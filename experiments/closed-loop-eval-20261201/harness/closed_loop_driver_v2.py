#!/usr/bin/env python
"""Closed-loop eval — sim driver (seat venv: MuJoCo 4.0.1, certified stack).

Drives ONE certified sim scene with a trained SmolVLA checkpoint served by
policy_server.py. The policy runs through its own declared interface:
rendered cameras + joint state in the DATASET convention, action chunks
of 50 at 20 fps, the engine stepping 100 substeps/frame at 2000 Hz with
linear ctrl interpolation between action frames — the exact stepping
semantics of enforce_replay.py (P5: actions are servo COMMANDS to ctrl;
qpos/qvel are never written after init).

Interface mappings (all recorded in the run manifest):
- wrist_roll: twin = recorded - 90 deg (shared-layer finding L2, settled
  in the eye lane, verdict panels/eye_drops_to_basket__ep1643_v2__legB).
  State to policy adds +90; policy actions subtract 90.
- gripper: dataset degrees <-> twin joint radians via the episode's own
  recorded gripper percentiles (p5 = open ref, p99 = closed ref), the
  replay stack's per-episode normalisation (_closedness_trace semantics,
  LOW = closed): closedness = clip((hi - deg)/(hi - lo), 0, 1);
  joint_rad = 1.45 + closedness * (0.10 - 1.45).
- init: folded home (scene keyframe where present; the standard folded
  values constructed at reset for ep1643 v3.1, mirroring pilot1643_v4.py),
  ctrl initialised to the start state, 0.25 s settle.
"""
import argparse, hashlib, io, json, socket, struct, sys, time
from pathlib import Path
import numpy as np

ENF = Path.home() / ("<seat-home>/validator-sets-20261123/"
                     "coverage-topup-work/vmstack/enforced")
sys.path.insert(0, str(ENF.parent))
sys.path.insert(0, str(ENF))
import twin_params as P  # noqa: E402
import grip_drive  # noqa: E402
import mujoco  # noqa: E402

JOINTS5 = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex",
           "wrist_roll"]
ALL_JOINTS = JOINTS5 + ["gripper"]
FOLDED = (0.0, -1.745329252, -1.308996939, 1.570796327, 0.0, 0.0)
GRIP_OPEN_RAD, GRIP_CLOSED_RAD = 1.45, 0.10
POLICY_CAM_RES = {"front": (1024, 576), "top": (1024, 576),
                  "wrist": (1280, 720)}   # (W, H) dataset-native
VIDEO_CAM_W, VIDEO_CAM_H = 512, 288
CHUNK = 50


def recv_exact(conn, n):
    buf = b""
    while len(buf) < n:
        part = conn.recv(n - len(buf))
        if not part:
            raise ConnectionError("socket closed")
        buf += part
    return buf


def query_policy(conn, state, imgs, chunk_idx, seed_base):
    buf = io.BytesIO()
    np.savez(buf, state=state.astype(np.float32),
             img_front=imgs["front"], img_top=imgs["top"],
             img_wrist=imgs["wrist"], chunk_idx=chunk_idx,
             seed_base=seed_base)
    data = buf.getvalue()
    conn.sendall(struct.pack("<Q", len(data)) + data)
    (n,) = struct.unpack("<Q", recv_exact(conn, 8))
    resp = np.load(io.BytesIO(recv_exact(conn, n)))
    return resp["chunk"].astype(np.float64)


def resolve_tracked_bodies(model, kind):
    """Resolve tracked object body names for a task kind against the
    loaded model. Names verified from certified scene XMLs in the seat
    tree (validator-sets-20261123 staging + package scenes, scenes-v4,
    photoreal variant packages):
      block: cube_a, cube_b | eye: carton, basket
      tool:  tool (the tool body), tray (its target/holder body)
      ring:  ring, peg
      cable: cable_seg_<n> for every n present (count varies: 24 in the
             package scenes, 20 in cable_clip__ep2169_v4) + clip_block
    Fallback (documented, never silent): an exact name wins; otherwise a
    UNIQUE body whose name contains the token (tool/tray/ring/peg/clip)
    is used. Cable segments are enumerated by the regex cable_seg_(<digits>)
    over all body names, sorted numerically. The resolved names are
    logged into the manifest (tracked_bodies). If any required body
    cannot be resolved, raise SystemExit listing the scene's bodies --
    fail loudly, never run blind.
    """
    import re
    all_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
                 for i in range(model.nbody)]
    all_names = [n for n in all_names if n]

    def exact_or_unique_token(want, token):
        if want in all_names:
            return want
        hits = [n for n in all_names if token in n.lower()]
        if len(hits) == 1:
            print(f"[driver] body fallback: {want!r} -> {hits[0]!r}",
                  flush=True)
            return hits[0]
        return None

    if kind == "block":
        wanted = [("cube_a", "cube_a"), ("cube_b", "cube_b")]
        resolved = [exact_or_unique_token(w, t) for w, t in wanted]
    elif kind == "eye":
        wanted = [("carton", "carton"), ("basket", "basket")]
        resolved = [exact_or_unique_token(w, t) for w, t in wanted]
    elif kind == "tool":
        resolved = [exact_or_unique_token("tool", "tool"),
                    exact_or_unique_token("tray", "tray")]
    elif kind == "ring":
        resolved = [exact_or_unique_token("ring", "ring"),
                    exact_or_unique_token("peg", "peg")]
    elif kind == "cable":
        segs = []
        for n in all_names:
            m = re.fullmatch(r"cable_seg_(\d+)", n)
            if m:
                segs.append((int(m.group(1)), n))
        resolved = [n for _, n in sorted(segs)]
        clip = exact_or_unique_token("clip_block", "clip")
        if clip is not None:
            resolved.append(clip)
        if not resolved:
            resolved = [None]
    else:  # argparse choices make this unreachable
        resolved = [None]
    if any(r is None for r in resolved):
        raise SystemExit(
            f"FATAL: task-kind {kind!r}: could not resolve tracked "
            f"bodies in scene; resolved={resolved}; scene bodies="
            f"{sorted(all_names)}")
    return {nm: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, nm)
            for nm in resolved}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--task-kind", choices=["block", "eye", "tool", "ring", "cable"], required=True)
    ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--socket", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--grip-lo", type=float, required=True)
    ap.add_argument("--grip-hi", type=float, required=True)
    ap.add_argument("--seed-base", type=int, required=True)
    ap.add_argument("--ckpt-name", required=True)
    ap.add_argument("--ckpt-path", required=True)
    ap.add_argument("--task-string", required=True)
    ap.add_argument("--canonical-scene-sha256", default="")
    args = ap.parse_args()

    out = Path(args.out_dir)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    scene_sha = hashlib.sha256(Path(args.scene).read_bytes()).hexdigest()

    model = mujoco.MjModel.from_xml_path(args.scene)
    model.opt.timestep = P.TIMESTEP
    model.vis.global_.offwidth = 1280
    model.vis.global_.offheight = 720
    act_g = grip_drive.configure(model)
    act_arm = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, j)
               for j in JOINTS5]
    data = mujoco.MjData(model)
    qadr = {j: int(model.joint(j).qposadr[0]) for j in ALL_JOINTS}

    # ---- init: folded home + ctrl init + 0.25 s settle (pilot semantics)
    kf = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "folded_home")
    if kf >= 0:
        mujoco.mj_resetDataKeyframe(model, data, kf)
        init_mode = "folded_home keyframe"
    else:
        mujoco.mj_resetData(model, data)
        for j, v in zip(ALL_JOINTS, FOLDED):
            data.qpos[qadr[j]] = v
        init_mode = "folded_home constructed at reset (pilot1643 pattern)"
    for k, a in enumerate(act_arm):
        data.ctrl[a] = float(data.qpos[qadr[JOINTS5[k]]])
    data.ctrl[act_g] = float(data.qpos[qadr["gripper"]])
    steps_per_frame = max(1, int(round((1.0 / P.FPS) / P.TIMESTEP)))
    for _ in range(int(0.25 / P.TIMESTEP)):
        mujoco.mj_step(model, data)

    cam_ids = {nm: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, nm)
               for nm in ["topcam", "frontcam", "wristcam"]}
    ren_policy = {nm: mujoco.Renderer(model, height=h, width=w)
                  for nm, (w, h) in [("frontcam", POLICY_CAM_RES["front"]),
                                     ("topcam", POLICY_CAM_RES["top"]),
                                     ("wristcam", POLICY_CAM_RES["wrist"])]}
    ren_video = mujoco.Renderer(model, height=VIDEO_CAM_H, width=VIDEO_CAM_W)

    def render(ren, cam):
        ren.update_scene(data, camera=cam)
        return ren.render().copy()

    def policy_state():
        q = np.array([np.degrees(data.qpos[qadr[j]]) for j in ALL_JOINTS])
        # twin -> recorded convention
        q[4] += 90.0  # wrist_roll
        closedness = float(np.clip(
            (GRIP_OPEN_RAD - float(data.qpos[qadr["gripper"]])) /
            (GRIP_OPEN_RAD - GRIP_CLOSED_RAD), 0, 1))
        q[5] = args.grip_hi - closedness * (args.grip_hi - args.grip_lo)
        return q

    def grip_closedness_actual():
        return float(np.clip(
            (GRIP_OPEN_RAD - float(data.qpos[qadr["gripper"]])) /
            (GRIP_OPEN_RAD - GRIP_CLOSED_RAD), 0, 1))

    obj_bids = resolve_tracked_bodies(model, args.task_kind)
    print(f"[driver] tracked bodies ({args.task_kind}): "
          f"{list(obj_bids)}", flush=True)

    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    conn.connect(args.socket)

    from PIL import Image
    trace = []
    chunk = None
    prev_targets = None  # (5 arm rad, grip rad) applied at previous frame
    t0 = time.time()
    n_frames = args.budget
    for f in range(n_frames):
        if f % CHUNK == 0:
            imgs = {"front": render(ren_policy["frontcam"], "frontcam"),
                    "top": render(ren_policy["topcam"], "topcam"),
                    "wrist": render(ren_policy["wristcam"], "wristcam")}
            chunk = query_policy(conn, policy_state(), imgs, f // CHUNK,
                                 args.seed_base)
        act = chunk[f % CHUNK]  # dataset convention, degrees
        arm_deg = act[:5].copy()
        arm_deg[4] -= 90.0  # recorded -> twin wrist_roll
        arm_rad = np.radians(arm_deg)
        closedness_cmd = float(np.clip(
            (args.grip_hi - act[5]) / (args.grip_hi - args.grip_lo), 0, 1))
        grip_rad = GRIP_OPEN_RAD + closedness_cmd * (
            GRIP_CLOSED_RAD - GRIP_OPEN_RAD)
        targets = (arm_rad, grip_rad)
        if prev_targets is None:
            prev_targets = (np.array([data.ctrl[a] for a in act_arm]),
                            float(data.ctrl[act_g]))
        for s in range(steps_per_frame):
            frac = (s + 1) / steps_per_frame
            for k, a in enumerate(act_arm):
                data.ctrl[a] = prev_targets[0][k] * (1 - frac) + \
                    targets[0][k] * frac
            data.ctrl[act_g] = prev_targets[1] * (1 - frac) + \
                targets[1] * frac
            mujoco.mj_step(model, data)
        prev_targets = targets
        # video frame (grid top|front|wrist)
        grid = np.concatenate(
            [render(ren_video, "topcam"), render(ren_video, "frontcam"),
             render(ren_video, "wristcam")], axis=1)
        Image.fromarray(grid).save(out / "frames" / f"frame_{f:04d}.jpg",
                                   quality=90)
        row = {"frame": f,
               "qpos_deg_twin": [round(float(np.degrees(data.qpos[qadr[j]])), 4)
                                 for j in ALL_JOINTS],
               "action_deg_recorded": [round(float(x), 4) for x in act],
               "grip_closedness": round(grip_closedness_actual(), 4)}
        for nm, bid in obj_bids.items():
            row[nm + "_pos"] = [round(float(x), 5) for x in data.xpos[bid]]
        trace.append(row)
        if f % 50 == 0:
            print(f"[driver] frame {f}/{n_frames}", flush=True)

    # ---- final settle 1.0 s holding last targets, then outcome features
    for _ in range(int(1.0 / P.TIMESTEP)):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    feats = {"gripper_joint_rad": float(data.qpos[qadr["gripper"]]),
             "gripper_closedness_end": grip_closedness_actual(),
             "arm_qpos_deg_twin": [float(np.degrees(data.qpos[qadr[j]]))
                                   for j in ALL_JOINTS]}
    for nm, bid in obj_bids.items():
        feats[nm + "_pos_end"] = [float(x) for x in data.xpos[bid]]
    if args.task_kind == "eye":
        # basket interior extent from its geoms' world AABBs
        basket_bid = obj_bids["basket"]
        los, his = [], []
        for g in range(model.ngeom):
            if int(model.geom_bodyid[g]) == basket_bid:
                c = data.geom_xpos[g]
                r = float(model.geom_rbound[g])
                los.append(c - r)
                his.append(c + r)
        lo, hi = np.min(los, axis=0), np.max(his, axis=0)
        feats["basket_aabb_lo"] = [float(x) for x in lo]
        feats["basket_aabb_hi"] = [float(x) for x in hi]
        cp = np.array(feats["carton_pos_end"])
        feats["carton_xy_inside_basket_aabb"] = bool(
            lo[0] <= cp[0] <= hi[0] and lo[1] <= cp[1] <= hi[1])
        contacts = set()
        for i in range(data.ncon):
            b1 = int(model.geom_bodyid[data.contact[i].geom1])
            b2 = int(model.geom_bodyid[data.contact[i].geom2])
            if obj_bids["carton"] in (b1, b2):
                other = b2 if b1 == obj_bids["carton"] else b1
                contacts.add(mujoco.mj_id2name(
                    model, mujoco.mjtObj.mjOBJ_BODY, other))
        feats["carton_contacts_end"] = sorted(c for c in contacts if c)
    elif args.task_kind == "block":
        a = np.array(feats["cube_a_pos_end"])
        b = np.array(feats["cube_b_pos_end"])
        top, bot = (a, b) if a[2] > b[2] else (b, a)
        feats["cube_centre_dz_mm"] = float((top[2] - bot[2]) * 1000)
        feats["cube_centre_xy_offset_mm"] = float(
            np.linalg.norm((top - bot)[:2]) * 1000)
        pair = False
        for i in range(data.ncon):
            b1 = int(model.geom_bodyid[data.contact[i].geom1])
            b2 = int(model.geom_bodyid[data.contact[i].geom2])
            if {b1, b2} == {obj_bids["cube_a"], obj_bids["cube_b"]}:
                pair = True
        feats["cube_cube_contact_end"] = pair


    else:
        # generic features for tool / ring / cable: every tracked body's
        # end position is already in feats (<name>_pos_end above); add
        # the end contact set involving tracked bodies (body names).
        contacts = {nm: set() for nm in obj_bids}
        for i in range(data.ncon):
            b1 = int(model.geom_bodyid[data.contact[i].geom1])
            b2 = int(model.geom_bodyid[data.contact[i].geom2])
            for nm, bid in obj_bids.items():
                if bid in (b1, b2):
                    other = b2 if b1 == bid else b1
                    oname = mujoco.mj_id2name(
                        model, mujoco.mjtObj.mjOBJ_BODY, other)
                    if oname:
                        contacts[nm].add(oname)
        feats["tracked_contacts_end"] = {
            nm: sorted(s) for nm, s in contacts.items()}
        if args.task_kind == "ring":
            # Peg axis: in the certified ring scenes the peg body's
            # geoms are cylinders offset only along the body's local
            # +z (pos="0 0 <z>"), so the peg body origin (data.xpos)
            # lies on the peg axis; the xy distance from the ring body
            # origin to that axis is well-defined.
            ring_nm, peg_nm = list(obj_bids)[:2]
            rp = np.array(feats[ring_nm + "_pos_end"])
            pp = np.array(feats[peg_nm + "_pos_end"])
            feats["ring_peg_axis_xy_dist_mm"] = float(
                np.linalg.norm((rp - pp)[:2]) * 1000)

    np.savez_compressed(out / "trace.npz",
                        trace=json.dumps(trace))
    manifest = {
        "lane": "closed-loop checkpoint eval (protocol SSOT 7.5)",
        "ckpt_name": args.ckpt_name, "ckpt_path": args.ckpt_path,
        "task_string": args.task_string, "task_kind": args.task_kind,
        "scene_path": args.scene, "scene_sha256_as_run": scene_sha,
        "scene_sha256_canonical": args.canonical_scene_sha256,
        "seed_base": args.seed_base, "budget_frames": n_frames,
        "fps": P.FPS, "timestep": P.TIMESTEP,
        "engine": f"MuJoCo {mujoco.__version__}",
        "init": init_mode,
        "grip_refs_recorded_deg": {"p5_open_ref": args.grip_lo,
                                   "p99_closed_ref": args.grip_hi},
        "interface_mappings": {
            "wrist_roll": "twin = recorded - 90 deg (L2, eye legB verdict)",
            "gripper": "closedness via episode p5/p99 refs; joint rad "
                       "1.45 open -> 0.10 closed (enforce_replay map)",
            "cameras": "front/top/wrist rendered dataset-native; policy "
                       "preprocessor of record applied server-side"},
        "wall_s": round(time.time() - t0, 1),
        "tracked_bodies": list(obj_bids),
        "outcome_features": feats,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({"done": True, "outcome_features": feats}, indent=1),
          flush=True)
    conn.close()


if __name__ == "__main__":
    main()
