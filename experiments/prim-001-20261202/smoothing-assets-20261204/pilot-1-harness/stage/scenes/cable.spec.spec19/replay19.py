#!/usr/bin/env python3
"""Wave-5 replay verification — fresh instance, distilled trajectory
at 20 FPS pacing (sibling semantics: each exported frame held for 100
physics steps), per-substep four-way jaw census (TIP/ROOT x FIXED/
MOVING, standing rule) with phase labels from the distilled frames,
then 2000 settle steps. Verifies the DISTILLED candidate end-to-end:
root-wedge pinch fractions per phase, seat reproduction, jaw-clear
withdrawal. Usage: wave5_replay.py [distilled_dir] [render]
"""
import sys, json, pathlib, numpy as np, mujoco
sys.path.insert(0, ".")
from teleop01_spec19_v2 import Seat, FOLDED

DD = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path("attempt1_distilled")
RENDER = len(sys.argv) > 2 and sys.argv[2] == "render"
z = np.load(DD / "distilled_traj.npz", allow_pickle=True)
gt = z["gt"]; frame_phase = [str(p) for p in z["frame_phase"]]
s = Seat(); s.settle(); m, d = s.m, s.d; s.reset()
BLOCK = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "clip_block")
GF = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
GB = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "gripper")
MB = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "moving_jaw_so101_v1")
d.qpos[:6] = FOLDED; mujoco.mj_forward(m, d)
_sp0 = d.site_xpos[GF].copy(); _R0 = d.site_xmat[GF].reshape(3, 3)
TIP_F, TIP_M, ROOT_F, ROOT_M = set(), set(), set(), set()
for g in s.jawset:
    bid = int(m.geom_bodyid[g])
    if bid not in (GB, MB): continue
    lx = float(((d.geom_xpos[g] - _sp0) @ _R0)[0])
    if bid == GB: (TIP_F if lx < -0.045 else ROOT_F).add(g)
    else: (TIP_M if lx < -0.045 else ROOT_M).add(g)
s.reset()
PHASE = ["replay"]
ALL_ROWS = []

def census_state():
    tf = tm = rf = rm = 0
    for c in d.contact:
        g1, g2 = int(c.geom1), int(c.geom2)
        for jg, cg in ((g1, g2), (g2, g1)):
            if cg in s.cableset:
                if jg in TIP_F: tf += 1
                elif jg in TIP_M: tm += 1
                elif jg in ROOT_F: rf += 1
                elif jg in ROOT_M: rm += 1
    return tf, tm, rf, rm

orig_step = mujoco.mj_step
def wrapped(mm, dd):
    orig_step(mm, dd)
    tf, tm, rf, rm = census_state()
    ALL_ROWS.append((PHASE[0], tf, tm, rf, rm, round(float(dd.qpos[5]), 4)))
mujoco.mj_step = wrapped

def seg_local(i):
    Rb = d.xmat[BLOCK].reshape(3, 3); return Rb.T @ (s.seg_centre(i) - d.xpos[BLOCK])
def seg_block_contact(i):
    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"cable_seg_{i}_geom")
    out = set()
    for c in d.contact:
        g = {int(c.geom1), int(c.geom2)}
        if gid in g:
            other = [x for x in g if x != gid][0]
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, other) or ""
            if nm in ("block_geom", "clip_jaw_a", "clip_jaw_b", "clip_end_wall", "clip_funnel_a", "clip_funnel_b"): out.add(nm)
    return sorted(out)
def criterion():
    seated, rows = [], {}
    for i in range(27):
        loc = seg_local(i)
        in_vol = abs(loc[0]) <= 0.006 and abs(loc[1] + 0.011) <= 0.012 and abs(loc[2]-0.061) <= 0.012
        con = seg_block_contact(i)
        if in_vol or con: rows[f"seg{i}"] = {"local_mm": np.round(1000*loc, 1).tolist(), "in_volume": bool(in_vol), "block_contacts": con}
        if in_vol and con: seated.append(i)
    return {"seated_segments": seated, "rows": rows}

ren = None; proc = None
if RENDER:
    import imageio_ffmpeg, subprocess
    cams = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, n) for n in ("topcam", "frontcam", "wristcam")]
    W, H = 384, 288
    ren = mujoco.Renderer(m, height=H, width=W)
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    proc = subprocess.Popen([ff, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{3*W}x{H}",
                             "-r", "20", "-i", "-", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                             "-crf", "18", str(DD / "multiview.mp4")], stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

peg_frames = 0; nonjaw_frames = 0
for fi, row in enumerate(gt):
    PHASE[0] = frame_phase[fi]
    d.ctrl[:6] = np.radians(row)
    for _ in range(100): mujoco.mj_step(m, d)
    c = s.contacts()
    if c["arm_peg"] > 0: peg_frames += 1
    if c["nonjaw_arm_cable"] > 0: nonjaw_frames += 1
    if ren is not None:
        panels = []
        for cam in cams:
            ren.update_scene(d, camera=cam); panels.append(ren.render())
        proc.stdin.write(np.concatenate(panels, axis=1).tobytes())
PHASE[0] = "settle"
settle_samples = {}
for _ in range(2000): mujoco.mj_step(m, d)
settle_samples["+2000"] = criterion()
for k in range(3):
    for _ in range(2000): mujoco.mj_step(m, d)
    settle_samples[f"+{4000 + 2000*k}"] = criterion()
mujoco.mj_step = orig_step
if proc is not None: proc.stdin.close(); proc.wait()

phases = sorted({r[0] for r in ALL_ROWS})
pidx = {p: i for i, p in enumerate(phases)}
cen = np.array([(pidx[r[0]], r[1], r[2], r[3], r[4], r[5]) for r in ALL_ROWS], dtype=np.float64)
np.savez(DD / "replay_census.npz", census=cen, phases=np.array(phases))

def summarize(rows):
    tf = np.array([r[1] for r in rows]); tm = np.array([r[2] for r in rows])
    rf = np.array([r[3] for r in rows]); rm = np.array([r[4] for r in rows])
    return {"substeps": len(rows),
            "frac_both_root": round(float(((rf > 0) & (rm > 0)).mean()), 3),
            "frac_both_tip": round(float(((tf > 0) & (tm > 0)).mean()), 3),
            "frac_fixed_root": round(float((rf > 0).mean()), 3),
            "frac_moving_root": round(float((rm > 0).mean()), 3),
            "frac_fixed_tip": round(float((tf > 0).mean()), 3),
            "frac_moving_tip": round(float((tm > 0).mean()), 3),
            "frac_any_jaw_cable": round(float(((tf + tm + rf + rm) > 0).mean()), 3)}
per_phase = {}
for p in phases:
    rows = [r for r in ALL_ROWS if r[0] == p]
    per_phase[p] = summarize(rows)
# retreat contact tail: last contact substep within retreat phase
retreat_rows = [r for r in ALL_ROWS if r[0] == "retreat"]
contact_idx = [i for i, r in enumerate(retreat_rows) if (r[1] + r[2] + r[3] + r[4]) > 0]
retreat_tail = {"retreat_substeps": len(retreat_rows),
                "contact_substeps": len(contact_idx),
                "last_contact_substep": (int(max(contact_idx)) if contact_idx else None),
                "contact_free_tail_substeps": (len(retreat_rows) - int(max(contact_idx)) - 1 if contact_idx else len(retreat_rows))}
final_c = s.contacts()
ver = {"replay": "fresh instance, distilled ctrl at 20 FPS pacing (100 physics steps/frame), then 2000 settle steps",
       "scene_sha256": "adcf644dd325dffe82a4a8d5d663c84a9dc5d944cefb2d3222fd98ae7caeacbb",
       "n_frames": int(len(gt)),
       "final_criterion": criterion(),
       "grip_q_final": round(float(d.qpos[5]), 3),
       "jaw_cable_pairs_final": final_c["jaw_cable"],
       "nonjaw_arm_cable_final": final_c["nonjaw_arm_cable"],
       "peg_contact_frames": peg_frames, "nonjaw_arm_cable_frames": nonjaw_frames,
       "per_phase_census": per_phase, "retreat_contact_tail": retreat_tail, "extended_settle_samples": settle_samples,
       "pinch_mm_final": np.round(1000*s.pinch(), 1).tolist()}
json.dump(ver, open(DD / "replay_verification.json", "w"), indent=1)
print(json.dumps(ver, indent=1))
print("DONE")
