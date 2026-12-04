#!/usr/bin/env python3
"""Smooth-resolve pilot — mirror executor.

Executes a 20 Hz command stream through the physics engine with EXACTLY
enforce_replay.py's drive semantics (protocol v2 P5: every trajectory
value is a servo command written to ctrl each substep, linear
interpolation between frames, frame-0 placement once, 0.25 s pre-settle,
1.0 s final settle; P4 grip conversion via grip_drive + the harness's
own _closedness_trace, copied verbatim). It exists to record what
enforce_replay does not: achieved arm qpos per frame, positions of
several named bodies, the final contact census among them, and an
optional 3-camera render for panel packages. It certifies nothing;
the official verification route stays enforce_replay.py / replay19.py.

Usage: exec_mirror.py <scene_xml> <traj.npz> <out.json> <body1,body2,...>
       [--render=<out.mp4>]
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE / "simstack" / "vmstack"))
sys.path.insert(0, str(_HERE / "simstack" / "vmstack" / "enforced"))
import twin_params as P  # noqa: E402
import grip_drive  # noqa: E402

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def closedness_trace(grip_deg):
    """enforce_replay._closedness_trace, verbatim semantics."""
    g = np.asarray(grip_deg, float)
    lo, hi = np.percentile(g, 5), np.percentile(g, 99)
    if hi - lo < P.GRIP_MIN_EXCURSION_DEG:
        return np.zeros_like(g), float(lo), float(hi), False
    return np.clip((hi - g) / (hi - lo), 0, 1), float(lo), float(hi), True


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    render = None
    for a in sys.argv[1:]:
        if a.startswith("--render="):
            render = a.split("=", 1)[1]
    scene_xml, traj_npz, out_json = args[0], args[1], args[2]
    bodies = args[3].split(",") if len(args) > 3 else []
    import mujoco

    gt = np.load(traj_npz)["gt"].astype(float)
    T = len(gt)
    gt_rad = np.radians(gt[:, :5])
    closed, g_lo, g_hi, chan_ok = closedness_trace(gt[:, 5])
    grip_joint_rad = 1.45 + closed * (0.10 - 1.45)

    model = mujoco.MjModel.from_xml_path(str(scene_xml))
    model.opt.timestep = P.TIMESTEP
    act_g = grip_drive.configure(model)
    act_arm = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, j) for j in JOINTS[:5]]
    data = mujoco.MjData(model)
    qadr = {j: int(model.joint(j).qposadr[0]) for j in JOINTS}
    bids = {b: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) for b in bodies}
    spf = max(1, int(round((1.0 / P.FPS) / P.TIMESTEP)))

    def set_arm(ff):
        i0 = int(math.floor(ff))
        i1 = min(i0 + 1, T - 1)
        f = ff - i0
        for k, a in enumerate(act_arm):
            data.ctrl[a] = gt_rad[i0, k] * (1 - f) + gt_rad[i1, k] * f
        data.ctrl[act_g] = grip_joint_rad[i0] * (1 - f) + grip_joint_rad[i1] * f

    ren = proc = None
    if render:
        import imageio_ffmpeg
        import subprocess
        cam_ids = []
        for n in ("topcam", "frontcam", "wristcam"):
            try:
                cam_ids.append(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, n))
            except Exception:
                pass
        W, H = 384, 288
        ren = mujoco.Renderer(model, height=H, width=W)
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        proc = subprocess.Popen([ff, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                 "-s", f"{len(cam_ids) * W}x{H}", "-r", "20", "-i", "-",
                                 "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                                 "-crf", "18", render],
                                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL)

    mujoco.mj_resetData(model, data)
    for k, j in enumerate(JOINTS[:5]):
        data.qpos[qadr[j]] = gt_rad[0, k]
    data.qpos[qadr["gripper"]] = grip_joint_rad[0]
    data.qvel[:] = 0.0
    set_arm(0.0)
    mujoco.mj_forward(model, data)
    for _ in range(int(0.25 / P.TIMESTEP)):
        set_arm(0.0)
        mujoco.mj_step(model, data)

    frames = []
    for fr in range(T):
        for s in range(spf):
            frac = (s + 1) / spf
            set_arm(min(fr + frac, T - 1))
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        row = {"frame": fr,
               "arm_qpos_deg": [round(float(np.degrees(data.qpos[qadr[j]])), 4) for j in JOINTS[:5]],
               "grip_qpos_rad": round(float(data.qpos[qadr["gripper"]]), 4)}
        for b, bid in bids.items():
            row[b] = [round(float(x), 5) for x in data.xpos[bid]]
        frames.append(row)
        if ren is not None:
            panels = []
            for cam in cam_ids:
                ren.update_scene(data, camera=cam)
                panels.append(ren.render())
            proc.stdin.write(np.concatenate(panels, axis=1).tobytes())
    for _ in range(int(P.SETTLE_S / P.TIMESTEP)):
        set_arm(T - 1)
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    if proc is not None:
        proc.stdin.close()
        proc.wait()

    names = {g: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom{g}"
             for g in range(model.ngeom)}
    bname = {bid: b for b, bid in bids.items()}
    contacts = []
    for i in range(data.ncon):
        c = data.contact[i]
        b1 = int(model.geom_bodyid[c.geom1])
        b2 = int(model.geom_bodyid[c.geom2])
        if b1 in bname and b2 in bname:
            contacts.append([bname[b1], bname[b2], round(float(c.dist), 6)])
    final = {b: [round(float(x), 5) for x in data.xpos[bid]] for b, bid in bids.items()}
    rec = {"scene": str(scene_xml), "trajectory": str(traj_npz), "n_frames": T,
           "grip_channel_ok": bool(chan_ok),
           "grip_norm": {"open_ref_deg": round(g_lo, 2), "closed_ref_deg": round(g_hi, 2)},
           "final_bodies": final, "final_contacts_among_named": contacts,
           "frames": frames}
    Path(out_json).write_text(json.dumps(rec, indent=1))
    print(json.dumps({"n_frames": T, "final_bodies": final,
                      "final_contacts_among_named": contacts}))


if __name__ == "__main__":
    main()
