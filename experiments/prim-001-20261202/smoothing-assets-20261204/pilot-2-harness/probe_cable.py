#!/usr/bin/env python3
"""Pilot-2 cable geometry probe (planning evidence, not a verification).

Steps a cable stream through the cable lane's Seat stack (replay19's own
route) and records, per frame: gripperframe site position, gripper joint
qpos, and the jaw x cable contact-pair count; at the end: cable segment
centres for segments 20..26 in world coordinates. Used by the smoother to
design the replacement retreat from measured geometry.

Usage: probe_cable.py <distilled_traj.npz> <out.json>   (run from the cable scene dir)
"""
import json
import sys

import numpy as np
import mujoco

sys.path.insert(0, ".")
from teleop01_spec19_v2 import Seat, FOLDED

z = np.load(sys.argv[1], allow_pickle=True)
gt = z["gt"]
s = Seat(); s.settle(); m, d = s.m, s.d; s.reset()
GF = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
d.qpos[:6] = FOLDED
mujoco.mj_forward(m, d)
s.reset()

rows = []
for fi, row in enumerate(gt):
    d.ctrl[:6] = np.radians(row)
    for _ in range(100):
        mujoco.mj_step(m, d)
    c = s.contacts()
    rows.append({"frame": fi,
                 "grip_site": [round(float(x), 4) for x in d.site_xpos[GF]],
                 "grip_qpos": round(float(d.qpos[5]), 4),
                 "jaw_cable_pairs": c["jaw_cable"],
                 "nonjaw_arm_cable": c["nonjaw_arm_cable"]})
segs = {i: [round(float(x), 4) for x in s.seg_centre(i)] for i in range(20, 27)}
out = {"n_frames": int(len(gt)), "frames": rows,
       "seg_centres_world_at_end": segs,
       "grip_site_final": rows[-1]["grip_site"]}
json.dump(out, open(sys.argv[2], "w"), indent=1)
print(json.dumps({"n_frames": len(gt), "seg_centres": segs,
                  "grip_site_final": rows[-1]["grip_site"]}))
