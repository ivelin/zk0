"""Measure terminal behaviour of the certified hint streams (dwell derivation).

For each hint: frame count, terminal exact-still run (arm channels), longest
still run, end grip command, grip range, frame_phase presence. These are the
measurements the terminal-dwell length derives from (PILOT_DESIGN amendment,
founder ruling 2026-12-03 ~08:54 CT).
"""
import glob
import sys
from pathlib import Path

import numpy as np

for f in sorted(glob.glob(sys.argv[1] if len(sys.argv) > 1 else "traj/*__hint.npz")):
    d = np.load(f)
    gt = d["gt"].astype(np.float64)
    steps = np.abs(np.diff(gt[:, :5], axis=0)).max(axis=1)
    n = 0
    for s in steps[::-1]:
        if s == 0.0:
            n += 1
        else:
            break
    best = cur = 0
    for s in steps:
        cur = cur + 1 if s == 0.0 else 0
        best = max(best, cur)
    print(f"{Path(f).name}: frames={len(gt)} terminal_still={n}f ({n*0.05:.2f}s) "
          f"longest_still={best}f ({best*0.05:.2f}s) end_grip={gt[-1,5]:.3f} "
          f"grip_min={gt[:,5].min():.3f} grip_max={gt[:,5].max():.3f} "
          f"has_phase={'frame_phase' in d}")
