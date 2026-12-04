"""Pooled still-run distribution of the certified hint streams.

Every maximal exact-zero arm-step run of >=1 frame, pooled across the four
pilot hints: count, median, quartiles. The terminal-dwell length derives
from this distribution (PILOT_DESIGN amendment, founder ruling 2026-12-03
~08:54 CT): the median seam pause the certified pipeline itself exhibits.
"""
import glob

import numpy as np

runs = []
per = {}
for f in sorted(glob.glob("traj/*__hint.npz")):
    gt = np.load(f)["gt"].astype(np.float64)
    steps = np.abs(np.diff(gt[:, :5], axis=0)).max(axis=1)
    cur = 0
    mine = []
    for s in steps:
        if s == 0.0:
            cur += 1
        elif cur:
            mine.append(cur)
            cur = 0
    if cur:
        mine.append(cur)
    per[f.split("/")[-1]] = mine
    runs.extend(mine)
runs = np.array(runs)
print(f"pooled still runs: n={len(runs)} total={runs.sum()} frames")
print(f"median={np.median(runs):.1f} f ({np.median(runs)*0.05:.2f} s) "
      f"p25={np.percentile(runs,25):.1f} p75={np.percentile(runs,75):.1f} "
      f"mean={runs.mean():.1f} max={runs.max()}")
for k, v in per.items():
    print(f"  {k}: {len(v)} runs, median {np.median(v) if v else 0:.1f} f")
