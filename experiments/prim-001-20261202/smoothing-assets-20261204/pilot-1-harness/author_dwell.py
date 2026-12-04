#!/usr/bin/env python3
"""Author a terminal-dwell (D) variant of a completing candidate stream.

D stream = candidate stream + DWELL_FRAMES frames repeating the candidate's
final 6-channel command verbatim (grip state included — never forced).
The dwell is actively simulated by the executors (every frame is stepped
through MuJoCo); nothing is pasted into a recording.

DWELL_FRAMES derivation (PILOT_DESIGN.md Amendment 2, founder ruling
2026-12-03 ~08:54 CT): pooled still-run distribution of the four certified
hint streams (harness/still_runs.py, n=92 runs) — median 12 frames
(0.60 s at 20 Hz). The true target quantity, Navigator wait time, is an
unmeasured GAP; 12 frames is the recorded proxy, not a performance value.

Usage: author_dwell.py <candidate.npz> <out.npz> <log.json>
"""
import json
import sys
from pathlib import Path

import numpy as np

DWELL_FRAMES = 12  # derivation above; founder ruling 2026-12-03 ~08:54 CT


def main():
    src, out, log = sys.argv[1], sys.argv[2], sys.argv[3]
    d = np.load(src)
    gt = d["gt"].astype(np.float64)
    hold = np.repeat(gt[-1:], DWELL_FRAMES, axis=0)
    new = np.concatenate([gt, hold], axis=0)
    payload = {"gt": new}
    if "frame_phase" in d:
        ph = list(d["frame_phase"])
        payload["frame_phase"] = np.array(ph + [ph[-1]] * DWELL_FRAMES)
    np.savez(out, **payload)
    Path(log).write_text(json.dumps({
        "mechanism": "D (terminal dwell, founder ruling 2026-12-03 ~08:54 CT)",
        "source_candidate": str(src),
        "candidate_frames": int(len(gt)),
        "dwell_frames": DWELL_FRAMES,
        "dwell_derivation": "median still-run of the pooled certified-hint "
                            "still-run distribution (n=92, harness/still_runs.py); "
                            "Navigator wait time itself is an unmeasured GAP",
        "dwell_command": "candidate final 6-channel command repeated verbatim "
                         "(grip state = the solution's own end state)",
        "total_frames": int(len(new)),
    }, indent=1))
    print(json.dumps({"candidate_frames": int(len(gt)),
                      "dwell_frames": DWELL_FRAMES,
                      "total_frames": int(len(new))}))


if __name__ == "__main__":
    main()
