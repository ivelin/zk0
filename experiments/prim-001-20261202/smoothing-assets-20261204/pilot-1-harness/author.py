#!/usr/bin/env python3
"""Smooth-resolve pilot — candidate stream authoring from a certified hint.

Mechanisms (PILOT_DESIGN.md §2 — nothing else is varied):
  A   de-paused re-time: drop every frame whose full 6-channel command is
      identical to the preceding frame. No path change, no parameter.
  B   waypoint re-plan: waypoints = hint poses at the slicing pilot's
      segment boundaries; per-segment frames = segment frames - segment
      still frames (slicing pilot's own measures), floored at 1 frame;
      arm channels minimum-jerk between waypoints; gripper channel =
      hint grip within the segment, linearly time-warped.
  B2  B + the hint's mid-segment pose as an extra waypoint in every
      segment (sub-span still-times measured on the hint with the same
      kin_measures at authoring time and logged).

Usage: author.py <hint.npz> <package_id> <A|B|B2> <out.npz> <log.json>
"""
import importlib.util
import json
import sys

import numpy as np

SEGMENTS = "<workspace>/research_notes/primitive-grid-search-20261202/slicing-pilot-20261203/work/segments_final.json"
SLICE = "<workspace>/research_notes/primitive-grid-search-20261202/slicing-pilot-20261203/work/slice.py"
PERIOD = 0.05


def load_kin():
    spec = importlib.util.spec_from_file_location("slicing_slice", SLICE)
    mod = importlib.util.module_from_spec(spec)
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(mod)  # slice.py re-runs its own main on import; its prints are not ours
    return mod.kin_measures


def minjerk(p0, p1, n):
    """n+1 poses from p0 to p1, min-jerk profile (zero end velocities)."""
    s = np.linspace(0.0, 1.0, n + 1)
    prof = 10 * s**3 - 15 * s**4 + 6 * s**5
    return p0[None, :] + (p1 - p0)[None, :] * prof[:, None]


def author_A(gt):
    keep = [0]
    for i in range(1, len(gt)):
        if not np.array_equal(gt[i], gt[i - 1]):
            keep.append(i)
    return gt[keep], {"kept_frames": len(keep), "dropped_frames": len(gt) - len(keep),
                      "kept_indices": keep}


def warp_grip(g, n):
    """Linearly resample grip segment g (len m+1) onto n+1 points."""
    if len(g) == n + 1:
        return g.copy()
    x_old = np.linspace(0.0, 1.0, len(g))
    x_new = np.linspace(0.0, 1.0, n + 1)
    return np.interp(x_new, x_old, g)


def author_B(gt, package_id, with_midpoints, kin_measures):
    segs_all = json.load(open(SEGMENTS))[package_id]["segments"]
    spans = []  # (f0, f1, still_frames, source)
    for s in segs_all:
        f0, f1 = int(s["frame_start"]), int(s["frame_end"])
        if with_midpoints and f1 - f0 >= 2:
            mid = (f0 + f1) // 2
            for a, b in ((f0, mid), (mid, f1)):
                m = kin_measures(gt[a:b + 1, :5], PERIOD)
                spans.append((a, b, int(round(m["still_s"] / PERIOD)), "B2-mid"))
        else:
            spans.append((f0, f1, int(round(float(s["still_s"]) / PERIOD)), "pilot-record"))
    out_arm, out_grip, log_spans, span_phases = [], [], [], []
    seg_by_span = []
    for s in segs_all:
        f0, f1 = int(s["frame_start"]), int(s["frame_end"])
        if with_midpoints and f1 - f0 >= 2:
            seg_by_span += [s.get("phase_label"), s.get("phase_label")]
        else:
            seg_by_span.append(s.get("phase_label"))
    for (f0, f1, still_f, source), ph in zip(spans, seg_by_span):
        frames_old = f1 - f0
        frames_new = max(1, frames_old - still_f)
        arm = minjerk(gt[f0, :5], gt[f1, :5], frames_new)
        grip = warp_grip(gt[f0:f1 + 1, 5], frames_new)
        if out_arm:
            arm, grip = arm[1:], grip[1:]
            span_phases.append([ph] * frames_new)
        else:
            span_phases.append([ph] * (frames_new + 1))
        out_arm.append(arm)
        out_grip.append(grip)
        log_spans.append({"f0": f0, "f1": f1, "frames_old": frames_old,
                          "still_frames": still_f, "frames_new": frames_new,
                          "still_source": source})
    arm = np.vstack(out_arm)
    grip = np.concatenate(out_grip)
    cand = np.column_stack([arm, grip])
    phases = [p for sp in span_phases for p in sp]
    return cand, {"spans": log_spans, "total_frames": int(len(cand)),
                  "frame_phase": phases}


if __name__ == "__main__":
    hint_path, package_id, mech, out_path, log_path = sys.argv[1:6]
    _npz = np.load(hint_path, allow_pickle=True)
    gt = np.asarray(_npz["gt"], float)
    if mech == "A":
        cand, log = author_A(gt)
    elif mech in ("B", "B2"):
        cand, log = author_B(gt, package_id, mech == "B2", load_kin())
    else:
        raise SystemExit(f"unknown mechanism {mech}")
    save = {"gt": cand.astype(np.float64)}
    if "frame_phase" in _npz.files:
        hint_phases = [str(x) for x in _npz["frame_phase"]]
        if mech == "A":
            save["frame_phase"] = np.array([hint_phases[i] for i in log["kept_indices"]])
        else:
            save["frame_phase"] = np.array(log.pop("frame_phase"))
    np.savez(out_path, **save)
    log.update({"mechanism": mech, "package": package_id,
                "hint_frames": int(len(gt)), "candidate_frames": int(len(cand))})
    json.dump(log, open(log_path, "w"), indent=1)
    print(json.dumps({"mechanism": mech, "hint_frames": len(gt),
                      "candidate_frames": len(cand)}))
