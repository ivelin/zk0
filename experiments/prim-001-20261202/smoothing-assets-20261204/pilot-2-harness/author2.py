#!/usr/bin/env python3
"""Pilot-2 frontier-model smoother — authoring renderer.

This tool contains NO smoothing policy. It renders the smoother model's
per-attempt design decisions (logged in ATTEMPTS.md before execution)
into a new 20 Hz command stream. Modes:

  warp     Per-span smooth time-warp of the hint path. Spans are given as
           hint-frame ranges with target frame counts; endpoints pinned;
           the path geometry is the hint's own (poses sampled on the hint
           path by linear interpolation). Protected windows are expressed
           by the designer as spans whose target = their hint length.
           --spans "a:b:n,a:b:n,..." covering [0, T-1] contiguously,
           where n = number of NEW frames in the span (span contributes
           n frames; consecutive spans share the boundary frame).

  hermite  Waypoint re-path with pass-through velocities. Waypoints are
           hint frame indices; per-span frame counts are the designer's;
           arm poses follow cubic Hermite curves whose waypoint
           velocities are Catmull-Rom estimates scaled by --vel-scale
           (1.0 = raw Catmull-Rom; the zero-velocity min-jerk of pilot 1
           is the vel-scale 0 special case, NOT used here unless the
           designer says so). Grip channel: linear warp per span between
           waypoint grip values (pilot-1 B convention).
           --waypoints "f0,f1,..." --span-frames "n1,n2,..."

  retreat  (cable) Keep the hint stream through --cut (inclusive), then
           append an authored retreat: min-jerk spans between waypoints
           given as joint-offsets (degrees, 5 arm channels) from the cut
           pose, cumulative. Grip: --grip-to G ramps the grip channel
           linearly to G over the first appended span, then holds; without
           it the grip holds the cut value. Appended frames are labelled
           "retreat" in frame_phase.
           --cut F --moves "d1,d2,d3,d4,d5:n;d1,...:n;..."

Every mode writes a JSON log with the full parameter set and the
designer's --rationale string. Usage:
  author2.py <hint.npz> <mode> <out.npz> <log.json> --rationale "..." [mode opts]
"""
import argparse
import json
import sys

import numpy as np


def sample_path(gt, pos):
    """Sample the 6-channel stream at fractional frame positions (linear)."""
    pos = np.clip(pos, 0, len(gt) - 1)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, len(gt) - 1)
    f = (pos - i0)[:, None]
    return gt[i0] * (1 - f) + gt[i1] * f


def mode_warp(gt, spans):
    pos = []
    for (a, b, n) in spans:
        seg = np.linspace(a, b, n + 1)
        pos.append(seg if not pos else seg[1:])
    pos = np.concatenate(pos)
    return sample_path(gt, pos), {"positions": [round(float(x), 3) for x in pos]}


def mode_hermite(gt, wps, span_frames, vel_scale):
    W = gt[wps]  # (m, 6)
    m = len(wps)
    # Catmull-Rom velocities (deg per frame) on arm channels at waypoints
    vel = np.zeros((m, 5))
    for k in range(m):
        if k == 0:
            vel[k] = (W[1, :5] - W[0, :5]) / span_frames[0]
        elif k == m - 1:
            vel[k] = (W[m - 1, :5] - W[m - 2, :5]) / span_frames[-1]
        else:
            vel[k] = vel_scale * (W[k + 1, :5] - W[k - 1, :5]) / (span_frames[k - 1] + span_frames[k])
    out = [W[0]]
    for k, n in enumerate(span_frames):
        p0, p1 = W[k, :5], W[k + 1, :5]
        v0, v1 = vel[k] * n, vel[k + 1] * n
        s = np.linspace(0, 1, n + 1)[1:, None]
        h00 = 2 * s**3 - 3 * s**2 + 1
        h10 = s**3 - 2 * s**2 + s
        h01 = -2 * s**3 + 3 * s**2
        h11 = s**3 - s**2
        arm = h00 * p0 + h10 * v0 + h01 * p1 + h11 * v1
        grip = np.linspace(W[k, 5], W[k + 1, 5], n + 1)[1:, None]
        out.append(np.column_stack([arm, grip]))
    return np.vstack(out), {"waypoint_velocities_deg_per_frame": np.round(vel, 4).tolist()}


def minjerk(p0, p1, n):
    s = np.linspace(0.0, 1.0, n + 1)
    prof = 10 * s**3 - 15 * s**4 + 6 * s**5
    return p0[None, :] + (p1 - p0)[None, :] * prof[:, None]


def mode_minjerk(gt, wps, span_frames):
    """Pilot-1 B's profile exactly (zero-velocity min-jerk between waypoint
    poses; grip linear warp per span) — the span budgets are the designer's,
    which is the only difference from pilot-1 author.py's B."""
    W = gt[wps]
    out = [W[0]]
    for k, n in enumerate(span_frames):
        arm = minjerk(W[k, :5], W[k + 1, :5], n)[1:]
        grip = np.linspace(W[k, 5], W[k + 1, 5], n + 1)[1:, None]
        out.append(np.column_stack([arm, grip]))
    return np.vstack(out), {}


def mode_retreat(gt, cut, moves, grip_to):
    base = gt[:cut + 1].copy()
    pose = gt[cut].copy()
    appended = []
    for i, (off, n) in enumerate(moves):
        target = pose.copy()
        target[:5] = pose[:5] + np.asarray(off, float)
        target[5] = pose[5]
        seg = minjerk(pose, target, n)
        grip = seg[:, 5].copy()
        if grip_to is not None:
            if i == 0:
                grip = np.linspace(pose[5], grip_to, n + 1)
            else:
                grip[:] = grip_to
        elif i > 0:
            grip[:] = pose[5] if grip_to is None else grip
        seg[:, 5] = grip
        appended.append(seg[1:])
        pose = target
        if grip_to is not None:
            pose[5] = grip_to
    cand = np.vstack([base] + appended) if appended else base
    return cand, {"cut_pose": gt[cut].round(3).tolist(),
                  "appended_frames": int(sum(n for _, n in moves))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hint")
    ap.add_argument("mode", choices=["warp", "hermite", "minjerk", "retreat"])
    ap.add_argument("out")
    ap.add_argument("log")
    ap.add_argument("--rationale", required=True)
    ap.add_argument("--spans")
    ap.add_argument("--waypoints")
    ap.add_argument("--span-frames")
    ap.add_argument("--vel-scale", type=float, default=1.0)
    ap.add_argument("--cut", type=int)
    ap.add_argument("--moves")
    ap.add_argument("--grip-to", type=float)
    a = ap.parse_args()

    z = np.load(a.hint, allow_pickle=True)
    gt = np.asarray(z["gt"], float)
    T = len(gt)
    log = {"mode": a.mode, "rationale": a.rationale, "hint": a.hint,
           "hint_frames": int(T)}

    if a.mode == "warp":
        spans = []
        for tok in a.spans.split(","):
            x, y, n = tok.split(":")
            spans.append((int(x), int(y), int(n)))
        assert spans[0][0] == 0 and spans[-1][1] <= T - 1, "spans must start at 0 and end at or before T-1 (an early end truncates the stream there, e.g. a front warp feeding retreat mode)"
        for (x0, y0, _), (x1, _, _) in zip(spans, spans[1:]):
            assert y0 == x1, "spans must be contiguous"
        cand, extra = mode_warp(gt, spans)
        log.update({"spans": spans, **extra})
        log.pop("positions", None)
        phases = None
        if "frame_phase" in z.files:
            hp = [str(p) for p in z["frame_phase"]]
            pos = []
            for (x, y, n) in spans:
                seg = np.linspace(x, y, n + 1)
                pos.append(seg if not pos else seg[1:])
            pos = np.concatenate(pos)
            phases = [hp[int(round(p))] for p in pos]
    elif a.mode in ("hermite", "minjerk"):
        wps = [int(x) for x in a.waypoints.split(",")]
        sf = [int(x) for x in a.span_frames.split(",")]
        assert len(sf) == len(wps) - 1 and wps[0] == 0 and wps[-1] == T - 1
        if a.mode == "hermite":
            cand, extra = mode_hermite(gt, wps, sf, a.vel_scale)
        else:
            cand, extra = mode_minjerk(gt, wps, sf)
        log.update({"waypoints": wps, "span_frames": sf,
                    "vel_scale": a.vel_scale, **extra})
        phases = None
        if "frame_phase" in z.files:
            hp = [str(p) for p in z["frame_phase"]]
            phases = []
            for k, n in enumerate(sf):
                seg = np.linspace(wps[k], wps[k + 1], n + 1)
                seg = seg if k == 0 else seg[1:]
                phases += [hp[int(round(p))] for p in seg]
    else:
        moves = []
        for tok in a.moves.split(";"):
            off, n = tok.rsplit(":", 1)
            moves.append(([float(x) for x in off.split(",")], int(n)))
        cand, extra = mode_retreat(gt, a.cut, moves, a.grip_to)
        log.update({"cut": a.cut, "moves": moves, "grip_to": a.grip_to, **extra})
        phases = None
        if "frame_phase" in z.files:
            hp = [str(p) for p in z["frame_phase"]]
            phases = hp[:a.cut + 1] + ["retreat"] * (len(cand) - a.cut - 1)

    save = {"gt": cand.astype(np.float64)}
    if phases is not None:
        save["frame_phase"] = np.array(phases)
    np.savez(a.out, **save)
    log["candidate_frames"] = int(len(cand))
    json.dump(log, open(a.log, "w"), indent=1)
    print(json.dumps({"mode": a.mode, "hint_frames": T,
                      "candidate_frames": int(len(cand))}))


if __name__ == "__main__":
    main()
