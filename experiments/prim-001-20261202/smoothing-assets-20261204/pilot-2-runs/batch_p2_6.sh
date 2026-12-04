#!/bin/bash
# Pilot 2 — batch 6: K1 baselines for eye/spec03/cable + eye Y1 + spec03 P1 + cable probe.
set -u
R=$HOME/muse-work/smooth-resolve-pilot2-20261203
PY=$HOME/muse-work/zk0-sim-seat-20261127/venv/bin/python
export JOB_GUARD_MEM_FLOOR_MB=16000 JOB_GUARD_ALLOW_NO_MIRROR=1
G() { local label=$1; shift; echo "### $label $(date -Is)";
  <run-home>/tools/job_guard.sh "$R/guard-runs/$label" "$label" active -- "$@" > "$R/out/$label.log" 2>&1;
  echo "### $label done rc=$? $(date -Is)"; }
cd "$R"
EYE_XML="$R/scenes/eye.spec.spec00.texvar1/scene/eye_drops_to_basket__spec00__texvar1.xml"
SP3_XML="$R/scenes/block.spec.spec03.texvar1/scene/block_stack__spec03_v2__texvar1__v4cam.xml"

# --- K1 baselines ---
G base-eye "$R/run_replay.sh" base-eye eye_drops_to_basket 0 pilot2-baseline \
  "$EYE_XML" "$R/traj/eye.spec.spec00.texvar1__hint.npz" \
  "$R/out/eye.spec.spec00.texvar1__baseline.json" carton
G base-spec03-mirror "$PY" "$R/exec_mirror.py" "$SP3_XML" \
  "$R/traj/block.spec.spec03.texvar1__hint.npz" \
  "$R/out/block.spec.spec03.texvar1__mirror-hint.json" cube_a,cube_b
mkdir -p "$R/cable-dirs/p2-baseline"
cp "$R/traj/cable.spec.spec19__hint.npz" "$R/cable-dirs/p2-baseline/distilled_traj.npz"
( cd "$R/scenes/cable.spec.spec19" && G base-cable-p2 "$PY" replay19.py "$R/cable-dirs/p2-baseline" )

# --- eye Y1 (hermite pass-through) ---
G author-eye-Y1 "$PY" "$R/author2.py" "$R/traj/eye.spec.spec00.texvar1__hint.npz" hermite \
  "$R/traj/eye.spec.spec00.texvar1__Y1.npz" "$R/out/eye.spec.spec00.texvar1__Y1.author.json" \
  --rationale "Beat mechanical B (565f, rev10, eff0.348, zero-velocity stops at every waypoint): same boundary+midpoint waypoints and B's still-removed span budgets, but cubic Hermite with Catmull-Rom pass-through velocities (vel-scale 1.0) so the path does not stop at waypoints." \
  --waypoints "0,141,282,402,523,553,584,639,694" --span-frames "92,93,120,121,25,25,44,44" --vel-scale 1.0
G cand-eye-Y1 "$R/run_replay.sh" cand-eye-Y1 eye_drops_to_basket 0 pilot2-Y1 \
  "$EYE_XML" "$R/traj/eye.spec.spec00.texvar1__Y1.npz" \
  "$R/out/eye.spec.spec00.texvar1__Y1.json" carton

# --- spec03 P1 (hermite pass-through) ---
G author-spec03-P1 "$PY" "$R/author2.py" "$R/traj/block.spec.spec03.texvar1__hint.npz" hermite \
  "$R/traj/block.spec.spec03.texvar1__P1.npz" "$R/out/block.spec.spec03.texvar1__P1.author.json" \
  --rationale "Beat mechanical B2 (377f, rev11, eff0.458, offset 0.88mm): B2's waypoint set, Hermite pass-through velocities instead of zero-velocity stops; B2's two degenerate 1-frame spans (558:1117 hold region, 1887:2023) replaced by short smooth spans (20f, 15f) - a 1-frame Hermite span is a step command. Total 413f vs baseline 2024." \
  --waypoints "0,558,1117,1434,1751,1887,2023" --span-frames "47,20,57,261,12,15" --vel-scale 1.0
G cand-spec03-P1 "$R/run_replay.sh" cand-spec03-P1 block_stack 3 pilot2-P1 \
  "$SP3_XML" "$R/traj/block.spec.spec03.texvar1__P1.npz" \
  "$R/out/block.spec.spec03.texvar1__P1.json" cube_a
G mirror-spec03-P1 "$PY" "$R/exec_mirror.py" "$SP3_XML" \
  "$R/traj/block.spec.spec03.texvar1__P1.npz" \
  "$R/out/block.spec.spec03.texvar1__mirror-P1.json" cube_a,cube_b

# --- cable geometry probe on the hint (planning evidence) ---
( cd "$R/scenes/cable.spec.spec19" && G probe-cable-hint "$PY" "$R/probe_cable.py" \
  "$R/traj/cable.spec.spec19__hint.npz" "$R/out/cable-hint-probe.json" )

sha256sum "$R/traj/eye.spec.spec00.texvar1__Y1.npz" "$R/traj/block.spec.spec03.texvar1__P1.npz"
echo "BATCH P2-6 COMPLETE $(date -Is)"
