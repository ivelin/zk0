#!/bin/bash
# Pilot 2 — batch 8: eye Y3 (boundaries only, vel 1.0), spec03 P3 (min-jerk re-budgeted), cable C2 (steer 430 + C1 retreat).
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

G author-eye-Y3 "$PY" "$R/author2.py" "$R/traj/eye.spec.spec00.texvar1__hint.npz" hermite \
  "$R/traj/eye.spec.spec00.texvar1__Y3.npz" "$R/out/eye.spec.spec00.texvar1__Y3.author.json" \
  --rationale "Y1 (midpoints, vel 1.0) completed rev 22; Y2 (midpoints, vel 0.5) FAILED the task. Y3: boundaries-only waypoints (0,282,523,584,694) at the completing vel-scale 1.0, B's span budgets. Tests whether the midpoint waypoints (uneven spans) were the oscillation source." \
  --waypoints "0,282,523,584,694" --span-frames "185,241,50,88" --vel-scale 1.0
G cand-eye-Y3 "$R/run_replay.sh" cand-eye-Y3 eye_drops_to_basket 0 pilot2-Y3 \
  "$EYE_XML" "$R/traj/eye.spec.spec00.texvar1__Y3.npz" \
  "$R/out/eye.spec.spec00.texvar1__Y3.json" carton

G author-spec03-P3 "$PY" "$R/author2.py" "$R/traj/block.spec.spec03.texvar1__hint.npz" minjerk \
  "$R/traj/block.spec.spec03.texvar1__P3.npz" "$R/out/block.spec.spec03.texvar1__P3.author.json" \
  --rationale "Hermite closed on spec03 (P1 completes but worse than B2 on rev/eff/offset; P2 fails). P3 returns to B2's proven zero-velocity min-jerk family with the frontier variable = span timing: B2's waypoints, B2's budgets except its two degenerate 1-frame step spans re-budgeted to 20f and 15f (413f total)." \
  --waypoints "0,558,1117,1434,1751,1887,2023" --span-frames "47,20,57,261,12,15"
G cand-spec03-P3 "$R/run_replay.sh" cand-spec03-P3 block_stack 3 pilot2-P3 \
  "$SP3_XML" "$R/traj/block.spec.spec03.texvar1__P3.npz" \
  "$R/out/block.spec.spec03.texvar1__P3.json" cube_a
G mirror-spec03-P3 "$PY" "$R/exec_mirror.py" "$SP3_XML" \
  "$R/traj/block.spec.spec03.texvar1__P3.npz" \
  "$R/out/block.spec.spec03.texvar1__mirror-P3.json" cube_a,cube_b

G author-cable-C2front "$PY" "$R/author2.py" "$R/traj/cable.spec.spec19__hint.npz" warp \
  "$R/traj/cable.spec.spec19__C2front.npz" "$R/out/cable.spec.spec19__C2front.author.json" \
  --rationale "C2 front: identical to C1 except ONE variable - the steer span 245:831 at 430 frames (C1: 240). C1 mis-seated ([23] not [24,25]); the steer's push-settle rhythm (492 of 586 frames still) is the suspected seating mechanism that C1's resample blended." \
  --spans "0:41:30,41:111:50,111:195:60,195:245:35,245:831:430,831:860:29"
FRONT_FRAMES=$("$PY" -c "import numpy as np; print(len(np.load('$R/traj/cable.spec.spec19__C2front.npz')['gt'])-1)")
echo "C2 front frames index: $FRONT_FRAMES"
G author-cable-C2 "$PY" "$R/author2.py" "$R/traj/cable.spec.spec19__C2front.npz" retreat \
  "$R/traj/cable.spec.spec19__C2.npz" "$R/out/cable.spec.spec19__C2.author.json" \
  --rationale "C1's authored retreat verbatim (it produced a 6009-substep contact-free tail): lift-clear move [0,-14,4,8,0] over 30f, then translate [2.9,-6.1,-3.8,2.6,-0.3] over 45f to the hint's final pose; grip held open." \
  --cut "$FRONT_FRAMES" --moves "0,-14,4,8,0:30;2.9,-6.1,-3.8,2.6,-0.3:45"
mkdir -p "$R/cable-dirs/C2"
cp "$R/traj/cable.spec.spec19__C2.npz" "$R/cable-dirs/C2/distilled_traj.npz"
( cd "$R/scenes/cable.spec.spec19" && G cand-cable-C2 "$PY" replay19.py "$R/cable-dirs/C2" )

sha256sum "$R/traj/eye.spec.spec00.texvar1__Y3.npz" "$R/traj/block.spec.spec03.texvar1__P3.npz" "$R/traj/cable.spec.spec19__C2.npz"
echo "BATCH P2-8 COMPLETE $(date -Is)"
