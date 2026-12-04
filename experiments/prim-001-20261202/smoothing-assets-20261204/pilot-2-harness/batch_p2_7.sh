#!/bin/bash
# Pilot 2 — batch 7: eye Y2 (vel 0.5), spec03 P2 (vel 0.5), cable C1 (warp front + authored retreat).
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

G author-eye-Y2 "$PY" "$R/author2.py" "$R/traj/eye.spec.spec00.texvar1__hint.npz" hermite \
  "$R/traj/eye.spec.spec00.texvar1__Y2.npz" "$R/out/eye.spec.spec00.texvar1__Y2.author.json" \
  --rationale "Y1 completed but rev 22 / eff 0.295 loses to mechanical B (10 / 0.348): Catmull-Rom vel-scale 1.0 overshoots between uneven spans. Y2: same waypoints/spans, vel-scale 0.5 (damped pass-through)." \
  --waypoints "0,141,282,402,523,553,584,639,694" --span-frames "92,93,120,121,25,25,44,44" --vel-scale 0.5
G cand-eye-Y2 "$R/run_replay.sh" cand-eye-Y2 eye_drops_to_basket 0 pilot2-Y2 \
  "$EYE_XML" "$R/traj/eye.spec.spec00.texvar1__Y2.npz" \
  "$R/out/eye.spec.spec00.texvar1__Y2.json" carton

G author-spec03-P2 "$PY" "$R/author2.py" "$R/traj/block.spec.spec03.texvar1__hint.npz" hermite \
  "$R/traj/block.spec.spec03.texvar1__P2.npz" "$R/out/block.spec.spec03.texvar1__P2.author.json" \
  --rationale "P1 completed (mirror read) but rev 26 / eff 0.429 / offset ~15.2mm all lose to mechanical B2 (11 / 0.458 / 0.88mm): vel-scale 1.0 overshoot. P2: same waypoints/spans, vel-scale 0.5." \
  --waypoints "0,558,1117,1434,1751,1887,2023" --span-frames "47,20,57,261,12,15" --vel-scale 0.5
G cand-spec03-P2 "$R/run_replay.sh" cand-spec03-P2 block_stack 3 pilot2-P2 \
  "$SP3_XML" "$R/traj/block.spec.spec03.texvar1__P2.npz" \
  "$R/out/block.spec.spec03.texvar1__P2.json" cube_a
G mirror-spec03-P2 "$PY" "$R/exec_mirror.py" "$SP3_XML" \
  "$R/traj/block.spec.spec03.texvar1__P2.npz" \
  "$R/out/block.spec.spec03.texvar1__mirror-P2.json" cube_a,cube_b

# --- cable C1: warp front (0:860), then authored retreat from the cut ---
G author-cable-C1front "$PY" "$R/author2.py" "$R/traj/cable.spec.spec19__hint.npz" warp \
  "$R/traj/cable.spec.spec19__C1front.npz" "$R/out/cable.spec.spec19__C1front.author.json" \
  --rationale "Front of C1: per-phase warp of the hint. Steer carries 24.6s of the baseline's still; A proved front compression still seats. Release extended to f860 so the grip is fully open (probe grip_q 1.19) at the retreat cut." \
  --spans "0:41:30,41:111:50,111:195:60,195:245:35,245:831:240,831:860:29"
FRONT_FRAMES=$("$PY" -c "import numpy as np; print(len(np.load('$R/traj/cable.spec.spec19__C1front.npz')['gt'])-1)")
echo "C1 front frames index: $FRONT_FRAMES"
G author-cable-C1 "$PY" "$R/author2.py" "$R/traj/cable.spec.spec19__C1front.npz" retreat \
  "$R/traj/cable.spec.spec19__C1.npz" "$R/out/cable.spec.spec19__C1.author.json" \
  --rationale "Authored retreat replacing the hint's contact-dragging one: move 1 lifts clear FIRST (shoulder_lift -14, elbow +4, wrist_flex +8 over 30f - the hint's own rise direction, taken before any translation); move 2 translates to the hint's final pose (residual offsets over 45f). Grip held open (cut value). Designed from probe geometry: gripper starts low (z 0.052) beside seated segs 24/25; the hint opens in place ~60f with jaw pairs never reaching 0 before sliding." \
  --cut "$FRONT_FRAMES" --moves "0,-14,4,8,0:30;2.9,-6.1,-3.8,2.6,-0.3:45"
mkdir -p "$R/cable-dirs/C1"
cp "$R/traj/cable.spec.spec19__C1.npz" "$R/cable-dirs/C1/distilled_traj.npz"
( cd "$R/scenes/cable.spec.spec19" && G cand-cable-C1 "$PY" replay19.py "$R/cable-dirs/C1" )

sha256sum "$R/traj/eye.spec.spec00.texvar1__Y2.npz" "$R/traj/block.spec.spec03.texvar1__P2.npz" "$R/traj/cable.spec.spec19__C1.npz"
echo "BATCH P2-7 COMPLETE $(date -Is)"
