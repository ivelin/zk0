#!/bin/bash
# Pilot 2 — batch 9: eye Y4 (boundaries, vel 0.5), spec03 P4 (hermite vel 0.75), cable C3 (A front + C1 retreat).
set -u
R=$HOME/muse-work/smooth-resolve-pilot2-20261203
R1=$HOME/muse-work/smooth-resolve-pilot-20261203
PY=$HOME/muse-work/zk0-sim-seat-20261127/venv/bin/python
export JOB_GUARD_MEM_FLOOR_MB=16000 JOB_GUARD_ALLOW_NO_MIRROR=1
G() { local label=$1; shift; echo "### $label $(date -Is)";
  <run-home>/tools/job_guard.sh "$R/guard-runs/$label" "$label" active -- "$@" > "$R/out/$label.log" 2>&1;
  echo "### $label done rc=$? $(date -Is)"; }
cd "$R"
EYE_XML="$R/scenes/eye.spec.spec00.texvar1/scene/eye_drops_to_basket__spec00__texvar1.xml"
SP3_XML="$R/scenes/block.spec.spec03.texvar1/scene/block_stack__spec03_v2__texvar1__v4cam.xml"

G author-eye-Y4 "$PY" "$R/author2.py" "$R/traj/eye.spec.spec00.texvar1__hint.npz" hermite \
  "$R/traj/eye.spec.spec00.texvar1__Y4.npz" "$R/out/eye.spec.spec00.texvar1__Y4.author.json" \
  --rationale "The untested cell of the eye Hermite 2x2: boundaries-only waypoints (midpoints/1.0 complete rev22; midpoints/0.5 fail; boundaries/1.0 abort). Without midpoints, Catmull-Rom velocities span whole segments, so vel-scale 0.5 damping may behave differently than in Y2." \
  --waypoints "0,282,523,584,694" --span-frames "185,241,50,88" --vel-scale 0.5
G cand-eye-Y4 "$R/run_replay.sh" cand-eye-Y4 eye_drops_to_basket 0 pilot2-Y4 \
  "$EYE_XML" "$R/traj/eye.spec.spec00.texvar1__Y4.npz" \
  "$R/out/eye.spec.spec00.texvar1__Y4.json" carton

G author-spec03-P4 "$PY" "$R/author2.py" "$R/traj/block.spec.spec03.texvar1__hint.npz" hermite \
  "$R/traj/block.spec.spec03.texvar1__P4.npz" "$R/out/block.spec.spec03.texvar1__P4.author.json" \
  --rationale "Dose-response on the one completing Hermite configuration: P1 (vel 1.0) completed, P2 (vel 0.5) failed. P4 = P1's waypoints/spans at vel-scale 0.75, the untested middle dose." \
  --waypoints "0,558,1117,1434,1751,1887,2023" --span-frames "47,20,57,261,12,15" --vel-scale 0.75
G cand-spec03-P4 "$R/run_replay.sh" cand-spec03-P4 block_stack 3 pilot2-P4 \
  "$SP3_XML" "$R/traj/block.spec.spec03.texvar1__P4.npz" \
  "$R/out/block.spec.spec03.texvar1__P4.json" cube_a
G mirror-spec03-P4 "$PY" "$R/exec_mirror.py" "$SP3_XML" \
  "$R/traj/block.spec.spec03.texvar1__P4.npz" \
  "$R/out/block.spec.spec03.texvar1__mirror-P4.json" cube_a,cube_b

# --- cable C3: pilot-1 A front through its release phase + C1 retreat ---
cp "$R1/traj/cable.spec.spec19__A.npz" "$R/traj/cable.spec.spec19__A.npz"
CUT=$("$PY" -c "
import numpy as np
z = np.load('$R/traj/cable.spec.spec19__A.npz', allow_pickle=True)
ph = [str(p) for p in z['frame_phase']]
rel = [i for i,p in enumerate(ph) if p == 'release']
print(rel[-1] if rel else len(ph)-1)")
echo "A release-end cut frame: $CUT"
G author-cable-C3 "$PY" "$R/author2.py" "$R/traj/cable.spec.spec19__A.npz" retreat \
  "$R/traj/cable.spec.spec19__C3.npz" "$R/out/cable.spec.spec19__C3.author.json" \
  --rationale "C1/C2 warps mis-seated ([23]); their retreats produced ~6000-substep contact-free tails. C3 transplants that retreat onto pilot-1 A's proven front (seated [24,25] on this route), cut at A's release end; tests only the retreat transplant. Retreat moves identical to C1 (A's release-end pose is within ~0.2 deg of the hint[860] design pose)." \
  --cut "$CUT" --moves "0,-14,4,8,0:30;2.9,-6.1,-3.8,2.6,-0.3:45"
mkdir -p "$R/cable-dirs/C3"
cp "$R/traj/cable.spec.spec19__C3.npz" "$R/cable-dirs/C3/distilled_traj.npz"
( cd "$R/scenes/cable.spec.spec19" && G cand-cable-C3 "$PY" replay19.py "$R/cable-dirs/C3" )

sha256sum "$R/traj/eye.spec.spec00.texvar1__Y4.npz" "$R/traj/block.spec.spec03.texvar1__P4.npz" "$R/traj/cable.spec.spec19__C3.npz"
echo "BATCH P2-9 COMPLETE $(date -Is)"
