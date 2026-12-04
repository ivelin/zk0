#!/bin/bash
# Smooth-resolve pilot — batch 1: remaining baselines + all A/B candidates.
# Each job runs under its own job_guard (active mode, 16 GB floor).
# Sequential for clean attribution. Logs: out/<label>.log + guard-runs/<label>/.
set -u
R=$HOME/muse-work/smooth-resolve-pilot-20261203
PY=$HOME/muse-work/zk0-sim-seat-20261127/venv/bin/python
export JOB_GUARD_MEM_FLOOR_MB=16000 JOB_GUARD_ALLOW_NO_MIRROR=1
G() { # label, cmd...
  local label=$1; shift
  echo "### $label $(date -Is)"
  <run-home>/tools/job_guard.sh "$R/guard-runs/$label" "$label" active -- "$@" > "$R/out/$label.log" 2>&1
  echo "### $label done rc=$? $(date -Is)"
}
cd "$R"

# --- baselines ---
G base-spec03 "$R/run_replay.sh" base-spec03 block_stack 3 pilot-baseline \
  "$R/scenes/block.spec.spec03.texvar1/scene/block_stack__spec03_v2__texvar1__v4cam.xml" \
  "$R/traj/block.spec.spec03.texvar1__hint.npz" "$R/out/block.spec.spec03.texvar1__baseline.json" cube_a
# cable runs execute from the cable scene dir (replay19 imports teleop01_spec19_v2 via ".")
# replay19.py must run from the cable scene dir (imports teleop01_spec19_v2 via ".")
( cd "$R/scenes/cable.spec.spec19" && G base-cable2 "$PY" replay19.py "$R/cable-dirs/baseline" )

# --- candidates: block ep411 ---
for M in A B; do
  G cand-block411-$M "$R/run_replay.sh" cand-block411-$M block_stack 411 pilot-$M \
    "$R/scenes/block.twin.ep411.texvar2/scene/block_stack__ep411_v4__texvar2__v4cam.xml" \
    "$R/traj/block.twin.ep411.texvar2__$M.npz" "$R/out/block.twin.ep411.texvar2__$M.json" cube_b
done
# --- candidates: eye spec00 ---
for M in A B; do
  G cand-eye-$M "$R/run_replay.sh" cand-eye-$M eye_drops_to_basket 0 pilot-$M \
    "$R/scenes/eye.spec.spec00.texvar1/scene/eye_drops_to_basket__spec00__texvar1.xml" \
    "$R/traj/eye.spec.spec00.texvar1__$M.npz" "$R/out/eye.spec.spec00.texvar1__$M.json" carton
done
# --- candidates: block spec03 ---
for M in A B; do
  G cand-spec03-$M "$R/run_replay.sh" cand-spec03-$M block_stack 3 pilot-$M \
    "$R/scenes/block.spec.spec03.texvar1/scene/block_stack__spec03_v2__texvar1__v4cam.xml" \
    "$R/traj/block.spec.spec03.texvar1__$M.npz" "$R/out/block.spec.spec03.texvar1__$M.json" cube_a
done
# --- candidates: cable spec19 ---
( cd "$R/scenes/cable.spec.spec19" && G cand-cable-A "$PY" replay19.py "$R/cable-dirs/A" )
( cd "$R/scenes/cable.spec.spec19" && G cand-cable-B "$PY" replay19.py "$R/cable-dirs/B" )

# --- mirror reads for spec03 (both cubes + mutual contact at end) ---
for V in hint A B; do
  case $V in
    hint) NPZ="$R/traj/block.spec.spec03.texvar1__hint.npz";;
    *) NPZ="$R/traj/block.spec.spec03.texvar1__$V.npz";;
  esac
  G mirror-spec03-$V "$PY" "$R/exec_mirror.py" \
    "$R/scenes/block.spec.spec03.texvar1/scene/block_stack__spec03_v2__texvar1__v4cam.xml" \
    "$NPZ" "$R/out/block.spec.spec03.texvar1__mirror-$V.json" cube_a,cube_b
done
echo "BATCH1 COMPLETE $(date -Is)"
