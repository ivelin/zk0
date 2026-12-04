#!/bin/bash
# Pilot 2 — batch 1: smoke (ep411 baseline) + ep411 attempt E1 + measures.
set -u
R=$HOME/muse-work/smooth-resolve-pilot2-20261203
PY=$HOME/muse-work/zk0-sim-seat-20261127/venv/bin/python
export JOB_GUARD_MEM_FLOOR_MB=16000 JOB_GUARD_ALLOW_NO_MIRROR=1
G() { # label, cmd...
  local label=$1; shift
  echo "### $label $(date -Is)"
  <run-home>/tools/job_guard.sh "$R/guard-runs/$label" "$label" active -- "$@" > "$R/out/$label.log" 2>&1
  echo "### $label done rc=$? $(date -Is)"
}
cd "$R"
EP411_XML="$R/scenes/block.twin.ep411.texvar2/scene/block_stack__ep411_v4__texvar2__v4cam.xml"

G smoke-base-ep411 "$R/run_replay.sh" smoke-base-ep411 block_stack 411 pilot2-baseline \
  "$EP411_XML" "$R/traj/block.twin.ep411.texvar2__hint.npz" \
  "$R/out/block.twin.ep411.texvar2__baseline.json" cube_b

G author-ep411-E1 "$PY" "$R/author2.py" "$R/traj/block.twin.ep411.texvar2__hint.npz" warp \
  "$R/traj/block.twin.ep411.texvar2__E1.npz" "$R/out/block.twin.ep411.texvar2__E1.author.json" \
  --rationale "Stay on the hint path (B/B2 grazed cube_b off-path); protect grasp-settle+lift 270:320 at 1:1 (A dropped the cube after removing the 290-295 settle); compress initial hold 36->8, approach ~0.85x, carry 0.9x, retreat 0.75x." \
  --spans "0:36:8,36:270:200,270:320:50,320:460:126,460:500:30"

G cand-ep411-E1 "$R/run_replay.sh" cand-ep411-E1 block_stack 411 pilot2-E1 \
  "$EP411_XML" "$R/traj/block.twin.ep411.texvar2__E1.npz" \
  "$R/out/block.twin.ep411.texvar2__E1.json" cube_b

G measure-ep411 "$PY" "$R/measure.py" \
  "$R/traj/block.twin.ep411.texvar2__hint.npz" "$R/traj/block.twin.ep411.texvar2__E1.npz"

sha256sum "$R/traj/block.twin.ep411.texvar2__E1.npz"
echo "BATCH P2-1 COMPLETE $(date -Is)"
