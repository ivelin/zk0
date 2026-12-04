#!/bin/bash
# Pilot 2 — batch 2: ep411 attempt E2.
set -u
R=$HOME/muse-work/smooth-resolve-pilot2-20261203
PY=$HOME/muse-work/zk0-sim-seat-20261127/venv/bin/python
export JOB_GUARD_MEM_FLOOR_MB=16000 JOB_GUARD_ALLOW_NO_MIRROR=1
G() { local label=$1; shift; echo "### $label $(date -Is)";
  <run-home>/tools/job_guard.sh "$R/guard-runs/$label" "$label" active -- "$@" > "$R/out/$label.log" 2>&1;
  echo "### $label done rc=$? $(date -Is)"; }
cd "$R"
EP411_XML="$R/scenes/block.twin.ep411.texvar2/scene/block_stack__ep411_v4__texvar2__v4cam.xml"

G author-ep411-E2 "$PY" "$R/author2.py" "$R/traj/block.twin.ep411.texvar2__hint.npz" warp \
  "$R/traj/block.twin.ep411.texvar2__E2.npz" "$R/out/block.twin.ep411.texvar2__E2.author.json" \
  --rationale "E1 failed like A (cube lost in carry) despite protected grasp/lift window. E2 isolates the cause: everything from hint f270 onward at exact 1:1 hint timing; compression only in initial hold (36->8) and approach (234->200). If E2 completes, carry timing is load-bearing; if it fails, approach arrival state is the cause." \
  --spans "0:36:8,36:270:200,270:283:13,283:305:22,305:460:155,460:500:40"

G cand-ep411-E2 "$R/run_replay.sh" cand-ep411-E2 block_stack 411 pilot2-E2 \
  "$EP411_XML" "$R/traj/block.twin.ep411.texvar2__E2.npz" \
  "$R/out/block.twin.ep411.texvar2__E2.json" cube_b

sha256sum "$R/traj/block.twin.ep411.texvar2__E2.npz"
echo "BATCH P2-2 COMPLETE $(date -Is)"
