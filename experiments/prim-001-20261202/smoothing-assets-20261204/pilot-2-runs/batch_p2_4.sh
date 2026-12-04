#!/bin/bash
# Pilot 2 — batch 4: ep411 attempt E4 (conservative: hold + retreat only).
set -u
R=$HOME/muse-work/smooth-resolve-pilot2-20261203
PY=$HOME/muse-work/zk0-sim-seat-20261127/venv/bin/python
export JOB_GUARD_MEM_FLOOR_MB=16000 JOB_GUARD_ALLOW_NO_MIRROR=1
G() { local label=$1; shift; echo "### $label $(date -Is)";
  <run-home>/tools/job_guard.sh "$R/guard-runs/$label" "$label" active -- "$@" > "$R/out/$label.log" 2>&1;
  echo "### $label done rc=$? $(date -Is)"; }
cd "$R"
EP411_XML="$R/scenes/block.twin.ep411.texvar2/scene/block_stack__ep411_v4__texvar2__v4cam.xml"

G author-ep411-E4 "$PY" "$R/author2.py" "$R/traj/block.twin.ep411.texvar2__hint.npz" warp \
  "$R/traj/block.twin.ep411.texvar2__E4.npz" "$R/out/block.twin.ep411.texvar2__E4.author.json" \
  --rationale "E1/E2/E3 all lost the cube at carry entry. E4 isolates the last suspects: compress ONLY the initial hold (36->8) and post-release retreat (40->30); approach/grasp/lift/carry byte-identical hint timing. Completes => any approach re-timing breaks this grasp. Fails => the initial hold itself is load-bearing settle." \
  --spans "0:36:8,36:460:424,460:500:30"

G cand-ep411-E4 "$R/run_replay.sh" cand-ep411-E4 block_stack 411 pilot2-E4 \
  "$EP411_XML" "$R/traj/block.twin.ep411.texvar2__E4.npz" \
  "$R/out/block.twin.ep411.texvar2__E4.json" cube_b

sha256sum "$R/traj/block.twin.ep411.texvar2__E4.npz"
echo "BATCH P2-4 COMPLETE $(date -Is)"
