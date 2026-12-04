#!/bin/bash
# Pilot 2 — batch 5: ep411 attempt E5 (full hold; retreat-only compression).
set -u
R=$HOME/muse-work/smooth-resolve-pilot2-20261203
PY=$HOME/muse-work/zk0-sim-seat-20261127/venv/bin/python
export JOB_GUARD_MEM_FLOOR_MB=16000 JOB_GUARD_ALLOW_NO_MIRROR=1
G() { local label=$1; shift; echo "### $label $(date -Is)";
  <run-home>/tools/job_guard.sh "$R/guard-runs/$label" "$label" active -- "$@" > "$R/out/$label.log" 2>&1;
  echo "### $label done rc=$? $(date -Is)"; }
cd "$R"
EP411_XML="$R/scenes/block.twin.ep411.texvar2/scene/block_stack__ep411_v4__texvar2__v4cam.xml"

G author-ep411-E5 "$PY" "$R/author2.py" "$R/traj/block.twin.ep411.texvar2__hint.npz" warp \
  "$R/traj/block.twin.ep411.texvar2__E5.npz" "$R/out/block.twin.ep411.texvar2__E5.author.json" \
  --rationale "E4 (hold 36->8 + retreat) failed at A's landing spot; its only pre-release difference from the certified hint is the initial hold. E5 keeps the FULL hold and all timing through release at 1:1, compressing only the post-release retreat (40->30). Completes => initial hold is load-bearing settle. Fails => retreat resample is the poison." \
  --spans "0:36:36,36:460:424,460:500:30"

G cand-ep411-E5 "$R/run_replay.sh" cand-ep411-E5 block_stack 411 pilot2-E5 \
  "$EP411_XML" "$R/traj/block.twin.ep411.texvar2__E5.npz" \
  "$R/out/block.twin.ep411.texvar2__E5.json" cube_b

sha256sum "$R/traj/block.twin.ep411.texvar2__E5.npz"
echo "BATCH P2-5 COMPLETE $(date -Is)"
