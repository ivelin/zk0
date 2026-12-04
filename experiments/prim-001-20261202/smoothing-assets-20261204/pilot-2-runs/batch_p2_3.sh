#!/bin/bash
# Pilot 2 — batch 3: ep411 attempt E3 (refined: protect final descent 200:283).
set -u
R=$HOME/muse-work/smooth-resolve-pilot2-20261203
PY=$HOME/muse-work/zk0-sim-seat-20261127/venv/bin/python
export JOB_GUARD_MEM_FLOOR_MB=16000 JOB_GUARD_ALLOW_NO_MIRROR=1
G() { local label=$1; shift; echo "### $label $(date -Is)";
  <run-home>/tools/job_guard.sh "$R/guard-runs/$label" "$label" active -- "$@" > "$R/out/$label.log" 2>&1;
  echo "### $label done rc=$? $(date -Is)"; }
cd "$R"
EP411_XML="$R/scenes/block.twin.ep411.texvar2/scene/block_stack__ep411_v4__texvar2__v4cam.xml"

G author-ep411-E3 "$PY" "$R/author2.py" "$R/traj/block.twin.ep411.texvar2__hint.npz" warp \
  "$R/traj/block.twin.ep411.texvar2__E3.npz" "$R/out/block.twin.ep411.texvar2__E3.author.json" \
  --rationale "E1=E2 failed identically (cube lost at carry entry ~f305-320; streams identical through f320). Only pre-loss difference from baseline: approach compression. E3 compresses only the EARLY approach (36:200 at ~0.85x) and initial hold; final descent 200:283, lift, carry all 1:1; retreat 0.75x." \
  --spans "0:36:8,36:200:140,200:283:83,283:305:22,305:460:155,460:500:30"

G cand-ep411-E3 "$R/run_replay.sh" cand-ep411-E3 block_stack 411 pilot2-E3 \
  "$EP411_XML" "$R/traj/block.twin.ep411.texvar2__E3.npz" \
  "$R/out/block.twin.ep411.texvar2__E3.json" cube_b

sha256sum "$R/traj/block.twin.ep411.texvar2__E3.npz"
echo "BATCH P2-3 COMPLETE $(date -Is)"
