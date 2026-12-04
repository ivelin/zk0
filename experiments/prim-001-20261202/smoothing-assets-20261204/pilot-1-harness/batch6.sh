#!/bin/bash
# Smooth-resolve pilot — batch 6: founder-viewing renders for the
# non-completing attempts whose filed reads are full-run final states
# (ep411 A, spec03 B, cable B, cable B2). Same render route as batch 4
# (exec_mirror --render; replay19 render for cable). ep411 B / B2 are
# NOT rendered: their filed reads are enforcement ABORTS (frames 94 /
# 143) — a mirror re-execution runs the full stream and cannot
# reproduce an abort-terminated read, so no clip is shipped for them.
set -u
R=$HOME/muse-work/smooth-resolve-pilot-20261203
PY=$HOME/muse-work/zk0-sim-seat-20261127/venv/bin/python
export JOB_GUARD_MEM_FLOOR_MB=16000 JOB_GUARD_ALLOW_NO_MIRROR=1
G() {
  local label=$1; shift
  echo "### $label $(date -Is)"
  <run-home>/tools/job_guard.sh "$R/guard-runs/$label" "$label" active -- "$@" > "$R/out/$label.log" 2>&1
  echo "### $label done rc=$? $(date -Is)"
}
cd "$R"
mkdir -p founder-renders cable-dirs/B-render cable-dirs/B2-render
cp traj/cable.spec.spec19__B.npz cable-dirs/B-render/distilled_traj.npz
cp traj/cable.spec.spec19__B2.npz cable-dirs/B2-render/distilled_traj.npz
export PYTHONPATH=$R/pylibs MUJOCO_GL=egl
G fv-render-ep411-A "$PY" "$R/exec_mirror.py" \
  "$R/scenes/block.twin.ep411.texvar2/scene/block_stack__ep411_v4__texvar2__v4cam.xml" \
  "$R/traj/block.twin.ep411.texvar2__A.npz" "$R/founder-renders/block.twin.ep411.texvar2__A.json" cube_a,cube_b \
  --render="$R/founder-renders/block.twin.ep411.texvar2__A.mp4"
G fv-render-spec03-B "$PY" "$R/exec_mirror.py" \
  "$R/scenes/block.spec.spec03.texvar1/scene/block_stack__spec03_v2__texvar1__v4cam.xml" \
  "$R/traj/block.spec.spec03.texvar1__B.npz" "$R/founder-renders/block.spec.spec03.texvar1__B.json" cube_a,cube_b \
  --render="$R/founder-renders/block.spec.spec03.texvar1__B.mp4"
( cd "$R/scenes/cable.spec.spec19" && G fv-render-cable-B "$PY" replay19.py "$R/cable-dirs/B-render" render )
( cd "$R/scenes/cable.spec.spec19" && G fv-render-cable-B2 "$PY" replay19.py "$R/cable-dirs/B2-render" render )
echo "BATCH6 COMPLETE $(date -Is)"
