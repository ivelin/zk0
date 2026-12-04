#!/bin/bash
# Smooth-resolve pilot — batch 4: panel renders for the five completing
# candidates (eye A, eye B, spec03 A, spec03 B2, cable A).
# imageio lives in the pilot-local pylibs/ (installed --no-deps; the shared
# seat venv is untouched). PYTHONPATH is set for render jobs only.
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
export PYTHONPATH=$R/pylibs MUJOCO_GL=egl
G render-eye-A "$PY" "$R/exec_mirror.py" \
  "$R/scenes/eye.spec.spec00.texvar1/scene/eye_drops_to_basket__spec00__texvar1.xml" \
  "$R/traj/eye.spec.spec00.texvar1__A.npz" "$R/panel-renders/eye.spec.spec00.texvar1__A.json" carton \
  --render="$R/panel-renders/eye.spec.spec00.texvar1__A.mp4"
G render-eye-B "$PY" "$R/exec_mirror.py" \
  "$R/scenes/eye.spec.spec00.texvar1/scene/eye_drops_to_basket__spec00__texvar1.xml" \
  "$R/traj/eye.spec.spec00.texvar1__B.npz" "$R/panel-renders/eye.spec.spec00.texvar1__B.json" carton \
  --render="$R/panel-renders/eye.spec.spec00.texvar1__B.mp4"
G render-spec03-A "$PY" "$R/exec_mirror.py" \
  "$R/scenes/block.spec.spec03.texvar1/scene/block_stack__spec03_v2__texvar1__v4cam.xml" \
  "$R/traj/block.spec.spec03.texvar1__A.npz" "$R/panel-renders/block.spec.spec03.texvar1__A.json" cube_a,cube_b \
  --render="$R/panel-renders/block.spec.spec03.texvar1__A.mp4"
G render-spec03-B2 "$PY" "$R/exec_mirror.py" \
  "$R/scenes/block.spec.spec03.texvar1/scene/block_stack__spec03_v2__texvar1__v4cam.xml" \
  "$R/traj/block.spec.spec03.texvar1__B2.npz" "$R/panel-renders/block.spec.spec03.texvar1__B2.json" cube_a,cube_b \
  --render="$R/panel-renders/block.spec.spec03.texvar1__B2.mp4"
( cd "$R/scenes/cable.spec.spec19" && G render-cable-A "$PY" replay19.py "$R/cable-dirs/A-render" render )
echo "BATCH4 COMPLETE $(date -Is)"
