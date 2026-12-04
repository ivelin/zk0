#!/bin/bash
# Pilot 2 — batch 13: dwell variants Y5D/P5D + renders for Y5/Y5D/P5/P5D.
set -u
R=$HOME/muse-work/smooth-resolve-pilot2-20261203
PY=$HOME/muse-work/zk0-sim-seat-20261127/venv/bin/python
export JOB_GUARD_MEM_FLOOR_MB=16000 JOB_GUARD_ALLOW_NO_MIRROR=1
export MUJOCO_GL=egl PYTHONPATH=$R/pylibs
G() { local label=$1; shift; echo "### $label $(date -Is)";
  <run-home>/tools/job_guard.sh "$R/guard-runs/$label" "$label" active -- "$@" > "$R/out/$label.log" 2>&1;
  echo "### $label done rc=$? $(date -Is)"; }
cd "$R"
EYE_XML="$R/scenes/eye.spec.spec00.texvar1/scene/eye_drops_to_basket__spec00__texvar1.xml"
SP3_XML="$R/scenes/block.spec.spec03.texvar1/scene/block_stack__spec03_v2__texvar1__v4cam.xml"

G dwell-eye-Y5 "$PY" "$R/author_dwell.py" "$R/traj/eye.spec.spec00.texvar1__Y5.npz" \
  "$R/traj/eye.spec.spec00.texvar1__Y5D.npz" "$R/out/eye.spec.spec00.texvar1__Y5D.author.json"
G cand-eye-Y5D "$R/run_replay.sh" cand-eye-Y5D eye_drops_to_basket 0 pilot2-Y5D \
  "$EYE_XML" "$R/traj/eye.spec.spec00.texvar1__Y5D.npz" \
  "$R/out/eye.spec.spec00.texvar1__Y5D.json" carton
G dwell-spec03-P5 "$PY" "$R/author_dwell.py" "$R/traj/block.spec.spec03.texvar1__P5.npz" \
  "$R/traj/block.spec.spec03.texvar1__P5D.npz" "$R/out/block.spec.spec03.texvar1__P5D.author.json"
G mirror-spec03-P5D "$PY" "$R/exec_mirror.py" "$SP3_XML" \
  "$R/traj/block.spec.spec03.texvar1__P5D.npz" \
  "$R/out/block.spec.spec03.texvar1__mirror-P5D.json" cube_a,cube_b

G render-eye-Y5 "$PY" "$R/exec_mirror.py" "$EYE_XML" \
  "$R/traj/eye.spec.spec00.texvar1__Y5.npz" "$R/panel-renders/eye.spec.spec00.texvar1__Y5.json" carton \
  --render="$R/panel-renders/eye.spec.spec00.texvar1__Y5.mp4"
G render-eye-Y5D "$PY" "$R/exec_mirror.py" "$EYE_XML" \
  "$R/traj/eye.spec.spec00.texvar1__Y5D.npz" "$R/panel-renders/eye.spec.spec00.texvar1__Y5D.json" carton \
  --render="$R/panel-renders/eye.spec.spec00.texvar1__Y5D.mp4"
G render-spec03-P5 "$PY" "$R/exec_mirror.py" "$SP3_XML" \
  "$R/traj/block.spec.spec03.texvar1__P5.npz" "$R/panel-renders/block.spec.spec03.texvar1__P5.json" cube_a,cube_b \
  --render="$R/panel-renders/block.spec.spec03.texvar1__P5.mp4"
G render-spec03-P5D "$PY" "$R/exec_mirror.py" "$SP3_XML" \
  "$R/traj/block.spec.spec03.texvar1__P5D.npz" "$R/panel-renders/block.spec.spec03.texvar1__P5D.json" cube_a,cube_b \
  --render="$R/panel-renders/block.spec.spec03.texvar1__P5D.mp4"
echo "BATCH P2-13 COMPLETE $(date -Is)"
