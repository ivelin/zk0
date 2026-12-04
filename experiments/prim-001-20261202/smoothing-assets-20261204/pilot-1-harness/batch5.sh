#!/bin/bash
# Smooth-resolve pilot — batch 5: terminal-dwell (D) variants.
# Founder ruling 2026-12-03 ~08:54 CT (PILOT_DESIGN.md Amendment 2):
# D = completing candidate + 12 frames (0.60 s) of its own final command,
# actively simulated. Reads: route-of-record completion (enforce /
# replay19), mirror per-frame record for dwell drift + final contact
# census incl. jaw bodies, renders for the panel packages.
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
mkdir -p cable-dirs/AD cable-dirs/AD-render panel-renders
cp traj/cable.spec.spec19__AD.npz cable-dirs/AD/distilled_traj.npz
cp traj/cable.spec.spec19__AD.npz cable-dirs/AD-render/distilled_traj.npz
EYE_XML="$R/scenes/eye.spec.spec00.texvar1/scene/eye_drops_to_basket__spec00__texvar1.xml"
S03_XML="$R/scenes/block.spec.spec03.texvar1/scene/block_stack__spec03_v2__texvar1__v4cam.xml"

for M in AD BD; do
  G cand-eye-$M "$R/run_replay.sh" cand-eye-$M eye_drops_to_basket 0 pilot-$M \
    "$EYE_XML" "$R/traj/eye.spec.spec00.texvar1__$M.npz" "$R/out/eye.spec.spec00.texvar1__$M.json" carton
done
for M in AD B2D; do
  G cand-spec03-$M "$R/run_replay.sh" cand-spec03-$M block_stack 3 pilot-$M \
    "$S03_XML" "$R/traj/block.spec.spec03.texvar1__$M.npz" "$R/out/block.spec.spec03.texvar1__$M.json" cube_a
done
( cd "$R/scenes/cable.spec.spec19" && G cand-cable-AD "$PY" replay19.py "$R/cable-dirs/AD" )

export PYTHONPATH=$R/pylibs MUJOCO_GL=egl
for M in AD BD; do
  G render-eye-$M "$PY" "$R/exec_mirror.py" "$EYE_XML" \
    "$R/traj/eye.spec.spec00.texvar1__$M.npz" "$R/panel-renders/eye.spec.spec00.texvar1__$M.json" \
    carton,moving_jaw_so101_v1,gripper \
    --render="$R/panel-renders/eye.spec.spec00.texvar1__$M.mp4"
done
for M in AD B2D; do
  G render-spec03-$M "$PY" "$R/exec_mirror.py" "$S03_XML" \
    "$R/traj/block.spec.spec03.texvar1__$M.npz" "$R/panel-renders/block.spec.spec03.texvar1__$M.json" \
    cube_a,cube_b,moving_jaw_so101_v1,gripper \
    --render="$R/panel-renders/block.spec.spec03.texvar1__$M.mp4"
done
( cd "$R/scenes/cable.spec.spec19" && G render-cable-AD "$PY" replay19.py "$R/cable-dirs/AD-render" render )
echo "BATCH5 COMPLETE $(date -Is)"
