#!/bin/bash
# Smooth-resolve pilot — batch 3: B2 attempts (block411, spec03, cable)
# + mirror renders for panel packages of the completing candidates
# (eye A, eye B, spec03 A via exec_mirror --render; cable A via replay19 render).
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
mkdir -p cable-dirs/B2 cable-dirs/A-render panel-renders
cp traj/cable.spec.spec19__B2.npz cable-dirs/B2/distilled_traj.npz
cp traj/cable.spec.spec19__A.npz cable-dirs/A-render/distilled_traj.npz

G cand-block411-B2 "$R/run_replay.sh" cand-block411-B2 block_stack 411 pilot-B2 \
  "$R/scenes/block.twin.ep411.texvar2/scene/block_stack__ep411_v4__texvar2__v4cam.xml" \
  "$R/traj/block.twin.ep411.texvar2__B2.npz" "$R/out/block.twin.ep411.texvar2__B2.json" cube_b
G cand-spec03-B2 "$R/run_replay.sh" cand-spec03-B2 block_stack 3 pilot-B2 \
  "$R/scenes/block.spec.spec03.texvar1/scene/block_stack__spec03_v2__texvar1__v4cam.xml" \
  "$R/traj/block.spec.spec03.texvar1__B2.npz" "$R/out/block.spec.spec03.texvar1__B2.json" cube_a
G mirror-spec03-B2 "$PY" "$R/exec_mirror.py" \
  "$R/scenes/block.spec.spec03.texvar1/scene/block_stack__spec03_v2__texvar1__v4cam.xml" \
  "$R/traj/block.spec.spec03.texvar1__B2.npz" "$R/out/block.spec.spec03.texvar1__mirror-B2.json" cube_a,cube_b
( cd "$R/scenes/cable.spec.spec19" && G cand-cable-B2 "$PY" replay19.py "$R/cable-dirs/B2" )

# renders for panel packages (mirror re-execution; its own final read is filed beside the video)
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
( cd "$R/scenes/cable.spec.spec19" && G render-cable-A "$PY" replay19.py "$R/cable-dirs/A-render" render )
echo "BATCH3 COMPLETE $(date -Is)"
