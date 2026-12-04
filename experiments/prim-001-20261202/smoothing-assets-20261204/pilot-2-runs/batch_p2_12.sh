#!/bin/bash
# Pilot 2 — batch 12: eye Y5 (warp, B's timing on hint path), spec03 P5 (warp), dwell variants for Y5/P5 if they complete (checked in batch 13), renders for confirmed completers.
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
EP411_XML="$R/scenes/block.twin.ep411.texvar2/scene/block_stack__ep411_v4__texvar2__v4cam.xml"

G author-eye-Y5 "$PY" "$R/author2.py" "$R/traj/eye.spec.spec00.texvar1__hint.npz" warp \
  "$R/traj/eye.spec.spec00.texvar1__Y5.npz" "$R/out/eye.spec.spec00.texvar1__Y5.author.json" \
  --rationale "Controlled attribution: B's exact per-segment timing budgets on the hint's own path (warp). Isolates timing vs path on eye: B re-pathed (rev 10), Y1 re-pathed with pass-through (rev 22), Y5 keeps the hint path (expect rev ~27) at the same 565f." \
  --spans "0:282:185,282:523:241,523:584:50,584:694:88"
G cand-eye-Y5 "$R/run_replay.sh" cand-eye-Y5 eye_drops_to_basket 0 pilot2-Y5 \
  "$EYE_XML" "$R/traj/eye.spec.spec00.texvar1__Y5.npz" \
  "$R/out/eye.spec.spec00.texvar1__Y5.json" carton

G author-spec03-P5 "$PY" "$R/author2.py" "$R/traj/block.spec.spec03.texvar1__hint.npz" warp \
  "$R/traj/block.spec.spec03.texvar1__P5.npz" "$R/out/block.spec.spec03.texvar1__P5.author.json" \
  --rationale "Path-preserving warp at judged per-segment rates (reach 0.25x - its 53.5s still is finder thinking; carry 0.25x; retreat 0.25x), 509f total. Tests whether spec03's hint path tolerates uniform judged compression, the question ep411 answered negatively for its own path." \
  --spans "0:1117:280,1117:1751:160,1751:2023:68"
G cand-spec03-P5 "$R/run_replay.sh" cand-spec03-P5 block_stack 3 pilot2-P5 \
  "$SP3_XML" "$R/traj/block.spec.spec03.texvar1__P5.npz" \
  "$R/out/block.spec.spec03.texvar1__P5.json" cube_a
G mirror-spec03-P5 "$PY" "$R/exec_mirror.py" "$SP3_XML" \
  "$R/traj/block.spec.spec03.texvar1__P5.npz" \
  "$R/out/block.spec.spec03.texvar1__mirror-P5.json" cube_a,cube_b

# --- renders for confirmed completers (panel packages) ---
G render-ep411-E5 "$PY" "$R/exec_mirror.py" "$EP411_XML" \
  "$R/traj/block.twin.ep411.texvar2__E5.npz" "$R/panel-renders/block.twin.ep411.texvar2__E5.json" cube_a,cube_b \
  --render="$R/panel-renders/block.twin.ep411.texvar2__E5.mp4"
G render-ep411-E5D "$PY" "$R/exec_mirror.py" "$EP411_XML" \
  "$R/traj/block.twin.ep411.texvar2__E5D.npz" "$R/panel-renders/block.twin.ep411.texvar2__E5D.json" cube_a,cube_b \
  --render="$R/panel-renders/block.twin.ep411.texvar2__E5D.mp4"
G render-eye-Y1 "$PY" "$R/exec_mirror.py" "$EYE_XML" \
  "$R/traj/eye.spec.spec00.texvar1__Y1.npz" "$R/panel-renders/eye.spec.spec00.texvar1__Y1.json" carton \
  --render="$R/panel-renders/eye.spec.spec00.texvar1__Y1.mp4"
G render-eye-Y1D "$PY" "$R/exec_mirror.py" "$EYE_XML" \
  "$R/traj/eye.spec.spec00.texvar1__Y1D.npz" "$R/panel-renders/eye.spec.spec00.texvar1__Y1D.json" carton \
  --render="$R/panel-renders/eye.spec.spec00.texvar1__Y1D.mp4"
G render-spec03-P1 "$PY" "$R/exec_mirror.py" "$SP3_XML" \
  "$R/traj/block.spec.spec03.texvar1__P1.npz" "$R/panel-renders/block.spec.spec03.texvar1__P1.json" cube_a,cube_b \
  --render="$R/panel-renders/block.spec.spec03.texvar1__P1.mp4"
G render-spec03-P1D "$PY" "$R/exec_mirror.py" "$SP3_XML" \
  "$R/traj/block.spec.spec03.texvar1__P1D.npz" "$R/panel-renders/block.spec.spec03.texvar1__P1D.json" cube_a,cube_b \
  --render="$R/panel-renders/block.spec.spec03.texvar1__P1D.mp4"

sha256sum "$R/traj/eye.spec.spec00.texvar1__Y5.npz" "$R/traj/block.spec.spec03.texvar1__P5.npz"
echo "BATCH P2-12 COMPLETE $(date -Is)"
