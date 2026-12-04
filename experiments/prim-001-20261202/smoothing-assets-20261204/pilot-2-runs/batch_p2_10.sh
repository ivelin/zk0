#!/bin/bash
# Pilot 2 — batch 10: cable C4 (A verbatim + appended disengagement) + dwell variants for completers E5/Y1/P1.
set -u
R=$HOME/muse-work/smooth-resolve-pilot2-20261203
PY=$HOME/muse-work/zk0-sim-seat-20261127/venv/bin/python
export JOB_GUARD_MEM_FLOOR_MB=16000 JOB_GUARD_ALLOW_NO_MIRROR=1
G() { local label=$1; shift; echo "### $label $(date -Is)";
  <run-home>/tools/job_guard.sh "$R/guard-runs/$label" "$label" active -- "$@" > "$R/out/$label.log" 2>&1;
  echo "### $label done rc=$? $(date -Is)"; }
cd "$R"

# --- cable C4 ---
LASTA=$("$PY" -c "import numpy as np; print(len(np.load('$R/traj/cable.spec.spec19__A.npz')['gt'])-1)")
echo "A last frame index: $LASTA"
G author-cable-C4 "$PY" "$R/author2.py" "$R/traj/cable.spec.spec19__A.npz" retreat \
  "$R/traj/cable.spec.spec19__C4.npz" "$R/out/cable.spec.spec19__C4.author.json" \
  --rationale "C3 proved A's seating completes during its in-contact retreat (cutting at release end mis-seats [23]). C4 keeps A's ENTIRE stream verbatim and appends only a disengagement: lift-clear [0,-10,2,6,0] over 25f (contact broke ~15f into this lift family in C1-C3) + 10f hold. Seating process untouched by construction." \
  --cut "$LASTA" --moves "0,-10,2,6,0:25;0,0,0,0,0:10"
mkdir -p "$R/cable-dirs/C4"
cp "$R/traj/cable.spec.spec19__C4.npz" "$R/cable-dirs/C4/distilled_traj.npz"
( cd "$R/scenes/cable.spec.spec19" && G cand-cable-C4 "$PY" replay19.py "$R/cable-dirs/C4" )

# --- dwell variants (12f, derivation: pilot-1 Amendment 2) for the completers ---
G dwell-ep411-E5 "$PY" "$R/author_dwell.py" "$R/traj/block.twin.ep411.texvar2__E5.npz" \
  "$R/traj/block.twin.ep411.texvar2__E5D.npz" "$R/out/block.twin.ep411.texvar2__E5D.author.json"
G cand-ep411-E5D "$R/run_replay.sh" cand-ep411-E5D block_stack 411 pilot2-E5D \
  "$R/scenes/block.twin.ep411.texvar2/scene/block_stack__ep411_v4__texvar2__v4cam.xml" \
  "$R/traj/block.twin.ep411.texvar2__E5D.npz" "$R/out/block.twin.ep411.texvar2__E5D.json" cube_b
G dwell-eye-Y1 "$PY" "$R/author_dwell.py" "$R/traj/eye.spec.spec00.texvar1__Y1.npz" \
  "$R/traj/eye.spec.spec00.texvar1__Y1D.npz" "$R/out/eye.spec.spec00.texvar1__Y1D.author.json"
G cand-eye-Y1D "$R/run_replay.sh" cand-eye-Y1D eye_drops_to_basket 0 pilot2-Y1D \
  "$R/scenes/eye.spec.spec00.texvar1/scene/eye_drops_to_basket__spec00__texvar1.xml" \
  "$R/traj/eye.spec.spec00.texvar1__Y1D.npz" "$R/out/eye.spec.spec00.texvar1__Y1D.json" carton
G dwell-spec03-P1 "$PY" "$R/author_dwell.py" "$R/traj/block.spec.spec03.texvar1__P1.npz" \
  "$R/traj/block.spec.spec03.texvar1__P1D.npz" "$R/out/block.spec.spec03.texvar1__P1D.author.json"
G mirror-spec03-P1D "$PY" "$R/exec_mirror.py" \
  "$R/scenes/block.spec.spec03.texvar1/scene/block_stack__spec03_v2__texvar1__v4cam.xml" \
  "$R/traj/block.spec.spec03.texvar1__P1D.npz" \
  "$R/out/block.spec.spec03.texvar1__mirror-P1D.json" cube_a,cube_b

sha256sum "$R/traj/cable.spec.spec19__C4.npz" "$R/traj/block.twin.ep411.texvar2__E5D.npz" \
  "$R/traj/eye.spec.spec00.texvar1__Y1D.npz" "$R/traj/block.spec.spec03.texvar1__P1D.npz"
echo "BATCH P2-10 COMPLETE $(date -Is)"
