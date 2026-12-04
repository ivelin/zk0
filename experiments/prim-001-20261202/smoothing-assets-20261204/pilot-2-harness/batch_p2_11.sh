#!/bin/bash
# Pilot 2 — batch 11: cable C5 (A verbatim + slow appended rise, 80f).
set -u
R=$HOME/muse-work/smooth-resolve-pilot2-20261203
PY=$HOME/muse-work/zk0-sim-seat-20261127/venv/bin/python
export JOB_GUARD_MEM_FLOOR_MB=16000 JOB_GUARD_ALLOW_NO_MIRROR=1
G() { local label=$1; shift; echo "### $label $(date -Is)";
  <run-home>/tools/job_guard.sh "$R/guard-runs/$label" "$label" active -- "$@" > "$R/out/$label.log" 2>&1;
  echo "### $label done rc=$? $(date -Is)"; }
cd "$R"
LASTA=$("$PY" -c "import numpy as np; print(len(np.load('$R/traj/cable.spec.spec19__A.npz')['gt'])-1)")
G author-cable-C5 "$PY" "$R/author2.py" "$R/traj/cable.spec.spec19__A.npz" retreat \
  "$R/traj/cable.spec.spec19__C5.npz" "$R/out/cable.spec.spec19__C5.author.json" \
  --rationale "C4's 25f appended lift extracted the cable (seated []). The certified hint rises over ~65f and its jaw pairs decline 2->0 during the rise (cable slips off); A's 18f rise carries it. C5 = A verbatim + C4's lift offsets over 80f + 10f hold: one variable vs C4, rise duration." \
  --cut "$LASTA" --moves "0,-10,2,6,0:80;0,0,0,0,0:10"
mkdir -p "$R/cable-dirs/C5"
cp "$R/traj/cable.spec.spec19__C5.npz" "$R/cable-dirs/C5/distilled_traj.npz"
( cd "$R/scenes/cable.spec.spec19" && G cand-cable-C5 "$PY" replay19.py "$R/cable-dirs/C5" )
sha256sum "$R/traj/cable.spec.spec19__C5.npz"
echo "BATCH P2-11 COMPLETE $(date -Is)"
