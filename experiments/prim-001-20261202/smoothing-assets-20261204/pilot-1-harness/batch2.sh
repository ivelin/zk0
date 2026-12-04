#!/bin/bash
# Smooth-resolve pilot — batch 2: cable spec19 route (baseline + A + B),
# rerun after staging the lane's ik3.py module (batch 1 cable runs failed
# at import: ModuleNotFoundError ik3 — harness staging gap, not physics).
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
cd "$R/scenes/cable.spec.spec19"
G base-cable "$PY" replay19.py "$R/cable-dirs/baseline"
echo "BATCH2 COMPLETE $(date -Is)"
