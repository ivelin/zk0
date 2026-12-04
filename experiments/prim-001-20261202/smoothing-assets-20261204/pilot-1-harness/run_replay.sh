#!/bin/bash
# Smooth-resolve pilot — one enforce_replay execution (certification mode).
# Usage: run_replay.sh <label> <task> <epi> <variant> <scene_xml> <npz> <out_json> [object]
set -u
LABEL=$1; TASK=$2; EPI=$3; VARIANT=$4; SCENE=$5; NPZ=$6; OUT=$7; OBJ=${8:-}
ROOT=$HOME/muse-work/smooth-resolve-pilot-20261203
PY=$HOME/muse-work/zk0-sim-seat-20261127/venv/bin/python
ER=$ROOT/simstack/vmstack/enforced/enforce_replay.py
EXTRA=()
[ -n "$OBJ" ] && EXTRA+=(--object="$OBJ")
echo "=== $LABEL $(date -Is) task=$TASK epi=$EPI variant=$VARIANT"
echo "scene=$SCENE npz=$NPZ out=$OUT object=${OBJ:-default}"
sha256sum "$SCENE" "$NPZ" "$ER"
"$PY" "$ER" "$TASK" "$EPI" "$VARIANT" "$SCENE" "$NPZ" "$OUT" --mode=certification "${EXTRA[@]}"; RC=$?
echo "=== $LABEL exit=$RC $(date -Is)"; exit $RC
