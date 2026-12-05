#!/usr/bin/env bash
# Closed-loop eval — run one (checkpoint x scene) pair end to end.
# Usage: run_pair.sh LABEL CKPT_PATH CKPT_NAME SCENE TASK_KIND BUDGET \
#                    GRIP_LO GRIP_HI TASK_STRING SEED_BASE OUT_DIR CANON_SHA
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
SEAT="<seat-home>"
BENCH_PY="<bench-home>/venv/bin/python"
SEAT_PY="$SEAT/venv/bin/python"
LABEL="$1"; CKPT_PATH="$2"; CKPT_NAME="$3"; SCENE="$4"; TASK_KIND="$5"
BUDGET="$6"; GRIP_LO="$7"; GRIP_HI="$8"; TASK_STRING="$9"; SEED="${10}"
OUT="${11}"; CANON="${12}"
SOCK="/tmp/cleval_${LABEL}.sock"
READY="/tmp/cleval_${LABEL}.ready"
rm -f "$SOCK" "$READY"
mkdir -p "$OUT"
export MUJOCO_GL=egl
"$BENCH_PY" "$HERE/policy_server.py" --ckpt-path "$CKPT_PATH" \
  --task "$TASK_STRING" --socket "$SOCK" --ready-file "$READY" \
  --device "${CLEVAL_DEVICE:-cuda}" \
  > "$OUT/policy_server.log" 2>&1 &
SRV=$!
for i in $(seq 1 120); do [ -f "$READY" ] && break; sleep 2; done
if [ ! -f "$READY" ]; then echo "POLICY SERVER FAILED"; cat "$OUT/policy_server.log"; kill $SRV 2>/dev/null; exit 1; fi
"$SEAT_PY" "$HERE/closed_loop_driver_v2.py" --scene "$SCENE" \
  --task-kind "$TASK_KIND" --budget "$BUDGET" --socket "$SOCK" \
  --out-dir "$OUT" --grip-lo "$GRIP_LO" --grip-hi "$GRIP_HI" \
  --seed-base "$SEED" --ckpt-name "$CKPT_NAME" --ckpt-path "$CKPT_PATH" \
  --task-string "$TASK_STRING" --canonical-scene-sha256 "$CANON" \
  > "$OUT/driver.log" 2>&1
DRV=$?
kill $SRV 2>/dev/null; wait $SRV 2>/dev/null
if [ $DRV -ne 0 ]; then echo "DRIVER FAILED ($DRV)"; tail -20 "$OUT/driver.log"; exit $DRV; fi
"$BENCH_PY" "$HERE/encode_grid.py" --frames "$OUT/frames" \
  --out "$OUT/replay_grid.mp4" >> "$OUT/driver.log" 2>&1 || { echo "ENCODE FAILED"; exit 1; }
sha256sum "$OUT/replay_grid.mp4" "$OUT/trace.npz" "$OUT/manifest.json"
echo "PAIR DONE: $LABEL"
