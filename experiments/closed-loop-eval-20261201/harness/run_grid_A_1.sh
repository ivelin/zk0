#!/usr/bin/env bash
set -u
HERE="<seat-home>/closed-loop-eval"
RUNS="<run-home>"
GRID="$RUNS/grid-20261201"
BUNDLES="$RUNS/bundles-20261201"
LANELOG="$GRID/lane_A_1.log"
STATUS="$GRID/lane_A_1.log"
export JOB_GUARD_MIRROR_TARGET="$RUNS/mirror"
export CLEVAL_DEVICE=cpu
export JOB_LOCK=0
export JOB_GUARD_MIN_MEM_AVAIL_MB=40000
export JOB_GUARD_MEM_FLOOR_MB=16000
unset OMP_NUM_THREADS
unset MKL_NUM_THREADS
mkdir -p "$RUNS/mirror" "$GRID/CKPT-A" "$BUNDLES"
CKPT="<checkpoint-CKPT-A>"
CKPT_NAME="CKPT-A"
DATA="$RUNS/episodes_A_1.txt"
log() { echo "$(date -u +%FT%TZ) $*" >> "$STATUS"; }
mem_avail_mb() { awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo; }
wait_for_window() {
  while true; do
    m=$(mem_avail_mb)
    if [ "$m" -ge 40000 ]; then return 0; fi
    log "waiting: MemAvailable=${m}MB < 40000MB"
    sleep 120
  done
}
verify_complete() {
  # $1=OUT $2=budget ; returns 0 if manifest+trace+mp4 exist and trace rows == budget
  python3 - "$1" "$2" <<'PYEOF'
import sys, os, json
import numpy as np
out, budget = sys.argv[1], int(sys.argv[2])
for f in ("manifest.json", "trace.npz", "replay_grid.mp4"):
    if not os.path.isfile(os.path.join(out, f)):
        sys.exit(1)
try:
    d = np.load(os.path.join(out, "trace.npz"), allow_pickle=True)
    t = d["trace"]
    if t.shape == ():
        v = t.item()
        if isinstance(v, bytes):
            v = v.decode("utf-8", "replace")
        rows = len(json.loads(v)) if isinstance(v, str) else len(v)
    else:
        rows = t.shape[0]
except Exception:
    sys.exit(1)
sys.exit(0 if rows == budget else 1)
PYEOF
}
build_bundle() {
  # $1=scene_id $2=OUT
  local sid="$1" out="$2"
  local bdir="$BUNDLES/${CKPT_NAME}__${sid}"
  mkdir -p "$bdir"
  cp -f "$out/replay_grid.mp4" "$bdir/replay_grid.mp4"
  cp -f "$out/trace.npz" "$bdir/trace.npz"
  python3 - "$out/manifest.json" "$bdir/manifest_redacted.json" <<'PYEOF'
import sys, json
src, dst = sys.argv[1], sys.argv[2]
BAD = ("S1-K25", "zk0-flgrid", "checkpoint_round")
def scrub(v):
    if isinstance(v, dict):
        return {k: scrub(x) for k, x in v.items()}
    if isinstance(v, list):
        return [scrub(x) for x in v]
    if isinstance(v, str):
        for b in BAD:
            if b in v:
                v = v.replace(b, "CKPT-A")
        return v
    return v
m = json.load(open(src))
m = scrub(m)
m["ckpt_name"] = "CKPT-A"
m["ckpt_path"] = "CKPT-A"
json.dump(m, open(dst, "w"), indent=1)
PYEOF
  local hits
  hits=$(grep -r -a -l -e "S1-K25" -e "zk0-flgrid" -e "checkpoint_round" "$bdir" 2>/dev/null | wc -l)
  log "BUNDLE $sid grep_hits=$hits dir=$bdir"
  if [ "$hits" -ne 0 ]; then log "BUNDLE $sid REDACTION FAILURE hits=$hits"; fi
}
log "grid lane A_1 runner started episodes=$(grep -c . "$DATA")"
while IFS='|' read -r SID SPATH FAM BUDGET GLO GHI TASK SEED CANON; do
  [ -z "$SID" ] && continue
  OUT="$GRID/$CKPT_NAME/$SID"
  mkdir -p "$OUT"
  if verify_complete "$OUT" "$BUDGET"; then
    log "$SID SKIPPED attempts=0 wall_s=0"
    if [ ! -f "$BUNDLES/${CKPT_NAME}__${SID}/manifest_redacted.json" ]; then build_bundle "$SID" "$OUT"; fi
    continue
  fi
  LABEL="A1_$(echo "$SID" | tr '.' '_')"
  DONE=0; ATTEMPTS=0; WALL=0
  n=0
  while [ $n -lt 6 ]; do
    n=$((n+1)); ATTEMPTS=$n
    wait_for_window
    t0=$(date +%s)
    log "$SID attempt $n launching"
    ~/<work>/tools/launch_dgx_job.sh "$GRID/guard-$LABEL-a$n" "grid-$LABEL" active -- \
      bash "$HERE/run_pair_v2.sh" "$LABEL" "$CKPT" "$CKPT_NAME" "$SPATH" "$FAM" "$BUDGET" \
      "$GLO" "$GHI" "$TASK" "$SEED" "$OUT" "$CANON" >> "$GRID/grid_driver_A_1.log" 2>&1
    rc=$?
    t1=$(date +%s); WALL=$((t1-t0))
    log "$SID attempt $n rc=$rc wall_s=$WALL"
    if verify_complete "$OUT" "$BUDGET"; then DONE=1; break; fi
    if [ $n -lt 6 ]; then log "$SID attempt $n incomplete; retry in 120s"; sleep 120; fi
  done
  if [ "$DONE" -eq 1 ]; then
    build_bundle "$SID" "$OUT"
    log "$SID DONE attempts=$ATTEMPTS wall_s=$WALL"
  else
    log "$SID FAILED_TO_RUN attempts=$ATTEMPTS wall_s=$WALL"
  fi
done < "$DATA"
log "grid lane A_1 runner finished"
