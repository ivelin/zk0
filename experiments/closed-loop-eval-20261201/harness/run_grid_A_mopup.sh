#!/usr/bin/env bash
set -u
unset OMP_NUM_THREADS MKL_NUM_THREADS
HERE="<seat-home>/closed-loop-eval"
RUNS="<run-home>"
GRID="$RUNS/grid-20261201"
BUNDLES="$RUNS/bundles-20261201"
LANE_LOG="$GRID/lane_A_mopup.log"
export JOB_GUARD_MIRROR_TARGET="$RUNS/mirror"
export CLEVAL_DEVICE=cpu
export JOB_LOCK=0
export JOB_GUARD_MIN_MEM_AVAIL_MB=40000
export JOB_GUARD_MEM_FLOOR_MB=16000
unset OMP_NUM_THREADS MKL_NUM_THREADS
mkdir -p "$RUNS/mirror" "$GRID/CKPT-A" "$BUNDLES"
CKPT="<checkpoint-CKPT-A>"
CKPT_NAME="CKPT-A"
log() { echo "$(date -u +%FT%TZ) $*" >> "$LANE_LOG"; }
trace_rows_ok() {
  python3 - "$1" "$2" << 'PYEOF'
import sys, numpy as np
path, budget = sys.argv[1], int(sys.argv[2])
try:
    import json
    d = np.load(path, allow_pickle=True)
    t = d['trace']
    if t.shape == ():
        t = t.item()
    if isinstance(t, str):
        t = json.loads(t)
    sys.exit(0 if len(t) == budget else 1)
except Exception:
    sys.exit(1)
PYEOF
}
episode_complete() {
  local out="$1" budget="$2"
  [ -f "$out/manifest.json" ] && [ -f "$out/trace.npz" ] && [ -f "$out/replay_grid.mp4" ] && trace_rows_ok "$out/trace.npz" "$budget"
}
build_bundle() {
  local sid="$1" out="$2"
  local bdir="$BUNDLES/CKPT-A__${sid}"
  mkdir -p "$bdir"
  cp -f "$out/replay_grid.mp4" "$bdir/replay_grid.mp4"
  cp -f "$out/trace.npz" "$bdir/trace.npz"
  python3 - "$out/manifest.json" "$bdir/manifest_redacted.json" << 'PYEOF'
import json, sys
src, dst = sys.argv[1], sys.argv[2]
with open(src) as f: m = json.load(f)
def scrub(v):
    if isinstance(v, dict): return {k: scrub(x) for k, x in v.items()}
    if isinstance(v, list): return [scrub(x) for x in v]
    if isinstance(v, str) and ("S1-K25" in v or "zk0-flgrid" in v or "checkpoint_round" in v): return "CKPT-A"
    return v
m = scrub(m)
m["ckpt_name"] = "CKPT-A"
m["ckpt_path"] = "CKPT-A"
with open(dst, "w") as f: json.dump(m, f, indent=1)
PYEOF
  local hits
  hits=$(grep -r -a -l -e 'S1-K25' -e 'zk0-flgrid' -e 'checkpoint_round' "$bdir" 2>/dev/null | wc -l)
  if [ "$hits" -ne 0 ]; then log "BUNDLE_LEAK sid=$sid hits=$hits"; return 1; fi
  log "BUNDLE_OK sid=$sid"
  return 0
}
log "lane_A_mopup started episodes=4 ckpt=CKPT-A"
while IFS='|' read -r SID SPATH FAM BUDGET GLO GHI TASK SEED CANON; do
  [ -z "$SID" ] && continue
  OUT="$GRID/CKPT-A/$SID"
  mkdir -p "$OUT"
  if episode_complete "$OUT" "$BUDGET"; then
    log "RESULT sid=$SID status=SKIPPED attempts=0 wall_s=0"
    build_bundle "$SID" "$OUT" || log "BUNDLE_FAIL sid=$SID"
    continue
  fi
  LABEL="gridAmopup_$(echo "$SID" | tr '.' '_')"
  DONE=0; ATTEMPT=0; WALL=0
  while [ $ATTEMPT -lt 6 ]; do
    ATTEMPT=$((ATTEMPT+1))
    T0=$(date +%s)
    log "ATTEMPT sid=$SID attempt=$ATTEMPT"
    ~/<work>/tools/launch_dgx_job.sh "$GRID/guard-${LABEL}-a${ATTEMPT}" "grid-$LABEL" active -- \
      bash "$HERE/run_pair_v2.sh" "grid_A_${SID}" "$CKPT" "$CKPT_NAME" "$SPATH" "$FAM" "$BUDGET" \
      "$GLO" "$GHI" "$TASK" "$SEED" "$OUT" "$CANON" >> "$GRID/grid_driver.log" 2>&1
    RC=$?
    T1=$(date +%s); WALL=$((WALL + T1 - T0))
    log "ATTEMPT_END sid=$SID attempt=$ATTEMPT rc=$RC wall_s=$((T1-T0))"
    if episode_complete "$OUT" "$BUDGET"; then DONE=1; break; fi
    if [ $ATTEMPT -lt 6 ]; then log "RETRY_WAIT sid=$SID sleep_s=120"; sleep 120; fi
  done
  if [ $DONE -eq 1 ]; then
    log "RESULT sid=$SID status=DONE attempts=$ATTEMPT wall_s=$WALL"
    build_bundle "$SID" "$OUT" || log "BUNDLE_FAIL sid=$SID"
  else
    log "RESULT sid=$SID status=FAILED_TO_RUN attempts=$ATTEMPT wall_s=$WALL"
  fi
done << 'EPISODES'
block.twin.ep453|<run-home>/scenes-20261201/block_stack__ep453_v2__v4cam.xml|block|1200|1.0872430801391602|38.45627098083484|Stack the colouful blocks on top of each other|453|b15894a349f223eed5ae88b3376a7c4e2f1dbd20f8eae8a15dbd593f3aa9de85
block.spec.spec02.texvar1|<run-home>/scenes-20261201/block.spec.spec02.texvar1/scene/block_stack__spec02_v2__texvar1__v4cam.xml|block|1200|1.0872430801391602|38.45627098083484|Stack the colouful blocks on top of each other|2|699f743b25984444cd2b22fa0dcadc6811e3093d9df9657569254351f1064234
cable.spec.spec13|<run-home>/scenes-20261201/REJECTED_cable_raised_clip__spec13_v1__v4cam.xml|cable|1400|0.43859200477600097|33.7320556640625|Push the Displayport cable into the cable holder on the white block|13|6d74f320f618b91fc21a037bc98d4d44b0a9f23d7ded9767fd717b5daeafafc3
eye.twin.ep1643.hedge1|<run-home>/scenes-20261201/eye_drops_to_basket__ep1643var1_v1__v4.xml|eye|1200|0.5575942993164062|41.89547119140625|Put the eye drops into the basket|1643|8fa752dd7ed75853bbeec23e7e9f5e9e04ee55115d898a67f7dfd89663d283b4
EPISODES
log "lane_A_mopup finished"
