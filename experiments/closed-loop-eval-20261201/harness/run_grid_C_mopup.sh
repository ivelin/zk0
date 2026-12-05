#!/usr/bin/env bash
set -u
unset OMP_NUM_THREADS
unset MKL_NUM_THREADS
HERE="<seat-home>/closed-loop-eval"
RUNS="<run-home>"
GRID="$RUNS/grid-20261201"
BUNDLES="$RUNS/bundles-20261201"
LANE_LOG="$GRID/lane_C_mopup.log"
DRIVER_LOG="$GRID/lane_C_mopup_driver.log"
export JOB_GUARD_MIRROR_TARGET="$RUNS/mirror"
export CLEVAL_DEVICE=cpu
export JOB_LOCK=0
export JOB_GUARD_MIN_MEM_AVAIL_MB=40000
export JOB_GUARD_MEM_FLOOR_MB=16000
mkdir -p "$RUNS/mirror" "$GRID/CKPT-C" "$BUNDLES"
CKPT="<checkpoint-CKPT-C>"
CKPT_NAME="CKPT-C"
log() { echo "$(date -u +%FT%TZ) $*" >> "$LANE_LOG"; }
mem_avail_mb() { awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo; }
wait_for_window() {
  while true; do
    m=$(mem_avail_mb)
    if [ "$m" -ge 40000 ]; then return 0; fi
    log "waiting: MemAvailable=${m}MB < 40000MB"
    sleep 120
  done
}
trace_rows() {
  python3 -c "
import numpy as np, json, sys
try:
    d = np.load(sys.argv[1], allow_pickle=True)
    t = d['trace'].item()
    if isinstance(t, str): t = json.loads(t)
    print(len(t))
except Exception:
    print(-1)
" "$1"
}
episode_complete() {
  local out="$1" budget="$2"
  [ -f "$out/manifest.json" ] && [ -f "$out/trace.npz" ] && [ -f "$out/replay_grid.mp4" ] || return 1
  local rows
  rows=$(trace_rows "$out/trace.npz")
  [ "$rows" = "$budget" ]
}
build_bundle() {
  local sid="$1" out="$2"
  local bdir="$BUNDLES/CKPT-C__${sid}"
  mkdir -p "$bdir"
  cp "$out/replay_grid.mp4" "$bdir/replay_grid.mp4"
  cp "$out/trace.npz" "$bdir/trace.npz"
  python3 - "$out/manifest.json" "$bdir/manifest_redacted.json" << 'PYEOF'
import json, sys
src, dst = sys.argv[1], sys.argv[2]
m = json.load(open(src))
BAD = ("S1-K25", "zk0-flgrid", "checkpoint_round")
def scrub(v):
    if isinstance(v, str):
        return "CKPT-C" if any(b in v for b in BAD) else v
    if isinstance(v, dict):
        return {k: scrub(x) for k, x in v.items()}
    if isinstance(v, list):
        return [scrub(x) for x in v]
    return v
m = scrub(m)
m["ckpt_name"] = "CKPT-C"
m["ckpt_path"] = "CKPT-C"
json.dump(m, open(dst, "w"), indent=2)
PYEOF
  local hits
  hits=$(grep -r -e "S1-K25" -e "zk0-flgrid" -e "checkpoint_round" "$bdir" 2>/dev/null | wc -l)
  log "BUNDLE $sid hits=$hits dir=$bdir"
  if [ "$hits" != "0" ]; then log "BUNDLE $sid REDACTION_FAIL hits=$hits"; fi
}
log "lane C_mopup started episodes=12"
EPN=0
while IFS='|' read -r SID SCENE_PATH FAMILY BUDGET GRIP_LO GRIP_HI TASK_STRING SEED_BASE CANON_SHA; do
  [ -z "$SID" ] && continue
  EPN=$((EPN+1))
  OUT="$GRID/CKPT-C/$SID"
  LABEL="gridCmopup_ep$(printf %02d $EPN)"
  if episode_complete "$OUT" "$BUDGET"; then
    log "EPISODE $SID SKIPPED attempts=0 wall_s=0"
    [ -f "$BUNDLES/CKPT-C__${SID}/manifest_redacted.json" ] || build_bundle "$SID" "$OUT"
    continue
  fi
  DONE=0
  ATTEMPT=0
  EP_T0=$(date +%s)
  while [ $ATTEMPT -lt 6 ]; do
    ATTEMPT=$((ATTEMPT+1))
    wait_for_window
    T0=$(date +%s)
    log "EPISODE $SID attempt $ATTEMPT launching"
    ~/<work>/tools/launch_dgx_job.sh "$GRID/guard-Cmopup-ep$(printf %02d $EPN)-a$ATTEMPT" "grid-Cmopup-ep$EPN" active -- \
      bash "$HERE/run_pair_v2.sh" "$LABEL" "$CKPT" "$CKPT_NAME" "$SCENE_PATH" "$FAMILY" "$BUDGET" \
      "$GRIP_LO" "$GRIP_HI" \
      "$TASK_STRING" "$SEED_BASE" \
      "$OUT" "$CANON_SHA" >> "$DRIVER_LOG" 2>&1
    RC=$?
    T1=$(date +%s)
    log "EPISODE $SID attempt $ATTEMPT rc=$RC wall_s=$((T1-T0))"
    if episode_complete "$OUT" "$BUDGET"; then DONE=1; break; fi
    if [ $ATTEMPT -lt 6 ]; then log "EPISODE $SID attempt $ATTEMPT incomplete; retry in 120s"; sleep 120; fi
  done
  EP_T1=$(date +%s)
  if [ $DONE -eq 1 ]; then
    echo "$((EP_T1-EP_T0))" > "$OUT/wall_s.txt"
    log "EPISODE $SID DONE attempts=$ATTEMPT wall_s=$((EP_T1-EP_T0))"
    build_bundle "$SID" "$OUT"
  else
    log "EPISODE $SID FAILED_TO_RUN attempts=$ATTEMPT wall_s=$((EP_T1-EP_T0))"
  fi
done << 'EPISODES_EOF'
block.spec.spec01|<run-home>/scenes-20261201/block_stack__spec01_v2__v4cam.xml|block|1200|1.0872430801391602|38.45627098083484|Stack the colouful blocks on top of each other|1|8d0f49d15f28c0c09973908a9d92295ec8ae0173d6d363d95f49b49d389ed184
block.twin.ep498.texvar2|<run-home>/scenes-20261201/block.twin.ep498.texvar2/scenes/block_stack__ep498_v2__texvar2__v4cam.xml|block|1200|1.0872430801391602|38.45627098083484|Stack the colouful blocks on top of each other|498|5d9e67df6c426767e38f5a34ae86823820a0588ad42dda8da36dff4abf192e6c
block.spec.spec04.texvar1-camfix1|<run-home>/scenes-20261201/block.spec.spec04.texvar1-camfix1/scenes/block_stack__spec04_v1__texvar1__blind20261129.xml|block|1200|1.0872430801391602|38.45627098083484|Stack the colouful blocks on top of each other|4|1bb1df51fef422e606b0739e92dbb7844c6a236845d1a1e7aa12dc18925913da
tool.spec.spec06|<run-home>/scenes-20261201/tool_insert__spec06_v1__v4.xml|tool|1200|0.7146449089050293|20.862216186523444|Insert the missing tool into the empty slot on the toolbox|6|2b39209f7cc413484ef613b6d1025217e34f5e3feb0cc5a3122c2146bd9d0a71
tool.spec.spec09|<run-home>/scenes-20261201/tool_insert__spec09_v2__v4.xml|tool|1200|0.7146449089050293|20.862216186523444|Insert the missing tool into the empty slot on the toolbox|9|d54c066185d5dc484d2c5adf4de4b00bfa2827ba306913f7a6d0ab3ef2770681
cable.spec.spec04|<run-home>/scenes-20261201/cable_raised_clip__spec04_v1__v4cam.xml|cable|1400|0.43859200477600097|33.7320556640625|Push the Displayport cable into the cable holder on the white block|4|daaa20afe4da8660ca30f1a703b3378222c6da74286aaea020ab362aa0cd9e6d
cable.spec.spec06|<run-home>/scenes-20261201/cable_raised_clip__spec06_v1__v4cam.xml|cable|1400|0.43859200477600097|33.7320556640625|Push the Displayport cable into the cable holder on the white block|6|78caeec06ddbe9f832a89006c958484b8eb3b160e5129e275dc0c1519c712f55
tool.spec.spec06.brave3|<run-home>/scenes-20261201/tool.spec.spec06.brave3/tool_insert__spec06_v1__brave3__v4.xml|tool|1200|0.7146449089050293|20.862216186523444|Insert the missing tool into the empty slot on the toolbox|6|f0bdb389188daa160da6a5a49326e1aff7722c76fea2dde221cea9fc21a5f21b
ring.spec.rd_spec12|<run-home>/scenes-20261201/rd_spec12.xml|ring|1200|0.7630060195922852|19.261798858642578|Insert the colourful ring into the central wooden peg|12|bb1d76328e29d0e6d1b1055fb483d6fce218eebb52f91c075f8ff58b43c5f040
ring.twin.ep31.v4|<run-home>/scenes-20261201/ring.twin.ep31.v4/ring_insert__ep31_v2__wave4__v4cam.xml|ring|1200|0.7630060195922852|19.261798858642578|Insert the colourful ring into the central wooden peg|31|ef7767f61dbe8ca583329e335103b642ac2572cfc98b953763028d10976d656f
ring.twin.ep31.v5|<run-home>/scenes-20261201/ring.twin.ep31.v5/ring_insert__ep31_v2__wave5__v4cam.xml|ring|1200|0.7630060195922852|19.261798858642578|Insert the colourful ring into the central wooden peg|31|93df2a7256d35b4706482b98bd89efc8d5c2b4cfe904817c4220ed3620b35419
ring.spec.rd_spec12.v4|<run-home>/scenes-20261201/ring.spec.rd_spec12.v4/ring_place__rd_spec12__wave4__v4cam.xml|ring|1200|0.7630060195922852|19.261798858642578|Insert the colourful ring into the central wooden peg|12|ffa6b28d96772ecb247537189ed0febb23fd0ecd07e45f887a9c743a8fcbfad4
EPISODES_EOF
log "lane C_mopup finished"
