#!/usr/bin/env bash
set -u
unset OMP_NUM_THREADS MKL_NUM_THREADS
HERE="<seat-home>/closed-loop-eval"
RUNS="<run-home>"
GRID="$RUNS/grid-20261201"
OUTBASE="$GRID/CKPT-B"
BUNDLES="$RUNS/bundles-20261201"
STATUS="$GRID/lane_B_1.log"
export JOB_GUARD_MIRROR_TARGET="$RUNS/mirror"
export CLEVAL_DEVICE=cpu
export JOB_LOCK=0
export JOB_GUARD_MIN_MEM_AVAIL_MB=40000
export JOB_GUARD_MEM_FLOOR_MB=16000
mkdir -p "$RUNS/mirror" "$GRID" "$OUTBASE" "$BUNDLES"
CKPT="<checkpoint-CKPT-B>"
CKPT_NAME="CKPT-B"
log() { echo "$(date -u +%FT%TZ) $*" >> "$STATUS"; }
mem_avail_mb() { awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo; }
wait_for_window() {
  while true; do
    m=$(mem_avail_mb)
    if [ "$m" -ge 40000 ]; then log "memory window open: MemAvailable=${m}MB"; return 0; fi
    log "waiting: MemAvailable=${m}MB < 40000MB"
    sleep 120
  done
}
check_complete() {
  # $1=outdir $2=budget
  python3 - "$1" "$2" << 'PYEOF'
import sys, os, json
import numpy as np
out, budget = sys.argv[1], int(sys.argv[2])
for f in ("manifest.json","trace.npz","replay_grid.mp4"):
    if not os.path.isfile(os.path.join(out,f)): sys.exit(1)
try:
    d=np.load(os.path.join(out,"trace.npz"), allow_pickle=True)
    t=d["trace"]
    v=t.item() if t.shape==() else t
    if isinstance(v,str): rows=len(json.loads(v))
    elif hasattr(v,"__len__"): rows=len(v)
    else: rows=int(v.shape[0])
except Exception:
    sys.exit(1)
sys.exit(0 if rows==budget else 1)
PYEOF
}
build_bundle() {
  # $1=sid $2=outdir
  local sid="$1" out="$2"
  local bdir="$BUNDLES/CKPT-B__${sid}"
  mkdir -p "$bdir"
  cp -f "$out/replay_grid.mp4" "$bdir/replay_grid.mp4"
  cp -f "$out/trace.npz" "$bdir/trace.npz"
  python3 - "$out/manifest.json" "$bdir/manifest_redacted.json" << 'PYEOF'
import json, sys
src, dst = sys.argv[1], sys.argv[2]
bad = ("centralized","zk0-qa","015000")
def scrub(v, key=None):
    if key in ("ckpt_name","ckpt_path"):
        return "CKPT-B"
    if isinstance(v, dict):
        return {k: scrub(x, k) for k, x in v.items()}
    if isinstance(v, list):
        return [scrub(x) for x in v]
    if isinstance(v, str) and any(b in v for b in bad):
        s = v
        for b in bad: s = s.replace(b, "CKPT-B")
        return s
    return v
m = json.load(open(src))
m = scrub(m)
m["ckpt_name"] = "CKPT-B"
m["ckpt_path"] = "CKPT-B"
json.dump(m, open(dst,"w"), indent=1)
PYEOF
  local hits
  hits=$(grep -r -a -c -E 'centralized|zk0-qa|015000' "$bdir" 2>/dev/null | awk -F: '{s+=$NF} END {print s+0}')
  log "BUNDLE $sid dir=$bdir scrub_hits=$hits"
  if [ "$hits" != "0" ]; then log "BUNDLE_SCRUB_FAIL $sid hits=$hits"; fi
}
log "grid lane B_1 started ckpt=CKPT-B episodes=50"
while IFS='|' read -r sid scene family budget grip_lo grip_hi task seed canon; do
  [ -z "$sid" ] && continue
  out="$OUTBASE/$sid"
  label=$(echo "$sid" | tr -c 'a-zA-Z0-9' '_')
  label=${label%_}
  if check_complete "$out" "$budget"; then
    log "EPISODE $sid SKIPPED attempts=0 wall_s=0"
    echo "$sid,SKIPPED,0,0" >> "$GRID/lane_B_1_status.csv"
    build_bundle "$sid" "$out"
    continue
  fi
  ep_t0=$(date +%s)
  done_ep=0
  attempt=0
  while [ $attempt -lt 6 ]; do
    attempt=$((attempt+1))
    wait_for_window
    t0=$(date +%s)
    log "EPISODE $sid attempt $attempt launching t0=$t0"
    ~/<work>/tools/launch_dgx_job.sh "$GRID/guard-B1-$label-a$attempt" "grid-B1-$label" active -- \
      bash "$HERE/run_pair_v2.sh" "grid_B1_$label" "$CKPT" "$CKPT_NAME" "$scene" "$family" "$budget" \
      "$grip_lo" "$grip_hi" \
      "$task" "$seed" \
      "$out" "$canon" >> "$GRID/grid_driver_B_1.log" 2>&1
    rc=$?
    t1=$(date +%s)
    log "EPISODE $sid attempt $attempt launch rc=$rc wall_s=$((t1-t0))"
    if check_complete "$out" "$budget"; then
      wall=$(( $(date +%s) - ep_t0 ))
      log "EPISODE $sid DONE attempts=$attempt wall_s=$wall"
      echo "$sid,DONE,$attempt,$wall" >> "$GRID/lane_B_1_status.csv"
      build_bundle "$sid" "$out"
      done_ep=1
      break
    fi
    log "EPISODE $sid attempt $attempt incomplete; retry in 120s"
    if [ $attempt -lt 6 ]; then sleep 120; fi
  done
  if [ $done_ep -eq 0 ]; then
    wall=$(( $(date +%s) - ep_t0 ))
    log "EPISODE $sid FAILED_TO_RUN attempts=$attempt wall_s=$wall"
    echo "$sid,FAILED_TO_RUN,$attempt,$wall" >> "$GRID/lane_B_1_status.csv"
  fi
done << 'EPISODES_EOF'
block.twin.ep453|<run-home>/scenes-20261201/block_stack__ep453_v2__v4cam.xml|block|1200|1.0872430801391602|38.45627098083484|Stack the colouful blocks on top of each other|453|b15894a349f223eed5ae88b3376a7c4e2f1dbd20f8eae8a15dbd593f3aa9de85
block.twin.ep498|<run-home>/scenes-20261201/block_stack__ep498_v2__v4cam.xml|block|1200|1.0872430801391602|38.45627098083484|Stack the colouful blocks on top of each other|498|045759e854c7115a72d7e7bec71d340a3f1c69e1b142657aa85eab096b4d22c2
block.spec.spec02|<run-home>/scenes-20261201/block_stack__spec02_v2__v4cam.xml|block|1200|1.0872430801391602|38.45627098083484|Stack the colouful blocks on top of each other|2|554c1a413bcdaf1726a67efa1431ac22a76b96a025bcb689faf8416279450503
block.spec.spec07|<run-home>/scenes-20261201/block_stack__spec07_v2__v4cam.xml|block|1200|1.0872430801391602|38.45627098083484|Stack the colouful blocks on top of each other|7|204e5375d176a13836ca68314cd7fac8ff6e4e13b0a20f7889751198ad6082ce
block.twin.ep527|<run-home>/scenes-20261201/block_stack__ep527_v3__v4cam.xml|block|1200|1.0872430801391602|38.45627098083484|Stack the colouful blocks on top of each other|527|1360f589a640779f90a4b6b43a251dca1fd3670e628ad83c6813f8544ce5fad9
block.twin.ep498.texvar2|<run-home>/scenes-20261201/block.twin.ep498.texvar2/scenes/block_stack__ep498_v2__texvar2__v4cam.xml|block|1200|1.0872430801391602|38.45627098083484|Stack the colouful blocks on top of each other|498|5d9e67df6c426767e38f5a34ae86823820a0588ad42dda8da36dff4abf192e6c
block.twin.ep489.texvar1|<run-home>/scenes-20261201/block.twin.ep489.texvar1/scene/block_stack__ep489_v0__texvar1__v4cam.xml|block|1200|1.0872430801391602|38.45627098083484|Stack the colouful blocks on top of each other|489|2c91d7350e80298c8d145bf6e1b67025dae171b76c48cc9834dcd7c9b489ed75
block.spec.spec05.texvar1-camfix1|<run-home>/scenes-20261201/block.spec.spec05.texvar1-camfix1/scenes/block_stack__spec05_v0__texvar1__blind20261129.xml|block|1200|1.0872430801391602|38.45627098083484|Stack the colouful blocks on top of each other|5|25adecaec810c93e4b0837057f9308fcd6570120aafb159a6eb4f19fe9416220
block.spec.spec01.texvar1|<run-home>/scenes-20261201/block.spec.spec01.texvar1/scene/block_stack__spec01_v2__texvar1__v4cam.xml|block|1200|1.0872430801391602|38.45627098083484|Stack the colouful blocks on top of each other|1|df4555fb72ab2b651aef7e934abf5a7985b5b8b9e367fbc2a8235c0dca5499fc
block.spec.spec03.texvar1|<run-home>/scenes-20261201/block.spec.spec03.texvar1/scene/block_stack__spec03_v2__texvar1__v4cam.xml|block|1200|1.0872430801391602|38.45627098083484|Stack the colouful blocks on top of each other|3|ad749040db5e485082aa4e6f3e5a08fd2aebf8793d07d4ea9a0f11f6582a941a
eye.twin.ep1639|<run-home>/scenes-20261201/eye_drops_to_basket__ep1639__nominal.xml|eye|1200|0.5575942993164062|41.89547119140625|Put the eye drops into the basket|1639|3cb8fae2b6adb17156da36bbd9c7451cc70e4d1d0fe16bb4feae7c5055a8e7c3
eye.twin.ep1798|<seat-home>/validator-sets-20261123/coverage-topup-work/vmstack/enforced/scenes-v4/eye_drops_to_basket__ep1798_v1__v4.xml|eye|1200|0.5575942993164062|41.89547119140625|Put the eye drops into the basket|1798|7d79c7e88dc274873537ec7ef1c7f3a26f4faed4ac8d37b51bf0123174e48bdc
eye.spec.spec01|<run-home>/scenes-20261201/eye_drops_to_basket__spec01_v1__v4.xml|eye|1200|0.5575942993164062|41.89547119140625|Put the eye drops into the basket|1|51fbc50e883da66feb6e8f8c24300d41464bb3f9345c62e8a495efda724ade67
eye.spec.spec03|<run-home>/scenes-20261201/eye_drops_to_basket__spec03_v1__v4.xml|eye|1200|0.5575942993164062|41.89547119140625|Put the eye drops into the basket|3|00bd01e698e9c90c1651b680dbdde9c3c5fc1a152ce4ffe2ff8d82418ab9d0f7
eye.twin.ep1639.texvar1b|<run-home>/scenes-20261201/eye.twin.ep1639.texvar1b/scenes/eye_drops_to_basket__ep1639__texvar1b.xml|eye|1200|0.5575942993164062|41.89547119140625|Put the eye drops into the basket|1639|24422fab4e42657bb9649be5e42443aeb5d403e3a657ec00c9368c8d79ee9d8f
eye.twin.ep1609.texvar1|<run-home>/scenes-20261201/eye.twin.ep1609.texvar1/scene/eye_drops_to_basket__ep1609__texvar1.xml|eye|1200|0.5575942993164062|41.89547119140625|Put the eye drops into the basket|1609|872810bcc4de5cbc4a35236bb68001ef4881162c8bf75b647136a683180f762d
eye.spec.spec00.texvar1|<run-home>/scenes-20261201/eye.spec.spec00.texvar1/scene/eye_drops_to_basket__spec00__texvar1.xml|eye|1200|0.5575942993164062|41.89547119140625|Put the eye drops into the basket|0|ed7962fd47275c44b7b390536a2e19526142611e13ffdedf58df0b16bd4c4025
eye.spec.spec02.texvar1|<run-home>/scenes-20261201/eye.spec.spec02.texvar1/scene/eye_drops_to_basket__spec02__texvar1.xml|eye|1200|0.5575942993164062|41.89547119140625|Put the eye drops into the basket|2|8ce20b7f5f37017b0f1f7c1585a055a414fbd13d8ed365da9e80af491ebb0907
eye.spec.spec06.texvar1|<run-home>/scenes-20261201/eye.spec.spec06.texvar1/scene/eye_drops_to_basket__spec06__texvar1.xml|eye|1200|0.5575942993164062|41.89547119140625|Put the eye drops into the basket|6|7d4b7706c79c196989cfe7ae863136cf260e5937303670d63b3cc7d09ed50b69
tool.twin.ep683|<run-home>/scenes-20261201/tool_insert__ep683_v2__v4.xml|tool|1200|0.7146449089050293|20.862216186523444|Insert the missing tool into the empty slot on the toolbox|683|cac014a6ddf932d0a6ae74cc6998188c5e89e2770531281b89c2c4f53dd054ee
tool.twin.ep852.placevar1|<run-home>/scenes-20261201/tool_insert__ep852_v4__placevar1.xml|tool|1200|0.7146449089050293|20.862216186523444|Insert the missing tool into the empty slot on the toolbox|852|7826affd179a57cbd0316a6d3cbdb6e2729ba644f16f0d3edb92f347afce4e6b
tool.spec.spec00|<run-home>/scenes-20261201/tool_insert__spec00_v1__v4.xml|tool|1200|0.7146449089050293|20.862216186523444|Insert the missing tool into the empty slot on the toolbox|0|f98c5c220789fea7bee00b613b280bb83a7a97ca9f2ed59585348fad8361a2a1
tool.spec.spec09|<run-home>/scenes-20261201/tool_insert__spec09_v2__v4.xml|tool|1200|0.7146449089050293|20.862216186523444|Insert the missing tool into the empty slot on the toolbox|9|d54c066185d5dc484d2c5adf4de4b00bfa2827ba306913f7a6d0ab3ef2770681
tool.spec.spec08.placevar1|<run-home>/scenes-20261201/tool_insert__spec08_v2__placevar1.xml|tool|1200|0.7146449089050293|20.862216186523444|Insert the missing tool into the empty slot on the toolbox|8|eb51c14cbff5db4fd14d5e2d05952e26077890aa4cee971b87f78902536e7550
tool.twin.ep885.texvar1|<run-home>/scenes-20261201/tool_insert__ep622_v3__v4.xml|tool|1200|0.7146449089050293|20.862216186523444|Insert the missing tool into the empty slot on the toolbox|885|613552a6ecc67171736849db624a7b6fb80da962e8c2ae2092b75f12e98cdb07
cable.spec.spec00|<run-home>/scenes-20261201/parent_cable_clip__spec00_v1__v4cam.xml|cable|1400|0.43859200477600097|33.7320556640625|Push the Displayport cable into the cable holder on the white block|0|96aa25315781b437d824501d5c802301baafd2519b533f8841c6e2b3b9e04f58
cable.spec.spec02|<run-home>/scenes-20261201/parent_cable_clip__spec02_v1__v4cam.xml|cable|1400|0.43859200477600097|33.7320556640625|Push the Displayport cable into the cable holder on the white block|2|ea4aa685ed92d17b78760bb43e1e02df01a3cd18a9a7516071d6228c26193e46
cable.spec.spec04|<run-home>/scenes-20261201/cable_raised_clip__spec04_v1__v4cam.xml|cable|1400|0.43859200477600097|33.7320556640625|Push the Displayport cable into the cable holder on the white block|4|daaa20afe4da8660ca30f1a703b3378222c6da74286aaea020ab362aa0cd9e6d
cable.spec.spec06|<run-home>/scenes-20261201/cable_raised_clip__spec06_v1__v4cam.xml|cable|1400|0.43859200477600097|33.7320556640625|Push the Displayport cable into the cable holder on the white block|6|78caeec06ddbe9f832a89006c958484b8eb3b160e5129e275dc0c1519c712f55
cable.spec.spec08|<run-home>/scenes-20261201/cable_raised_clip__spec08_v1__v4cam.xml|cable|1400|0.43859200477600097|33.7320556640625|Push the Displayport cable into the cable holder on the white block|8|a6f1fc7b90b5ff6b9140f8b401dc51e6e6fd7db5f5543ed2035dcc855fce55c7
cable.spec.spec10|<run-home>/scenes-20261201/cable_raised_clip__spec10_v1__v4cam.xml|cable|1400|0.43859200477600097|33.7320556640625|Push the Displayport cable into the cable holder on the white block|10|9cbeccd5022f56ffbc67c2554a1a21bcaf15d8c0dcbf8089af72b9af672ff4e0
cable.spec.spec13|<run-home>/scenes-20261201/REJECTED_cable_raised_clip__spec13_v1__v4cam.xml|cable|1400|0.43859200477600097|33.7320556640625|Push the Displayport cable into the cable holder on the white block|13|6d74f320f618b91fc21a037bc98d4d44b0a9f23d7ded9767fd717b5daeafafc3
cable.spec.spec19|<run-home>/scenes-20261201/cable_raised_clip__spec19_v2__v4cam.xml|cable|1400|0.43859200477600097|33.7320556640625|Push the Displayport cable into the cable holder on the white block|19|adcf644dd325dffe82a4a8d5d663c84a9dc5d944cefb2d3222fd98ae7caeacbb
cable.spec.spec21|<run-home>/scenes-20261201/cable_raised_clip__spec21_v1__v4cam.xml|cable|1400|0.43859200477600097|33.7320556640625|Push the Displayport cable into the cable holder on the white block|21|38d7c1a1ed2975add08f53ca265e5ea24d75ee87678a252d0697082e004906e2
cable.spec.spec00.brave3fix|<run-home>/scenes-20261201/cable.spec.spec00.brave3fix/cable_raised_clip__spec00_v2__brave3fix__v4cam.xml|cable|1400|0.43859200477600097|33.7320556640625|Push the Displayport cable into the cable holder on the white block|0|b86a022b6f6d2045bc238df565aac9bb33a8324306510c4f97205cb88061f2bf
tool.spec.spec06.brave3|<run-home>/scenes-20261201/tool.spec.spec06.brave3/tool_insert__spec06_v1__brave3__v4.xml|tool|1200|0.7146449089050293|20.862216186523444|Insert the missing tool into the empty slot on the toolbox|6|f0bdb389188daa160da6a5a49326e1aff7722c76fea2dde221cea9fc21a5f21b
tool.spec.spec12.brave3|<run-home>/scenes-20261201/tool.spec.spec12.brave3/tool_insert__spec12_v2__placevar1__brave3.xml|tool|1200|0.7146449089050293|20.862216186523444|Insert the missing tool into the empty slot on the toolbox|12|99fa5aa3c577594a7c0b0ab91fabe73a2bf688026bf6c0b277850bafc1249068
tool.twin.ep852.brave3|<run-home>/scenes-20261201/tool.twin.ep852.brave3/tool_insert__ep852_v4__placevar1__brave3.xml|tool|1200|0.7146449089050293|20.862216186523444|Insert the missing tool into the empty slot on the toolbox|852|e3dcf0fe192c3cfda44540e0a595a241eebc4755049947aa648d7db79f0271d7
tool.twin.ep697.brave3|<run-home>/scenes-20261201/tool.twin.ep697.brave3/tool_insert__ep697_v4__placevar1__brave3.xml|tool|1200|0.7146449089050293|20.862216186523444|Insert the missing tool into the empty slot on the toolbox|697|647a893df4663de7fd2e99809864c0204e220a4550d4738fe95edac9f4a3d3e3
eye.twin.ep1643.hedge1|<run-home>/scenes-20261201/eye_drops_to_basket__ep1643var1_v1__v4.xml|eye|1200|0.5575942993164062|41.89547119140625|Put the eye drops into the basket|1643|8fa752dd7ed75853bbeec23e7e9f5e9e04ee55115d898a67f7dfd89663d283b4
ring.spec.s1_spec01.brave3|<run-home>/scenes-20261201/ring.spec.s1_spec01.brave3/ring_insert__s1_spec01_v1__brave3__v4cam.xml|ring|1200|0.7630060195922852|19.261798858642578|Insert the colourful ring into the central wooden peg|1|e1839a88c5053dad4b71aee9173c82ce776c24f84128459807d8ab940d2102aa
ring.spec.rd_spec12.brave3|<run-home>/scenes-20261201/ring.spec.rd_spec12.brave3/rd_spec12__brave3__v4cam.xml|ring|1200|0.7630060195922852|19.261798858642578|Insert the colourful ring into the central wooden peg|12|e05d3ae026cdeca4428ee45d6b84d608dfc531e04d641d251cecbd871e3c6309
ring.twin.ep31.brave3|<run-home>/scenes-20261201/ring.twin.ep31.brave3/ring_insert__ep31_v2__brave3__v4cam.xml|ring|1200|0.7630060195922852|19.261798858642578|Insert the colourful ring into the central wooden peg|31|68661ef9218aea01988698b25bc470c457dde6967702d17a299134e57ee7ec60
ring.twin.ep31.v2|<run-home>/scenes-20261201/ring.twin.ep31.v2/ring_insert__ep31_v2__wave2__v4cam.xml|ring|1200|0.7630060195922852|19.261798858642578|Insert the colourful ring into the central wooden peg|31|e64b500a1b768fc854b41079da2c14009ffd1b9d51d4a9fbe263d8309762f0ec
ring.twin.ep31.v4|<run-home>/scenes-20261201/ring.twin.ep31.v4/ring_insert__ep31_v2__wave4__v4cam.xml|ring|1200|0.7630060195922852|19.261798858642578|Insert the colourful ring into the central wooden peg|31|ef7767f61dbe8ca583329e335103b642ac2572cfc98b953763028d10976d656f
ring.twin.ep31.v6|<run-home>/scenes-20261201/ring.twin.ep31.v6/ring_insert__ep31_v2__wave6__v4cam.xml|ring|1200|0.7630060195922852|19.261798858642578|Insert the colourful ring into the central wooden peg|31|fdfc9239028ebb77ad40d9bd79737011f6393d2d594a9a0591ea1bc4547bded2
ring.twin.ep31.v8|<run-home>/scenes-20261201/ring.twin.ep31.v8/ring_insert__ep31_v2__wave8__v4cam.xml|ring|1200|0.7630060195922852|19.261798858642578|Insert the colourful ring into the central wooden peg|31|0c7cd625bbe947cd0815e531520917dbc9ee557930e4d9f259d5c672153916e5
ring.spec.s1_spec01.v3|<run-home>/scenes-20261201/ring.spec.s1_spec01.v3/ring_insert__s1_spec01_v1__wave3__v4cam.xml|ring|1200|0.7630060195922852|19.261798858642578|Insert the colourful ring into the central wooden peg|1|f9659f022d54272f64600b1b2883624392e152a8316a90ef529f6268070d72c5
ring.spec.rd_spec12.v2|<run-home>/scenes-20261201/ring.spec.rd_spec12.v2/ring_place__rd_spec12__wave2__v4cam.xml|ring|1200|0.7630060195922852|19.261798858642578|Insert the colourful ring into the central wooden peg|12|1e2012c6bca17752dd17c34ce7d7c4f1f971ca2fdfa277e9e29a0a8477017222
ring.spec.rd_spec12.v4|<run-home>/scenes-20261201/ring.spec.rd_spec12.v4/ring_place__rd_spec12__wave4__v4cam.xml|ring|1200|0.7630060195922852|19.261798858642578|Insert the colourful ring into the central wooden peg|12|ffa6b28d96772ecb247537189ed0febb23fd0ecd07e45f887a9c743a8fcbfad4
EPISODES_EOF
log "grid lane B_1 finished"
