#!/usr/bin/env bash
set -u
HERE="<seat-home>/closed-loop-eval"
RUNS="<run-home>"
GRID="$RUNS/grid-20261201"
BUNDLES="$RUNS/bundles-20261201"
STATUS="$GRID/lane_C_0.log"
DRIVERLOG="$GRID/grid_driver_C_0.log"
export JOB_GUARD_MIRROR_TARGET="$RUNS/mirror"
export CLEVAL_DEVICE=cpu
export JOB_LOCK=0
export JOB_GUARD_MIN_MEM_AVAIL_MB=40000
export JOB_GUARD_MEM_FLOOR_MB=16000
unset OMP_NUM_THREADS
unset MKL_NUM_THREADS
mkdir -p "$RUNS/mirror" "$GRID/CKPT-C" "$BUNDLES"
CKPT="<checkpoint-CKPT-C>"
CKPT_NAME="CKPT-C"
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
  local out="$1"; local budget="$2"
  [ -f "$out/manifest.json" ] && [ -f "$out/replay_grid.mp4" ] && [ -f "$out/trace.npz" ] || return 1
  python3 - "$out/trace.npz" "$budget" << 'PYEOF'
import numpy as np, json, sys
try:
    d = np.load(sys.argv[1], allow_pickle=True)
    t = d['trace']
    s = t.item() if t.shape == () else str(t)
    rows = len(json.loads(s))
    sys.exit(0 if rows == int(sys.argv[2]) else 1)
except Exception:
    sys.exit(1)
PYEOF
}
build_bundle() {
  local sid="$1"; local out="$2"
  local bdir="$BUNDLES/CKPT-C__${sid}"
  mkdir -p "$bdir"
  cp "$out/replay_grid.mp4" "$bdir/replay_grid.mp4"
  cp "$out/trace.npz" "$bdir/trace.npz"
  python3 - "$out/manifest.json" "$bdir/manifest_redacted.json" << 'PYEOF'
import json, sys
with open(sys.argv[1]) as f:
    m = json.load(f)
bad = ("S1-K25", "zk0-flgrid", "checkpoint_round")
def scrub(x):
    if isinstance(x, dict):
        return {k: scrub(v) for k, v in x.items()}
    if isinstance(x, list):
        return [scrub(v) for v in x]
    if isinstance(x, str) and any(b in x for b in bad):
        return "CKPT-C"
    return x
m = scrub(m)
m["ckpt_name"] = "CKPT-C"
m["ckpt_path"] = "CKPT-C"
with open(sys.argv[2], "w") as f:
    json.dump(m, f, indent=1)
PYEOF
  local hits
  hits=$(grep -r -a -c -e "S1-K25" -e "zk0-flgrid" -e "checkpoint_round" "$bdir" 2>/dev/null | awk -F: '{s+=$NF} END {print s+0}')
  log "BUNDLE $sid dir=$bdir scrub_hits=$hits"
  if [ "$hits" != "0" ]; then log "BUNDLE_WARNING $sid scrub_hits=$hits"; fi
}
run_episode() {
  local sid="$1" scene="$2" fam="$3" budget="$4" glo="$5" ghi="$6" task="$7" seed="$8" sha="$9"
  local out="$GRID/CKPT-C/$sid"
  local san=$(echo "$sid" | tr -c 'A-Za-z0-9_' '_')
  local label="gridC0_${san}"
  local ep_t0=$(date +%s)
  if check_complete "$out" "$budget"; then
    log "EPISODE $sid SKIPPED attempts=0 wall_s=0"
    build_bundle "$sid" "$out"
    return 0
  fi
  local n=0
  while [ $n -lt 6 ]; do
    n=$((n+1))
    wait_for_window
    local t0=$(date +%s)
    log "$sid: attempt $n launching t0=$t0"
    ~/<work>/tools/launch_dgx_job.sh "$GRID/guard-${label}-a$n" "grid-C0-$san" active -- \
      bash "$HERE/run_pair_v2.sh" "grid_C0_${san}" "$CKPT" "$CKPT_NAME" "$scene" "$fam" "$budget" \
      "$glo" "$ghi" "$task" "$seed" "$out" "$sha" >> "$DRIVERLOG" 2>&1
    local rc=$?
    local t1=$(date +%s)
    log "$sid: attempt $n launch rc=$rc wall_s=$((t1-t0)) t1=$t1"
    if check_complete "$out" "$budget"; then
      local ep_t1=$(date +%s)
      log "EPISODE $sid DONE attempts=$n wall_s=$((ep_t1-ep_t0))"
      build_bundle "$sid" "$out"
      return 0
    fi
    log "$sid: attempt $n incomplete; retry in 120s"
    sleep 120
  done
  local ep_t1=$(date +%s)
  log "EPISODE $sid FAILED_TO_RUN attempts=$n wall_s=$((ep_t1-ep_t0))"
  return 1
}
log "lane C_0 runner started ckpt=CKPT-C episodes=50"
while IFS='|' read -r sid scene fam budget glo ghi task seed sha; do
  [ -z "$sid" ] && continue
  run_episode "$sid" "$scene" "$fam" "$budget" "$glo" "$ghi" "$task" "$seed" "$sha"
done << 'EPISODES'
block.twin.ep411|<run-home>/scenes-20261201/block_stack__ep411_v4__v4cam.xml|block|1200|1.0872430801391602|38.45627098083484|Stack the colouful blocks on top of each other|411|4d4c00bbb92364bdb3e3027549b4dc279fe9304d3d82da9f33c7abef97a8727e
block.twin.ep489|<run-home>/scenes-20261201/block_stack__ep489_v1__v4cam.xml|block|1200|1.0872430801391602|38.45627098083484|Stack the colouful blocks on top of each other|489|821276ef5edfd3985abf996ec83c3d48cd4f37657ed1c3d4e5c226d066c8f3e5
block.spec.spec01|<run-home>/scenes-20261201/block_stack__spec01_v2__v4cam.xml|block|1200|1.0872430801391602|38.45627098083484|Stack the colouful blocks on top of each other|1|8d0f49d15f28c0c09973908a9d92295ec8ae0173d6d363d95f49b49d389ed184
block.spec.spec03|<run-home>/scenes-20261201/block_stack__spec03_v2__v4cam.xml|block|1200|1.0872430801391602|38.45627098083484|Stack the colouful blocks on top of each other|3|e437e258c1acbed9daf59d0bdc37b9b2573e7962cf8b1c6f7b830bbe466e1a29
block.spec.spec08|<run-home>/scenes-20261201/block_stack__spec08_v2__v4cam.xml|block|1200|1.0872430801391602|38.45627098083484|Stack the colouful blocks on top of each other|8|7574ddb6763b96694ec9c37068bf1fc84f1db0f3e050be95c2262de5ac56a053
block.twin.ep411.texvar2|<run-home>/scenes-20261201/block.twin.ep411.texvar2/scenes/block_stack__ep411_v4__texvar2__v4cam.xml|block|1200|1.0872430801391602|38.45627098083484|Stack the colouful blocks on top of each other|411|693d5eae4f26b1fa6fe34e553a608f18ce6860499fbca353320e4ce31512d0b0
block.twin.ep527.texvar1|<run-home>/scenes-20261201/block.twin.ep527.texvar1/scene/block_stack__ep527_v2__texvar1__v4cam.xml|block|1200|1.0872430801391602|38.45627098083484|Stack the colouful blocks on top of each other|527|8e3fee6ac25b148a2a47e9d82b4feead8f3f53f79ab40dadc57d1a3355e13915
block.twin.ep453.texvar1|<run-home>/scenes-20261201/block.twin.ep453.texvar1/scene/block_stack__ep453_v2__texvar1__v4cam.xml|block|1200|1.0872430801391602|38.45627098083484|Stack the colouful blocks on top of each other|453|d0a261fbd0b88947d1ff1c1aa2b05e98ad7b5abca9b0f74b662153d2966daeeb
block.spec.spec04.texvar1-camfix1|<run-home>/scenes-20261201/block.spec.spec04.texvar1-camfix1/scenes/block_stack__spec04_v1__texvar1__blind20261129.xml|block|1200|1.0872430801391602|38.45627098083484|Stack the colouful blocks on top of each other|4|1bb1df51fef422e606b0739e92dbb7844c6a236845d1a1e7aa12dc18925913da
block.spec.spec02.texvar1|<run-home>/scenes-20261201/block.spec.spec02.texvar1/scene/block_stack__spec02_v2__texvar1__v4cam.xml|block|1200|1.0872430801391602|38.45627098083484|Stack the colouful blocks on top of each other|2|699f743b25984444cd2b22fa0dcadc6811e3093d9df9657569254351f1064234
eye.twin.ep1609|<seat-home>/validator-sets-20261123/coverage-topup-work/vmstack/enforced/scenes-v4/eye_drops_to_basket__ep1609_v1__v4.xml|eye|1200|0.5575942993164062|41.89547119140625|Put the eye drops into the basket|1609|c85da16c18aa0e36c34c0e7295f832babdf3b4a9500c4d76c0c0aa833f6b2b12
eye.twin.ep1643|<run-home>/scenes-20261201/eye_drops_to_basket__ep1643__nominal.xml|eye|1200|0.5575942993164062|41.89547119140625|Put the eye drops into the basket|1643|a93e9e23addbb3a4c4440d9779966b7bfc6f2a8942eeecb42bcd883babeeed24
eye.spec.spec00|<run-home>/scenes-20261201/eye_drops_to_basket__spec00_v1__v4.xml|eye|1200|0.5575942993164062|41.89547119140625|Put the eye drops into the basket|0|97d1c19b97f69eafe74b6886ab34048209dd6de4f4207a8280966846f93c0636
eye.spec.spec02|<run-home>/scenes-20261201/eye_drops_to_basket__spec02_v1__v4.xml|eye|1200|0.5575942993164062|41.89547119140625|Put the eye drops into the basket|2|9495c23eea7b4124fed52f92e8606d06f2daa5a2cf12a4530f7a1ed4f863ac64
eye.spec.spec06|<run-home>/scenes-20261201/eye_drops_to_basket__spec06_v1__v4.xml|eye|1200|0.5575942993164062|41.89547119140625|Put the eye drops into the basket|6|335d85a47cd8381bb6ae51aaba18836068dc8fc2fb7218bd1433ef5061dab3b1
eye.twin.ep1643.texvar1b|<run-home>/scenes-20261201/eye.twin.ep1643.texvar1b/scenes/eye_drops_to_basket__ep1643__texvar1b.xml|eye|1200|0.5575942993164062|41.89547119140625|Put the eye drops into the basket|1643|6f93cea50feddab35f34bb18aa41cb731654e72aaf361901f6d5537a810bbf9a
eye.twin.ep1798.texvar1|<run-home>/scenes-20261201/eye.twin.ep1798.texvar1/scene/eye_drops_to_basket__ep1798__texvar1.xml|eye|1200|0.5575942993164062|41.89547119140625|Put the eye drops into the basket|1798|cad81cb4d8c0a429e4a71cf3f2ebc361361c5aa8cf40eabe850e5fbb48d9390c
eye.spec.spec01.texvar1|<run-home>/scenes-20261201/eye.spec.spec01.texvar1/scene/eye_drops_to_basket__spec01__texvar1.xml|eye|1200|0.5575942993164062|41.89547119140625|Put the eye drops into the basket|1|e4bd7af21d8732933c29bfa5a70e4d1154b8942c323c45e0984343e5cd215b3e
eye.spec.spec03.texvar1|<run-home>/scenes-20261201/eye.spec.spec03.texvar1/scene/eye_drops_to_basket__spec03__texvar1.xml|eye|1200|0.5575942993164062|41.89547119140625|Put the eye drops into the basket|3|9c909c51c8db17d52cdb2f9b47ef70cea8a4ccad1e9ca32f4abd25d95115d604
tool.twin.ep622|<run-home>/scenes-20261201/tool_insert__ep622_v1__v4.arena.xml|tool|1200|0.7146449089050293|20.862216186523444|Insert the missing tool into the empty slot on the toolbox|622|3d6c7066566d8bfd50a8a3e30be25042660e1d5365154677f8a472d559c48456
tool.twin.ep885|<run-home>/scenes-20261201/tool_insert__ep885_v1__v4.arena.xml|tool|1200|0.7146449089050293|20.862216186523444|Insert the missing tool into the empty slot on the toolbox|885|5777fad7b1c68998c6eb9c3a5d81192f0c7c3843f7aebc85c140bc6c904d9628
tool.twin.ep697.placevar1|<run-home>/scenes-20261201/tool_insert__ep697_v4__placevar1.xml|tool|1200|0.7146449089050293|20.862216186523444|Insert the missing tool into the empty slot on the toolbox|697|524f356fcf9f032fa43f8b9d02d67c66aaa2fdc37a90c1d7ebd94d8eb1a06543
tool.spec.spec06|<run-home>/scenes-20261201/tool_insert__spec06_v1__v4.xml|tool|1200|0.7146449089050293|20.862216186523444|Insert the missing tool into the empty slot on the toolbox|6|2b39209f7cc413484ef613b6d1025217e34f5e3feb0cc5a3122c2146bd9d0a71
tool.spec.spec12.placevar1|<run-home>/scenes-20261201/tool_insert__spec12_v2__placevar1.xml|tool|1200|0.7146449089050293|20.862216186523444|Insert the missing tool into the empty slot on the toolbox|12|90d1d144136d202497fd188f519c21319aa0915f6109f6586e27f6773e0ef62f
tool.twin.ep622.texvar1|<run-home>/scenes-20261201/tool.twin.ep622.texvar1/tool_insert__ep622_v3__texvar1__v4.xml|tool|1200|0.7146449089050293|20.862216186523444|Insert the missing tool into the empty slot on the toolbox|622|c940ae53d02e25140850d48d9d1382729120c61b801923909c4e60640d1dc63e
ring.spec.s1_spec01|<run-home>/scenes-20261201/ring_insert__s1_spec01_v1__v4.xml|ring|1200|0.7630060195922852|19.261798858642578|Insert the colourful ring into the central wooden peg|1|e96f0d79059a1b9e4146bcf6ab3ae39137631020f4f97abfcaea6328858355a4
cable.spec.spec01|<run-home>/scenes-20261201/parent_cable_clip__spec01_v1__v4cam.xml|cable|1400|0.43859200477600097|33.7320556640625|Push the Displayport cable into the cable holder on the white block|1|319f6fea4e97da85fa7ea14a723ec12e94a4d383895d10c63d8d5367043298e5
cable.spec.spec03|<run-home>/scenes-20261201/cable_raised_clip__spec03_v1__v4cam.xml|cable|1400|0.43859200477600097|33.7320556640625|Push the Displayport cable into the cable holder on the white block|3|380669b2049177efb0ab804e959edbf3b0b1d97badca59d28493852eff63ef22
cable.spec.spec05|<run-home>/scenes-20261201/cable_raised_clip__spec05_v1__v4cam.xml|cable|1400|0.43859200477600097|33.7320556640625|Push the Displayport cable into the cable holder on the white block|5|44d41c78c4794b16a54363f5a33c0811f3a1d86640963e5586ab8e2cccafce17
cable.spec.spec07|<run-home>/scenes-20261201/cable_raised_clip__spec07_v1__v4cam.xml|cable|1400|0.43859200477600097|33.7320556640625|Push the Displayport cable into the cable holder on the white block|7|a48ceb5154644ef020dad825fd1f02fa5bc300691c416ed89f6c569d31f13176
cable.spec.spec09|<run-home>/scenes-20261201/cable_raised_clip__spec09_v1__v4cam.xml|cable|1400|0.43859200477600097|33.7320556640625|Push the Displayport cable into the cable holder on the white block|9|685a611bc14e83e03773276426ad221b138ef1a787ffed3f117be31ac3ebc6ac
cable.spec.spec11|<run-home>/scenes-20261201/cable_raised_clip__spec11_v1__v4cam.xml|cable|1400|0.43859200477600097|33.7320556640625|Push the Displayport cable into the cable holder on the white block|11|571e391dc49f4a4591201a5c3fd8c7f0645228070847c6dd47ea3cbf536b114a
cable.spec.spec17|<run-home>/scenes-20261201/base_cable_raised_clip__spec12_v1__v4cam.xml|cable|1400|0.43859200477600097|33.7320556640625|Push the Displayport cable into the cable holder on the white block|17|8943c1e53f652e5d60f8820dc4757bf88e1a4bf6f06162727632c8fb4051d698
cable.spec.spec20|<run-home>/scenes-20261201/cable_raised_clip__spec20_v3__v4cam.xml|cable|1400|0.43859200477600097|33.7320556640625|Push the Displayport cable into the cable holder on the white block|20|bda0d1d14c9f3db00915387a532ff4e02f06761e6dff19924ceb8876af9be016
tool.spec.spec00.brave3|<run-home>/scenes-20261201/tool.spec.spec00.brave3/tool_insert__spec00_v1__brave3__v4.xml|tool|1200|0.7146449089050293|20.862216186523444|Insert the missing tool into the empty slot on the toolbox|0|f7dab6ebde7516d932914e59104821e9e603ed79fff1b7bf1d0488cdcf661b2e
cable.spec.spec17.brave3|<run-home>/scenes-20261201/cable.spec.spec17.brave3/cable_raised_clip__spec17_v3__brave3__v4cam.xml|cable|1400|0.43859200477600097|33.7320556640625|Push the Displayport cable into the cable holder on the white block|17|cb516ff77b9da616e00c44a898fc05809562f47b7461b0130c7e98206fe876bb
tool.spec.spec09.brave3|<run-home>/scenes-20261201/tool.spec.spec09.brave3/tool_insert__spec09_v2__brave3__v4.xml|tool|1200|0.7146449089050293|20.862216186523444|Insert the missing tool into the empty slot on the toolbox|9|0dc9ff660668d6f679181fe64a89f1aac4433992e2a8068cd994efbdb717d2ed
tool.spec.spec08.brave3|<run-home>/scenes-20261201/tool.spec.spec08.brave3/tool_insert__spec08_v2__brave3__placevar1.xml|tool|1200|0.7146449089050293|20.862216186523444|Insert the missing tool into the empty slot on the toolbox|8|ea2216505caeac4812963b27543aac1eb232d3317add2d2c9efbf9b393b4db77
tool.twin.ep683.brave3|<run-home>/scenes-20261201/tool.twin.ep683.brave3/tool_insert__ep683_v2__brave3__v4.xml|tool|1200|0.7146449089050293|20.862216186523444|Insert the missing tool into the empty slot on the toolbox|683|db7cd993df927431f94f11f83f59a3dbeae2c80b3227200fe5ea33ecd5705358
cable.spec.spec20.brave3|<run-home>/scenes-20261201/cable.spec.spec20.brave3/cable_raised_clip__spec20_v3__brave3__v4cam.xml|cable|1400|0.43859200477600097|33.7320556640625|Push the Displayport cable into the cable holder on the white block|20|a05aa188ef5c4edf018292030f8a4921ceb1692e9e9376a4832465ba3816fe12
eye.twin.ep1639.alpine|<run-home>/scenes-20261201/eye.twin.ep1639.alpine/eye_drops_to_basket__ep1639__brave3.xml|eye|1200|0.5575942993164062|41.89547119140625|Put the eye drops into the basket|1639|3f10a753c4c6d716a0dc814f05c8795bf4b3ac56e659685299928b909bb25a95
ring.spec.rd_spec12|<run-home>/scenes-20261201/rd_spec12.xml|ring|1200|0.7630060195922852|19.261798858642578|Insert the colourful ring into the central wooden peg|12|bb1d76328e29d0e6d1b1055fb483d6fce218eebb52f91c075f8ff58b43c5f040
ring.twin.ep31|<run-home>/scenes-20261201/ring_insert__ep31_v2__v4cam.xml|ring|1200|0.7630060195922852|19.261798858642578|Insert the colourful ring into the central wooden peg|31|2ac1d0380fead3d7cc306020b8cca793a3c40ebbdd2f31c2bb6a4c4227e704d9
ring.twin.rv06|<run-home>/scenes-20261201/ring.twin.rv06/rv06.xml|ring|1200|0.7630060195922852|19.261798858642578|Insert the colourful ring into the central wooden peg|6|98db9fb030acdc587757372a19cf711be9d43e3035ad910c20bc4209e0c624ec
ring.twin.ep31.v3|<run-home>/scenes-20261201/ring.twin.ep31.v3/ring_insert__ep31_v2__wave3__v4cam.xml|ring|1200|0.7630060195922852|19.261798858642578|Insert the colourful ring into the central wooden peg|31|27793edb631524dd4e5c08aabcec476a9ac2afc22cb755c8bee762be25ca840e
ring.twin.ep31.v5|<run-home>/scenes-20261201/ring.twin.ep31.v5/ring_insert__ep31_v2__wave5__v4cam.xml|ring|1200|0.7630060195922852|19.261798858642578|Insert the colourful ring into the central wooden peg|31|93df2a7256d35b4706482b98bd89efc8d5c2b4cfe904817c4220ed3620b35419
ring.twin.ep31.v7|<run-home>/scenes-20261201/ring.twin.ep31.v7/ring_insert__ep31_v2__wave7__v4cam.xml|ring|1200|0.7630060195922852|19.261798858642578|Insert the colourful ring into the central wooden peg|31|65f16c3c42903476cc9fbf88207f6688533ce5017725dde1498a0ae2026d2df7
ring.spec.s1_spec01.v2|<run-home>/scenes-20261201/ring.spec.s1_spec01.v2/ring_insert__s1_spec01_v1__wave2__v4cam.xml|ring|1200|0.7630060195922852|19.261798858642578|Insert the colourful ring into the central wooden peg|1|2baaf40d51cb2ffad07387ed81b185f44446a77ce7022d7552335b31a0d087db
ring.spec.s1_spec01.v4|<run-home>/scenes-20261201/ring.spec.s1_spec01.v4/ring_insert__s1_spec01_v1__wave4__v4cam.xml|ring|1200|0.7630060195922852|19.261798858642578|Insert the colourful ring into the central wooden peg|1|805f1a57625fac4480abd33c126a9d27cd4e53a610a48263406c86e316891c4f
ring.spec.rd_spec12.v3|<run-home>/scenes-20261201/ring.spec.rd_spec12.v3/ring_place__rd_spec12__wave3__v4cam.xml|ring|1200|0.7630060195922852|19.261798858642578|Insert the colourful ring into the central wooden peg|12|77533cff87e189ccfb35378f7a7e3863e236f8769789d9fc727b114df2f7b875
EPISODES
log "lane C_0 runner finished"
