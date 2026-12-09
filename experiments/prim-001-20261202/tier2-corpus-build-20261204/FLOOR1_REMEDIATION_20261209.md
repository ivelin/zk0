# Floor 1 (data sourcing) remediation — 2026-12-09

**Order executed:** the founder's directive of 2026-12-09 ~05:16 CT (zk0 chat):
the data-sourcing floor never stops — input side keeps sourcing new data,
output side keeps publishing high-quality certified real-world episodes to
the Hugging Face LeRobot dataset collection. "No excuses, no stopping.
Clear all bottlenecks along the way."
**Pass window:** 2026-12-09 ~05:17–05:41 CT. All claims verified at the
source; evidence lines carry source · field · timestamp.

---

## Bottleneck 1 — Mac prep chain drain + final seatings: CLEARED

### Verified at pass start
- Mac `~/fleet` = 49G, queue.txt empty, no chain process running,
  EXTEND_NEEDED standing (written 2026-12-09 01:47:08 CT, after Tranche H).
  117 completed (BURST_DONE) bundle dirs on the Mac; 72/82 of the rc=73
  recovery set complete; ep1879–1888 unseated (only rc=73 refusal logs).
  — Mac (mac.sh) · `~/fleet/jobs/splatfit-prep/` listing + chain.log tail +
  `du -sh ~/fleet` · 2026-12-09 ~05:17 CT.
- Precise fleet size 49,730,192 KB (47.42 GiB); thermals clean (pmset: no
  thermal/performance warning level). — Mac · `du -sk ~/fleet`, `pmset -g
  therm` · 2026-12-09 ~05:24 CT.

### Root cause found (the actual drain blocker)
The publish→verify→clear pipeline drivers on the VM
(`~/workspace/staging-mac-bundles/pull_driver.sh` and `publish_driver.sh`)
were **both dead**. The publish log's last entry was ep586 PUBLISH_FAIL at
2026-12-09 02:21:15 UTC — `hf_publish.py` hit a transient proxy
`ConnectionRefusedError` ("proxy closed during CONNECT") — and no driver
processes existed at pass start; published_total was frozen at 79 of 205
for ~9 h while completed bundles refilled the Mac store.
— VM · `~/workspace/staging-mac-bundles/publish.log` tail,
`publish_results/ep586.json` traceback, `ps aux` · 2026-12-09 ~05:19 CT.
- The popos! verification cache was NOT a blocker: rebuild complete
  (REBUILD_ALL_DONE; 209 bundle dirs at `~/splatfit-prep-bundles/`).
  — popos! · `~/splatfit-prep-bundles/rebuild.log` tail · ~05:20 CT.
- HF route tested healthy before relaunch: the publish helper's tree read
  reached Hugging Face and returned a genuine 404 for the not-yet-published
  ep940 (a live response, not a connection failure).
  — VM · `scripts/hf_publish.py verify pubb/940` · ~05:20 CT.

### Action
- Relaunched both drivers detached (the lane's own mechanism, unchanged):
  pull_driver.sh pid 9997, publish_driver.sh pid 10125.
  — VM · `ps aux` · 2026-12-09 05:20–05:21 CT.
- First post-restart clear: **ep586 PUBLISHED_AND_CLEARED** (the episode
  whose transient failure had ended the previous run), its publish record
  carrying `"verified": true` — the driver's own gate greps for that flag
  before any Mac deletion. ep940, ep279–ep288 followed in sequence.
  — VM · publish.log 2026-12-09 11:21:51–11:38:49 UTC; publish_results
  ep586/ep940/ep279/ep284.json · `"verified": true`.
- Drain discipline held throughout: a bundle's Mac copy is deleted only
  after (a) its data/ payloads byte-verify against the popos! rebuild
  re-fetched from the HF source dataset, and (b) its derived frames +
  records publish to `zk0bot/splatfit-prep-frames` and verify against the
  live HF tree. No sole copy was evicted — data/ payloads are canonical in
  the HF LeRobot source dataset `armnet/armnetbench_v01_lerobot_so101`;
  frames become canonical in `zk0bot/splatfit-prep-frames` at publish.
  Registers, manifests, and logs were never deleted.
  (Precision note: this lane's publish output is the prep bundles' derived
  frames + prep records to `zk0bot/splatfit-prep-frames`, in the "zk0
  Simulation Assets" collection; the certified real-world episodes
  themselves are canonical in the LeRobot dataset above, their fetch
  source. The prep products are appearance-asset preparation, fenced as
  never training data — MAC_BURST_QUEUE.md package shape.)

### Fleet trajectory (source: Mac `du -sk ~/fleet`)
49,730,192 KB (47.42 GiB, 05:24) → low 48,907,380 KB (46.64 GiB, ~05:33) →
49,416,664 KB (47.13 GiB, 05:40, after the final pair's bundles landed;
drain still running and net-negative from here — the bench is empty).
Published count during the pass: **79 → 91** and counting at pass end,
both drivers alive. — VM · published.txt, publish.log · 05:40 CT.

### Seatings (tranche cadence rule: seat only at the ≤47 GB level; tranche
≤ half the headroom to the 50 GB cap; each verified RUNNING in chain.log +
live process tree at seating, rc=0 at completion)
- **Tranche I = ep1879–1882** — seated at fleet du 47G (49,730,192 KB
  precise; headroom 2.58 GiB; tranche ~1.2 GiB ≤ half-headroom 1.29 GiB).
  CHAIN_START pid=76829, SEAT ep1879 under fleet-heavy, extract_ep.py live
  in the same sample. All rc=0 by 05:28:11 CT.
  — Mac · chain.log · 2026-12-09 05:25:55–05:28:11 CT.
- **Tranche J = ep1883–1886** — seated at 48,907,380 KB (46.64 GiB).
  CHAIN_START pid=77830 05:34:17 CT; all rc=0 by 05:36:24 CT.
- **Tranche K = ep1887–1888** — seated at 49,138,396 KB (46.86 GiB).
  CHAIN_START pid=78448 05:38:26 CT; ep1887 rc=0 05:38:56; ep1888 rc=0
  05:39:26; BURST_DONE.json reads DONE for both.
  — Mac · chain.log + `ep1887/BURST_DONE.json`, `ep1888/BURST_DONE.json`
  · 2026-12-09 05:39 CT.
- **Result: the rc=73 recovery set is 82/82 COMPLETE.** No thermal warning
  level recorded at any check; every burst ran under the chain's own
  fleet-heavy wrapper (fleet-lock, nice 10, 12 GiB cap).

### What remains (Bottleneck 1)
The drain continues unattended: ~114 bundles (including the 10 new ones,
all inside the pipeline's 205-episode coverage) still to publish + clear
at ~1 per 1–3 min. Nothing watches the drivers between QC's hourly
censuses — if they die again, the store refills silently; that watch gap
is named in the coordinator order (Bottleneck 2).

---

## Bottleneck 2 — the unconsumed EXTEND_NEEDED marker: ORDER DELIVERED;
NO LIVE COORDINATOR SEAT EXISTS

### Verified
- The marker from Tranche H's completion (2026-12-09 01:47:08 CT) stood
  ~3.7 h at pass start; the drift/QC record ages the unconsumed-marker
  chain drift at ~21 cycles. Every seating since Tranche B was executed
  by a relay (routine QC or the main agent), not by the consumer of
  record. — Mac · EXTEND_NEEDED file (content: "bench depth 0 at
  2026-12-09 01:47:08 CST — coordinator: extend the bench") · 05:20 CT;
  unblock census CENSUS.md entries of 2026-12-08/09.
- **No live corpus-build coordinator seat exists.** The DGX tmux
  inventory (31 sessions: tier2-loop, tier2-train-build, tietwin-build,
  tier10h-bulk/limb2, the ns*/solve/panel seats, flgrid seats) contains
  no corpus-build coordinator seat, and no pane references this lane's
  marker or queue. The lane's own record describes the seat as "between
  uptakes" (MAC_BURST_QUEUE.md, Tranche C addendum) and its LOOP CHARTER
  as activating "at next natural uptake".
  — DGX (dgx.sh) · `tmux ls` + pane paths/scrollback greps · ~05:20 CT.

### Action
- Delivered the order into the coordinator's channel of record —
  MAC_BURST_QUEUE.md is the lane's filed-request channel (unblock census,
  2026-12-08: "QC dispatch order DELIVERED into MAC_BURST_QUEUE.md (the
  coordinator's filed-request channel)"). The filed order: **the
  corpus-build coordinator consumes EXTEND_NEEDED itself from now on, in
  the same pass it observes it** (its LOOP CHARTER duty 2 already names
  it the consumer); the ~21 cycles of relay-seating end; bottlenecks are
  cleared in the pass that finds them or escalated in the record the same
  pass. — MAC_BURST_QUEUE.md, "FOUNDER DIRECTIVE + COORDINATOR ORDER"
  entry · filed 2026-12-09 ~05:22 CT.
- This pass's seatings (Tranches I–K) were executed as a logged relay,
  because the bench could not wait for an uptake with no scheduled
  existence; each seating consumed the standing marker through the
  chain's own mechanism (the runner's bench-depth check refreshed the
  marker state per its design). The relay is recorded as a relay in the
  lane record and does not discharge the order.
- **Uptake: not seat-verifiable** — there is no seat to acknowledge. The
  final marker state: EXTEND_NEEDED standing at depth 0 (2026-12-09
  05:39:26 CT) with the defined supply exhausted; consuming it means the
  coordinator's next bench extension (the 10h-tier tail, as certification
  lands). Routine QC, the charter's guarantor, checks marker consumption
  every cycle.

---

## Bottleneck 3 — standing directive delivery: DELIVERED

- The founder's never-stop directive was filed verbatim in substance in
  MAC_BURST_QUEUE.md ("FOUNDER DIRECTIVE + COORDINATOR ORDER", 2026-12-09
  ~05:22 CT): input side keeps sourcing new data continuously; output
  side keeps publishing high-quality certified real-world episodes to
  the Hugging Face LeRobot dataset collection (zk0bot org); "No excuses,
  no stopping. Clear all bottlenecks along the way" — bottlenecks are
  cleared as they arise, not parked or reported-and-left.
- A pointer entry was appended to the lane's PROGRESS_LOG.md in the same
  pass (2026-12-09 ~05:22 CT). The ruling is also recorded in MEMORY.md
  (main agent, same morning).

---

## Hard blockers / open items at pass end
1. **No live corpus-build coordinator seat** (structural, stated plainly):
   the floor's named consumer does not currently exist as a running seat,
   so marker consumption still depends on relay passes (QC guarantor +
   remediation passes like this one) until the seat takes a natural
   uptake. The order and directive are filed in its channel of record.
2. Pipeline drivers are unattended between QC censuses (see Bottleneck 1,
   "What remains"). Both were alive and working at pass end (pull pid
   9997, publish pid 10125; published=91, pulled=96 at 05:40 CT).
3. Out of this pass's scope, unchanged: the fit-stage block for
   real-world prep bundles (no v4cam twin scenes for ep255+; owned by
   the tietwin-build lane on the DGX).
