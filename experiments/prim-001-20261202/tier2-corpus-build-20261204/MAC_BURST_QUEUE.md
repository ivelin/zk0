# Mac burst queue — standing (round-up Step 3, 2026-12-07)

**Origin:** factory floor managers round-up, 2026-12-07 ~21:43 CT (report:
`~/workspace/research_notes/factory-roundup-20261207/ROUNDUP.md` §3 Step 3).
Owner: the Tier-2 corpus build coordinator (this lane). Purpose: the MacBook
Air M5 never sits empty-idle for want of a packaged queue — it holds a
standing queue of short, guarded, CPU-shaped bursts drawn from the standing
compute backlog (BACKLOG.md items P4 + P1 packaging support).

## Mac discipline (binding, founder 2026-12-04)

Fanless box: bursty/short jobs only, never unattended sustained full load.
Every burst runs wrapped in `~/fleet/fleet-heavy` (one heavy job at a time,
nice 10, utility QoS, 12 GiB cap, 120-min duty limit) under the thermal
guard (Moderate blocks new jobs, Heavy pauses, sustained Heavy kills).
Thermals + load are checked before every launch; headroom is left.

## Package shape — SPLATFIT-PREP (backlog item P4, preparation stage)

Per-episode Gaussian splat-fit PREPARATION, following the ep411 probe
pipeline of record (`~/workspace/gsplat-probe-ep411-20261207/work/scripts/`)
with the episode number parameterized; the probe's sampling and split logic
is unchanged:

1. **Fetch** — download ONLY that episode's files from
   `armnet/armnetbench_v01_lerobot_so101` (meta, the data parquet, the three
   camera videos), with a DOWNLOAD_RECORD (file, bytes) written beside them.
2. **Extract** — decode the three camera videos, sample every 5th frame,
   write PNG frames + `states.npy` + `frames.json` carrying the
   deterministic split (every 5th sampled frame held out as test, rest
   train — the probe's split, unchanged).

Deliverable per episode: a fit-ready prep bundle on the Mac at
`~/fleet/jobs/splatfit-prep/ep<NNN>/` (`data/` + `work/frames/` +
`BURST_DONE.json` manifest). The pose/build stage (MuJoCo FK from the twin's
v4cam scene) and the GPU fit itself stay with the GPU boxes (popos!/DGX,
job guard) — they are dispatched as the follow-on step when a fit is
scheduled; the bundle stages back at that point.

**Per-object note (the reshuffle probe's correction, binding on the fit
stage):** where an episode's segmentation/masks exist, fits are per-object
MASKED fits from the start — never a decomposition of a static whole-scene
fit after the fact. Prep records, per episode, whether masks exist so the
fit stage is briefed correctly.

**Fences (BACKLOG P4, unchanged):** fits derive only from the episode's own
frames; the train/held-out split is respected (held-out frames are never
fit); splat assets are APPEARANCE assets only — never training data, and
nothing enters a training corpus from this queue without the certified-data
gate in full.

## Queue order (BACKLOG P4 order: certified sim episodes with full camera records first)

| Burst | Episode | Basis | State |
|---|---|---|---|
| 1 | block ep453 | certified twin `block_stack__ep453_v0__v4cam.xml` on the DGX (pose source for the fit stage); sibling of the ep411 worked example | defined 2026-12-07 ~23:47 CT; launched + verified — see this lane's PROGRESS_LOG entry of the same date |
| 2 | block ep489 | certified twin `block_stack__ep489_v0__v4cam.xml` on the DGX; same lineage | COMPLETE 2026-12-07 ~23:55 CT (BURST_DONE.json DONE: 6 files / 571,754,373 bytes; 451 frames; 91 sampled per cam; 273 PNGs; split 219 train / 54 held-out test views) |
| 3 | block ep498 | certified twin `block_stack__ep498_v2__v4cam.xml` on the DGX (`solution-block-ep498-20261128/scene/scenes/`); same block lineage, next in ascending episode order after 489; recorded_success=1 (twin-suite scene inventory ground truth: all 20 block_stack episodes); absent from both holdout draws (verified 2026-12-08) | COMPLETE 2026-12-08 01:50 CT (BURST_DONE.json DONE: 6 files / 200,553,114 bytes; 250 frames; 50 sampled per cam; 150 PNGs; split 120 train / 30 held-out test views; thermals nominal throughout) |
| 4 | block ep527 | certified twin `block_stack__ep527_v3__v4cam.xml` on the DGX (`build-block-ep527-v3-20261128/`); same block lineage, next after 498; recorded_success=1 (same ground truth); absent from both holdout draws (verified 2026-12-08) | COMPLETE 2026-12-08 (BURST_DONE.json DONE: 6 files / 379,468,056 bytes; 230 frames; 46 sampled per cam; 138 PNGs; split 111 train / 27 held-out test views) |
| 5 | ring_insert ep7 | certified twin `ring_insert__ep7_v2__v4cam.xml` on the DGX (`scene-fidelity-ring_insert__ep7-legB-v2r/`); ring_insert lineage, first of the re-projected tail in ascending order; recorded_success=1 (twin-suite scene inventory ground truth: all 20 ring_insert episodes recorded_success=1); absent from both holdout draws (verified 2026-12-08) | COMPLETE 2026-12-08 (BURST_DONE.json DONE: 6 files / 301,307,799 bytes; 272 frames; 55 sampled per cam; 165 PNGs; split 132 train / 33 held-out test views; thermals nominal throughout) |
| 6 | ring_insert ep11 | certified twin `ring_insert__ep11_v3__v4cam.xml` on the DGX (`legBp-ring-ep11-v3/scene/`); same ring lineage, next after ep7; recorded_success=1 (same ground truth); absent from both holdout draws (verified 2026-12-08) | defined 2026-12-08 ~02:50 CT; NEVER SEATED (no mechanism executed the standing rule — see mechanism note below); re-sequenced as burst 10 on 2026-12-08 |
| 7 | ring_insert ep48 | certified twin `ring_insert__ep48_v3__v4cam.xml` on the DGX (`legBp-ring-ep48-v3/scene/`); same ring lineage, next after ep11; recorded_success=1 (same ground truth); absent from both holdout draws (verified 2026-12-08) | defined 2026-12-08 ~02:50 CT; NEVER SEATED (same gap); re-sequenced as burst 11 on 2026-12-08 |
| 8 | ring_insert ep160 | certified twin `ring_insert__ep160_v0__v4cam.xml` on the DGX (`scene-fidelity-ring_insert__ep160-legB/`); same ring lineage, next after ep48; recorded_success=1 (same ground truth); absent from both holdout draws (verified 2026-12-08) | defined 2026-12-08 ~02:50 CT; NEVER SEATED (same gap); re-sequenced as burst 12 on 2026-12-08 |
| 9 | ring_insert ep165 | certified twin `ring_insert__ep165_v3__v4cam.xml` on the DGX (`legBp-ring-ep165-v3/scene/`, verified on the DGX 2026-12-08); same ring lineage, last category-(1) ring item; recorded_success=1 (same ground truth); absent from both holdout draws (draws carry ring groups ep31 + s1_spec01 only — verified 2026-12-08) | RUNNING 2026-12-08 03:47 CT — seated by the chain runner (see mechanism note); extract live + thermals nominal in the verification sample |
| 10 | ring_insert ep11 | re-sequenced burst 6 (basis unchanged, above) | defined in `queue.txt` 2026-12-08; seats on burst 9's completion via the chain |
| 11 | ring_insert ep48 | re-sequenced burst 7 (basis unchanged, above) | defined in `queue.txt` 2026-12-08; seats on burst 10's completion via the chain |
| 12 | ring_insert ep160 | re-sequenced burst 8 (basis unchanged, above) | defined in `queue.txt` 2026-12-08; seats on burst 11's completion via the chain |
| 13 | ring_insert ep255 — REAL-WORLD, category (2) | first certified real-world episode of the 1h tier in ascending episode-index order: register.csv (tier10h-certification-20261123) — primary PASS, cleanliness CLEAN, subset "imitation core" (train pool; tier-1h-manifest.yaml role: train), human_status CERTIFIED by unanimous Muse + Gemini agreement (founder rule 2026-11-23); full three-camera record in `armnet/armnetbench_v01_lerobot_so101` (same fetch source). Exclusions checked: not ep604 (the tier's one certified FAIL), not among the 10 cable episodes re-split into the eval companion set, not an eval-reserved held-out task | COMPLETE 2026-12-08 03:49 CT via the chain (seated second, ahead of bursts 10–12, when the bench-order correction to `queue.txt` landed mid-flight during burst 9 — outcome unaffected: every defined burst runs exactly once, and the chain's skip-if-DONE check prevents any re-run of ep255 when its line surfaces again) |
| 14 | ring_insert ep256 — REAL-WORLD, category (2) | same register basis as burst 13 (primary PASS, CLEAN, imitation core, CERTIFIED unanimous); next ascending index in the 1h tier's ring_insert range (255–304) | COMPLETE 2026-12-08 03:52 CT via the chain (BURST_DONE.json DONE: 6 files / 251,918,335 bytes; 216 frames; 44 sampled per cam; 132 PNGs; split 108 train / 24 held-out test views) |
| 15 | ring_insert ep257 — REAL-WORLD, category (2) | register.csv (tier10h-certification-20261123), verified at the source 2026-12-08: primary PASS + Gemini PASS, cleanliness CLEAN, subset "imitation core" (train pool), contested empty, provenance CONFIRMED, human_status CERTIFIED — unanimous Muse + Gemini agreement (founder rule 2026-11-23); source `armnet/armnetbench_v01_lerobot_so101` (the standing fetch source). Exclusions checked 2026-12-08: not in `armnetbench-heldout_episodes.csv` (150 held-out indices); ring_insert is not an eval-reserved task (`arm_heldout_taskmap.json`: eye_drops_to_shelf, tool_removal, cable_unclip); not a re-split eval cable episode; not a certified FAIL (primary PASS). Next ascending certified index after ep256 | defined in `queue.txt` 2026-12-08 ~04:47 CT (EXTEND_NEEDED extension); COMPLETE 2026-12-08 04:47 CT via the relaunched chain (BURST_DONE.json DONE: 6 files / 251,918,335 bytes; 190 frames; 38 sampled per cam; 114 PNGs; split 93 train / 21 held-out test views; masks_present null) |
| 16 | ring_insert ep258 — REAL-WORLD, category (2) | same register basis + exclusion checks as burst 15, verified per-row 2026-12-08 | defined in `queue.txt` 2026-12-08; RUNNING 2026-12-08 04:47 CT via the chain (extract live under fleet-heavy in the verification sample, thermals nominal) |
| 17 | ring_insert ep259 — REAL-WORLD, category (2) | same register basis + exclusion checks as burst 15, verified per-row 2026-12-08 | defined in `queue.txt` 2026-12-08; seats via the chain |
| 18 | ring_insert ep260 — REAL-WORLD, category (2) | same register basis + exclusion checks as burst 15, verified per-row 2026-12-08 | defined in `queue.txt` 2026-12-08; seats via the chain |
| 19 | ring_insert ep261 — REAL-WORLD, category (2) | same register basis + exclusion checks as burst 15, verified per-row 2026-12-08 | defined in `queue.txt` 2026-12-08; seats via the chain |
| 20 | ring_insert ep262 — REAL-WORLD, category (2) | same register basis + exclusion checks as burst 15, verified per-row 2026-12-08 | defined in `queue.txt` 2026-12-08; seats via the chain |
| 21 | ring_insert ep263 — REAL-WORLD, category (2) | same register basis + exclusion checks as burst 15, verified per-row 2026-12-08 | defined in `queue.txt` 2026-12-08; seats via the chain |
| 22 | ring_insert ep264 — REAL-WORLD, category (2) | same register basis + exclusion checks as burst 15, verified per-row 2026-12-08 | defined in `queue.txt` 2026-12-08; seats via the chain |
| 23–60 | ring_insert ep265–290 and ep293–304 — REAL-WORLD, category (2) (38 bursts) | FULL-DEPTH BENCH (2026-12-08 ~05:48 CT extension): register basis verified per-row at the source for every episode (register.csv, tier10h-certification-20261123): task ring_insert, source `armnet/armnetbench_v01_lerobot_so101`, primary PASS + Gemini PASS, cleanliness CLEAN, subset "imitation core" (train pool), contested empty, provenance CONFIRMED, human_status CERTIFIED (unanimous, founder rule 2026-11-23); none in `armnetbench-heldout_episodes.csv`; ring_insert not an eval-reserved task. **ep290 IS included**: the earlier prose tail ("265–289 and 293–304") skipped it, but the per-row register check governs and ep290 passes every criterion — prose corrected by the register. Excluded within the range: ep291/ep292 (cleanliness RECOVERED, subset "recovery-training" — no certified ring row) | defined in `queue.txt` 2026-12-08 ~05:48 CT; burst 23 (ep265) COMPLETE + burst 24 (ep266) RUNNING in the verification sample; the rest seat via the chain |
| 61–108 | block_stack ep560–569, ep571–603, ep605–609 — REAL-WORLD, category (2) (48 bursts) | same per-row register basis as bursts 23–60, task block_stack (tier-1h-manifest.yaml range 560–609, role: train), verified per-row 2026-12-08. Excluded within the range: ep570 (cleanliness RECOVERED, subset "recovery-training"); **ep604 — the tier's one certified FAIL** (primary FAIL + Gemini FAIL, cleanliness INCIDENT, subset empty) | defined in `queue.txt` 2026-12-08; seat via the chain |
| 109–158 | tool_insert ep910–959 — REAL-WORLD, category (2) (50 bursts) | same per-row register basis, task tool_insert (tier range 910–959, role: train), verified per-row 2026-12-08: all 50 rows eligible, no exclusions in range | defined in `queue.txt` 2026-12-08; seat via the chain |
| 159–208 | eye_drops_to_basket ep1839–1888 — REAL-WORLD, category (2) (50 bursts) | same per-row register basis, task eye_drops_to_basket (tier range 1839–1888, role: train), verified per-row 2026-12-08: all 50 rows eligible, no exclusions in range. NOT the eval-reserved eye_drops_to_shelf task (a different task; held out by design) | defined in `queue.txt` 2026-12-08; seat via the chain |
| 209 | push_green_button ep0 — REAL-WORLD, category (2), **source `armnet/busybox_push_green_button`** (BusyBox) | first burst under the source-parameterized chain (2026-12-09, see the SOURCE-PARAMETERIZED FETCH section at the end of this file): register.csv per-row basis (primary PASS + Gemini PASS, CLEAN, imitation core, uncontested, CERTIFIED); expected task string `push the green button` guarded against the fetched episode's own task metadata | COMPLETE 2026-12-09 08:52:19 CT — FULL-PATH SMOKE PASS (BURST_DONE.json DONE: 6 files / 358,012,982 bytes; 130 frames = register frame count; guard MATCH; 26 sampled per cam; 78 PNGs; split 63 train / 15 held-out test views; bundle `ep0--armnet--busybox_push_green_button`, armnet bundle shape) |
| 210–219 | push_green_button ep1, ep10–ep18 — REAL-WORLD, category (2), **source `armnet/busybox_push_green_button`** (BusyBox) (10 bursts) | same per-row register basis + task guard as burst 209; ascending eligible order after ep0 (eligible indices: 0, 1, 10–29) | TRANCHE A (source-parameterized): seated 2026-12-09 08:52:52 CT under the tranche cadence rule (fleet 35,835,656 KB = 34.17 GiB ≤ 47 GiB; headroom to the 50 GiB cap ≈15.8 GiB; tranche ≈4.3 GB ≤ half-headroom); ALL 10 COMPLETE rc=0 by 08:59:07 CT (BURST_DONE.json DONE each, guard MATCH each); fleet after 39,340,824 KB = 37.52 GiB. Remaining BusyBox supply after this tranche: ep19–ep29 (11 episodes), for later tranches under the same rule |
| tail | **ring_insert ep31 stays EXCLUDED: drawn holdout group (`ring.twin.ep31`, HOLDOUT_DRAW.md) — never a burst.** **cable_clip (ep1905/2169/2173/2174/2186/2187): eligibility re-check RESOLVED 2026-12-08 — INELIGIBLE under the P4 basis as it stands.** P4 category (1) is certified sim episodes, and every burst defined so far rests on the same evidence pair: a certified v4cam twin + recorded_success=1 in the twin-suite scene inventory. The inventory records cable_clip recorded_success=0 for all 20 episodes — the recorded runs did not complete the task — so no cable_clip episode carries the certification basis; defining cable bursts would rest them on a basis the record contradicts. Not a permanent bar: a cable_clip episode that later gains a certified record re-enters by the same checks. After burst 14: category (2) continues in ascending episode-index order through the certified 1h tier (bursts 15–22 took ring 257–264; **the FULL-DEPTH extension of 2026-12-08 ~05:48 CT then defined the entire remaining certified 1h-tier supply as bursts 23–208 — ring 265–290 + 293–304 (ep290 included per its register row; 291/292 excluded, RECOVERED), block 560–609 minus ep570 (RECOVERED) and ep604 (certified FAIL), tool 910–959 (all 50), eye_drops_to_basket 1839–1888 (all 50) — 186 bursts, ~2.3 h of cover at the measured ~45 s/episode**). With bursts 23–208 the certified 1h tier is fully defined as a bench; the tail after it is 10h-tier episodes as their certification lands (same per-row register basis + exclusions, defined when the bench next runs low) | per-episode basis confirmed before a burst is defined | standing |

**Standing rule (added 2026-12-08, after the bench ran dry when burst 4
completed with the tail still unconverted):** the next defined burst seats
immediately on the running burst's completion — the bench never waits for
a new definition cycle. Whenever fewer than two defined-but-unrun bursts
remain, the coordinator extends the bench in the same pass that seats a
burst, so one completion can never idle the box.

**Mechanism — completion-triggered chaining (STRENGTHENED 2026-12-08,
after the rule above failed in practice).** Why the prose rule did not
fire: it had no executor. Bursts were seated by hand, one launch per
passing agent; nothing watched a burst complete. Burst 5 (ep7) completed
and seated nothing; bursts 6–8 sat defined-but-unrun until routine QC
(2026-12-08 03:43 CT) found the box EMPTY-IDLE for the third time. The
rule is now a mechanism, not an intention:

- The bench lives on the Mac as `~/fleet/jobs/splatfit-prep/queue.txt`
  (one episode number per line, in bench order) — the coordinator edits
  this file when defining bursts; this table mirrors it.
- `~/fleet/jobs/splatfit-prep/run_queue.sh` (the chain runner, launched
  detached) executes the bench: for the head episode it runs the burst
  under its own `fleet-heavy` invocation (one heavy job at a time; a busy
  heavy lock stops the chain with rc=75 logged — no retry loop), then, IN
  THE SAME PASS as the completion: pops the episode, appends the outcome
  to `chain.log`, runs the BENCH-DEPTH CHECK (defined-but-unrun count),
  and seats the next defined burst immediately.
- Whenever the depth check finds fewer than two defined-but-unrun bursts,
  the completion step itself writes/refreshes
  `~/fleet/jobs/splatfit-prep/EXTEND_NEEDED` (depth + timestamp) and logs
  BENCH_LOW in `chain.log`; at depth 0 it logs BENCH_EMPTY and exits. The
  extension trigger is the completion step — never a later audit. The
  coordinator extends the bench from the EXTEND_NEEDED marker (define the
  next episodes per the P4 order + eligibility checks, append them to
  `queue.txt` and to this table, relaunch the chain if it has exited).
- Stated limit: if the chain process itself dies, `chain.log`'s tail and
  the EXTEND_NEEDED state show exactly where it stopped; a burst that
  fails writes FAILED into its BURST_DONE.json, the chain logs it and
  advances — nothing retries in a loop.

Between bursts the Mac is reported idle-by-queue in the census, never
silently. A burst that fails writes its error into its `BURST_DONE.json`
and the lane log; it does not retry in a loop.

**Fit-stage follow-on (2026-12-08 ~03:03 CT):** burst 1's bundle (block ep453)
was staged to popos! and its GPU fit was seated under the job guard as the
round-up Step 4 gap-fill, directed by the tier2-loop coordinator seat
(SEQUENCE_LOG 2026-12-08 02:51 + 02:59 CT): run home `~/splatfit-ep453/` on
popos!, guard label `splatfit-ep453`, the ep411 probe chain generalized per
the seat's direction (kinematics + camlight pose calls per its 02:59 ruling —
the v0 scene's contact count overflows `mj_forward`'s solver stack). Verified
running 2026-12-08 03:04 CT (train_splat at step 7000/12000, GPU 92%), and
COMPLETE the same morning: TRAIN_DONE 14,504 Gaussians in 63 s, checkpoint
`work/train/ckpts/ckpt_11999.pt`; the eval stage finished under a second
sequential guard (`guard-eval`, rc=0 03:06:49 CT) — held-out metrics in
`~/splatfit-ep453/results/metrics.json`: splat ALL PSNR 19.24 / SSIM 0.823 /
LPIPS 0.315 over the 30 never-fit test views (MuJoCo twin render: 9.87 /
0.476 / 0.717).
`masks_present: null` for ep453, so the fit is the whole-scene static fit —
no masked fit applies. Bursts 2–4 bundles (ep489, ep498, ep527) remain
fit-ready on the Mac, unstaged.

**Fit-stage follow-on, completed (2026-12-08 ~03:21 CT):** the remaining
three bundles were staged to popos! and fit in sequence under
`SPLATFIT_SEQUENCE_DIRECTION_20261208.md`, directed by the tier2-loop
coordinator seat (SEQUENCE_LOG 2026-12-08) and executed by the Muse VM
lane — each in a single job guard on popos!, in order, one at a time, all
rc=0, `masks_present: null` throughout (whole-scene static fits):
ep489 — guard pid 2479036, TRAIN_DONE 14,162 Gaussians in 62 s, held-out
(54 views) splat ALL PSNR 17.82 / SSIM 0.800 / LPIPS 0.361 vs
MuJoCo twin 9.90 / 0.470 / 0.725; ep498 — guard pid 2480096, 14,600
Gaussians in 62 s, held-out (30 views) ALL PSNR 19.61 / SSIM 0.820 /
LPIPS 0.309 vs twin 10.05 / 0.488 / 0.703; ep527 — guard pid 2480846,
14,408 Gaussians in 62 s, held-out (27 views) ALL PSNR 18.42 / SSIM 0.816 /
LPIPS 0.325 vs twin 9.93 / 0.483 / 0.703. Checkpoints and
`results/metrics.json` in `~/splatfit-ep<NNN>/` on popos!. All four
prepared bundles (bursts 1–4) now have completed fit stages; the splats
remain APPEARANCE assets only, never training data.

**Fit-stage follow-on — ring_insert sequence (2026-12-08 ~03:52–04:25 CT):**
under `SPLATFIT_RING_FIT_DIRECTION_20261208.md` (tier2-loop coordinator seat,
SEQUENCE_LOG 2026-12-08 03:49 CT), the seat logged a STANDING fit sequence:
as each bundle in this queue reaches BURST_DONE, its fit stage runs on
popos! in queue order, one job guard at a time, no new direction per
episode. The five completed sim bundles were fit the same morning, each in
a single guard on popos!, all rc=0, `masks_present: null` throughout
(whole-scene static fits), checkpoints + `results/metrics.json` in
`~/splatfit-ep<NNN>/` on popos!: ep7 — guard pid 2484421, TRAIN_DONE 13,767
Gaussians in 62 s, held-out (33 views) splat ALL PSNR 17.67 / SSIM 0.794 /
LPIPS 0.340 vs MuJoCo twin 9.24 / 0.446 / 0.723; ep11 — 14,059 Gaussians,
held-out (27) 17.44 / 0.800 / 0.338 vs twin 9.24 / 0.440 / 0.727; ep48 —
14,060 Gaussians, held-out (27) 16.83 / 0.794 / 0.355 vs twin 9.31 / 0.446 /
0.728 (first attempt failed in build_dataset on a zero-length frames.json —
the Muse VM's /tmp filled mid-pull and truncated the bundle; remedied by
re-pulling to overlay storage and verifying every file against a Mac-side
md5 manifest, 140/140 exact, before relaunch); ep160 — 14,360 Gaussians,
held-out (27) 17.80 / 0.793 / 0.333 vs twin 9.53 / 0.454 / 0.713; ep165 —
14,095 Gaussians, held-out (21) 17.36 / SSIM 0.791 / LPIPS 0.360 vs twin
9.74 / 0.447 / 0.706. Bundles for ep48/ep160/ep165 were likewise verified
file-by-file against Mac-side md5 manifests (146/146, 119/119) before
staging. **Bursts 13–14 (real-world ep255, ep256) are fit-stage BLOCKED:**
no v4cam twin scene exists for either episode anywhere on the DGX
(verified by find, 2026-12-08), so the fit stage has no pose source of
record; their bundles stay staged on the Mac and fit as soon as twin
scenes exist. ring_insert ep31 remains excluded (holdout) at the fit
stage as at prep. The splats remain APPEARANCE assets only, never
training data.

**Bench extension from the EXTEND_NEEDED marker (2026-12-08 ~04:47 CT):**
the chain emptied the bench at 03:52:28 CT (BENCH_EMPTY, marker written)
and the marker stood ~55 minutes until this extension — the coordinator
half of the mechanism is still an agent pass, so a marker raised while no
agent is looking waits; the drift audit's bench-empty watch caught it.
Extension executed per the mechanism: bursts 15–22 (real-world ring_insert
ep257–264, register basis + exclusions verified per-row at the source,
recorded in the table above) were written to the Mac's `queue.txt`, the
chain runner was relaunched detached (it had exited at BENCH_EMPTY), and
on burst 15's completion the runner's own bench-depth check cleared the
EXTEND_NEEDED marker (depth 7 ≥ 2) — the marker lifecycle completed end to
end with no hand-clearing. **Cycle-time finding (bears on this queue's
ceiling):** the observed prep cycle is ~33–64 s per episode (bursts 9–14:
37–64 s; burst 15: 33 s), so an eight-burst bench is ~6 minutes of work.
This queue produces fit-ready bundles at a good rate, but at under a
minute per episode it cannot by itself keep the Mac busy across an hourly
audit cycle — holding the box would need the whole certified tier defined
at once (~80 episodes per hour of cover) or a second, heavier Mac-shaped
workload beside it. Recorded plainly for the next bench design; no change
made to the package shape in this pass.

**Full-depth bench extension (2026-12-08 ~05:48 CT):** routine QC
(2026-12-08 05:43 CT) found the bench empty again — bursts 15–22 had
completed by 04:51:23 CT and EXTEND_NEEDED stood from that minute. Acting
on the cycle-time finding above, this extension defines the ENTIRE
remaining certified 1h-tier supply at once instead of another tranche:
**bursts 23–208 = 186 episodes** (ring 38 + block 48 + tool 50 + eye 50),
every row verified per-episode against register.csv (basis and exclusions
in the table above; totals reconcile: 196 certified-eligible episodes
across the tier's four P4 tasks, minus the 10 already completed as bursts
13–22 = 186). Expected cover at the measured ~45 s/episode cycle:
**~2.3 hours** (observed band 33–64 s → 1.7–3.3 h). The 186 numbers were
written to the Mac's `queue.txt` and the chain runner relaunched detached
(pid 34086; it had exited at BENCH_EMPTY); the runner's own bench-depth
check cleared EXTEND_NEEDED on burst 23's completion — the marker was not
hand-cleared. Verification (fresh sample, 2026-12-08 05:48–05:49 CT):
CHAIN_START depth=186 at 05:48:03; burst 23 (ep265) COMPLETE rc=0 at
05:48:38 (35 s); burst 24 (ep266) seated the same second, extract live
under fleet-heavy/fleet-lock; ep265's BURST_DONE.json DONE (6 files /
251,918,335 bytes; 228 frames; 46 sampled per cam; 138 PNGs; split 111
train / 27 held-out test views; masks_present null); thermals nominal;
load 2.03/1.35/1.18. **Disk trajectory, recorded plainly:** real-world
bundles run ~280–325 MB on the Mac, so 186 more bundles add ~57 GB to the
current 7.5 GB of fleetbots use — past the fleet disk guard's 50 GB
fleetbots block (the Mac's physical free space, ~293 GiB, is not the
binding limit). At the current bundle size the guard will start blocking
new bursts after roughly 135 more bundles unless completed bundles are
staged off the Mac (they stage to the GPU boxes at fit time) or removed
after staging. No package-shape change made in this pass; the block, if
reached, stops the chain visibly (fleet-heavy refuses; chain.log +
EXTEND_NEEDED show where), it does not corrupt anything. Fit-stage caveat
unchanged: no v4cam twin exists for these real-world episodes, so their
fit stages stay blocked on a pose source of record; the prep bundles
stage on the Mac regardless.

**TWIN-BUILD COMMISSION — real-world v4cam twin scenes for ep255 + ep256
(founder directive, voice call, 2026-12-08 ~17:17 CT: "make sure every
floor is unblocked"; executed 2026-12-08 ~17:20 CT).** The fit-stage block
recorded above (bursts 13–14 and, by extension, every real-world burst
15–208) is now commissioned work on the real-to-sim floor (DAG node
S-TIERTWIN), not a standing caveat:

- **Scope, in order:** (1) `ring_insert__ep255` — build a NEW v4cam twin
  scene for real-world ep255; (2) `ring_insert__ep256` — the same for
  ep256; (3) the remaining real-world bursts (257–264, then the full-depth
  bench's real-world rows) follow in queue order once the first two prove
  the build path.
- **Build practice (the floor's established one):** a new scene file per
  episode, structurally templated on the existing ring_insert v4cam twins
  (e.g. `ring_insert__ep165_v3__v4cam.xml`); the three cameras fitted to
  the episode's own real cameras by the camera-model-fix method
  (distortion-aware fit, TRAIN frames only — CAMERA_FIX_REPORT.md,
  blender-probe-20261207); scene object poses set from the episode's
  recorded state; validation = FK render of the recorded states through
  the new scene with alignment metrics reported against the episode's
  train frames. Certified twins are NEVER modified — a new version is
  built alongside, per the regeneration policy (founder, 2026-12-07
  16:07 CT).
- **Fences:** fits derive only from the episode's own frames; held-out
  frames are never fit; splats remain appearance assets only.
- **Downstream interlock this unblocks:** the moment a twin scene for
  ep255 (then ep256) exists on the DGX as pose source of record, the
  tier2-loop standing fit sequence (SEQUENCE_LOG, 2026-12-08 03:49 CT)
  fits that episode's staged bundle on popos! in queue order, one guard
  at a time — no new direction needed per episode.
- **Builder seat:** DGX tmux seat `tietwin-build` (Grok Build CLI) under
  the job guard, run home `~/muse-work/tietwin-build-20261208/` on the
  DGX; brief of record: `BUILD_BRIEF.md` in that run home. Source bundles:
  ep255/ep256 prep bundles as staged off the Mac (popos! staging from the
  2026-12-08 bundle move, else the Mac originals via the VM relay).

---

## DISK-CAP REMEDY — EXECUTED 2026-12-08 (founder order 17:11 CT; cache-doctrine sharpening 17:30 CT)

**State that forced this:** `~/fleet` on the MacBook Air = **52 GB**, over the
50 GB fleetbots guard cap. The cap killed this queue: **82 episodes failed
rc=73** (tool_insert ep928–959, eye_drops_to_basket ep1839–1888) and the
chain died 2026-12-08 07:13:08 CT (BENCH_EMPTY; EXTEND_NEEDED standing).
The Mac's physical disk had 249 GB free the whole time — only the guard
cap binds. Inventory at source: **123 completed (BURST_DONE) bundles,
54,150,468 KB (~51.6 GiB)** — work/ (derived frames) 10.57 GB, data/
(episode payloads) 43.3 GB. (The "104 bundles" figure in the morning QC
reports was superseded by this source count.)

**Mechanism, per the founder's cache doctrine (2026-12-08 ~17:27–17:30
CT): local disks are cache; Hugging Face is the canonical home for large
blobs.** The 123 bundles were cleared by path, per bundle:

1. **data/ payloads — already on Hugging Face, cleared with no transfer.**
   Every payload was originally fetched from the HF dataset
   `armnet/armnetbench_v01_lerobot_so101` (Apache-2.0, HEAD
   1db69c82b589). Verification at the source: each bundle was re-fetched
   from HF on popos! with the Mac's exact pinned prep environment
   (numpy 1.26.4 / pillow 10.4.0 / pyarrow 14.0.2 / av 12.3.0 /
   huggingface_hub 0.23.4), and its data payloads check byte-for-byte
   against the Mac sha256 manifest (23,442 files across 123 bundles;
   downloader cache sidecars under `data/.huggingface/` excluded — they
   are regenerable cache bookkeeping, and their substance is preserved
   in the published DOWNLOAD_RECORD.json). Only bundles passing this
   check 100% were cleared.
2. **Derived frames + prep records — published to Hugging Face, then
   cleared.** New dataset repo **`zk0bot/splatfit-prep-frames`**
   (https://huggingface.co/datasets/zk0bot/splatfit-prep-frames), card
   with an overview section, added to the "zk0 Simulation Assets"
   collection (verified in the collection's item list 2026-12-08).
   Per bundle it holds `ep<NNN>/work/frames/` (PNG frames, frames.json,
   states.npy) + `ep<NNN>/BURST_DONE.json` + `ep<NNN>/DOWNLOAD_RECORD.json`,
   uploaded via the connector's LFS path and verified against the live
   tree (file sizes + LFS oids == the Mac manifest sha256 hashes).
   Pilot ep498: 154 files / 78.2 MB, verified true. Desktop fit jobs
   pull frame sets from this repo on demand.
3. **Transferred disk-to-disk — exactly one bundle, with the reason:**
   ep498 moved Mac → VM → popos! and verified 174/174 sha256 before
   its Mac deletion, under the founder's original 17:11 CT order,
   before the 17:30 CT publish-and-pull sharpening arrived; its frames
   were ALSO published to the HF repo above, so its canonical home is
   HF like every other bundle.

**Why not the originally prescribed pure relay for everything:** measured
on this VM's routes — the Mac↔VM↔popos! relay sustains ~0.85–1.06 MB/s
per hop (latency-bound through the ts-proxy/DERP path; four parallel
streams gave no aggregate gain), so shipping 51.6 GiB disk-to-disk was a
≥28-hour path, while the data/ bulk (43.3 GB) never needed to move at
all. Also recorded: no bot-to-bot SSH exists in any direction (the Mac
holds no private keys; DGX↔popos!, NUC↔popos!, DGX→Mac, NUC→Mac all
Permission denied) — the cross-machine key access Cos was asked for
2026-12-07 and urgently re-asked 2026-12-08 17:10 CT is still
outstanding; this remedy needed none of it. One technical finding from
the verification work: frames re-decoded on x86_64 differ from the Mac's
arm64 decodes by decoder rounding only (max 3/255 per channel, mean
0.65; identical shapes and frames.json) — which is why the ORIGINAL
frames, not re-decodes, are the ones published to HF. popos! holds a
working cache of all bundles at `~/splatfit-prep-bundles/` with a
README_CACHE.txt stating this.

**Queue re-seat — DONE, verified running.** `queue.txt` refilled with
the 82 rc=73 episodes in bench order (928–959, then 1839–1888) and the
chain runner relaunched detached 2026-12-08 18:26:51 CT (CHAIN_START
pid=13132, depth=82). Fresh-sample evidence: **ep928 COMPLETE rc=0 at
18:27:51 CT** (222 PNG frames, BURST_DONE status DONE), ep929 seated
immediately after; no thermal warnings. The publish-and-clear pipeline
was extended to all 205 episodes (the 82 re-runs publish + clear through
the same gates as they complete), so the queue and the drain now run
concurrently with the drain ahead: at re-seat the Mac stood at 49 GB
and falling.

**State at this log entry (2026-12-08 ~18:30 CT):** Mac `~/fleet`
52 GB → **49 GB and falling** (cap cleared; pipeline mid-run). Bundles
fully published + cleared: 10 of 123 and counting (ep498, ep7, ep11,
ep48, ep255–ep258 among them; ep259/ep260 published and re-verified
after a tree-read fix — the flat recursive HF tree listing silently
truncates near 1,000 entries, so verification now reads each bundle's
own subtree). Pipeline drivers + logs live on the VM at
`~/workspace/staging-mac-bundles/` (pull.log, publish.log,
publish_results/); the popos! rebuild/verification log is
`~/splatfit-prep-bundles/rebuild.log` (123/123 rebuilt, 0 failures).
A completion addendum with final counts follows when the pipeline
finishes.

**ADDENDUM (2026-12-08 ~19:15 CT) — second rc=73 wave, and the tranche cadence that answers it.**
The first re-seat (18:26:51 CT, all 82 at once) ran ahead of the drain:
bursts produce ~0.55 GB each at ~1/minute while the publish-and-clear
pipeline frees ~0.44 GB per bundle at ~1 per 2–3 minutes. The fleet
crossed the cap mid-bench — **ep928–941 COMPLETE rc=0 (14 bursts), then
ep942–959 and ep1839–1888 FAILED rc=73 a second time (68 episodes)** and
the chain exited BENCH_EMPTY at 18:43:50 CT. No data was harmed (the
guard refuses before any fetch; the 68 have no directories). Cause is
recorded plainly: the re-seat was sized to the bench, not to the drain
rate. **Cadence rule from here: re-seat in tranches whose total size is
at most half the current headroom under the 50 GB cap, and only when
`~/fleet` reads ≤47 GB.** Tranche A (ep942–947) seated 19:12:23 CT at
46 GB — ep942 COMPLETE rc=0 19:13:35 CT, fleet holding 46 GB.
**Remaining after tranche A: ep948–959 (12) and ep1839–1888 (50) = 62
episodes**, to be seated in further tranches under the same rule (the
lane coordinator or the next remedy pass owns them; the publish
pipeline already covers every one of these episodes — pull driver #2
holds the queue-range list, and the popos! rebuild of the full
205-episode list is running, so each completed burst publishes + clears
through the same gates). Pipeline state at this addendum: **43 of the
original 123 bundles published + cleared** and counting; `~/fleet`
52 GB → **46 GB**; HF repo `zk0bot/splatfit-prep-frames` holds every
cleared bundle's frames + records, tree-verified.

**TRANCHE B — seated 2026-12-08 20:08 CT (second-cycle utilization order, through this lane's chain mechanism).**
At 20:05 CT the Mac stood EMPTY-IDLE for the second consecutive cycle (chain
exited BENCH_EMPTY 19:19:42 CT after Tranche A; EXTEND_NEEDED standing) and
the seating order was executed under the tranche rule from the addendum
above: `~/fleet` read **36 GB** (≤47 GB seating condition met); headroom
under the 50 GB cap = 14 GB; half-headroom = 7 GB; at the recorded
~0.55 GB per burst the largest in-order tranche inside the rule is the
remaining tool_insert block. **Tranche B = ep948–959 (12 bursts,
~6.6 GB)** written to `queue.txt` in bench order; chain runner relaunched
detached (CHAIN_START pid=24611, depth=12, 20:08:28 CT). Fresh-sample
verification: ep948 COMPLETE rc=0 20:09:32 CT, ep949 rc=0 20:10:36,
ep950 rc=0 20:11:40, ep951 rc=0 20:12:52, ep952 rc=0 20:13:58, ep953
seated the same second under fleet-heavy (fleet-lock held, nice 10,
12 GiB cap); thermals nominal (no warnings recorded); `~/fleet` 37 GB at
20:14 CT with the publish-and-clear drain running concurrently.
**Remaining after Tranche B: ep1839–1888 (50 episodes)** — seatable only
in later tranches under the same rule as the drain frees headroom (the
lane coordinator or the next remedy pass owns them).

**Tranche C addendum (2026-12-08 20:27 CT, Muse main as the marker's
relay while the coordinator seat is between uptakes; the LOOP CHARTER
below names the coordinator as consumer and routine QC as guarantor):**
Tranche B completed 20:20:49 CT (ep959 rc=0) and the chain wrote
EXTEND_NEEDED on BENCH_EMPTY. Fleet read 39 GB (≤47 GB seat level);
headroom 11 GB → tranche ≤5.5 GB. **Tranche C = ep1839–1848 (10 bursts,
~5.5 GB)** written to `queue.txt` in bench order; chain relaunched
detached (CHAIN_START pid=27254, depth=10, 20:27:18 CT); ep1839 seated
under fleet-heavy the same second. **Remaining after Tranche C:
ep1849–1888 (40 episodes)** for later tranches under the same rule.

**Tranche D addendum (2026-12-08 20:45 CT, same relay pattern):**
Tranche C completed 20:31:25 CT (chain BENCH_EMPTY, EXTEND_NEEDED);
the 20:43 drift audit verified 42/82 of the rc=73 set COMPLETE at the
Mac source and re-reported the chain drift at age 13 cycles. Fleet
41–42 GB (≤47 GB seat level); headroom ~8–9 GB → tranche ≤4.5 GB.
**Tranche D = ep1849–1856 (8 bursts)** written to `queue.txt`; chain
relaunched detached (CHAIN_START pid=29275, depth=8, 20:45:21 CT);
ep1849 seated under fleet-heavy the same second. **Remaining after
Tranche D: ep1857–1888 (32 episodes).**

---
## LOOP CHARTER — persistent coordinator loop (founder fix, 2026-12-08 20:11 CT)

Filed under the founder's routine fix of 2026-12-08 20:11 CT ("Fix the routines now" + "Make the most use of agy and grok long loops and workflows"). This seat/lane is a persistent loop, not a brief-driven seat. Three standing duties:

1. LOOP — re-read this lane's own queue and triggers on the cadence this lane's record states and continue to the next ready item without waiting for a fresh brief. Idle beside ready, ungated work in this lane is a defect of the seat, not a status.
2. SUCCESSOR — when a run completes, seat its recorded successor in the same pass. When an input stalls (a missing relay, a walled agy pool, a denied route), execute the documented workaround — the other agy pool, the Grok Build substitution on the DGX, the Muse-VM / Hugging Face relay — and log an escalation entry in this lane's log. Never stop polling silently; a stall is logged with its workaround or its named blocker, every pass, until it clears.
For this lane: the corpus build coordinator is the NAMED CONSUMER of the Mac prep chain's EXTEND_NEEDED / BENCH_EMPTY markers. When the chain writes one, the coordinator extends the queue with the next tranche — sized per the remedy record already in this file (at most half the headroom under the cap, seated only at or below the recorded fleet level) — in the same pass it observes the marker. The routine QC is the guarantor and checks marker consumption every cycle.
3. HEARTBEAT — append a dated heartbeat line to this lane's log on each loop pass (what ran, what is queued, what is blocked and why). A missed heartbeat is an alarm the routine-QC chain-completion check reads.

Triggers and hand-off markers for this lane live on Muse's VM or on Hugging Face — never only on another box's filesystem (bot-account SSH between boxes is denied; a trigger the seat cannot read is a broken chain). Engine routing follows the two-pool agy doctrine: Pool B (NUC, Ultra account) first for heavy seats; Pool A (DGX) is walled until 2026-12-12; Grok Build on the DGX is the standing substitution engine; the resume-guard runs before any agy resume; conversations never cross accounts. Every job runs under the job guard; whole-box use stays at or below 70%.

ACTIVATION: Filed 2026-12-08 evening; ACTIVATES AT NEXT NATURAL UPTAKE — a Mac tranche seating order is in flight through this lane tonight and must not be interrupted.
---


---
**Panel order — runner failure semantics (factory-stall panel, 2026-12-08 ~20:55 CT; for the corpus-build coordinator, apply at a burst boundary — do not restart the live chain mid-burst):**
1. Exit 75 (fleet-heavy lock busy): the runner must leave the episode at the head of queue.txt, log the contention, and retry on a later pass instead of exiting the chain. (Unanimous across all three panel seats.)
2. rc=73 (disk guard), exit 75, and thermal pause/kill: requeue the episode at head with a refusal flag; never pop it as consumed-FAILED. True work-product failures still pop and record FAILED with the episode's own error. (Seats 1 Claude + 2 Gemini majority. DISSENT recorded: Seat 3 Grok would keep rc=73 popping as FAILED and rely on seat-time tranche discipline — the in-force tranche rule (seat only at ≤47 GB fleet, tranche ≤ half the headroom) stays binding under either reading; the panel adopted the majority because the 07:13 and 18:43 mass-consume events both began as capacity refusals recorded as failures.)
3. The publish→verify→clear drain in the same pass as a refusal is the standing remedy (already this lane's practice since the 2026-12-08 remedy).
Check: chain.log shows zero episodes consumed as FAILED with rc=73/75 after the change; the next exit 75 is followed by a later attempt of the same head episode.
---


---
**QC DISPATCH ORDER — 2026-12-08 20:43 CT (routine QC zk0-routine-qc-6h, steps 2A/2E):** Mac chain wrote BENCH_EMPTY / EXTEND_NEEDED at 20:31:25 CT after completing ep1848 rc=0 (chain.log, verified this run). Fleet reads 41 GB — under the ≤47 GB seat rule; headroom to the 50 GB cap ≈9 GB, so the next tranche is sized ≤ half the headroom (≈4.5 GB ≈ 8 episodes): **seat ep1849–ep1856** under the standing tranche rule, with the publish→verify→clear drain running. Remaining after this tranche: ep1857–ep1888 (32). Consumer of record: corpus build coordinator (LOOP CHARTER above); QC is guarantor and will verify uptake next cycle. Also apply the panel's runner failure-semantics order (filed above, 20:55 CT) at the next burst boundary.

---
**QC DISPATCH ORDER — 2026-12-08 21:43 CT (routine QC zk0-routine-qc-6h, steps 2A/2E, cycle 2 for this marker):** Verified at the Mac source this run: Tranche D (ep1849–1856) completed rc=0, chain wrote BENCH_EMPTY / EXTEND_NEEDED at 20:48:52 CT and exited (chain.log, ~/fleet/jobs/splatfit-prep/); no chain running at 21:45 CT; fleet 43 GB (≤47 GB seat rule), AC, thermal nominal, pressure level 1. Headroom to the 50 GB cap ≈7 GB → next tranche ≤ half the headroom (≈3.5 GB ≈ 6 episodes at the Tranche D rate): **seat Tranche E = ep1857–ep1862** under the standing tranche rule with the publish→verify→clear drain running, and apply the panel runner failure-semantics order (above) at this burst boundary. Remaining after Tranche E: ep1863–ep1888 (26 episodes). Consumer of record: corpus build coordinator (LOOP CHARTER); QC is guarantor and will verify uptake next cycle. Mac is EMPTY-IDLE cycle 2 until a successor is seated.

**Tranche E addendum (2026-12-08 21:46 CT, same relay pattern):**
Tranche D completed 20:48:52 CT (chain BENCH_EMPTY, EXTEND_NEEDED);
the 21:43 drift audit re-reported the chain drift at age 14 cycles
with the marker unconsumed ~55 min. Fleet 43 GB (≤47 GB seat level).
**Tranche E = ep1857–1864 (8 bursts)** written to `queue.txt`;
EXTEND_NEEDED consumed; chain relaunched detached (CHAIN_START
pid=35639, depth=8, 21:46:40 CT); ep1857 seated under fleet-heavy
the same second. **Remaining after Tranche E: ep1865–1888
(24 episodes).**

**Tranche F addendum (2026-12-08 22:45 CT, same relay pattern):**
Tranche E completed 21:50:05 CT (58/82 of the rc=73 set COMPLETE);
the 22:43 drift audit re-reported the chain drift at age 15 cycles
with the marker unconsumed ~53 min. Fleet 45 GB (≤47 GB seat level).
**Tranche F = ep1865–1872 (8 bursts)** written to `queue.txt`;
EXTEND_NEEDED consumed; chain relaunched detached (CHAIN_START
pid=40916, depth=8, 22:45:29 CT); ep1865 seated under fleet-heavy
the same second. **Remaining after Tranche F: ep1873–1888
(16 episodes).**

---
**QC DISPATCH ORDER — 2026-12-08 23:52 CT (routine QC zk0-routine-qc-6h, steps 2A/2B/2E):** Verified at the Mac source this run: Tranche F (ep1865–1872) completed rc=0, chain wrote BENCH_EMPTY / EXTEND_NEEDED at 22:49:36 CT and exited (chain.log, ~/fleet/jobs/splatfit-prep/); marker unconsumed ~62 min at census; no chain running at 23:44 CT; fleet 47 GB (at the ≤47 GB seat level), AC, thermal nominal, pressure level 1. Headroom to the 50 GB cap ≈3 GB → run the publish→verify→clear drain first, then seat the next tranche sized ≤ half the post-drain headroom (at the current read ≈1.5 GB ≈ 3 episodes): **seat Tranche G = ep1873–ep1875** under the standing tranche rule. Remaining after Tranche G: ep1876–ep1888 (13 episodes). Consumer of record: corpus build coordinator (LOOP CHARTER); QC is guarantor and will verify uptake next cycle. Mac is EMPTY-IDLE cycle 1 until a successor is seated.

---
**QC RELAY EXECUTED — 2026-12-09 00:47 CT (routine QC zk0-routine-qc-6h, steps 2A/2B/2E, Mac EMPTY-IDLE cycle 2):** The 23:52 CT Tranche G order sat unconsumed ~55 min (no chain running; queue.txt empty; EXTEND_NEEDED still present at census 00:44 CT). This run executed the standing relay pattern itself (Tranches E/F precedent): queue.txt = ep1873, ep1874, ep1875 written on the Mac, EXTEND_NEEDED consumed, chain relaunched detached — verified in chain.log: CHAIN_START pid=51822 depth=3 at 00:47:00 CST, SEAT ep1873 under fleet-heavy the same second; fleet 47G. Remaining after Tranche G: ep1876–ep1888 (13 episodes). Consumer of record: corpus build coordinator; QC guarantor.

---
**QC RELAY EXECUTED — 2026-12-09 01:45 CT (routine QC zk0-routine-qc-6h, steps 2A/2B/2E, Mac EMPTY-IDLE cycle 1):** The 00:48 CT EXTEND_NEEDED marker (Tranche G completion) stood ~55 min at census. This run executed the standing relay pattern itself: queue.txt = ep1876, ep1877, ep1878 written on the Mac, EXTEND_NEEDED consumed, chain relaunched detached — verified in chain.log: CHAIN_START pid=57030 depth=3 at 01:45:31 CST, ep1876/1877/1878 all COMPLETE rc=0 by 01:47:08 CST, EXTEND_NEEDED re-written on BENCH_EMPTY; fleet 49G. Remaining after Tranche H: ep1879–ep1888 (10 episodes), drain-gated under the tranche cadence rule (fleet 49 GB is above the ≤47 GB seat level — seat the next tranche only after the publish→verify→clear drain restores the seat level). Consumer of record: corpus build coordinator; QC guarantor.

---
**FOUNDER DIRECTIVE + COORDINATOR ORDER — delivered into this channel 2026-12-09 ~05:22 CT (Floor 1 remediation pass, executing the founder's order in the zk0 chat, 2026-12-09 ~05:16 CT).**

**The founder's standing directive, verbatim in substance (Ivelin, 2026-12-09 ~05:16 CT, zk0 chat, ruling on the Floor 1 postmortem):** the data-sourcing floor NEVER STOPS. On its input side it keeps sourcing new data continuously; on its output side it keeps publishing high-quality certified real-world episodes to the Hugging Face LeRobot dataset collection (zk0bot org). "No excuses, no stopping. Clear all bottlenecks along the way." Bottlenecks on this floor are cleared as they arise — not parked, and not reported-and-left.

**ORDER to the corpus-build coordinator (consumer of record for this lane's EXTEND_NEEDED / BENCH_EMPTY markers, per the LOOP CHARTER above):** consume EXTEND_NEEDED yourself from now on, in the same pass you observe it, per your charter duty. The ~21 cycles of relay-seating by routine QC and the main agent (Tranches C–H and the QC relays of 2026-12-09 00:47 / 01:45 CT) were the guarantor covering a consumer that did not consume; that pattern ends with this order. When a bottleneck arises on this floor — disk headroom, a dead pipeline driver, a stalled marker — clear it in the pass that finds it, or log the escalation with its named blocker in this record the same pass. Silence beside a standing marker is a defect of this seat.

**Delivery state, stated plainly:** no live corpus-build coordinator seat exists to acknowledge this order. Verified 2026-12-09 ~05:20 CT: the DGX tmux inventory (31 sessions — tier2-loop, tier2-train-build, tietwin-build, tier10h-*, the ns*/solve/panel seats) contains no corpus-build coordinator seat, and this lane's own record describes the seat as "between uptakes" with the LOOP CHARTER activating "at next natural uptake". This filing in MAC_BURST_QUEUE.md — the coordinator's filed-request channel of record (unblock census, 2026-12-08) — IS the delivery; uptake is to be verified at the coordinator's next natural uptake, and routine QC (guarantor) checks marker consumption every cycle. The current seating (final tranche, ep1879–ep1888) is being executed by the 2026-12-09 Floor 1 remediation pass as a logged relay, because the bench cannot wait for an uptake that has no scheduled existence; that relay does not discharge this order — the next marker belongs to the coordinator.

**FINAL TRANCHES — EXECUTED 2026-12-09 05:25–05:39 CT (Floor 1 remediation pass, logged relay per the delivery state above; full record: FLOOR1_REMEDIATION_20261209.md).** Blocker found upstream of the seatings: the publish→verify→clear pipeline drivers on the VM (~/workspace/staging-mac-bundles/pull_driver.sh + publish_driver.sh) had both been dead since 2026-12-09 02:21 UTC — the publish driver's last act was ep586's PUBLISH_FAIL on a transient proxy connection refusal, and published_total sat frozen at 79 of 205 for ~9 h while the fleet store refilled to 49G. Both drivers relaunched detached 05:20–05:21 CT (pull pid 9997, publish pid 10125); ep586 then PUBLISHED_AND_CLEARED at 11:21:51 UTC with its publish_results record "verified": true. Seat­ings under the tranche cadence rule (seat only at the ≤47 GB level; tranche ≤ half the headroom to the 50 GB cap), each verified RUNNING in chain.log + process tree at seating and rc=0 at completion: **Tranche I = ep1879–1882** (seated 05:25:55 CT, CHAIN_START pid=76829, fleet du 47G / 49,730,192 KB precise, headroom 2.58 GiB, tranche ~1.2 GiB; all rc=0 by 05:28:11); **Tranche J = ep1883–1886** (seated 05:34:17 CT, CHAIN_START pid=77830, fleet 48,907,380 KB = 46.64 GiB; all rc=0 by 05:36:24); **Tranche K = ep1887–1888** (seated 05:38:26 CT, CHAIN_START pid=78448, fleet 49,138,396 KB = 46.86 GiB; ep1887 rc=0 05:38:56, ep1888 rc=0 05:39:26; BURST_DONE.json DONE for both). **The rc=73 recovery set is now 82/82 COMPLETE.** No thermal warning level was recorded at any check. The chain exited BENCH_EMPTY at 05:39:26 CT with EXTEND_NEEDED standing at depth 0 — the defined supply (the certified 1h tier) is exhausted; the next bench extension is the 10h-tier tail as certification lands, and under the order above it belongs to the coordinator. The drain continues unattended (published 79 → 91 during this pass and counting; the 10 new bundles are inside the pipeline's 205-episode coverage and publish + clear through the same gates).

---

## FOUNDER ORDER — 2026-12-09 06:48 CT: ACT ON THE LEROBOT-RECIPE PANEL RECOMMENDATION

Full reconciled synthesis: `LEROBOT_PANEL_SYNTHESIS_20261209.md` in this folder (three blind seats — Claude / Gemini 4 Neon XHigh / Grok 4.7 — reconciled). The founder ordered the panel's reconciled set acted on. For the next corpus-build coordinator uptake; routine QC is guarantor until then. Sequenced actions:

1. **Rejected as designed — do not build:** image end-state filtering, length-outlier removal, CLIP-SARM import, DAgger correction episodes.
2. **Build the telemetry-first triage** (the panel's one construction item): stream-relative terminal gripper opening, active-vs-idle duration decomposition, integrity checks, observability tagging FORBIDDEN from penalizing record-only. Posts: judge-queue ordering + belt dead-air re-trim. Deterministic, zero-ML, covers record-only. Ships with a watcher (this floor lost ~9 h to dead drivers this week) or it doesn't ship.
3. **Retrospective experiment before any learned score:** score the belt's 170 dispositioned packages offline (zero judge hours); telemetry baseline vs any learned scorer; kill test — a visual score that does not rise across certified record-only segments is rejected for corpus-wide use; record-only harm metrics co-primary. Verify the Tier-2 holdout is parent-stream-disjoint before it is ever used to judge a scorer. A promising result earns a shadow run, not a switch-on.
4. **Capture standard + per-family task-definition cards** for new recordings (framing, gripper-open end hold, boundary ritual; opt-in subgoal-sequence playbooks for cable/eye/tool; capture-only for block/ring). Publish metadata tiers (camera-checkable / record-only, strategy tags) in the HF collection instead of suppressing subsets.
5. **Verdict-triggered re-record requests** adopted as the correction mechanism: a split, disputed, or near-miss verdict generates a targeted re-record request for that task, entering through the same two-judge gate.
6. **Guardrails pre-committed if any score ever goes live:** judges never see scores; protected record-only lane; permanent random tail audit; queue-tail age + record-only share reported beside the certified-hours metric in Floor 1 daily reporting.
7. **Rubric wording fix (lane records):** state the two certification paths explicitly — the one-line "visibly completed, gripper visibly open" sentence contradicts the record-only telemetry path and two panel seats flagged it independently.

---

## CONVERSION FIX ORDERS — 2026-12-09 ~06:55 CT (founder escalation: find the root cause and fix it now)

Root-cause record: `CONVERSION_ROOT_CAUSE_20261209.md` in this folder. Headline: genuine both-judge task failures are ~6% of paneled rows; the conversion loss is judging-layer friction (INDETERMINATE mass, split-defaults, a known camera defect never fixed, panels never completed) plus the post-Dec-7 stoppage. Orders for the next coordinator uptake; routine QC guarantor:
1. Re-run ring.spec.rv06__A3 and tool.twin.ep885.texvar1__A3 via the processing-permitted re-seat route (ep622 A2 precedent: INDET → CERTIFIED → entry #69).
2. After the camfix re-render of the tool ep885 texvar1 scene lands (ordered into the real-to-sim build seat 2026-12-09), re-panel tool.twin.ep885.texvar1__A1 whole.
3. File the belt sweep-3 INDETERMINATE-cause breakdown (256 both-INDET rows) from the verdict files, then re-judge with evidence packages carrying the missing context.
4. Completion-agreed tier-2 splits are routed to founder adjudication (decision put to the founder 2026-12-09); do not re-panel or enter them until he rules.

---

## FOUNDER RULING — 2026-12-09 06:53 CT: INDEPENDENT RE-PANELS FOR THE COMPLETION-AGREED SPLITS

Supersedes item 4 of the CONVERSION FIX ORDERS above (founder adjudication routing is discharged — the founder chose re-panels over tiebreaks). ORDER, for the next coordinator uptake; routine QC guarantor:

Re-panel, with FRESH BLIND seats (neither leg sees the prior verdicts; two different model families; full three-camera video + full physics telemetry; composition recorded in each new verdict), the tier-2 packages whose panels split with the task recorded as completing:
- block.twin.ep411.texvar2__W3
- block.twin.ep453__A1
- eye.twin.ep1639.texvar1b__A1
- eye.twin.ep1798__A1
- eye.twin.ep1798__A3
- cable.spec.spec03__A1
- cable.spec.spec20__A2
Plus any further tier-2 package whose PANEL_VERDICT records a split with at least one leg recording completion — the lane enumerates them from the verdict files as the first step of this order, before seating.
Rules: Pool B carries (Pool A walled until 2026-12-12); job guard on every seat; a re-panel that splits again routes to founder tiebreak (his V1/V3 precedent) — it does not default to either leg. The Dec 23 Grok audit flags on the original splits stay on record; the re-panel verdicts are new filings, never edits of the originals. Certified re-panels proceed to segmentation and corpus entry under D8 as usual. The belt's split rows are NOT in this order — they ride the belt re-judge order (fix 3) already filed.

---
**COORDINATOR MARKER CONSUMPTION — 2026-12-09 ~08:46 CT (corpus-build coordinator, consumer of record).** EXTEND_NEEDED (depth 0, standing since 2026-12-09 05:39:26 CT) is CONSUMED with this outcome: the extension was executed and the seatable supply is exhausted. Register of record (hash-decided): the VM working copy `~/workspace/research_notes/zk0-baseline-dataset-20261118/tier10h-certification-20261123/register.csv` (md5 c010c3fd…, 3,971 rows) — all DGX copies are stale Nov-23/24 snapshots. Census under the standing per-row basis: armnet eligible 267 = 196 bursted (bursts 1–208 complete) + 25 eval-reserved/held-out excluded + cable_clip 46−10 re-split held-out = 36 barred by this file's own 2026-12-08 ruling (INELIGIBLE under P4 while twin-suite recorded_success=0). 269 certified rows in other datasets (RoboColosseum stack_bowls 100 / stack_cubes 85, BusyBox remove_screwdriver 62 / push_green_button 22) are not seatable on this chain — `fetch_ep.py` hard-codes `armnet/armnetbench_v01_lerobot_so101` by bare index; a source-parameterized fetch build is dispatched (coordinator, 2026-12-09). The runner's failure-semantics order (2026-12-08 ~20:55 CT) was applied in this pass (requeue-at-head with refusal stamps for rc=73/75/thermal; backup `run_queue.sh.bak-pre-panel-20261209` on the Mac). The marker stands refreshed at depth 0 by the runner's own smoke pass — its meaning from this entry forward is **supply exhausted pending new certification**, and routine QC's marker check should read it against this entry, not as an unconsumed extension. Refill triggers, either one reopens seating: (a) the source-parameterized fetch lands and a non-armnet tranche seats; (b) a cable_clip episode gains a certified record (36 episodes unlock); (c) newly sourced armnet episodes are certified into the register.

---

## SOURCE-PARAMETERIZED FETCH — LANDED 2026-12-09 ~08:50–08:59 CT (corpus-build coordinator worker; refill trigger (a) of the 08:46 marker-consumption entry FIRED for BusyBox)

**Where the dataset assumption lived (chain map, read at the source on the Mac):** `fetch_ep.py` hard-coded `REPO = "armnet/armnetbench_v01_lerobot_so101"` and took a bare episode index; the bundle dir was `ep<EP>` (a non-armnet index would have prepped the WRONG armnet episode into a colliding dir). `extract_ep.py` addressed the same `ep<EP>` dir and consumes: `ep<EP>_meta.json` (length, `data/chunk_index|file_index`, `videos/<cam>/chunk_index|file_index|from_timestamp` for top/front/wrist), `meta/info.json` (fps, `features.observation.state.names`), the data parquet's rows for the episode (`observation.state`), and the three camera mp4s. `run_burst.sh` took only `<episode>`; `run_queue.sh` read bare numbers from `queue.txt`. BURST_DONE.json carried episode/status/byte+frame counts only — no source field.

**Per-source compatibility verdicts (verified on HF at the register's pinned revisions; all four dataset HEADs match the register's `source_revision`):**
- **`armnet/busybox_push_green_button` (push_green_button, 22 eligible) — COMPATIBLE.** Same LeRobot layout as armnetbench: one `meta/episodes` file (39 rows), `meta/info.json` + `meta/tasks.parquet`, three cameras (top/front/wrist), fps 20. Episode indexing verified against the register: ep0 length 130 = register frames 130; row `tasks` = ["push the green button"] = register task_string.
- **`RoboColosseum/so101-stack-bowls` (100), `so101-stack-cubes` (85), `so101-remove-screwdriver` (62) — STRUCTURALLY INCOMPATIBLE with the extractor as it stands; STOPPED for these datasets, data not bent.** Exact gaps, verified per dataset: (1) only TWO camera records ship — `observation.images.front` + `observation.images.wrist`; there is NO `observation.images.top`, which extract_ep.py hard-codes (the prep bundle shape is three-camera). (2) Episode metadata/data/videos are sharded one file per episode (100 `meta/episodes` files; file-000 holds only ep0's row), so the old single-file fetch would have missed every ep>0. Indexing itself is sound (stack_bowls ep0: length 347 = register frames 347, task string exact match) — the block is the missing third camera, a capture-side fact, not an indexing problem. Unblocking these 247 episodes needs a founder/lane decision on two-camera prep bundles (a package-shape change), not a fetch change. NOTE on the 08:46 census entry above: it grouped remove_screwdriver under "BusyBox" — per the register it is a RoboColosseum dataset (`RoboColosseum/so101-remove-screwdriver`); the only BusyBox source is `armnet/busybox_push_green_button`.

**The change (Mac `~/fleet/jobs/splatfit-prep/`; backups `*.bak-pre-source-20261209` beside each file, run_queue.sh.bak precedent):**
- `fetch_ep.py <EP> [DATASET] [EXPECTED_TASK]` — dataset explicit (default = the legacy armnet repo, byte-identical behaviour); episode row located by scanning the dataset's `meta/episodes/*.parquet` in sorted order (armnet: the same single file as before). **Task guard:** for a non-default dataset the expected task string is REQUIRED (absent = recorded refusal); the fetched row's own `tasks` must contain it exactly, else fetch exits 3 with `TASK_GUARD.json` status MISMATCH (expected vs actual recorded) before any data/video download. **Structural gate:** a row missing any of the three camera records exits 4 with status STRUCTURAL_GAP recorded. Every fetch writes TASK_GUARD.json (MATCH / LEGACY_NO_EXPECTATION / MISMATCH / STRUCTURAL_GAP) and DOWNLOAD_RECORD.json now names repo + bundle.
- Bundle dirs are source-qualified for non-default datasets: `ep<EP>--<owner>--<repo>` (armnet legacy stays `ep<EP>` — no existing bundle moved).
- `extract_ep.py <EP> [DATASET]` — same bundle addressing; sampling/split logic untouched.
- `run_burst.sh <episode> [dataset] [expected task...]` — passes source + expectation through; BURST_DONE.json (DONE and FAILED alike) now carries source_dataset, bundle, expected_task, actual_tasks, task_guard_status; a guard failure lands in the FAILED record's error text.
- `run_queue.sh` — queue.txt lines are either legacy bare numbers (armnet) or `<dataset> <episode> <expected task string...>`; an index is never parsed without its dataset on sourced lines. Panel failure semantics (requeue-at-head on rc=73/75/thermal) preserved, keyed by bundle name.

**Verification (all at the source, 2026-12-09):**
- REGRESSION: generalized fetch (default armnet form) for already-bursted ep255 produced a DOWNLOAD_RECORD identical to the published record of burst 13 — 6 files, 251,918,335 bytes, file-for-file equal (test dir removed after; ep255 was not re-seated).
- GUARD NEGATIVE TEST: BusyBox ep0 fetched with a wrong expected task → rc=3, TASK_GUARD MISMATCH recorded, stopped after meta only (no data/video downloaded); test dir removed.
- ROBOCOLOSSEUM FETCH TEST: stack_bowls ep0 with its correct task string → task MATCH, then STRUCTURAL_GAP rc=4 (missing `observation.images.top`) recorded in TASK_GUARD.json; test dir removed.
- FULL-PATH SMOKE (burst 209): BusyBox ep0 through the real chain (queue.txt → run_queue.sh → fleet-heavy → run_burst.sh) — COMPLETE rc=0 08:52:19 CT, BURST_DONE DONE, guard MATCH, bundle shape identical to armnet bundles (data/ + work/frames/ with frames.json + states.npy + 78 PNGs).
- TRANCHE A (bursts 210–219): BusyBox ep1, ep10–ep18 seated 08:52:52 CT under the tranche cadence rule (fleet before 35,835,656 KB = 34.17 GiB; after 39,340,824 KB = 37.52 GiB); all 10 COMPLETE rc=0 by 08:59:07 CT, guard MATCH each; chain exited BENCH_EMPTY with EXTEND_NEEDED standing — the marker's next consumption (remaining BusyBox ep19–ep29, 11 episodes ≈ 3.8 GiB) belongs to the coordinator under the LOOP CHARTER. No thermal warnings recorded.
- DRAIN CAVEAT (new with this supply): the publish→verify→clear pipeline's coverage list is the 205 armnet episodes; the 11 BusyBox bundles seated here (~3.8 GiB) are NOT in it and will not auto-clear — extending the drain's coverage to source-qualified bundles is coordinator follow-up before the fleet next nears the cap.
