# EXT-MATCHED intermediate offline evaluation — log (append-only)

Purpose: score EXT-MATCHED's checkpoints every 50 rounds on the Stage-1
88-episode trajectory-matching pool, so the round-200 stop/continue call can
be made against S1-K25-QA's 28.86 from measured reads, not vibes.
Founder proposal 2026-12-02 ~17:16 CT, approved as designed; noise-floor and
stop-rule amendments adopted ~17:20–17:21 CT (recorded verbatim below).

Scoring seat: the desktop (<fleet-account> account, RTX 3090) — by design this lane
never touches the DGX or its fleet lock while EXT-MATCHED trains there.
EXT-MATCHED itself is never signalled, stopped, or disturbed by this lane.

## The round-200 stop rule (founder-adopted 2026-12-02 ~17:20–17:21 CT)

EXT-MATCHED continues past round 200 only if ALL THREE hold:

- (a) its round-200 score is BELOW 25 (mean_err on the 88 pool);
- (b) it beats S1-K25-QA's 28.86 by MORE than the measured noise floor;
- (c) the 150→200 step is still improving.

Otherwise it is cut at 200 and the DGX goes to SC-LORA64 + the S2 finish.
The determination is computed from the scored curve when round 200 banks,
filed in this log BEFORE any stop is executed, and surfaced to the founder
with the numbers. The rule's arithmetic is mechanical; the filing comes
first regardless.

Noise floor (founder-adopted definition): score the round-50 checkpoint
TWICE (two independent scoring runs, same everything); the spread between
the two reads is the measured noise floor for this eval.

## Measurement identity — is this the same measurement as Stage 1's 28.86?

YES in construction, with one measured device caveat:

- Same code: `eval-traj-20261122/scripts/eval_traj.py` (Stage-1 lineage),
  transferred as a whole-tree tar from the DGX, sha256
  `08848553da8973951ecafac6e64f77deff9e9f4425b78c46e931d3819742c98f`.
- Same pool: `split88.json` (block 18 · eye 20 · ring 20 · tool 20 ·
  cable 10), sha256 `c261352460c2b3d3de6e3b9f7ad1002eaecfefac37014b36b6b634479d38d433`.
- Same headline aggregation: plain mean of per-episode mean_err over 88
  episodes (verified against S1-K25-QA's own summary: 28.8593 → 28.86;
  the length-weighted mean, 29.784, is NOT the headline).
- Same dataset: `armnet/armnetbench_v01_lerobot_so101` — the desktop copy
  was hash-verified file-by-file against the DGX tree (633/633 at the
  2026-11-30 placement; the <fleet-account>-readable staged copy re-verified
  1902/1902 on 2026-12-02 — one video file, `observation.images.top/
  chunk-000/file-066.mp4`, was corrupt in the staged copy, matched neither
  the DGX nor the desktop source, and was re-copied and re-verified to
  sha256 `99d30e55…`; that file is used by NONE of the 88 eval episodes).
- Same preprocessor provenance: the eval builds pre/post processors from
  the checkpoint directory itself. EXT-R50's normalizer sha256
  `57437da957a2415720557b41b163c8f5609e3cdb7f3e6c781ee465e8d623e021` is
  identical to S1-K25-QA's; EXT-R50's `config.json` sha256
  `1318776304ea9f6b981a6e62c9bcb1ed0426d02bead09450035f991dab3f4942` is
  identical to S1-K25-QA's (EXT-MATCHED's 2-line config delta —
  rounds 120→600, lr horizon 3000→15000 — lives in the training config,
  not in the checkpoint's config.json; neither line touches the
  preprocessor).
- Same environment shape: the desktop seat reproduces the DGX absolute
  paths inside a user+mount namespace (the eval script hardcodes the DGX
  dataset root); venv stack = the DGX FL venv (torch 2.15.0+cu132,
  lerobot 0.7.0) with the same site-packages shadowing Stage 1 used.
- Gate overrides: `EVAL_GATE_OVERRIDE=1` / `STUDY_GATE_OVERRIDE=1`, the
  same deliberate, logged overrides the Stage-1 eval launches used.
- Guard: the desktop job guard, active mode, `JOB_LOCK=0` (no fleet lock
  exists on the desktop; the DGX lock is never touched), watchdog memory
  floor 16,000 MB (founder floor for the desktop), preflight min-avail
  40,000 MB (the PRIM-001 the desktop seat precedent; the guard default
  60,000 MB refused the first attempt at 58,030 MB available — that
  refusal is in guard-EXT-R50-A's log; the watchdog floor was never
  changed).
- DEVICE CAVEAT (measured, see control run below): Stage 1 was scored on
  the DGX (GB10); this seat scores on an RTX 3090. The same-checkpoint
  control (S1-K25-QA round 120) reads 28.8245 on the desktop vs 28.8593 on
  the DGX — a cross-device delta of −0.035 in the mean (per-episode
  |diff| mean 0.283, max 1.544; the variation largely cancels in the
  mean). Any EXT read from this seat compared against 28.86 carries
  this ≈0.03 device offset, which is immaterial against the stop
  rule's margins (condition (a) requires < 25, i.e. a ≥3.86 gap).

## Checkpoints and hashes (DGX source of truth)

EXT-MATCHED output dir:
`<run-home>/zk0-flgrid-20261128/configs/EXT-MATCHED/outputs/2026-12-02_11-13-45/models/checkpoint_round_<N>`
(one dir per round; completeness of a mark = checkpoint dir present +
`../server/aggregation_round_<N>.json` present).

- checkpoint_round_50 (banked 2026-12-02 17:04 CT):
  model.safetensors sha256 `2e33d83cb3b2e081ab64b1af89e95e1f378199ec0e481138e6ccece30537b7d8`
  (1,197,789,224 B) — the assembled the desktop copy hashes to the same value.
- checkpoint_round_100 (banked 2026-12-02 22:55 CT):
  model.safetensors sha256 `bf66e07d292b6b85f95bfc48c27b0b7fa8daf9f6969ac8c277a9ab80179a6ad8`
  (1,197,789,224 B) — the assembled the desktop copy hashes to the same value;
  all 9 relay parts passed the DGX manifest check on the desktop.
- checkpoint_round_150 (banked 2026-12-03 04:51 CT):
  model.safetensors sha256 `00a69c14eaefddbdda8acd54c84f68215c99a6bf6d9e22c30645681b3b8068e1`
  (1,197,789,224 B) — the assembled the desktop copy hashes to the same value;
  all 9 relay parts passed the DGX manifest check on the VM, and the
  rest bundle's the desktop sha256 `78d402bf…` matches the DGX tar hash.
- checkpoint_round_200 (banked 2026-12-03 ~10:37 CT):
  model.safetensors sha256 `b0b1d50bf30f0931d18cfb12a6ad32b7128cab4f7f4c33a9e0f3401dd189c441`
  (1,197,789,224 B) — the assembled the desktop copy hashes to the same value;
  all 9 relay parts passed the DGX manifest check on the VM and the
  remote-hash check on the desktop; the rest bundle's sha256 `410f4efa…`
  matches the DGX tar hash.
- Control checkpoint S1-K25-QA checkpoint_round_120:
  model.safetensors sha256 `ab8babec67a6c87230a1475ef213e2b011e30f0eeda4bf632ee9e623cf86f09c`
  (= CKPT-C pin) — the assembled the desktop copy hashes to the same value.

## Results

### Round 50 — scored twice (noise floor), 2026-12-02 evening CT

| run | label | mean_err (plain, n=88) | per-task: block / cable / eye / ring / tool | guard wall | episode wall Σ |
|---|---|---|---|---|---|
| A | EXT-R50-A | **34.4316** | 36.11 / 38.77 / 41.36 / 30.87 / 27.39 | 245 s (18:46:11→18:50:16) | 213.7 s |
| B | EXT-R50-B | **34.4316** | 36.11 / 38.77 / 41.36 / 30.87 / 27.39 | 167 s (18:51:34→18:54:21) | 140.1 s |

- Per-episode comparison A vs B: 88/88 identical, max |diff| = 0.0.
- **Spread = 0.0000 → measured noise floor on this seat = 0.00.**
  (The eval's seeded per-(episode,chunk) noise plus this serving stack
  is bit-deterministic across independent runs on the RTX 3090.)
- Both runs rc=0 under the guard; zero guard STOP/freeze events.
- Reading vs 28.86: EXT-MATCHED at round 50 of 600 reads 34.43, i.e.
  5.57 WORSE than S1-K25-QA's converged round-120 read. This is a
  mid-schedule read — EXT-MATCHED's cosine horizon is stretched to
  15,000 steps, so at round 50 the LR is still high and the run is not
  expected to match its own 120-round ancestor yet. The stop rule does
  not bite before round 200; rounds 100/150/200 are the reads that
  decide.

### Control — S1-K25-QA round 120 rescored on the desktop, 2026-12-02 evening CT

| run | label | mean_err (plain, n=88) | per-task: block / cable / eye / ring / tool | guard wall |
|---|---|---|---|---|
| control | QA-CONTROL | **28.8245** | 27.69 / 36.71 / 33.06 / 25.48 / 25.01 | 152 s (19:53:17→19:55:49) |

- DGX original read of the same checkpoint: 28.8593 (per-task
  27.63 / 36.71 / 33.05 / 25.59 / 25.12).
- Cross-device delta: −0.0348. Conclusion: the desktop reads are comparable
  to the Stage-1 DGX reads at the precision the stop rule needs.

### Round 100 — scored once, 2026-12-03 ~00:25 CT (guard clock)

| run | label | mean_err (plain, n=88) | per-task: block / cable / eye / ring / tool | guard wall | episode wall Σ |
|---|---|---|---|---|---|
| single | EXT-R100 | **32.6089** | 32.63 / 36.25 / 39.33 / 29.75 / 26.91 | 151 s (00:25:13→00:27:44) | 131.8 s |

- Scored ONCE per the repeat procedure (the seat's measured noise
  floor is 0.00; no anomaly required a second read). rc=0 under the
  guard; zero guard STOP/freeze events.
- Hash chain verified end to end: DGX model sha256 `bf66e07d…` =
  assembled the desktop copy; config.json `1318776304…` and normalizer
  `57437da9…` identical to the round-50 / S1-K25-QA provenance.
- Reading vs 28.86: EXT-MATCHED at round 100 of 600 reads 32.61, i.e.
  3.75 WORSE than S1-K25-QA's converged round-120 read — still a
  mid-schedule read (cosine horizon 15,000 steps).
- Reading vs the round-50 read (34.4316): IMPROVED by 1.82. The curve
  so far: 50 → 34.43, 100 → 32.61.
- The round-200 stop rule is NOT evaluated at round 100 — this is a
  curve point only. EXT-MATCHED was never touched (DGX read-only
  throughout; it banked round 107 during this scoring window).

### Round 150 — scored once, 2026-12-03 ~05:28 CT (guard clock)

| run | label | mean_err (plain, n=88) | per-task: block / cable / eye / ring / tool | guard wall | episode wall Σ |
|---|---|---|---|---|---|
| single | EXT-R150 | **32.6312** | 34.51 / 35.26 / 36.66 / 31.73 / 26.51 | 151 s (05:26:16→05:28:47) | 131.0 s |

- Scored ONCE per the repeat procedure (the seat's measured noise
  floor is 0.00; no anomaly required a second read). rc=0 under the
  guard; zero guard STOP/freeze events. The plain mean was recomputed
  from the summary's per-episode records (the recompute method was
  cross-checked against round 100's summary, reproducing its logged
  32.6089 exactly).
- Hash chain verified end to end: DGX model sha256 `00a69c14…` =
  assembled the desktop copy; rest bundle sha256 `78d402bf…` identical on
  DGX and the desktop; config.json `1318776304…` and normalizer
  `57437da9…` identical to the round-50 / S1-K25-QA provenance.
- Reading vs 28.86: EXT-MATCHED at round 150 of 600 reads 32.63, i.e.
  3.77 WORSE than S1-K25-QA's converged round-120 read — still a
  mid-schedule read (cosine horizon 15,000 steps).
- Reading vs the round-100 read (32.6089): the 100→150 step is FLAT
  (+0.02, no improvement). The curve so far: 50 → 34.43, 100 → 32.61,
  150 → 32.63.
- The round-200 stop rule is NOT evaluated at round 150 — this is a
  curve point only. (Note for the round-200 filing: condition (c)
  concerns the 150→200 step, which is still to be measured.)
  EXT-MATCHED was never touched (DGX read-only throughout; it banked
  round 156 during this scoring window).

### Round 200 — scored once, 2026-12-03 ~11:42 CT (guard clock) + ROUND-200 DETERMINATION

| run | label | mean_err (plain, n=88) | per-task: block / cable / eye / ring / tool | guard wall | episode wall Σ |
|---|---|---|---|---|---|
| single | EXT-R200 | **32.2948** | 32.17 / 37.74 / 39.02 / 27.76 / 27.50 | 152 s (11:40:23→11:42:55) | 131.7 s |

- Scored ONCE per the repeat procedure (the seat's measured noise
  floor is 0.00; no anomaly required a second read). rc=0 under the
  guard; zero guard STOP/freeze events. The plain mean was recomputed
  from the summary's per-episode records; the recompute method was
  cross-checked against the round-100 and round-150 summaries,
  reproducing their logged 32.6089 / 32.6312 exactly.
- Hash chain verified end to end: DGX model sha256 `b0b1d50b…` =
  assembled the desktop copy; rest bundle sha256 `410f4efa…` identical on
  DGX and the desktop; config.json `1318776304…` and normalizer
  `57437da9…` identical to the round-50 / S1-K25-QA provenance.
  (Transfer note: the first relay's push phase failed because
  `parts/ext-r200/` did not yet exist on the desktop; the directory was
  created and the push was re-run hash-gated to completion — every
  part's the desktop sha256 verified against the DGX manifest.)
- Reading vs 28.86: EXT-MATCHED at round 200 of 600 reads 32.29, i.e.
  3.43 WORSE than S1-K25-QA's converged round-120 read.
- Reading vs the round-150 read (32.6312): the 150→200 step IMPROVED
  by 0.34. The full curve: 50 → 34.43, 100 → 32.61, 150 → 32.63,
  200 → 32.29.

#### Round-200 stop-rule determination (founder rule, 2026-12-02 ~17:20–17:21 CT)

Continue past 200 only if ALL THREE hold:

- (a) round-200 score < 25 → **FAIL.** 32.29 is not below 25
  (misses by 7.29).
- (b) beats S1-K25-QA's 28.86 by more than the measured noise floor
  (0.00) → **FAIL.** 32.29 does not beat 28.86 at all; it is 3.43
  worse.
- (c) the 150→200 step still improving → **HOLDS.** 32.63 → 32.29,
  an improvement of 0.34.

**DETERMINATION: CUT at round 200.** Two of the three conditions
fail, so under the founder-adopted rule EXT-MATCHED does not continue
past round 200; per the rule, the DGX then goes to SC-LORA64 + the S2
finish. This determination is filed BEFORE any stop is executed, per
the rule. EXT-MATCHED was never touched by this lane (DGX read-only
throughout; it banked round 209 during this scoring window) and
**keeps running until the founder decides on this determination** —
no stop has been executed by this filing.

- Addendum (independent duplicate read, 2026-12-03): a second guarded
  run of the same assembled checkpoint was executed at 11:44 CT
  (guard wall 151 s, 11:44:33→11:47:04, rc=0, zero STOP/freeze) by a
  parallel scoring lane; its summary recomputes to the identical
  plain mean **32.2948** with identical per-task values — consistent
  with the seat's measured 0.00 noise floor. The 11:40 read above
  stands as the read of record; this addendum records the duplicate
  for completeness, per the log's append-only rule.

## On-box layout (the desktop, <fleet-account>) — persists for rounds 100/150/200

`<run-home>/ext-eval-20261202/` (<fleet-account>): `ckpts/EXT-R50`,
`ckpts/QA-R120`, `harness/eval-traj-20261122/`, `eval/split88.json`,
`tools/` (guard + launcher + breaker, DGX-identical hashes),
`enter_ext.sh` (namespace), `launch_ext_eval.sh`, `out/<LABEL>/`,
`guard-<LABEL>/`, `logs/`.
Staged DGX-path sources live at `/var/tmp/ext-eval-stage/` (dataset,
FL venv tree, bench tree, HF hub) — staged copies of ivelin's trees,
hash-verified as above. CAUTION: /var/tmp can be cleaned on reboot; if
lost, re-stage with `cp -a` from `<run-home>/flgrid-data/`,
`<run-home>/zk0-flgrid-20261128/` (venv), `<run-home>/zk0-bench-20261117/`,
`<home>/.cache/huggingface/hub` (ivelin) + `chmod -R a+rX`, then re-verify the
dataset manifest against the DGX before scoring.
Relay scratch on the VM: `<workspace>/ext-transfer/` (scripts + logs).

## Repeat procedure — rounds 100 / 150 / 200 (exact)

Trigger: the checkpoint for round N has banked on the DGX (checkpoint
dir + `server/aggregation_round_N.json` both present). Do NOT touch the
DGX beyond read-only listing/hashing; never signal EXT-MATCHED.

1. On the DGX (read-only), in
   `configs/EXT-MATCHED/outputs/2026-12-02_11-13-45/models/checkpoint_round_N`:
   sha256 the model.safetensors; split it into 128 MiB parts under
   `eval/ext-transfer/ext-rN-parts/` + `MANIFEST.sha256`; tar the rest
   of the checkpoint dir (excluding model.safetensors) to
   `eval/ext-transfer/ext-rN-rest.tar`; sha256 the tar.
2. Relay DGX → VM → the desktop with per-file hash gates at every hop
   (pattern: `<workspace>/ext-transfer/pull_push2.sh` /
   `qa_push3.sh`). Use at most 3–4 parallel scp streams — 9-wide pushes
   repeatedly failed under bridge contention; 3-wide is proven.
   The VM's /tmp is a 512 MB tmpfs: stage in `<workspace>/ext-transfer/`.
3. On the desktop (<fleet-account>): assemble `ckpts/EXT-RN/model.safetensors`
   from the parts; its sha256 MUST equal the DGX hash from step 1 —
   stop and report if not. Untar the rest bundle into `ckpts/EXT-RN/`;
   verify config.json + normalizer hashes.
4. Score ONCE per mark (the seat's measured noise floor is 0.00; a
   second read is only needed if the first is anomalous):
   `cd <run-home>/ext-eval-20261202 && setsid nohup ./enter_ext.sh
   <run-home>/ext-eval-20261202/launch_ext_eval.sh
   EXT-RN EXT-MATCHED-RN <run-home>/ext-eval-20261202/ckpts/EXT-RN
   > logs/run_RN.log 2>&1 &`
   (absolute paths are required — the namespace script cd's to /).
   Expect ~2–4 min guard wall for 88 episodes.
5. Aggregate: plain mean of per-episode mean_err from
   `out/EXT-RN/summary__EXT-MATCHED-RN.json` (recompute; do not trust
   any weighted variant). Append the read (score, per-task, walls,
   hashes, guard rc) to this log + one line in the FL PROGRESS_LOG.
6. At round 200 additionally: evaluate the three stop-rule conditions
   from the filed curve (50/100/150/200), file the determination in
   this log, and surface it to the founder with the numbers BEFORE
   any stop is executed.

## Transfer/ops notes (for whoever runs the next mark)

- The ts-proxy bridge is the only VM↔boxes route; interactive ssh
  drops at ~23 s — always launch runs detached (setsid nohup) and poll
  logs. scp streams survive; hash-gate every file, retry per file.
- A service restart on the VM kills detached relay scripts too —
  check `ps` + the relay log after any restart and relaunch; completed
  parts are skip-verified by hash, so relaunching is safe.
- First launch attempt of Run A was refused by the guard preflight
  (MemAvailable 58,030 MB < default 60,000 MB min) — resolved by the
  40,000 MB preflight precedent above; the refusal and the fix are in
  the guard log and this record. No run was ever left unguarded.

---

## Round-200 determination EXECUTED — founder decision + stop (2026-12-03 ~12:22–12:25 CT)

- **Founder decision (voice, 2026-12-03 ~12:22 CT): stop EXT-MATCHED** — "it makes sense to stop at 200, we're not seeing real progress." The CUT determination filed above is thereby adopted and executed.
- Stop executed by the EXT-cut execution lane (launcher of record per the LAUNCH_LEDGER reassignment of 2026-12-03). State verified BEFORE any signal: launch chain fleet-lock 2405622 → guard 2405629 → flwr 2405650 alive (elapsed 25 h 10 m); last banked round = **215** (`aggregation_round_215.json` present); round 216 was in the client-fit phase (its configure_fit completed 12:22:36) and **no checkpoint write was in flight** — `checkpoint_round_216` did not exist.
- Mechanism: SIGTERM to the job's process group (pgid 2405650) at **12:24:43 CT** — the job guard's own termination semantics (its circuit breaker terminates a job the same way). No SIGKILL was needed: the guard log records "command exited rc=143" at **12:24:51**; guard `exit_code` file = 143.
- Post-stop verification (12:25 CT): all three chain pids gone; no flwr/ray processes remain on the box; the fleet lock `gpu-large-model` has **no holder** (fuser: no holder); MemAvailable 114,569 MB.
- Preserved state: **215 checkpoint dirs banked** (rounds 1–215) with all aggregation records; `checkpoint_round_200/model.safetensors` re-hashed after the stop: `b0b1d50bf30f0931d18cfb12a6ad32b7128cab4f7f4c33a9e0f3401dd189c441` — identical to the filed value. Round 216 was in progress and is not banked (the program's recorded ≤1-round kill-loss bound).
- **EXT-MATCHED is closed:** launched 2026-12-02 11:13:38 CT, stopped 2026-12-03 12:24:51 CT (wall ≈25.2 h); terminal scored checkpoint = round 200 (**32.2948**, the read of record). Per the stop rule, the DGX now goes to SC-LORA64 + the S2 finish, with the S2-COMP10 offline score taken at this first lawful lock gap.
