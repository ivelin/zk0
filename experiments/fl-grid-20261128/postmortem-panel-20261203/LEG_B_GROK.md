I'll read only the five raw study records and write the assessment from those.

The two long logs need to be read in sections. I'll pull the outcome numbers and each failure the brief names.

# Independent assessment — FL-GRID-20261128

No registered headline verdict is available. The launch queue is empty and every cell has a disposition. The registered question is unanswered on its own terms: T1 parity was not reached on the only metric that was measured, T2 was never measured, the two-seed finalist confirmation never ran, and the client construction was later classified as not bench-equivalent. The scores below are real screening measurements. They are not that verdict.

## 1. Outcome vs plan

The registered question (preregistration, signed 2026-11-28) is whether, under five clients each holding exactly one task's data, any federated configuration matches or beats centralized pooled training of the same shared model on the same certified data.

T1 is trajectory mean_err on the 88-episode pool (the Q-A 90 minus ep489 and ep499). Beat means below the 88-pool centralized reference. Parity (D-2) means within 10% relative of that reference. The reference, re-based before Stage 1 and recomputed on 2026-12-02 with max absolute difference 0.0 against the per-episode records, is **19.85**. T2 is judged completion on the 88: within 5 points of centralized, no task regressing more than 5. A verdict is defined only from §7.3 confirmed finalists (top two cells, seeds 1000 and 1001), and the progress log's 2026-12-03 reconciliation records that this confirmation never ran. These five documents contain no centralized T2 reference fixed on the 88, and no judged-completion count for any grid cell. The Q-A 90-pool single-leg figures (centralized 71/90, FL round 30 27/90) stay context only.

The four registered verdict words therefore cannot be assigned.

- **FL BEATS CENTRALIZED** and **FL MATCHES CENTRALIZED** both require T1 and T2 from a confirmed finalist. The best screening mean is S1-K25-QA **28.86** against **19.85**, which the log itself calls **1.45×**. A 1.45× ratio is outside a 10% relative band. T2 does not exist for the cell.
- **GAP NARROWED, NOT CLOSED** requires an improvement on Q-A's FL read beyond its seed interval, plus a miss of both parity targets. The 88-pool FL round-30 read is **36.40**; 28.86 is lower. The seed interval was never measured. One screening seed (1000) cannot supply it.
- **GAP STANDS** requires that no cell improved on that FL read beyond the seed interval. The same missing interval blocks this word. The screening movement from 36.40 to 28.86 is visible and is not a verdict.

§8's study-level stop (report and stop if nothing is in the T1 band after Stage 3) never fired. Stage 3 did not start. SCAFFOLD, TIES, and the carry-versus-reset ablation have no runs. The step-shape arm has no scored cell. The scope screen did not graduate a cell under D-6. The subtask-conditioning screen stayed behind its annotation gate. Amendments A–C are still empty in the preregistration.

What did finish, as offline 88-pool plain means:

| Cell | mean_err | Status in the record |
|---|---|---|
| Centralized reference | 19.85 | Premise-clean reference |
| Base | 102.35 | Premise-clean reference |
| S1-K25-QA | 28.86 | 120/120, seed 1000, best screening FL mean |
| S1-K25-INC | 30.24 | 120/120 |
| S1-K50-QA | 30.91 | 60/60 |
| S1-K50-INC | 31.63 | 60/60 |
| S1-K100-INC | 35.51 | 30/30 |
| S1-K100-QA | 36.40 | Artifact re-eval, not retrained |
| Q-A FL r30 on the 88 | 36.40 | Same artifact point; worst task eye 55.50 |
| EXT-MATCHED round 200 | 32.2948 | Cut; 215 rounds banked, only round 200 scored |
| SC-LORA64 merged round 10 | 41.5300 | 1,000 steps/node |
| SC-EXPERT | 42.54 | Scope control, 1,000 steps/node |
| S2-COMP10 | 44.4335 | 250 steps/node, not budget-matched |
| SC-FULLFT | none | Void (X-3) |
| S2-K100-QA-STEP | none | Terminal at 25/30, not scored |
| Five other step cells | none | Trimmed at X-7 |

The 2026-12-02 ~07:05 independent recompute covers the six trained Stage-1 cells and the three references (base, centralized, FL r30). It does not cover EXT-MATCHED, S2-COMP10, SC-LORA64, or the closed-loop tally. Those later means are filed as recomputes from summary JSON in the logs. The raw per-episode arrays are not in this directory, so this assessment does not re-derive them.

Envelope. D-8 is a hard cap of about **115 DGX-hours** for Stages 1–2. The first cell realized **11.20 h** against an estimate band of 8.5–10.3 h, and the projection was about **140 h**. At the X-7 close (2026-12-02) the recorded fit-time sum is about **85.1 h** consumed and about **29.9 h** unspent: six scored trained cells **67.02 h**, SC-FULLFT segments about **2.8 h**, SC-LORA64 attempts about **3.9 h**, S2-K100-QA-STEP segments about **11.4 h**, eval and smoke excluded. The cell-status table's SC-FULLFT figure of about 2.6 h does not match the 2.8 h used in that sum. This assessment uses the X-7 sum and does not repair the difference.

X-7 stopped inside the cap. The stated reason is that 29.9 h was less than the protected step remainder at realized rates (the entry's figure is 34.4 h), in an environment that was killing or wedging long runs. That determination explicitly supersedes the 2026-11-28 22:50 protected-pair clause, which had shielded the S2 K=100 step pair from trimming. The founder later unfroze S2-K100-QA-STEP (2026-12-02 11:33) and, after the resume proved unlawful, accepted it as terminal (2026-12-03 23:49, option c). The cap was a constraint. It was not exhausted, and it is not why the step arm has no score.

Post-X-7 walls are recorded and are not rolled into a new consumed total in the grid-complete entry, which still cites 85.1 of 115. Separately: EXT-MATCHED's own envelope sits outside D-8 (A-1 estimate **68.2 h** at K=25); the run's wall is about **25.2 h** because it was cut. S2-COMP10 ran 08:59:20–10:19:22 CT (**1 h 20 min**). The SC-LORA64 fresh restart ran 13:01:54–21:22:13 CT (about **8.34 h**). The two S2 finish attempts on 2026-12-03 trained nothing. A planning note of about 28.6 h of remainder after COMP10 exists; a revised ledger total does not. §10.3 Verification Desk certifications for the post-Stage-1 scores are not in these five records.

§7.2 was applied only as a screening selection. S1-K25-QA has the lowest pool mean among the cosine cells, and its worst task (cable **36.71**) is inside the D-9 guard against Q-A r30's worst task (eye **55.50**). The tie rule — if per-episode intervals overlap, carry both cells and card the founder — has no interval computation in these records. Carrying only S1-K25-QA into EXT-MATCHED assumes a separation the file does not show. The K=25 QA–INC gap on the pool mean is **1.38** (28.86 vs 30.24).

## 2. The failures

### (a) K, and the client construction

The registration defines K as local steps per round: K ∈ {25, 50, 100} gives 120, 60, and 30 rounds at a fixed 3,000 steps/node. The 2026-12-02 client-construction audit, two read-only legs, settles the misread: **K is not a client count**. Every cell has exactly five clients. The config generator writes K into `local-epochs`. A claim that this grid trained 25-, 50-, or 100-client federations is false on the configs. These five documents state the correction. They do not quote the original mistaken sentence, so this assessment does not name an author for it.

The construction, as settled by both audit legs:

- One dataset, `armnet/armnetbench_v01_lerobot_so01` wait: the record says `armnet/armnetbench_v01_lerobot_so101` (2,499 episodes, 8 tasks, `robot_type: so-101`), one on-disk root.
- The study uses the certified **239** episodes, partitioned by task onto five simulated clients: block_stack 49, eye_drops_to_basket 50, ring_insert 50, tool_insert 50, cable_clip 40.
- A client is an index into a five-row table. It loads the shared root, restricted to its episode list. `fraction-fit = 1`, `min-fit-clients = 5`, `num-supernodes = 5`, `max-parallelism = 1`. Fits are serialized on one machine. There is no client sampling and no second machine.
- Disjointness was computed on the real lists: pairwise intersections empty, no within-list duplicates, union 239. Train ∩ eval-90 = ∅ and train ∩ eval-88 = ∅.
- The act the founder named — spreading one task's episodes across multiple operators — **did not occur**. Each task sits whole in one client.
- The pooled preprocessor is a separate channel. One preprocessor was built from all 239 episodes and loaded by every client, so each client's normalization embeds the other four clients' aggregate statistics, computed centrally before training. INC cells also feed per-client `policy_loss` into aggregation weights. Raw episodes do not cross the Flower messages. The server process shares the host filesystem with the whole dataset.

The supportable description is the audit's: a Flower multi-client simulation over five task-disjoint partitions of one centrally collected dataset, with parameters and scalar metrics exchanged each round and normalization statistics pooled in advance. "Federation across distinct operators" and "privacy-preserving federation" are not supportable for any cell. The heterogeneity is task heterogeneity.

That finding agrees with the audit, including the half that is easy to drop. Calling the grid premise-breaking does not mean a task was split across operators. It means one bench's collection was treated as five operators.

### (b) The premise episode and the acceptance ruling

The founder's mapping, recorded verbatim at 2026-12-02 ~07:27 CT, is: one bench = one dataset = one set of episodes = one node operator; nodes sit across benches; taking one task collected on one bench and spreading it across operators breaks the privacy premise. Under that mapping the audit classified every FL cell, including smoke and the then-unrun EXT-MATCHED, as **NOT BENCH-EQUIVALENT / premise-breaking**, and classified only the centralized reference and the base checkpoint as premise-clean. The premise-clean FL subset is empty. The progress-log annotation says compliance would require per-bench collections and per-client statistics, not a different cell from this grid. Stage-1 numbers were left standing as simulation measurements. A correction note appended to the preregistration supersedes the 2026-11-28 sentence that had called per-task clients the realistic node-operator scenario. The original sentence remains in the file. The correction governs the reading from 2026-12-02 forward.

The acceptance ruling is thinner than that classification. The resume directive of 2026-12-02 08:35 CT paraphrases an 08:03 CT voice ruling as accepting the partition-by-task construction and lifting the audit hold. The sequence that then ran was S2-COMP10, the SC-LORA64 continuation, and EXT-MATCHED. These records do not contain a verbatim acceptance text, and they do not withdraw the NOT BENCH-EQUIVALENT labels, the pooled-preprocessor finding, or the correction note. Acceptance authorized more measurement on the classified construction. It did not convert the construction into cross-operator federation. Later rulings narrow the queue further (2026-12-02 ~21:02: no new cells on the old full-task labels after the then-current queue; 2026-12-03 ~07:24: new training only on the S1-K25-QA configuration, with named exceptions filed afterward). The grid-complete state is the end of that queue, not a reversal of the classification.

### (c) The EXT-MATCHED round-200 cut

The read of record is sound as a measurement. Round 200, plain mean over the same 88, is **32.2948** (per-task block 32.17 / cable 37.74 / eye 39.02 / ring 27.76 / tool 27.50), scored once at 11:40 CT and matched by an independent duplicate at 11:44 CT. The seat's noise floor, two bit-identical reads of round 50, is **0.0000**. The curve is 50 → **34.4316**, 100 → **32.6089**, 150 → **32.6312**, 200 → **32.2948**. Hashes, split, harness, preprocessor, and normalizer were checked against S1-K25-QA. A same-checkpoint control of S1-K25-QA round 120 read **28.8245** on the RTX 3090 against **28.8593** on the DGX (delta **−0.0348**; per-episode absolute-diff mean 0.283, max 1.544). The device offset is too small to create or erase the gap to 28.86. Every round-200 per-task mean is worse than S1-K25-QA's corresponding per-task mean (27.63 / 36.71 / 33.05 / 25.59 / 25.12). The miss is not an average hiding a task win.

The founder rule (2026-12-02 ~17:20–17:21 CT) continues past round 200 only if all three hold: (a) score below 25, (b) beats 28.86 by more than the noise floor, (c) the 150→200 step is still improving. As arithmetic on the filed curve: (a) fails, and the log's own statement is that 32.29 misses 25 by 7.29; (b) fails, 32.29 is 3.43 worse than 28.86 and the floor is 0; (c) holds, 32.63 → 32.29, an improvement of 0.34. The determination CUT was filed before the stop. The founder adopted it at ~12:22 CT ("we're not seeing real progress"). SIGTERM at 12:24:43 reached a job that had already banked round **215**. The scored terminal checkpoint is round 200. Rounds 201–215 are banked and unscored. Round 216 was in fit and was not banked, inside the program's recorded bound of at most one round lost to the kill.

The arithmetic was applied as written. The comparison the rule uses is not a like-for-like test of the registered arm.

EXT-MATCHED is the S1-K25-QA recipe at **15,000 steps/node**, **600** rounds, horizon re-registered to 15,000. Round 200 is 200 × K=25 = **5,000 steps** on that horizon, one third of the registered step budget. S1-K25-QA's 28.86 is the round-120 checkpoint at the end of a **3,000-step** horizon. The eval log itself calls the round-50, round-100, round-150, and round-200 reads mid-schedule, and says the stretched cosine has the learning rate still high. Condition (b) compares that mid-horizon checkpoint with an end-of-horizon ancestor. Failing (b) shows that this checkpoint is worse than that ancestor. It does not show that the 15,000-step configuration is worse than the 3,000-step configuration. The applied learning rate at round 200 is not filed as a measured server-log value in these five documents. A "~76% of peak" figure appears only as a later reconciliation sentence, without that measurement. This assessment does not adopt it. The structural confound does not need it.

Condition (a)'s constant 25 is a founder stop threshold. It is not the D-2 parity band, which is defined off 19.85 and is never given a computed numeric edge in these records. The noise floor is eval repeatability of one checkpoint on one GPU. It is not seed-to-seed training variance. With a floor of 0, (b) is a strict inequality against a single screening read. On a gap of 3.43 that strictness does not change the pass/fail. It would matter for any closer call, and it is the wrong uncertainty for a training comparison.

The registered stop for this arm is D-1: two consecutive 10-round blocks, each improving pool mean_err by under 2% relative, applied at the matched point and then in +10-round blocks (A-1: no founder block cap; the plateau rule is the stop). The filed curve is sampled every 50 rounds. D-1 cannot be evaluated on it. The 100→150 step is recorded as flat (+0.02). The 150→200 step improved. Neither fact is a D-1 result. The later founder rule lawfully superseded A-1 for this run because the founder adopted it. Supersession is not the same as the plateau having been reached.

The cut is a documented founder decision on a confounded comparison, executed cleanly, with fifteen unscored rounds left on disk and about 400 registered rounds unrun. It is not evidence that further training of this configuration had failed.

### (d) S2-K100-QA-STEP

Two different failures are in this cell. They are often collapsed into one stall. They should not be.

The round-26 death of the original segment (SEG1, 2026-12-02 00:23) is the earlyoom-class event in section (f): two client fits banked, SIGTERM mid-client-2, no `aggregation_round_26`. Checkpoint round 25 remained intact (sha256 `e30709c4a444ebabe320df6857beddf23cd2814916c83c94a80319108d4fc8b9`).

The resume stall is separate and is identified. SEG2, SEG3, SEG5, and SEG6 each died inside `ray.init` because the Ray plasma-store AF_UNIX socket path exceeded **107 bytes**. The segments' `command.out` carries `OSError: AF_UNIX path length cannot exceed 107 bytes` from Ray's `_prepare_socket_file`. The simulation thread crashed. The server kept running, loaded round 25, finished round-26 `configure_fit`, and waited for clients that could not exist. Measured lengths: SEG1 **107** bytes exactly (6-digit pid) and it ran; SEG5 and SEG6 on the original tmpdir **108** (7-digit pids); SEG2 and SEG3 **113**; the one working resume in the program, SC-FULLFT-SEG2, **102**, on a shorter cell name. Stalled session directories are hollow. Client-crash, protocol-mismatch, and checkpoint-corruption hypotheses were excluded on that pass. The failure is invisible in `server.log` and in the tail of `command.out`, which is why it survived hours of investigation. The specified fix is a short `RAY_TMPDIR` (example `<run-home>/rt/s2`, worst case about 96 bytes), a launch preflight that refuses a worst-case path over 107, and a liveness check of the head of `command.out`.

On 2026-12-03 the finish script did apply that fix. Preflight reported a worst-case path of **81 bytes**. Attempt 1 (22:59:16) exited rc=2 in 15 seconds: run-config overrides were passed as separate words. The same signature retro-explains the SEG5 waiter's 04:01 rc=2. Attempt 2 (23:00:34) died in server init: `pyproject.toml` was not found because the transcription omitted the `cd` the gate script performs. Nothing trained. Both defects were fixed in the script.

The launch that was then withheld failed a different check. Flag-C requires `saved_after_round == 25` for the round-26 fits. Every surviving optimizer copy (SEG1 root, SEG5 copy, SEG3 copy) reads **[26, 26, 25, 25, 25]**. Clients 0 and 1 hold states from SEG1's un-aggregated round-26 fits (saved 00:01–00:22 CT), which overwrote their round-25 states. No round-25 state for those two clients exists on the box. The December 2 reconciliations checked hash identity and did not check round counters, because no resume had reached a client fit. A launch as filed would have trained clients 2–4 and aborted at aggregation.

The founder chose option (c) at 23:49 CT: terminal at 25/30, not scored, no resume, no re-run. Options (a) (reset clients 0–1 and accept a two-client carry break) and (b) (fresh 30-round re-run, the entry's figure about 11.2 h) were on the record. The grid-complete entry says the choice was forced by the optimizer evidence. The evidence forced one conclusion: the filed resume could not pass Flag-C. It did not force the cell to close unscored. Option (c) is a founder decision among three filed options, and it leaves the step-shape arm with zero completed cells. X-7's count of "four" subsequent resume attempts enumerates five segments (SEG2, SEG3, SEG4 preflight refusal, SEG5, SEG6). The segments are the record. The numeral four is not.

### (e) SC-LORA64 eval load

The fresh restart completed 10/10 rounds (guard rc=0 at 2026-12-03 21:22:13, wall about 8.34 h). The first 88-pool score, **104.7330**, is an artifact. The checkpoint holds 1,106 tensors (380 `.base.` weights, 303 `lora_A`, 303 `lora_B`, 120 plain). Plain `SmolVLAPolicy.from_pretrained` reported all 380 adapted weights missing and every `.base.` and LoRA tensor unexpected. Only the 120 plain tensors loaded. Adapted-layer weights in the loaded policy matched neither the checkpoint base nor the merged values. The scored network was mostly a fresh initialization. Base on the same pool is 102.35. The artifacts were kept and the number was not adopted as the cell score. That discard is correct.

The merged eval is the measurement. The training-path load matched keys exactly, `merge_lora_` folded **303** adapters to **500** dense keys, and the merged directory loaded with zero missing and zero unexpected keys. The plain mean is **41.5300** (block 38.55 / cable 49.66 / eye 52.62 / ring 36.60 / tool 33.99), from checkpoint sha256 prefix `ad6871e75b925bdb`.

Against the founder's filed bar (beat S1-K100-INC **35.51** or S1-K100-QA **36.40**), 41.53 does not win, so the founder's "baseline only, no LoRA-tweak follow-up" consequence follows from that bar. The bar compares a **1,000-step** LoRA cell with **3,000-step** expert cells. The budget-matched control is SC-EXPERT at **42.54**. The absolute difference is 1.01 in LoRA's favor. D-6 graduation requires at least 10% relative improvement over that control and no worst-task regression. The worst task improves (eye 52.62 against SC-EXPERT's eye 55.35). The 10% relative limb is not met by a 1.01 difference on a 42.54 control. LoRA does not graduate under the registered rule either. "Baseline only" is the founder's unmatched-budget consequence. It is stronger than "screened and not graduated," which is the registered description, and it should not be quoted without the step counts.

The loader lesson is already in the smoke that preceded the run. SC-LORA64-SMOKE S-4 passed by showing that the harness can see 1,106 tensors and that the merge produces 500. The production scorer then pointed the COMP10-mirror script at the raw checkpoint. A smoke that proves a merge path does not bind the next launch unless the launch script is the merged script and it refuses a non-zero missing-key count before it writes a mean.

The earlier continuation failure (2026-12-02 10:22, abort 10:33) is the same family as the S2 identity defect. The banked round-1 model was intact (`e6f6cab0…`, 1,106 arrays, load test passed). The optimizer root was not at round 1. The corrected map says all five clients held `saved_after_round=2` and AdamW step 200: clients 0–3 had saved un-aggregated round-2 fits on December 1 before the earlyoom-class death, and client 4 advanced to round 2 during the December 2 attempt. The 10:33 entry names clients 0, 2, and 3; the 10:36 entry names clients 0 and 3. The corrected map is the entry that supersedes both. The fresh restart, after the root was moved aside, is the run that produced 41.53. The December 1 and December 2 partials are not a score.

### (f) SIGTERM and kill events

Only what the record attributes is stated here. Where the record gives a mechanism class and also says the killer's journal was unread, both are kept.

**Attributed to a named actor, with a logged sequence.**

- The FL coordinator SIGTERMed the wedged `SC-LORA64-plumb` probe's process group on 2026-12-01 at 11:08, after 72 minutes of zero I/O past `configure_fit`. The lock released. The probe's owner is not identifiable from the box.
- The fleet utilization guardian terminated the frozen SC-FULLFT SEG3 tree at 09:33:49 (CONT+TERM, guard rc=143) after guard STOPs on the util ceiling (GPU average 71%) and the memory floor (MemAvailable 27,655 MB against a 28,000 MB floor). The progress log is the specific account. The §12 X-3 sentence that the final sender is unidentified is the older wording of the same event.
- SEG6 of S2-K100-QA-STEP was stopped by main-agent order. SIGTERM to flwr pid 1811032 at 06:46:57 (guard rc=143 at 06:47:10), SIGTERM to the surviving flower-simulation at 06:47:07, SIGKILL at 06:47:42. The launch was a freeze breach. The X-7 timeline and the cell-status table, which call this SIGTERM unidentified, are superseded by the 09:43 CT reconciliation. SEG6 had already stalled after `configure_fit` with the 108-byte socket path. The stop is still the main agent's.
- The same intervention wave SIGTERMed the SEG2 and SEG3 flower-simulation husks at about 03:49 and the 04:19 SEG5 husk at about 04:49.
- The S2-COMP10 process launched at about 07:26 was SIGTERMed at about 07:28 on receipt of the founder hold, and the reparented simulation child was SIGTERMed after that. Round 1 had not aggregated.
- EXT-MATCHED received SIGTERM to pgid 2405650 at 12:24:43 from the EXT-cut execution lane. Guard rc=143 at 12:24:51. No SIGKILL. Founder CUT decision.
- Three SIGKILLs are drill kills by the launching lane: EXT-SMOKE at 11:01:57, SC-LORA64-SMOKE seg1 at 12:40:23 (rc=137), seg1b at 12:47:22 (rc=137).

**Attributed as an earlyoom-class mechanism. The killer's journal was not read.** The <shared-account> account cannot read `journalctl`. Attribution is by signature and exclusion: Ray reports SIGTERM rather than the kernel OOM killer's SIGKILL, the guard log shows no STOP for these events, MemAvailable is at or under the live earlyoom SIGTERM line, and the live earlyoom cmdline prefers python. That is what "verified as a mechanism class" means in X-5. It is not a journal line naming the victim.

- SC-FULLFT SEG2, 2026-12-01 08:27:11. One SIGTERM to the single ClientAppActor failed all five round-3 fits. MemAvailable fell from 55,212 MB at 08:26:53 to **24,699 MB** at 08:27:08. The live line was SIGTERM at 25,600 MB. Guard recorded command rc=0 at 08:27:23, masking the abort. X-1's first text called the sender unidentified and earlyoom unverified. The census and X-5 are the later account. The journal gap is restated in the 11:48 ruling.
- SC-LORA64 fresh run, 14:24:13. Ray: the worker "receives a SIGTERM", exit code 1. Caretaker alert 14:15:34: MemAvailable 27.1 GB, the tree about 50 GB RSS. earlyoom was still `-M 26214400,23068672` (25 GiB / 22 GiB). The founder's 14/12 GiB re-alignment, asked of Cos at 09:27, was not on the live process. The 2026-12-02 hardening note says co-tenancy's share of the decisive margin is unattributable from the surviving alert. Guard rc=0 at 14:24:28 again masks the abort.
- S2-K100-QA-STEP SEG1 round 26, 00:23. The forensics pass re-confirms this one as the same class: SIGTERM mid-client-2, two fits banked, no round-26 aggregation. Caretaker 00:17:34: MemAvailable 27.5 GB, the run's tree about 52 GB RSS plus another tenant's about 11 GB of new python. X-6 withdraws the earlier claim that expert-scope cells were exempt.

The re-alignment is a separate fact, later in time. At 2026-12-02 07:08 a new earlyoom pid 1867768 was running `-M 14680064,12582912` (14 GiB / 12 GiB), below the 16 GB guard floor. The SC-LORA64 fresh restart of December 3 completed under that configuration. MemAvailable on that run stayed above about 42 GB. That does not rewrite the December 1 attributions.

**Guard STOP, then an exit whose SIGTERM sender the record leaves unidentified.** SC-FULLFT segment 1 was SIGSTOPped by the guard at MemAvailable 27,727 MB against the 28,000 MB floor, held its memory, and exited 143 at 07:38. X-1 states that the SIGTERM sender is not identified in the available logs.

**Guard death with training left alive.** These are hangup/observation-limit events, not training kills. S1-K50-QA's guard exited about 08:09 on 2026-11-29 at the launcher's 10-hour observation limit; flwr was reparented to init and was not signalled. S1-K50-INC's guard log ends 20:11:35 the same day, same pattern, and the owed fix had not been made. S1-K25-QA's pre-fix guard telemetry ends 2026-11-30 08:18:09, the time the log predicted; the cell finished and was recomputed. The lifetime fix (ignore SIGHUP, `JOB_DETACH=1`, guard lifetime equals job lifetime) was drill-verified 2026-11-30 07:58–08:02. It did not cover the cell already running.

**Not established. Left unresolved on purpose.**

- The flwr SIGTERMs on S2 SEG2 (rc=143 at 02:53:06), SEG3 (03:17:25), and the 04:19 SEG5 (04:43:39). The intervention entry rules out the job guard, earlyoom, and kernel OOM: MemAvailable was about 84–109 GB, and the signal hit flwr while flower-simulation survived orphaned. The timeline says the coordinator killed those wedges after 25–50 minutes. The 09:43 reconciliation leaves these three senders unidentified and distinguishes them from SEG6. Cos on 2026-12-02 09:50 reported no fleet-side cause, auditd off, and identification unprovable, with a Muse-side stall-watch described as likely. The drift audit kept the item unresolved. The "likely" cause is not an attribution. This assessment does not adopt it.
- The coordinator's 11:08 SC-LORA64 run stalled in round 2 from 12:31 (log silence, 0% GPU). Its processes disappeared when another lane relaunched into the same rundir. The guard log was overwritten. The record says the cause is not recoverable.
- S1-K25-INC's guard telemetry ends 2026-11-30 22:24:39, about 10 hours after the 12:24 launch and about 4 hours before the job finished. There is no `exit_code` file. The 03:52 owed-unknown list asks for this cause. These records do not close it. The clock resemblance to the 10-hour limit is not a filed attribution, because this launch sat after the detach-guard rule and the record still treats the disposition as open.
- The December 1 lock holder during the 72-minute zero-I/O interval. The launch-coordination audit says the episode is most consistent with the study's own waiter apparatus, and that process-level proof no longer exists. That is a hypothesis the audit itself did not promote to a finding.

A recording defect sits beside the signals. Guard rc=0 was written on the FULLFT SEG2 abort, the LORA64 14:24 death, and the LORA64 10:33 Flag-C abort. A completion rule that trusts rc=0 will certify dead runs. The Flag-C abort is not a signal. It is included here only because its rc=0 is part of the same mask.

## 3. The headline result

S1-K25-QA's screening mean is **28.86** (unrounded DGX read **28.8593**), worst task cable **36.71**, per-task block 27.63 / cable 36.71 / eye 33.05 / ring 25.59 / tool 25.12, checkpoint round 120, seed 1000, 3,000 steps/node, Q-A recipe (fixed μ 0.1, example-count weighting, cosine, expert scope, AdamW carry). Centralized on the same 88 is **19.85**. The logged ratio is **1.45×**. Q-A's FL round 30 on the same 88 is **36.40**.

The per-task specialist range **17.02–35.15** is the Q-A own-task diagonal on the **90-episode** pool, five specialist models, 489-tensor full fine-tune scope (§2.1, census corrected by V-3). It is not an 88-pool number, not a single shared model, and not SC-EXPERT. The founder grounds sentence that treated 42.54 as per-task overfitting was corrected on 2026-12-03 ~18:00 CT. The correction stands: 42.54 is the federated expert-scope control at 1,000 steps. The specialist range was not recomputed by the 2026-12-02 verifier, and these records give no per-task breakdown inside 17.02–35.15. A shared-model pool mean of 28.86 sitting inside a 90-pool own-task range does not mean the federated model matches the specialists. Some specialist tasks, on that other pool and that other scope, are better than centralized's 90-pool 19.99. Some are worse. Which task is which is not in these files.

Closed-loop, 300/300 episodes, both legs, verdict class agreed on all 300, zero splits. This tally is final in RESULTS.md. Centralized **2/100**, S1-K25-INC **1/100**, S1-K25-QA **1/100**. All four passes are eye scenes. No checkpoint completed a block, tool, ring, or cable scene. Ninety-six of 100 scenes were failed by all three. The ranking is limit-dependent: at a 30 s cap and at a 45 s cap the tally is 1–1–1. Centralized's second pass, eye.spec.spec00, first held at about 55 s inside a 60 s budget. On the 77 cap-measurable scenes the tally stays 2 / 1 / 1, because every pass is an eye scene and every eye certified duration is within 60 s. Twenty-three scenes (ring 14, block 8, tool 1) are flagged CAP_BELOW_CERTIFIED. Demonstration maxima in the record sit inside the budgets (cable max 58.3 s inside 70 s). The fails on those 23 scenes can be cap artifacts relative to slow certified references and still be fails relative to demonstration pace. Judges were blind to checkpoint identity. Serving was CPU for all 300. Sixteen episodes were delayed by guard preflight refusals and were completed later at the same budgets.

The recordings add a qualitative split the completion counts flatten. The two FL checkpoints rarely engage the objects. The centralized checkpoint grasps, lifts, and carries, and usually fails alignment or release. There is one FAIL-ENDSTATE, centralized on eye.twin.ep1639. Scene-level results cut against a single ranking: S1-K25-QA completed eye.twin.ep1639.alpine and centralized did not; centralized completed eye.twin.ep1643.hedge1 and both FL checkpoints did not; centralized completed eye.spec.spec00, INC completed only the texvar1 variant, and QA completed neither.

What this licenses:

- At seed 1000, on this 88, the Q-A recipe at K=25 has a lower screening mean than the same recipe at K=50 (30.91 → 28.86) and a lower mean than the incumbent recipe at the same K (30.24). Both comparisons hold μ, scope, schedule family, preprocessor generation, and step budget matched. The K=100 QA point (**36.40**) is not in that matched set: it is an artifact read and, by §5.2, keeps Q-A's own preprocessor, which included held-out statistics. The three-point "re-slicing" monotone on the QA side mixes that artifact with two retrains.
- The incumbent column is a weaker slicing instrument. Terminal μ is **0.0125** at K=100 and **0.1/2^12** at K=25, because μ halves every 10 rounds and the round counts differ. More rounds also resample the learning rate more often. The recipe contrast was registered as a bundle (R-1), not a single-factor test. The sign of QA versus INC flips across K (INC better by 0.89 at K=100, QA better by 0.72 at K=50 and by 1.38 at K=25). The grid does not isolate μ, weighting, or learning-rate handling.
- The incumbent that was trained is the Study 001 lineage recipe (V-1), not the founder's announced shipped setup. The 2026-11-29 pin-and-diff records μ0 0.1 against his 0.01, halving against his trend rule, no server eval, and no client warm restarts. This grid does not test that announced system.
- Offline, the best screening FL cell trails centralized by the logged 1.45× and improves on the artifact FL read of 36.40. Closed-loop, none of the three checkpoints is a competent closer on this battery. Centralized is the only one whose behaviour is described as grasp-lift-carry, and its completion lead is one eye pass that exists at 60 s and not at 45 s.
- The premise label on every one of these FL numbers is the audit's label. They are optimisation dynamics under an extreme task partition with pooled statistics.

What it does not license:

- Any of the four registered verdict words.
- A claim that K=25 is an optimum. K=10 was not run. The K=25 versus K=50 difference is one seed. Intervals were not computed. The incumbent series confounds K with μ.
- A claim that more rounds of the winning recipe fail. EXT-MATCHED's 32.2948 is a 5,000-step read on a 15,000-step horizon.
- A claim that cosine beat step decay. There is no scored step cell.
- A claim that LoRA lost to expert training at a matched budget. It is 1.01 mean_err better than SC-EXPERT and short of D-6. It lost the founder's comparison to 3,000-step K=100 cells.
- A claim that per-task fine-tuning overfits, sourced from 42.54.
- A claim that FL matches centralized at task completion. The counts are 1 and 2 out of 100, the margin is cap-dependent, and T2 was not run.
- A claim that offline mean_err selects a policy for deployment. The offline order centralized < QA < INC is not inverted at the top of the closed-loop tally, and the QA-versus-INC offline gap disappears in a 1–1 tie. The closed-loop battery is also not the §7.3 top-two set. By screening mean the second cell would be S1-K50-QA (30.91). It has no closed-loop read. EXT-MATCHED, SC-LORA64, and S2-COMP10 have no closed-loop reads either.
- A privacy or multi-operator claim.

S2-COMP10 at 44.4335 (250 steps, warmup fixed at 100 of those 250) is a completed probe under amendment C-1. It is worse than SC-EXPERT and is not evidence about the 3,000-step configuration.

## 4. Lessons and action items

Owners are lanes and routines named in the records. Founder rulings already filed are constraints, not new assignments.

1. **Say K as local steps, and say five clients, in every claim.** The audit's instruction is to correct a client-count reading on sight. Owner: the FL coordinator logging duty, which owns PROGRESS_LOG and the cell-status table. The header cell-status table is stale against the 2026-12-03 23:49 disposition (it still shows SC-LORA64 environment-blocked, S2 incomplete, and the SEG6 "unexplained SIGTERM" wording the 09:43 reconciliation superseded). The log is append-only. The action is an appended governing pointer, which the grid-complete section begins, plus a drift-audit check that later summaries do not revive the header rows. Owner of that check: the hourly drift audit.

2. **Keep the premise sentence the audit wrote.** The supportable description is the Flower simulation over task-disjoint partitions with pooled statistics. The 08:03 acceptance ruling resumed the queue. The correction note still classifies every FL cell NOT BENCH-EQUIVALENT. Owner: the same logging duty for any hand-back or outward text. No new cell on this construction is implied here. The 21:02 re-scoping already stopped new training on the old full-task labels after the queue, and that queue is now empty.

3. **A stop filing has to state what was compared.** The round-200 rule's arithmetic can be perfect while the read is mid-horizon and the margin is eval determinism. The 2026-12-03 ~12:28–12:31 deterministic-checks ruling already adopts the forward procedure: a confounded stop goes to review, and the margin has to be the uncertainty of the quantity being compared. Owner for the next curve: the scoring seat that files EXT-style reads (the desktop lane, for a GPU eval that must not touch the DGX lock). Owner for refusing to treat the arithmetic as the scientific result: the FL coordinator, before a launcher executes a stop. D-1 remains unevaluable unless the curve contains consecutive 10-round blocks. The fifteen banked unscored EXT rounds (201–215) are a measurement gap with no training required to close it. Owner: the eval lane, if a later founder-authorized scoring window exists. This item does not authorize a restart.

4. **Resume preflight reads the five `saved_after_round` values.** Hash-identical optimizer files still killed the SC-LORA64 continuation, the first S2-COMP10 relaunch, and the S2 finish. Owner: the launcher of record under the LAUNCH_LEDGER rule (ledger before launch; one launcher; no waiter). The independent gate checker extends check 7 so a mixed vector fails closed. The snapshot method that worked is the on-box poller in SC-LORA64-SMOKE, which copied state at the moment `checkpoint_round_1` appeared. Owner for any future drill: the launching lane, using that pattern.

5. **The plasma-path check belongs in the sanctioned launch path.** `logs/launch_S2-FINAL.sh` refused paths over 107 bytes and then passed at 81. `gate/launch_cell.sh` is the path every cell is supposed to use. The preflight and the head-of-`command.out` liveness check are specified in the 2026-12-02 11:31 root-cause entry and are not shown there as a gate-script change. Owner: whichever lane holds the launcher role and the gate script. A tail-only log check will miss this failure again.

6. **Do not publish a mean_err from a load with missing keys.** SC-LORA64's 104.7330 is the exhibit. The merged 41.5300 is the score. Owner: the eval-script lane (the `eval/launch_*.sh` series the FL-grid-finish lane mirrored from COMP10). The script asserts zero missing keys, and a LoRA checkpoint is scored only after the merge path the smoke already demonstrated. The same assertion would have distinguished a void full-FT load from a real one, had FULLFT ever reached eval.

7. **Guard rc=0 is not completion.** FULLFT SEG2, the LORA64 14:24 death, and the LORA64 10:33 Flag-C abort all exited with guard rc=0. Owner: the launcher-of-record liveness check, which already has a written form for S2 (aggregation file plus checkpoint plus non-empty Ray logs). That form becomes the completion test for every cell. Owner of the wrapper behaviour itself: the job-guard routine, which is what recorded rc=0 while the server had aborted.

8. **earlyoom attribution stays partial until the journal is readable.** The 14/12 GiB lines were verified on the live process from 2026-12-02 07:08. The December 1 kills remain signature-and-exclusion, and the hardening note leaves co-tenancy's share of the LORA64 margin unattributable. Owner: Cos / the fleet caretaker, who hold the earlyoom unit and the journal. The drift audit's job is to check the live cmdline rather than the request. That check is what caught the unapplied re-alignment. It stays a standing check.

9. **The three overnight S2 flwr SIGTERMs stay unresolved.** SEG2, SEG3, and the 04:19 SEG5 are not SEG6, and they are not the earlyoom class. No action item here assigns them a cause. Owner of the open item: the drift audit, which already marked the Cos answer unprovable. Closing it requires a sender record the current account cannot read, or a coordinator account of a kill. Neither is in these files. The same posture applies to the S1-K25-INC guard disappearance, which the 03:52 owed-unknown list left with the FL coordinator and which these records never close.

10. **Reporting stays inside §9.** Screening means, closed-loop passes, and single-leg Q-A judged numbers do not share a sentence. No verdict word appears until a §7.3 confirmation exists. It does not. The step-shape arm is reported as unscored, not as a loss for step decay. SC-LORA64 is reported as 41.5300 at 1,000 steps, 1.01 better than SC-EXPERT 42.54, short of D-6, and short of the founder's 3,000-step K=100 bar. Those are three different facts. Owner: the FL coordinator logging duty.

11. **The server μ field was an open defect going into later stages.** Hygiene audit D2: incumbent server logs printed μ=0.1 while clients received the halved schedule. The action was to correct or label the field before Stage 2. These five records do not show that closure. Owner: the FL coordinator, to verify the field against client-received configs before any incumbent log is quoted. This assessment does not treat the server μ column as the applied μ. The cell-status table's "halved to …" notes are the client-side record.

12. **Per-client statistics are a Tier-2 data-build item, already routed.** The 21:02 re-scoping folds them into the PRIM-001 Tier-2 corpus and moots an old-data bridging arm. Owner: that data-build lane. Nothing in the FL grid's closed queue should be reopened to answer it. The pooled preprocessor remains, on the evidence, a cross-client channel in every score this study published.
