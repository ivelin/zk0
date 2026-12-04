I'll answer each open question only from the five named grid records. First I'll read those files and ignore every other panel output.

The preregistration and launch ledger are in. Next I’ll pull the results and the progress log for what the closed grid actually measured.

RESULTS.md is the closed-loop tally. The grid’s training numbers live in the progress log, so I’ll extract those next.

The closed grid does not answer any of the ten questions. It measures one data regime, one client cardinality, one shared global model, and two bundled aggregation recipes. Sequential joins, per-client statistics, ADMM, quality gating, and personalization were never arms. No registered verdict word is available: every scored cell is a single seed (1000), and the §7.3 confirmation at seeds 1000 and 1001 never ran (PROGRESS_LOG, 2026-12-03 reconciliation entry and the final disposition table).

Numbers below are as filed in the five records. The 2026-12-02 independent verifier recomputed the Stage-1 table from per-episode records (max abs diff 0.0). EXT, S2-COMP10, SC-LORA64, and the closed-loop tally carry their own recompute notes. This leg did not recompute them from raw arrays. Where a figure below is arithmetic on filed numbers, it is marked derived.

**What was actually varied.** Training data was fixed: 239 certified episodes of one bench collection (`armnet/armnetbench_v01_lerobot_so101`), whole-task instructions, split by task across five simulated clients (block 49, eye 50, ring 50, tool 50, cable 40). Held-out pool fixed at 88 (block 18, eye 20, ring 20, tool 20, cable 10). K is local steps per round, not a client count (audit annotation, PROGRESS_LOG 2026-12-02). All five clients fit every round. Execution was serialized (`max-parallelism = 1`).

Screening metric: plain mean of per-episode `mean_err` on the 88, plus the worst task. Lower is better.

| Cell | What it is | 88-pool mean_err | Worst task |
|---|---|---|---|
| Centralized reference | pooled, 15,000 steps, non-federated | 19.85 | not filed per task |
| Base | untrained | 102.35 | — |
| S1-K100-QA | Q-A artifact re-read, not a retrain; keeps Q-A's own preprocessor (§2.3, §5.2) | 36.40 | eye 55.50 |
| S1-K100-INC | retrained, 3,000 steps/node | 35.51 | eye 53.98 |
| S1-K50-QA | retrained | 30.91 | eye 38.78 |
| S1-K50-INC | retrained | 31.63 | eye 44.46 |
| S1-K25-QA | retrained; best federated cell | 28.86 | cable 36.71 |
| S1-K25-INC | retrained | 30.24 | eye 39.17 |
| SC-EXPERT | federated expert-scope control, 1,000 steps/node | 42.54 | eye 55.35 |
| SC-LORA64 fresh | 1,000 steps/node, merged-model score | 41.53 | eye 52.62 |
| S2-COMP10 | same recipe as S1-K25-QA, 250 steps/node | 44.4335 | eye 55.49 |
| EXT-MATCHED | S1-K25-QA recipe, horizon 15,000, scored at round 200 (5,000 of 15,000 steps/node) | 32.2948 | eye 39.02 |

Closed-loop, three checkpoints only, 100 sim scenes, two-judge, 0 splits (RESULTS.md): centralized 2/100, S1-K25-INC 1/100, S1-K25-QA 1/100. All four passes are eye scenes. At the 30 s and 45 s virtual caps the tally is a 1–1–1 tie; the centralized lead exists only at the 60 s cap. 96 of 100 scenes were failed by all three.

The log's 1.45× is 28.86 against 19.85. D-2 parity is within 10% relative of 19.85. Derived: (28.86 − 19.85) / 19.85 is about 45% relative, outside that band. T1 beat did not occur on any scored cell. T2 (judged completion on the 88) was never taken. The 90-pool single-leg reads (centralized 71/90, FL r30 27/90, cable FL 0/10) are context with the pool size attached, not this study's T2.

Unscored or void, so they support no scientific claim: SC-FULLFT (void), the five step-decay cells (trimmed or terminal at 25/30 with no score), EXT rounds 201–215 (banked, not scored). S1-K100-QA must not be treated as a matched retrain.

Budget classes used below, all sourced: **B0** eval-only on banked checkpoints. **B1** 1,000 steps/node (D-5). **B2** 3,000 steps/node, batch 32 (PREREGISTRATION §4). **B3** 15,000 steps/node (amendment A-1), outside the D-8 cap. Anything else needs an amendment of the C-1 kind before launch. Seed 1000 is the screening seed; a result is not a registered confirmation until seed 1001 is also run (§7.3).

---

## 1. What type of training data helps the driver generalize?

**(i) Evidence.** The grid is silent on data type. Every trained cell used the same 239 episodes, the same whole-task instruction contract, and the same task-disjoint partition (PREREGISTRATION §1; audit annotation). Mixed or IID shards were ruled out of the study. Subtask-level instruction training was rejected for Stage 1. A gated subtask-conditioning screen was pre-authorized (PROGRESS_LOG 2026-11-28 17:24 and 2026-11-29 09:04) and never run: same episodes, same step budget, oracle subtask instruction per segment, cable as the interference canary, advancement bar left for a later founder number. Sim scenes were validators only; no sim client trained. The founder's later re-scope names PRIM-001 Tier-2 (re-segmented primitive labels) as the next training data (PROGRESS_LOG 2026-12-02 ~21:02). No Tier-2 cell ran. The parent LeRobot set is filed as 2,499 episodes and 8 tasks; only the certified 239 of five tasks were used. The other three tasks are not named here.

What the single regime shows about generalization:

- Offline, held-out episodes of the same five tasks: the best shared FL model (28.86) remains well above the centralized trainer of the same pooled episodes (19.85). Shortening the local step from 100 to 25 lowered error under both recipes. That is a round-structure result on fixed data, not a data-type result.
- Worst-task identity is not a monotone function of episode count. Cable is the smallest client (40) and is the worst task only for S1-K25-QA (36.71). Eye (50 episodes) is the worst task for the other scored full cells. No volume-matched control separates "cable is hard" from "cable has fewer episodes."
- Closed-loop is the only measured shift of scene (RESULTS.md). Policies trained on real whole-task demos almost do not complete sim scenes. The two FL checkpoints rarely engage the objects. The centralized checkpoint grasps and carries and usually fails alignment or release. One eye scene was passed by S1-K25-QA and failed by centralized (`eye.twin.ep1639.alpine`); other eye scenes go the other way. No block, tool, ring, or cable scene was passed by anyone.
- Q-A's own-task specialist diagonal, 17.02–35.15, is a 90-pool range for a different scope (489 tensors), not a per-task table, and not this grid (PREREGISTRATION §2.1, V-3). The 2026-12-03 ~18:00 grounds amendment corrects the mislabel: 42.54 is SC-EXPERT, the federated expert-scope control, not per-task fine-tuning. Which specialist task is 17.02 is not in these files.

**(ii) Experiment.** Three single-factor arms on the locked recipe (S1-K25-QA: fixed μ = 0.1 FedProx, example-count weights, AdamW carry, K = 25, cosine, expert scope), each against that recipe trained on the certified 239 as the control. The control's 28.86 and its closed-loop 1/100 already exist (B0 for the control's offline and closed-loop reads).

- Arm W: whole-task instructions, the control.
- Arm S: the already-registered subtask screen. Same 239 episodes. Instruction is the oracle subtask label per segment. It cannot launch until that annotation workstream exists and passes the spot check already required. The advancement threshold was explicitly "not invented now"; leave it to-be-ruled. Cable stays the named canary.
- Arm P: primitive-relabelled episodes, the Tier-2 corpus named in the 2026-12-02 re-scope. Corpus size and its held-out split are to-be-derived from that build. Do not reuse 88 as if it were that split.

Metric: 88-pool mean and worst-task where the corpus is the certified set; the analogous split on Tier-2, size to-be-derived. Plus Amendment D closed-loop, per family, twin vs spec, at the adopted budgets (60 s; 70 s cable) and with the 30/45/60 s virtual-cap re-tally, because the completion ranking already moved when the cap moved. Budget class: B2 per arm. Confirmation: seeds 1000 and 1001 before any "helps" claim. A centralized anchor on the same arm's data is required to interpret generalization; see question 9 for the ruling conflict that creates.

A separate, smaller question ("does giving cable more episodes change the worst task?") is not this question. If it is asked, the added episode count is to-be-derived from how many certified cable episodes exist outside the 40. That count is not in these files.

---

## 2. How many simultaneous clients are optimal?

**(i) Evidence.** Silent. Cardinality is 5 in every cell, fixed by the §1 ruling, and it was never a factor. The audit is explicit: there are no 25-, 50-, or 100-client cells, and any reading of K as a client count is wrong. "Simultaneous" splits in two, and both were frozen. Logically, all five clients participate every round (`fraction-fit = 1`, `min-fit-clients = 5`); a round with fewer than 5/5 fits voids the run. Physically, the Flower simulation runs at `max-parallelism = 1` on one machine. No cohort sampling, no second cardinality, no parallelism sweep.

The audit also says these five are not five operators. They are task partitions of one centrally collected bench. A sweep that only re-shards those 239 episodes would still be that construction.

**(ii) Experiment.** Decide which question is being asked, then do not mix them.

Logical cohort size, on a premise-clean construction. The founder's 2026-12-02 mapping is the source of the arm set: one bench = one dataset = one operator, and the operators collect the same spec. The arm cardinalities are the bench counts in that deployment census. That census is not a number in these files; it is to-be-derived. The historical arm N = 5 stays only as the already-measured task-partition simulation, labelled the way the audit labels it.

Hold constant: the locked S1-K25-QA recipe, expert scope, seed 1000 then 1001, whole-task contract unless question 1 has already changed it. Participation rule stays all-clients-every-round, because that is the registered rule; a sampled-cohort arm is a different experiment and has to amend the 5/5 void rule or it can never drop a client.

Budget invariance has two sourced choices and must be ruled before launch. Per-node B2 (3,000 steps/node) makes aggregate steps grow with N. Aggregate-matched to the centralized 15,000 makes per-node steps fall as N grows. The study used the first, with aggregate 15,000 only because N was 5. Report both only if both are run; do not pick silently.

Metric: pool mean and worst-task on the held-out pool of that corpus, plus per-client task slices so a larger N cannot hide a starved client. "Optimal" is the N with the lowest pool mean among arms whose worst-task still passes the D-9 form of guard. D-9's reference worst-task was Q-A r30's eye 55.50 on the 88; on a new corpus the reference worst-task is to-be-measured on that corpus's centralized or locked-recipe anchor. Overlapping per-episode intervals are carded, not broken (§7.2).

Hardware parallelism is not this arm. If wall-clock concurrency is the question, the arms are `max-parallelism` values, and the only sourced point is 1. Further values are to-be-derived from the machine's admission limits. The metric is then round-time and whether the 88-pool score moves at all. A score change means the parallelism arm is not a pure systems arm.

---

## 3. When new clients join with local data, how do we check preservation vs forgetting?

**(i) Evidence.** Silent on joins. No cell added a client after round 0. The client table is a fixed five-entry config. There is no frozen prior-client eval taken before and after a join.

The nearest filed curves are same-client continued training, and they are confounded:

- EXT-MATCHED kept the same five clients and the same recipe, stretched the cosine horizon from 3,000 to 15,000, and was scored every 50 rounds. Pool: 34.4316, 32.6089, 32.6312, 32.2948. Every per-task mean at round 200 is higher than S1-K25-QA's finished per-task means (block 32.17 vs 27.63, cable 37.74 vs 36.71, eye 39.02 vs 33.05, ring 27.76 vs 25.59, tool 27.50 vs 25.12). Derived step count at the scored checkpoint: 200 × 25 = 5,000 of the registered 15,000. The log calls rounds 50–150 mid-schedule for that reason. This is not a forgetting measurement of a new client. Rounds 201–215 were banked and never scored.
- Within a simultaneous round, per-task means move in opposite directions across recipes (question 7). That shows task interference inside one shared model. It does not say whether a newly admitted client's update caused it.
- The eval noise floor on one seat was 0.00 for a bit-identical rescore (EXT_EVAL_LOG, round 50 twice, 88/88 identical). The cross-device delta on the same S1-K25-QA checkpoint was −0.0348. The 2026-12-03 deterministic-checks note in the progress log says that eval-determinism margin must not gate a training comparison. Training-seed variance was never measured.

**(ii) Experiment.** No new coefficient.

Protocol. Order the five existing task-clients in an order to-be-ruled (the files contain no arrival order). Phase A trains the locked recipe on a proper subset. Phase B adds exactly one held-out client, training only on that client's own episode list (the census counts above). The control is the already-trained simultaneous five-client model at the same per-node step budget.

Check, which is the whole measurement: on the checkpoint immediately before the join and the checkpoint immediately after, score the identical prior-task slice of the 88 and the joining client's own slice. Slice sizes are the filed ones (18/20/20/20/10), not a new pool. Retention fails if the prior-slice mean rises. Acquisition is the drop on the joiner's slice. Report both, and the worst task. Do this at every subsequent join until all five are in.

Uncertainty: repeat at seeds 1000 and 1001. The retention call uses that paired seed spread, to-be-measured. The 0.00 rescore floor is the wrong margin.

Budget: this protocol has no registered class. Per-node steps should be B2 counted across the phases the client actually participates in, so a late joiner does not secretly train more steps than an early one. State that accounting in an amendment before launch. A B0 descriptive companion, not a substitute: score the banked per-round checkpoints of S1-K25-QA (the log records all 120 as present) on each task slice. That describes within-run regression under simultaneous training only.

---

## 4. How to stabilize incremental learning so new clients do not erase prior knowledge?

**(i) Evidence.** Silent on sequential stability. The methods that were registered against client drift, and what happened to them:

- More frequent averaging. On fixed simultaneous clients, lowering K from 100 to 25 lowered pool mean_err under both recipes. The fully retrained incumbent column is 35.51, 31.63, 30.24. The retrained Q-A points are K = 50 at 30.91 and K = 25 at 28.86; the K = 100 Q-A point is the artifact read. K = 25 is the best measured point on {25, 50, 100}. It is not an optimum: nothing below 25 was run, and the seed interval is unmeasured. This is simultaneous non-IID drift control, not an incremental-join method.
- FedProx μ was never isolated. Both recipes start at μ = 0.1 (D-4). The incumbent then halves μ every 10 rounds. There is no μ = 0 cell (PROGRESS_LOG, S2-COMP10 design entry: the μ value itself was never varied).
- Loss-based aggregation weights ran only inside the incumbent bundle. At the winning K, that bundle lost to example-count weights.
- SCAFFOLD (§3.4), TIES (§3.5), and AdamW carry vs per-round reset (§3.8) never ran. Carry was on in every finished cell, so its contribution is unpriced. The composed-cell note records the founder's statement that carry did not close the Q-A gap; the note also says no cell isolates carry.
- Step-decay vs cosine: zero completed reads.
- No rehearsal, replay, distillation, or parameter-regularizer arm exists in the registration or the runs.

EXT is the cautionary continued-training point: more steps of the winning recipe, under a re-registered horizon, did not hold the 28.86 and did not beat it at round 200. The founder cut it for lack of real progress (2026-12-03 ~12:22). Schedule stretch and true returns are not separated by that curve.

**(ii) Experiment.** Run the missing single-factor arms on the locked S1-K25-QA base, and cross them with the join protocol of question 3. One factor each.

- Base: the locked recipe, already measured for the simultaneous case.
- μ = 0, same weights, same K, same schedule. This is the missing FedProx control. μ = 0 is a sourced contrast (the registered μ is 0.1), not a new constant.
- SCAFFOLD layered on the base, as §3.4 already specified.
- TIES as a drop-in for averaging, as §3.5 already specified.
- Carry vs per-round optimizer reset, as §3.8 already specified, one cell each.
- For the join protocol only: a replay arm whose replay set is the previous clients' own training lists (already delimited), mixed at a ratio to-be-derived from a pilot on the B1 short budget and then frozen. Do not invent the ratio here. The no-replay join from question 3 is the control.

Metric: the question-3 pair (prior-slice delta, joiner-slice delta), plus pool mean and worst-task. An arm "stabilizes" only if the prior-slice mean does not rise beyond the seed-1000/1001 spread and the joiner-slice mean falls. Budget: B2 for each simultaneous arm; the join arms use the question-3 amendment. §7.3's second seed before a method is carried forward. Selecting the winner by pool mean alone repeats the failure mode the registration forbade (§6).

---

## 5. How to eval expanding knowledge with a stable regression detector whose work stays roughly constant?

**(i) Evidence.** The grid never grew the eval set, so it never tested this. The 88 was frozen before Stage 1 (90 minus ep489 and ep499) and every screening read scored all 88. Work was constant because the pool was constant.

What that full-pool read costs and how stable it is:

- Popos EXT scoring, 88 episodes: guard wall about 151–245 s; episode-wall sum about 131–214 s (EXT_EVAL_LOG). DGX S2-COMP10 scoring: launch 12:26:46, guard exit 12:29:02. Same harness, same plain mean.
- Rescore noise on the RTX 3090 was 0.00 (round 50 twice; the round-200 duplicate also matched 32.2948). Cross-device delta on one checkpoint was −0.0348 (desktop 28.8245 vs DGX 28.8593).
- The mean can hide the weak task. The registration requires the worst task every time. At K = 25 under the Q-A recipe the worst task flipped from eye to cable.
- Closed-loop PASS counts are a poor regression detector on this evidence. Dynamic range was 2 vs 1 vs 1, the lead is cap-dependent, 96 scenes never passed, and the battery was 300 judged episodes. Sub-label disagreements (44 of 295 timeouts) did not change verdict class, but the completion tally is too coarse to see a small regression.
- Random subsampling of a historic pool was not done. No growing pool was defined.

**(ii) Experiment.** B0. No training. Checkpoints already banked: centralized, S1-K25-QA round 120, S1-K25-INC round 120, EXT round 200, and the task slices of the 88.

Arms:

- Full 88, the study's method. This is the reference estimator.
- One stratified draw whose stratum sizes are the filed split: block 18, eye 20, ring 20, tool 20, cable 10. Total stays 88, so episode work matches the measured full-pool cost for as long as the historic pool is at least 88. Repeat the draw enough times to estimate the spread of this estimator on each fixed checkpoint. The repeat count is to-be-derived: stop when the running spread estimate stabilizes. Do not copy the 0.00 rescore floor into that count.
- As new certified episodes arrive, they enter a historic pool and do not enter the draw size. Draw size stays 18/20/20/20/10. The admission rule for a new episode is the existing certification rule; the count of future episodes is to-be-derived. If a new task appears, its stratum size is to-be-ruled before the first draw that includes it, or the worst-task report silently changes meaning.

Metric: for each checkpoint, the full-pool mean and worst-task, and the distribution of the stratified estimator. The stratified read is usable as a regression detector only where its draw-to-draw spread, to-be-measured, is small beside the gap the detector must notice. The gaps already on file (for example 28.86 vs 19.85, and the EXT steps of 1.82, 0.02, and 0.34) are the calibration examples. A detector that cannot resolve the 0.34 step is the wrong tool for a stop rule of the EXT kind.

The regression margin is the training uncertainty, not the 0.00 eval floor (PROGRESS_LOG, 2026-12-03 deterministic-checks note). Until seeds 1000 and 1001 exist, report the eval spread and refuse a training regression call. Keep closed-loop as a separate column (Amendment D). Do not convert a `mean_err` change into a completion claim: the offline order and the scene-level passes already diverge.

---

## 6. Pooled vs per-client preprocessor statistics (Muse addition)

**(i) Evidence.** Still open as an A/B. Every cell in this study used one pooled preprocessor rebuilt from the 239 training episodes only, hash-pinned, same hash at every client (PREREGISTRATION §1, §5.2; hygiene audit Q2, as-run hash matches the train-only rebuild). Stage-0 check 3 cleared a different claim: Q-A's clients all used the one pooled preprocessor, and cable's collapse was not a per-client-stats artifact. Flag B was hygiene: Q-A's pooled stats had included 10 held-out cable episodes' means and stds, identical across Q-A arms. The artifact reads, including S1-K100-QA, keep Q-A's preprocessor and are labelled as such. No paired rescore of one checkpoint under both stat sets is filed, so the numerical effect of Flag B on mean_err is unmeasured.

The 2026-12-02 audit states the scientific gap directly: pooled stats are a cross-client information flow, computed centrally before training, and a premise-clean construction needs per-client statistics. No per-client arm was trained. A design note the same day proposed one bridging arm (S1-K25-QA with statistics provenance as the only change) and recorded the trap that deleting the pooled path falls back to dataset-global stats, not per-client stats. The 2026-12-02 ~21:02 re-scope then mooted that old-data bridge and folded per-client stats into the Tier-2 build. That is a ruling, not a measurement. Scores under the two provenances are not directly comparable to each other (same design note).

**(ii) Experiment.** One factor. Arm Pooled: the locked S1-K25-QA config and the pinned train-239 preprocessor. Already measured if the corpus stays the 239. Arm Per-client: the same config, each client's statistics computed only from that client's episode list. Five hashes, gated, with the fallback trap closed so a missing path cannot silently become global stats.

Metric: 88-pool mean and worst-task, reported as two provenance families, not as one ladder. Budget: B2. Seeds 1000 and 1001. If the founder keeps the re-scope, run the same pair on Tier-2 and do not spend B2 on the old corpus; the corpus size is to-be-derived. Either way the arm is still unrun.

---

## 7. Aggregation method A/B: FedAvg / FedProx vs ADMM (Muse addition)

**(i) Evidence.** ADMM does not appear in any of the five records. The grid is silent on it.

What was compared is a bundle, and the registration says a single-variable split was not part of the study (R-1). Q-A is FedAvg by example count, plus fixed-μ FedProx at μ = 0.1, plus AdamW carry, plus one global cosine. The incumbent is dynamic μ (halving; the eval-trend factor inert because there is no server eval), plus dynamic per-round LR, plus loss-based weights. Q-A is not plain FedAvg (Stage-0 Flag A). There is no μ = 0 cell.

Single-seed pool means: at K = 25, Q-A 28.86 vs incumbent 30.24; at K = 50, 30.91 vs 31.63; at K = 100, incumbent 35.51 vs the Q-A artifact 36.40. The sign flips with K. At K = 25 the per-task signs also split. Q-A is better on eye (33.05 vs 39.17) and block (27.63 vs 29.41). The incumbent is better on cable (35.97 vs 36.71), ring (24.97 vs 25.59), and tool (24.47 vs 25.12). Derived from those filed task means and the filed composition (18/20/20/20/10), eye is the largest piece of the pool gap and block also favors Q-A; the other three tasks favor the incumbent. The pool win is real on the single seed and is not uniform. It is not an ADMM result, and it is not a clean FedProx-vs-FedAvg result.

SCAFFOLD and TIES, the registered alternative aggregators, did not run. The 2026-12-03 best-FL ruling then locked later training to the Q-A bundle. That chooses a bundle. It does not identify which term of the bundle mattered.

**(ii) Experiment.** On the K = 25, cosine, expert-scope, seed-1000 base, four arms, one factor each:

- The locked bundle, already measured (B0 for its existing score).
- Plain averaging by example count with μ = 0. Same LR, same carry. This separates FedProx from FedAvg.
- The incumbent's loss-based weights with μ fixed at 0.1 and the Q-A LR schedule. This separates weighting from μ dynamics.
- ADMM as a drop-in server method. The constraint form and the penalty are not in these records. Both are to-be-specified in an amendment before the arm exists. This leg does not fill them.

Metric: pool mean, worst-task, and the five task means, because the K = 25 bundle win already hides a task split. Budget: B2. Seed 1001 before a winner is named. Do not cross ADMM with a stats change or a client-count change in the same cell.

---

## 8. Contribution quality gating / bad-client detection for open federation (Muse addition)

**(i) Evidence.** Silent on open federation and on bad clients. The client set is a closed five-row table. No client was corrupted, relabelled, or held out as a quality probe. No rejection threshold was registered.

Two mechanisms are easy to misread as gates:

- The 5/5 rule is a liveness rule. It voided rounds when a fit failed (S2-COMP10's stale optimizer state; SC-FULLFT's dead actors). It does not score contribution quality. Under that rule a quality reject that drops a fit voids the round, so a gate cannot be added without amending §8.
- The incumbent's loss-based weight, `round(n_examples × clip(median/policy_loss, 0.5, 2.0))`, is a bounded reweight. It ran only inside the bundle, it was active (cell-status notes), and at K = 25 the bundle lost on the pool mean to uniform example-count weights. How far the clipped factors actually moved is in the per-round logs the registration required; those series are not transcribed in these five files. Unverifiable from this packet.

Per-round per-client policy losses exist as a class of record (a few medians are filed, such as S2-COMP10 round 10 median 0.2569, and SC-LORA64 round-1 ranges). They were not used to detect a bad client.

**(ii) Experiment.** First compute, do not train. From the retained per-round per-client `policy_loss` logs of the finished B2 cells, derive the empirical distribution of client loss relative to that round's median. The gate threshold comes from that distribution. It is to-be-derived, and it is not invented here. The clip [0.5, 2.0] is the only sourced bound; it can be the incumbent arm's bound, not necessarily the reject threshold.

Arms, locked recipe, K = 25, B2, after a one-line amendment that a rejected client does not void the round:

- Always aggregate 5/5. Already measured.
- Incumbent clip, isolated, μ and LR held at the Q-A values.
- Hard reject above the threshold derived above. If the reject leaves zero clients, the round voids; that fallback is the current §8 behaviour and should be counted, not hidden.

Bad-client condition: one of the five lists is replaced by a registered corruption. No corruption model is in these files. The class of corruption is to-be-ruled before launch (wrong-task labels on one client's own episodes is the natural class, because the episode lists are already task-pure; the fraction corrupted is to-be-ruled). Cable is the smallest list, so a single corrupted client is a larger share of the round there than on a 50-episode task; report the gated result separately for a corrupted cable client and a corrupted 50-episode client.

Metric: pool mean, worst-task, and the clean clients' task-slice means (the question-3 retention check). A gate that saves the pool mean by abandoning the corrupted client's task has not succeeded under the worst-task rule. Seeds 1000 and 1001.

---

## 9. Under what data conditions FL beats centralized at all (Muse addition)

**(i) Evidence.** Under the only condition tested, FL did not beat centralized, and the registered verdict cannot be issued.

The condition: one bench, 239 certified episodes, five task-disjoint simulated clients, shared SmolVLA, no server data, no personalization, expert scope, aggregate step-equivalents matched to centralized 15,000 at N = 5, screening seed 1000. In that cell, best FL is 28.86 against 19.85. Every other scored FL cell is worse. D-2's 10% relative band is not met (derived relative gap about 45%). T2 on the 88 was never taken, so the header definitions of FL BEATS CENTRALIZED and FL MATCHES CENTRALIZED are unavailable. GAP NARROWED requires the improvement over Q-A's FL read to exceed the seed interval. The single-seed drop from the artifact 36.40 to 28.86 is large, and the seed interval does not exist. Stage 3, which is where §8 would have stopped the study for lack of parity, never started.

Closed-loop does not reverse the pool ranking at the top, and it does not show a beat either: 2/100 vs 1/100 vs 1/100, tie if the cap is 30 s or 45 s, all passes in eye, and one scene where FL passed and centralized failed. Amendment D forbids conflating that with T1 or T2.

Two budget variants on the same data did not close the gap. EXT at 15,000 steps/node scored 32.29 at round 200, worse than the 3,000-step ancestor, horizon-confounded. S2-COMP10 at 250 steps scored 44.4335 and is not budget-matched. SC-LORA64 at 1,000 steps scored 41.53.

Conditions explicitly not tested, each of which could move the answer: a second bench, shared-spec operators, mixed or IID shards (ruled out), subtask or primitive labels, per-client statistics, personalization, μ = 0, any scope other than expert (full fine-tune void, LoRA not budget-matched to B2), a second seed. Q-A's 90-pool specialist range overlaps the centralized 19.99 on the 90 for some unnamed tasks. That is a different trainer (per-task full fine-tune), a different pool, and a different scope. It is not "FL beats centralized."

The 2026-12-03 best-FL-only ruling forbids new centralized training. A beat on any new corpus is undefined without a centralized anchor trained on that corpus. The progress log's reconciliation entry already flags that conflict and does not resolve it.

**(ii) Experiment.** A condition is a "beat" only under the registered definition: T1 strictly below that condition's centralized reference, and T2 within 5 points of centralized with no task regressing more than 5 points (D-3), read on §7.3 finalists at seeds 1000 and 1001. Screening mean_err does not issue the word.

Minimum condition grid, one axis moved at a time off the tested cell, locked recipe, B2, N fixed at the bench census from question 2 once that census exists:

- The tested cell, already measured. No retraining. Its missing pieces are B0-infeasible: T2 and seed 1001 require the confirmation protocol, which is a B2 rerun at seed 1001 plus the two-judge panel. That rerun is what would allow a verdict word on the condition already tested.
- Bench-equivalent partition (same spec, each operator's own collection) vs the tested task-partition. This is the audit's stated change of construction.
- Whole-task labels vs the subtask screen vs Tier-2 primitive labels (question 1).
- Pooled vs per-client stats (question 6), crossed with a beat claim only after the main effect is known.

Each new corpus carries its own centralized B2-equivalent anchor: 15,000 steps, same episodes pooled, same preprocessor provenance as that arm. That anchor contradicts the 2026-12-03 no-new-centralized ruling. Settle the contradiction by founder card before launch; otherwise the question stays open by policy rather than by evidence. Held-out size on a new corpus is to-be-derived by the same rule that made the 88 (certified pool minus the founder-excluded episodes). Closed-loop stays a third column with the cap sensitivity, and a closed-loop lead of 2 vs 1 is not a T1 or T2 beat.

---

## 10. Global model vs per-node personalization on a shared backbone (Muse addition)

**(i) Evidence.** Silent by ruling. PREREGISTRATION §1: personalization none; the only deliverable is one shared global model. No cell trained a local head, a local adapter, or a post-round fine-tune on one client's data. SC-LORA64 averaged B matrices into one global model. Its 41.53 is a global-model scope screen at B1, and under the founder's later bar it does not beat the K = 100 expert cells (35.51 / 36.40), which are B2. Those are different budget classes. Against SC-EXPERT at the same 1,000 steps (42.54), the logged improvement is about 1.0 absolute. Derived: that is well under D-6's ≥10% relative graduation bar. D-6 was not the bar the founder applied on 2026-12-03; both comparisons are in the record and they answer different questions. Neither is personalization.

The symptom personalization would target is visible and untested. At S1-K25-QA the task means run from tool 25.12 and ring 25.59 to eye 33.05 and cable 36.71, against a pool of 28.86. The shared model does not serve the five tasks equally. Q-A's specialist diagonal on the 90 shows separate per-task models can land inside 17.02–35.15, on a different scope, without a shared backbone. Closed-loop non-engagement of the FL globals is also a property of those global checkpoints, not a comparison against a personalized deploy.

**(ii) Experiment.** Amend §1 first. The registered deliverable is one global model; a personalized deploy is a different deliverable and cannot be slipped in as an eval trick.

Arms, shared backbone = the locked S1-K25-QA global (already banked at round 120):

- G: deploy that global to every client. Scores already filed, including per-task means. B0.
- L: from that checkpoint, each client continues on its own episode list only. Local budget is to-be-ruled. The sourced candidate classes are B1 (1,000 steps/node) and a fraction of B2; the fraction is to-be-ruled, not filled here. Same μ, same batch 32, no aggregation during the local phase.
- Do not use Q-A's specialists as arm L. Different scope, different pool, unknown step budget in these files.

Metric, per client: mean_err on that client's task slice of the 88, and mean_err on the other four slices. Personalization helps only if the client's own slice improves and the other slices, scored with that client's personalized weights, are reported rather than dropped. The global's other-slice means stay the control. Also report the model the client would actually deploy, which is no longer a single number for the pool. Worst-task across the five deployed models remains mandatory. Seeds 1000 and 1001 for the local phase. Closed-loop per family on G and on each L model, Amendment D budgets, or the engagement gap stays an offline story.

Budget class for L: the chosen sourced class above, stated in the amendment. The global phase is already paid.

---

**Cross-cuts that bind all ten.** Seed 1001 is unpaid, so nothing here is a confirmed finalist. T2 on the 88 is unpaid. The K = 100 Q-A number is an artifact read. EXT's round-200 comparison is 5,000 steps into a 15,000-step horizon against an ancestor that had finished its own horizon. The five "clients" are not five benches. ADMM, join order, per-client stats, corruption class, Tier-2 size, bench census, local-personalization budget, and any new parity threshold on a new corpus are not in these records and should stay blank until their named source produces them.
