# FL-GRID-20261128 — Preregistration — SIGNED / ACTIVE for Stage 1 (2026-11-28)

**Question in one sentence:** Under zk0's realistic federation — five clients, each holding exactly one task's data — can a federated configuration be found that matches or beats centralized pooled training of the same shared model on the same certified data?

> **Study:** FL-GRID-20261128 — A grid search over federated configurations (aggregation recipe, local-step slicing, schedule, drift correction, trainable scope) on the certified Study 001 data, against the Q-A centralized reference.
> **Registered by:** zk0 lane **Date:** 2026-11-28 **Founder signature:** APPROVED 2026-11-28 09:18 CT — the founder approved the grid plus the recommended defaults for D-1…D-9 by card (widget-a5c7e389) and authorized Stage 1 screens to start. All D-items are RESOLVED below with that source.
> **Launch gate (binding):** (a) signed ✓ (2026-11-28 09:18 CT); (b) Amendments A–C (§11) remain OPEN for the in-flight Grok/OpenCode/Cos consultations and do **not** block Stage 1 — founder direction 2026-11-28 09:18 CT (recorded in §12 as pre-launch entry P-1); they fold in as amendments for later stages when they land; (c) the §5 config-equivalence gate must pass for each arm before it launches.
> **Rule:** any change to §§1–8 after the first training run starts is a protocol amendment: appended to the deviation log (§12) with date and reason *before* the affected run, never retroactively.

**Targets, registered as two separate reads (they may not move together):**
- **T1 — trajectory-error parity/beat.** Screening metric: mean per-step L2 action error (mean_err) against ground truth on the held-out pool, computed by the Q-A eval harness (`eval_traj.py` lineage, metric code unchanged). Reference: the centralized checkpoint's mean_err **re-evaluated on this study's 88-episode pool** (§2.3). *Beat* = the FL cell's mean_err is below the reference. *Parity* = within **10% relative** of the 88-pool centralized reference **[RESOLVED: D-2, founder approval of recommended defaults, 2026-11-28]**.
- **T2 — judged-completion parity/beat.** Judged task completion on the held-out pool under the standing two-judge panel standard. Bar: **within 5 points of centralized, no task regressing more than 5 points** — the Study 001 precedent, carried unchanged [SOURCE: Study 001 registration bar, restated 2026-11-22] **[RESOLVED: D-3, founder approval of recommended defaults, 2026-11-28]**. The centralized T2 reference on the 88 is fixed at finalist stage from Q-A's per-episode panel records (single-leg label stays, per R-2), unless the founder cards a fresh two-judge read.

**Verdicts, defined up front:** the study ends in exactly one headline verdict —
- **FL BEATS CENTRALIZED** — a registered FL cell beats the reference on T1 *and* meets the T2 bar (both reads, finalist confirmation §7.3).
- **FL MATCHES CENTRALIZED** — a registered FL cell reaches T1 parity (per D-2) *and* meets the T2 bar, without beating T1.
- **GAP NARROWED, NOT CLOSED** — the best FL cell improves on Q-A's FL read (§2.2) beyond its seed interval but reaches neither parity target.
- **GAP STANDS** — no registered cell improves on Q-A's FL read beyond its seed interval. This is a reportable result, not a failed study (§9).

**Marking convention:** every value from a source carries its source; every free choice is **[OURS]**; every founder ruling is **[FOUNDER RULING 2026-11-28]**; every value only the founder can set is **[DECISION-NEEDED: D-n]** and is also listed in `OPEN-DECISIONS.md`. No other numbers appear. Where this draft needs a constant it cannot derive, it leaves the placeholder — it does not fill it.

---

## 1. Fixed setup (not variables)

| Element | Registered value | Provenance |
|---|---|---|
| Training data | Certified 239 episodes: block_stack 49, eye_drops_to_basket 50, ring_insert 50, tool_insert 50, cable_clip 40 | [SOURCE: certified census, Study 001 / Q-A lineage] |
| Held-out eval pool | **88 episodes** — the Q-A 90 minus ep489 and ep499 | [FOUNDER RULING 2026-11-28: ep489 + ep499 excluded from future evals] |
| Clients | 5, each holding **exactly one task's** training episodes | [FOUNDER RULING 2026-11-28: per-task clients are the realistic node-operator scenario; mixed/IID shard partitions are **out** — not a variable of this study] |
| Model | One shared SmolVLA, initialized from the pinned `lerobot/smolvla_base` snapshot (`5e8d12a6…`, as pinned in the Study 001 / Q-A lineage) | [SOURCE: Study 001 re-execution design record, 2026-11-21] |
| Personalization | None — one shared global model is the only deliverable | [FOUNDER RULING, standing] |
| Server-side training data | None — the server holds no training data; aggregation and scheduling only | [FOUNDER RULING, standing] |
| Sim twins / spec scenes | **Validators only** in this study — sim scenes may judge or gate checkpoints; no sim client contributes training updates | [FOUNDER RULING 2026-11-28] |
| Aggregation participation | All 5 clients in every round; any round aggregating fewer than 5/5 fits voids the run | [SOURCE: Study 001 registered round-completeness rule] |
| Scope fence | This study's target is simple path execution + simple instruction following on static, unoccluded, single-attempt tasks. Complex recovery, occlusions, and dynamic scene changes are out of scope for the driver phase; a reasoning/planning overlay is a deferred later phase, not part of this study. Claims from this study must not overreach beyond this fence | [FOUNDER RULING 2026-11-28 14:24–14:34 CT] |
| Instruction contract | The driver trains on whole-task instructions. Subtask segment labels are metadata only (a future annotation workstream, outside Stage 1); subtask-level instruction training is not part of this study | [FOUNDER RULING 2026-11-28 14:24–14:34 CT] |
| Preprocessor | One pooled preprocessor for all clients and all arms, **rebuilt from the training split only** (§5.2), hash pinned pre-launch | This study's disposition of Stage-0 Flag B (§10) |
| Batch size | 32 | [SOURCE: Q-A / Study 001 registered recipe] |
| Screening seed | 1000 (client seed = 1000 + client_id) | [SOURCE: Study 001 lineage precedent, G-5] |

## 2. Reference numbers (the bar, stated before any run)

### 2.1 Q-A reads on the 90-episode pool [SOURCE: Q-A eval records, 2026-11-27/28]

Trajectory error (mean_err over the pool; lower is better):

| Checkpoint | mean_err |
|---|---|
| Base (`smolvla_base`, untrained) | 101.89 |
| Centralized (expert-only, 15,000 steps) | **19.99** |
| FL round 10 | 43.90 |
| FL round 20 | 38.99 |
| FL round 30 | **36.26** |
| Specialists, own-task diagonal (range over 5 tasks) | 17.02 – 35.15 |

Judged completion (**single Muse judge leg — labelled as such wherever quoted; the Gemini leg is still pending**): centralized 71/90 · FL r30 27/90 · cable FL 0/10.

### 2.2 What Q-A's FL arm actually was [SOURCE: Stage-0 audit, 2026-11-28 — §10]

FedAvg aggregation **+ fixed-μ FedProx local objective (μ = 0.1, `fixed_fedprox`)** + AdamW carry (per-client local state files) + one global planned LR curve (warmup 100 steps → cosine to 2.5e-6 over a 3,000-step horizon, sampled at mid-round, constant within round). Per-client work: exactly 100 steps × batch 32 × 30 rounds = **3,000 steps/node**; aggregate 15,000 step-equivalents = the centralized arm's budget. Q-A's FL arm is therefore **not** a plain-FedAvg read, and no text from this study may describe it as one.

### 2.3 Re-basing the references onto the 88 (pre-flight, no training)

Before Stage 1, the Q-A checkpoints (base, centralized, FL r10/r20/r30) are re-evaluated with the unchanged harness on the 88-episode pool, and the centralized T2 reference is fixed per D-3. All parity/beat reads in this study are against the **88-pool references**, never against the 90-pool numbers in §2.1 (those are context, quoted only with their pool size attached).

## 3. Arms

All FL arms share §1's setup and §4's budget unless a cell's registration says otherwise. The screen is a phased factorial: the registered cells are fixed here; the execution order (§3.8) is an **[OURS]** ordering choice and does not change the cells.

### 3.1 Arm 1 — Incumbent recipe vs Q-A control (headline)

- **Incumbent:** the founder's dynamic FedProx recipe, with the shipped substrate's semantics [SOURCE: Study 001 re-execution design record, 2026-11-21, items G-2/G-3/G-4]:
  - **Dynamic μ:** the proximal coefficient follows the substrate's dynamic rule — halved every 10 rounds, with an eval-trend factor applied per the substrate code. Initial μ = **0.1** **[RESOLVED: D-4, founder approval of recommended defaults, 2026-11-28]** (the certified Study 001 configuration value; it also equals Q-A's fixed μ, so the incumbent-vs-control contrast isolates the dynamics, weighting, and LR handling).
  - **Dynamic LR scheduling:** server-computed per-round LR from the registered schedule curve, evaluated at the mid-round offset, flat within the round [SOURCE: G-4 adaptation lineage, as run in Q-A].
  - **Loss-based aggregation weighting:** client weight = round(n_examples × clip(median/policy_loss, 0.5, 2.0)), factors logged every round [SOURCE: G-3].
- **Control:** the Q-A configuration exactly as run (§2.2) — fixed μ = 0.1, FedAvg (example-count) aggregation weighting, AdamW carry, planned cosine curve. Its K = 100 cell is read from Q-A artifacts re-evaluated on the 88 (§2.3); it is not re-trained.
- **Attribution note (registered):** incumbent-vs-control is a *recipe-level* contrast — μ dynamics, LR handling, and aggregation weighting differ together, as they do in the founder's shipped system. A single-variable decomposition is **not** part of this registration; if wanted, it enters by amendment.

### 3.2 Arm 2 — Re-slicing (headline)

Local steps per round K ∈ {25, 50, 100} at a fixed 3,000 steps/node → rounds = {120, 60, 30}. Crossed with both configurations of §3.1 (Q-A control, incumbent). K is the study's highest-conviction axis [triple support: founder's recorded drift principle, 2026-11-14; deep-research ranking, 2026-11-28; Stage-0 audit's exact 100-step baseline].

### 3.3 Arm 3 — LR schedule shape (headline, crossed with K)

Schedule shape over the full horizon: **cosine** (the Q-A as-run shape) vs **step decay**. Warmup happens **once**, at the start of the run, never per round. Crossed with K ∈ {25, 50, 100} on both §3.1 configurations. (The Stage-0 audit established that Q-A already ran a planned global decay; the live variables of this arm are therefore *shape* and *horizon registration*, not decay-vs-none.)

### 3.4 Arm 4 — SCAFFOLD (headline)

Control-variate drift correction with stateful clients, layered on the best configuration emerging from §§3.1–3.3 (selection per §7.2). All other elements of that configuration are held identical, so the cell reads SCAFFOLD's contribution against its own base configuration.

### 3.5 Arm 5 — TIES aggregation (headline)

Sign-conflict-aware server aggregation (trim small updates, resolve sign conflicts, average agreeing signs) as a **drop-in replacement for plain averaging**; clients, local objective, and schedule unchanged from the best §§3.1–3.3 configuration. Server-side only.

### 3.6 Arm 6 — Scope screen (one screen, three cells)

Trainable-scope cells, run as **short runs** on trajectory error [FOUNDER RULING 2026-11-28: one screen, all three cells; no cell is a headline arm unless the screen clearly moves the number]:
1. **Expert-only, full rank** (control) — the Q-A scope: action-expert subset, 155 tensors / 99,880,992 params [SOURCE: Study 001 re-execution design record, 2026-11-21].
2. **Full fine-tune** — the Q-A specialists' scope (untested in our FL program). Census corrected by §12 entry V-3: 489 trainable tensors / 392,904,096 params (11 frozen), not the full 500-tensor state.
3. **LoRA on the full unfrozen model** (founder's variant) — adapters across the whole model in **frozen-A + train-B** form, so federated averaging of the factors is well-defined. Rank = **64** **[RESOLVED: D-7, founder approval of recommended defaults, 2026-11-28]**.

Short-run length = **1,000 steps/node** per cell **[RESOLVED: D-5, founder approval of recommended defaults, 2026-11-28]**. Graduation rule: a cell graduates iff its mean_err improves **≥10% relative** over the scope-screen control cell (cell 1 at the same 1,000 steps/node) **AND** its worst-task mean_err does not regress vs that control **[RESOLVED: D-6, founder approval of recommended defaults, 2026-11-28]**. A graduated cell re-runs at the full 3,000 steps/node under §7.3 finalist confirmation.

### 3.7 Arm 7 — Rounds extension (headline, on the best screened configuration)

+10 rounds, then +20 rounds, then to-plateau, applied to the best screened configuration (§7.2). **Hard rule [Stage-0 audit constraint]:** the LR horizon is re-registered to the extended total step count *in the same config* — extra rounds never train at the exhausted schedule's floor. Extension steps = added rounds × that configuration's K; horizon = total steps/node after extension. Plateau definition: **two consecutive 10-round blocks each improving mean trajectory error by <2% relative** **[RESOLVED: D-1, founder approval of recommended defaults, 2026-11-28]**.

### 3.8 Arm 8 — Carry vs reset (minor ablation, demoted)

AdamW carry (Q-A mechanism, §10) vs per-round optimizer reset, on the best screened configuration, one cell each. Registered as minor: the Stage-0 audit found the carry mechanism clean, so this ablation is not a headline suspect and runs last.

### 3.9 Execution order [OURS]

Stage 0 pre-flight (§5) → Stage 1: §§3.1–3.2 cells at cosine (K × configuration; the K = 100 control cell is an artifact read) → Stage 2: §3.3 step-shape cells → Stage 3: §§3.4–3.5 layers → Stage 4: §3.6 scope screen (may run in parallel with Stages 2–3; it shares no configuration with them) → Stage 5: §3.7 extension → Stage 6: §3.8 ablation → §7.3 finalist confirmation. If the compute envelope (D-8) cannot cover a stage, that stage is truncated only by founder card, recorded in §12 — never silently.

## 4. Budget accounting (binding)

The unit of account is the **optimizer step at batch 32**, with views = 3 cameras (top/front/wrist) per sample.

| Quantity | Value | Derivation |
|---|---|---|
| Per-node budget (full cell) | 3,000 steps | = Q-A per-node budget [SOURCE: §2.2] |
| Aggregate per full FL cell | 15,000 steps | 5 nodes × 3,000 |
| Centralized reference budget | 15,000 steps | [SOURCE: Q-A] — aggregate-matched by construction |
| Samples seen per full cell | 480,000 | 15,000 × 32 |
| Images seen per full cell | 1,440,000 | 480,000 × 3 views |
| Re-sliced cells | 3,000 steps/node at K ∈ {25, 50, 100} → {120, 60, 30} rounds | §3.2 — total steps invariant under slicing |
| Extension cells | + (added rounds × K) steps/node, horizon re-registered | §3.7 |

No cell may exceed its registered step count; a cell that trains more steps than registered is a deviation (§12), not a result. Screening cells are full-budget in steps (the screen is the *metric* — trajectory error without judging — not a reduced budget), except §3.6's registered short runs.

**Honest cost [ESTIMATE from sourced rates]:** at the Study 001 realized ≈2.05 s/step and planning ≈2.47 s/step [SOURCE: 2026-11-21 design record], one full cell ≈ 8.5–10.3 DGX-hours of fits. Stages 1–2 are 11 new full cells ≈ 95–115 DGX-hours; Stage 3 adds 2 cells; Stage 5 up to +20 rounds on one configuration; finalist confirmation multiplies the winning cell by its seed count (D-8 = 2 seeds). **Stages 1–2 envelope ≈115 DGX-hours [RESOLVED: D-8, founder approval of recommended defaults, 2026-11-28]** — consumption is tracked against this envelope in the study progress log; the §8 envelope rule applies to it.

## 5. Config-equivalence gate (pre-launch, per arm — binding)

No arm launches until an independent checker (not the arm's builder) verifies, from the arm's actual config files, **all** of:

1. Base snapshot hash = the pinned snapshot (§1); initial weights identical across arms.
2. Trained-tensor census identical across FL arms, except where §3.6 registers a scope difference — and there, exactly the registered difference.
3. Preprocessor = the §5.2 pooled stats; stats hash == the pinned hash (§5.2), at every client.
4. Data wiring: each client's episode list = exactly its own task's 239-split episodes; no held-out episode in any training list; pooled-stats membership = training split only.
5. Budget: registered steps × batch × views == §4 for that cell.
6. **Horizon registration:** the LR schedule's registered horizon == the cell's total steps/node (the Stage-0 audit constraint; an extension cell whose horizon was not re-registered fails this gate by definition).
7. Optimizer-state handling == the cell's registration (carry / reset / SCAFFOLD state), including the §10 Flag-C loader fix wherever a resume path exists.
8. Seed registration == §1 / §7.3.

A failed gate stops the launch; the failure and its fix are recorded in §12 before any re-attempt.

### 5.1 Full-path smoke (standing rule, adopted)

Before the first full cell: a miniature end-to-end run of the full path (train → aggregate → checkpoint → eval) with every production code path enabled, plus a **kill-and-resume drill** on any code path this study will use for resumption. The smoke manifest is filed with the run records.

### 5.2 Pooled stats rebuild (disposition of Stage-0 Flag B)

Q-A's pooled statistics were computed over Study 001's union-250 pool, which includes 10 held-out cable episodes' action/state statistics (means/stds only, identical across all Q-A arms — a hygiene item, not an FL confound [SOURCE: Stage-0 audit Flag B]). **This study rebuilds the pooled preprocessor from the 239-episode training split only**, before Stage 1; the resulting stats hash is pinned here by amendment-free pre-launch record (the hash value is written into the run manifest and §12's pre-launch entries — it is a measurement, not a choice). All arms, including the §2.3 reference re-evaluations' *training* comparisons, use §1's registered preprocessor handling; the Q-A artifact reads of §2.3 keep Q-A's own preprocessor, as-run, and are labelled accordingly.

## 6. Metrics

- **Screening metric (all cells):** trajectory mean_err on the 88-episode held-out pool, computed with the unchanged Q-A harness. **Every cell reports the pool mean AND the worst-task mean** (the task with the highest per-task mean_err) — a cell is never summarized by its mean alone [FOUNDER RULING 2026-11-28, actionable insight #5: the weakest task must not hide inside the average].
- **Finalist metric (in addition):** judged completion on the 88 under the standing two-judge panel standard (unanimity, full-parity judge inputs), reported pooled and per task.
- **Training-side records (every cell):** per-round per-client policy losses, aggregation weights actually applied (including §3.1's dynamic factors), LR actually applied per round, μ actually applied per round (incumbent cells), and the full config as run. A cell whose as-run config differs from its registration is a deviation (§12), and its reads are labelled as-run.

## 7. Selection rules (binding)

### 7.1 Targets

T1 and T2 as defined in the header block. The T1 reference and T2 reference are the §2.3 88-pool values, fixed before Stage 1 and recorded in §12's pre-launch entries.

### 7.2 "Best screened configuration"

The configuration carried into §§3.4, 3.5, 3.7, 3.8 is the screened cell with the lowest pool mean_err, subject to the worst-task guard: **a cell whose worst-task mean_err is >10% relative worse than Q-A r30's worst-task mean_err (re-based on the 88, §2.3) is not carried** **[RESOLVED: D-9, founder approval of recommended defaults, 2026-11-28]**. If two cells' mean_err intervals (across the screening seed's per-episode distribution) overlap, both are carried and the founder is carded — the study does not break ties silently.

### 7.3 Finalist confirmation

The **top-2 cells** overall advance to confirmation **[RESOLVED: D-9, founder approval of recommended defaults, 2026-11-28]**, subject to the §7.2 worst-task guard (a guarded-out cell does not advance; the next cell takes its place): re-run at full budget at **2 seeds** (1000, 1001, per §1 precedent) **[RESOLVED: D-8, founder approval of recommended defaults, 2026-11-28]**, then judged per §6. A verdict (§ header) is read only from confirmed finalists, never from screening cells.

### 7.4 Scope-screen graduation

Per D-6. A scope cell that does not graduate is reported as screened-and-not-graduated, with its numbers — it is not deleted from the record.

## 8. Stopping rules (binding)

- **Cell level:** a cell runs its registered rounds to completion. Non-finite loss or a round aggregating < 5/5 fits aborts the cell; the abort is recorded and the cell is reported as aborted, not silently re-run (a re-run is a §12 deviation with reason).
- **Extension level:** §3.7 proceeds +10 → +20 → to-plateau strictly in that order, re-reading trajectory error after each step; it stops early only at the D-1 plateau or by founder card.
- **Study level:** if no cell reaches the T1 parity band after Stage 3, the study **reports that result** (§9) and stops. Extending the grid beyond the registered cells — new knobs, new ranges — is an amendment (§12), never an in-flight decision.
- **Envelope level:** if the D-8 envelope is exhausted mid-stage, work stops at the current stage boundary and the founder is carded with the state of the grid. Partial stages are reported as partial.

## 9. Reporting commitments

Adopted from the house pattern (BENCH-002 §7):
- Results are reported **whatever they show** — including GAP STANDS; the report leads with the one-sentence verdict, then the numbers, then the per-task reads.
- Every figure carries its count, checkpoint hash, dataset/stats hash, and run manifest ID. Per-round logs for every cell are retained and listed.
- Screening reads (trajectory error) and judged reads are **never conflated** in any sentence, table, or headline; single-leg judged numbers are never quoted without their label.
- No public claim (Signal, blog, model card, white paper) is made from these results before independent verification is filed (§10.2).

## 10. Integrity — Stage-0 audit of Q-A (incorporated by reference, summarized)

[SOURCE: Stage-0 audit of the Q-A federated run, 2026-11-28, read-only, four checks.]

### 10.1 Verdicts

| # | Check | Verdict |
|---|---|---|
| 1 | LR warmup/schedule restart per round | **CLEARED** — one global planned curve, continuous across Q-A's resume; no per-round restart |
| 2 | AdamW state across the averaging boundary | **CLEARED** — local state files, loaded every round, no hidden reset; moment staleness against post-average weights is inherent to the registered carry design |
| 3 | Per-client vs pooled normalization stats | **CLEARED** — all clients used the one pooled preprocessor (D-9 hash `a0455b5b…`); cable's collapse is not a stats artifact |
| 4 | Steps-vs-epochs accounting | **CLEARED** — exactly 100 steps × batch 32 per client per round; cable did equal steps and cycled its data most |

Consequence registered: the Q-A gap (36.26 vs 19.99 on the 90) is **not** explained by pipeline defects in these four classes; it is treated in this study as a federation effect under the Q-A configuration.

### 10.2 Flags and their dispositions in this study

- **Flag A — Q-A ≠ plain FedAvg.** Disposition: §2.2's precise description is the only authorized description of Q-A's FL arm in this study's documents; §3.1's control is that configuration.
- **Flag B — pooled stats pool included held-out statistics.** Disposition: §5.2 train-only rebuild + hash pin.
- **Flag C — optimizer-state loader lacks a round/identity check.** Disposition: the loader is fixed to verify round and client identity before any run in this study that can resume; the fix is verified by the §5.1 kill-and-resume drill. No resume-style run launches on the unfixed loader.

### 10.3 Independent verification (staged; builder ≠ verifier)

1. **Data stage:** an independent agent re-derives the 239/88 splits from the certified census, verifies the §5.2 stats pool membership (training split only) and the pinned hash.
2. **Training stage:** an independent agent audits every cell's manifest against §§3–5 (config as run, budget arithmetic, horizon registration, per-client data hashes).
3. **Evaluation stage:** an independent agent re-derives every reported mean_err from the per-episode records and re-applies §§7–8 to the recounted numbers; judged reads are re-derived from the panel records.
4. **Filing:** each stage's certification (or corrections) is filed to the Verification Desk as it completes; the final claim set is sealed to its exact input set.

## 11. Amendment slots (pending consultations — open, non-blocking for Stage 1 per P-1)

### Amendment A: Gemini Neon XHigh consultation (pending)

*PENDING — empty at registration. Per founder direction 2026-11-28 09:18 CT (§12 entry P-1), this slot does not block Stage 1; its content folds in as an amendment for later stages when it lands.*

### Amendment B: Claude Opus 5.5 consultation (pending)

*PENDING — empty at registration. Same disposition as Amendment A (P-1).*

### Amendment C: Grok fleet / Cos input (pending)

*PENDING — empty at registration. Same disposition as Amendment A (P-1).*

### Amendment D: Closed-loop checkpoint eval leg (founder ruling, 2026-11-28 12:28 CT)

*ADOPTED at ruling, non-blocking for Stage 1 (screens are trajectory-error reads; this leg attaches at finalist confirmation).* The founder ruled that trained checkpoints must also be pass/fail tested **closed-loop in sim scenes — twin and spec scenes per task** — because the offline judged-completion proxy never has a checkpoint drive a scene, and closed-loop runs on scene variations are the generalization test. Disposition for this study: the §7.3 finalists (both seeds, §6 finalist metric) additionally receive the closed-loop leg defined in the sim-verification protocol SSOT **§7.5** (policy drives through its own declared interface; physics end-state + gripper-release standard; two-judge panel on the full replay for certification-grade reads; every replay founder-reviewable). Closed-loop reads are reported per checkpoint × per task, split twin vs spec, and are never conflated with the §6 screening or judged-completion numbers (§9 discipline unchanged). Scene availability gates coverage, not the obligation: finalists run on every scene usable at confirmation time (certified twins first; provisional/spec scenes labelled with their status), and uncovered task families are reported as uncovered with their blocker.

## 12. Deviation log

Pre-registered design decisions that depart from a naive reading (accepted at registration):

| # | Decision | Reason |
|---|---|---|
| R-1 | The §3.1 contrast is recipe-level (μ dynamics + LR handling + weighting together) | That is the founder's shipped system as a whole; single-variable decomposition was not ruled into this study |
| R-2 | Q-A's judged numbers are quoted only as single-leg, and the T2 reference is fixed per D-3 before Stage 1 | The Q-A Gemini leg is still pending; this study does not silently upgrade single-leg reads |
| R-3 | References are re-based onto the 88-episode pool (§2.3) | Founder ruling 2026-11-28 excluding ep489/ep499 from future evals; 90-pool numbers are context only |
| R-4 | Screening cells run full step budgets; only §3.6 runs short | The screen's economy is the metric (no judging), per the founder's staging direction; honest cost is stated in §4 |

Pre-launch entries:

| # | Date | Entry | Reason |
|---|---|---|---|
| P-1 | 2026-11-28 | Amendments A–C (§11) do not block Stage 1; Stage 1 launched with consultations in flight | Founder approval 2026-11-28 09:18 CT (card widget-a5c7e389): grid + recommended defaults approved, Stage 1 screens authorized; consultations (Grok/OpenCode/Cos) fold in as amendments for later stages |
| P-2 | 2026-11-28 | D-1…D-9 resolved to the recommended defaults (§§ header, 3.1, 3.6, 3.7, 4, 7.2, 7.3) | Same founder approval, 2026-11-28 09:18 CT |

New deviations (blank — append only, with date + reason, **before** the affected run):

| # | Date | Deviation | Reason |
|---|---|---|---|
| V-1 | 2026-11-28 | **Incumbent dynamic-μ semantics clarified (§3.1):** μ executes per the substrate code path — halved every 10 rounds from μ0 = 0.1; the eval-trend factor applies per that same code *when server eval losses exist*. This study configures no server eval (§1: the server holds no data; the 88-pool stays a clean, non-adaptive read), so the trend factor is inert by the code's own precondition, not by removal. Executed incumbent = dynamic μ (halving) + dynamic per-round LR + loss-based weighting | Package A code audit of the study copy: `compute_fedprox_parameters` branches — the trend path (×0.8/1.0/1.1 on initial μ) requires ≥3 server eval losses; the Q-A lineage config produces none (`eval-frequency = 31`, no server dataset). Recorded before any incumbent cell runs |
| V-2 | 2026-11-28 | **Step-decay shape parameterized (§3.3 left the parameters open):** one-time warmup identical to the cosine arm; then 4 equal-length segments over the horizon, LR_i = peak × (floor/peak)^(i/3) for segment i = 0..3 (peak 1e-4, floor 2.5e-6); same mid-round sampling and flat-within-round mechanics as the cosine arm | No step-decay exists in the substrate (Package A audit: `lr_schedule.py` is warmup+cosine only). This is the canonical step counterpart matching the cosine arm's endpoints, so shape is the only difference between the §3.3 cells. Recorded before any step cell runs; mirrored in the run home's `gate/STEP_SHAPE_APPROVED` |
| V-3 | 2026-11-28 | **§3.6 cell 2 (SC-FULLFT) census corrected:** 489 trainable tensors / 392,904,096 params, 11 tensors frozen (last VLM text layer, final norm, `lm_head`) — the Q-A specialists' as-run scope — replacing the registration's "the full 500-tensor state trains" phrasing | Package A census audit: the library full-fine-tune configuration the specialists actually ran trains 489 of 500 tensors; the registration's own intent clause ("the Q-A specialists' scope") governs over its census phrasing. The §5 gate check 2 for this cell uses the 489 census. Recorded before the cell runs |
| V-4 | 2026-11-28 | **§3.6 cell 3 (SC-LORA64) adapter scope clarified:** the frozen-A + train-B form trains **only** the B matrices; the 33 `lm_expert` LayerNorm weights the adapter wrapper left trainable are frozen as part of the base | Package D census measurement (`manifests/lora_census.json`): 303 adapters, A identical across loads, but `only_b_trainable` false due to 33 LayerNorm weights. The registered form defines averaging on B alone; trainable norms would silently widen the cell's scope. Recorded before the cell runs |
| X-1 | 2026-12-01 | **Execution deviation — SC-FULLFT aborted at round 3 (0/5 fits, §8 abort fired correctly); segment 2 ran under a lowered guard memory floor.** Record: segment 1 (standard guard, 28 GB floor) completed round 1, then the guard SIGSTOPped the job at MemAvailable 27,727 MB vs the 28,000 MB floor (2026-12-01 07:05); the stopped job held its memory, the floor never cleared, and the process exited 143 (SIGTERM, sender not identified in available logs) at 07:38 with only `checkpoint_round_1` written. The builder resumed as segment 2 (07:40, from `checkpoint_round_1`, `round_offset=1`) with `JOB_GUARD_MEM_FLOOR_MB=16000` — **below the founder's 28 GB DGX memory floor, changed without a coordinator ruling**. Segment 2 completed round 2 (08:26); in round 3 all five client actors died by SIGTERM at 08:27 (MemAvailable 24,699 MB at 08:27:08 — below the 28 GB floor and below earlyoom's ~25 GiB SIGTERM region; sender not identified in available logs; earlyoom is the consistent but unverified explanation). The cell is VOID under §8, not a merit result. The lowered floor did not alter any training mathematics; it removed a pause protection | Full-FT's memory demand plus co-tenant load crossed the box's memory lines. The builder stopped the series and held for coordinator word, per §8. Coordinator ruling X-2 governs the recovery |
| X-2 | 2026-12-01 | **Coordinator ruling — SC-FULLFT recovery + standing guard discipline + remaining order.** (1) SC-FULLFT resumes from `checkpoint_round_2` (`round_offset=2`, 8 rounds remaining) under the **standard guard configuration — no floor or safety-parameter overrides** — launched while box headroom is high (112 GB MemAvailable at ruling time). If it aborts again on the memory wall, the cell is recorded environment-blocked and is not re-attempted inside Stage 1; the scope screen is then reported with the FULLFT cell void. (2) **No guard safety-parameter override (memory floor, util ceiling, thermal) without a written coordinator ruling recorded in this register first** — standing instruction to the builder. (3) Remaining series order follows the founder's 2026-11-28 22:52 reprioritization for the cells not yet run: SC-LORA64 → S2 K=100 step pair → S2 K=50 step pair → S2 K=25 step pair, with the founder's 22:50 trim order applied at the envelope boundary (trim K25 step pair first, then S2-K50-QA-STEP, then S2-K50-INC-STEP; each trim recorded in the progress log when it fires). Note: the cells already run followed the original §3.9 order (the 22:50/22:52 rulings reached the DGX copy of this document after the series had advanced); no protected cell was displaced by that order difference. (4) The aborted segments' fit time (~2.1 h) counts toward the D-8 envelope | The scope screen is protected under the founder's envelope ruling (all three cells), so the FULLFT cell is completed if the environment permits; the recovery changes no training parameter — resume state, config, and trajectory continue from the round-2 checkpoint |
| X-3 | 2026-12-01 | **SC-FULLFT determined ENVIRONMENT-BLOCKED; cell VOID; scope screen reports the FULLFT cell as void.** The X-2 resume (from `checkpoint_round_2`, standard guard, launch headroom 114,397 MB MemAvailable) was guard-STOPped twice in its first round (round 3 of the cell): once on the util ceiling (rolling GPU avg 71%), once on the memory floor (MemAvailable 27,655 MB vs the 28,000 MB floor, 09:27:31), and the job exited rc=143 at 09:33:49 while stopped, never resuming. The cell's own allocations drove MemAvailable from ~114 GB at launch through the founder's 28 GB floor inside one round — on the Spark's unified-memory architecture the full fine-tune's training footprint does not fit this box's memory envelope alongside the floor. (Sender of the final SIGTERM is not identified in available logs; the abort is on the memory wall by the guard's own STOP record, which is what X-2's condition names.) Per X-2, no further Stage 1 re-attempt. D-6 scope graduation is judged on the cells that ran (SC-EXPERT control vs SC-LORA64); any future FULLFT attempt needs its own ruling (e.g., a memory-reduced configuration or an emptier box), outside this Stage 1 execution | X-2 pre-committed this determination and its condition; the resume attempt satisfied it (second abort, memory wall, standard guard, high launch headroom) |
| X-4 | 2026-12-01 | **Builder-apparatus interference discovered; coordinator stands down from driving SC-LORA64; the apparatus's fresh run is the cell's live run, under observation.** Facts: the (weekly-limit-dead) builder had pre-armed watcher/recovery scripts in the run home (`logs/watch_*.sh`, launch-guardian outputs). They ran the 09:40–09:56 LORA64 plumbing probes (the first wedged and was terminated by the coordinator — see progress log), resumed SC-LORA64 from the coordinator run's round-1 checkpoint as "SEG2" at 12:49 (quiet exit rc=0 within ~7 min, no rounds completed), then launched a **fresh full SC-LORA64 at 12:56** (output `2026-12-01_12-56-08`), which is live and guard-cycling normally. The apparatus's launches set the guard memory floor to **16000 MB via `dgx-fl-env.sh` in the run home ("floor of record")** — the same override class as X-1, contradicting X-2's standing instruction; it does not alter training mathematics. The coordinator's own 11:08 standard-guard run completed round 1 (49 min) and stalled in round 2's client phase from 12:31 (log silence, 0% GPU — consistent with a guard STOP that the overwritten guard log can no longer confirm or deny; the run's processes vanished when the apparatus relaunched into the same rundir). **Coordinator decision:** do not fight the apparatus — no competing launches for this cell; the live fresh run's result, if it completes and evals, is accepted into the screen table only after the coordinator's independent verification of its eval records; the floor deviation is recorded here and flagged to the parent (the apparatus's operator is not identifiable from the box: the Grok session remains at its weekly-limit menu). Before any step-cell launch, the coordinator will re-check for apparatus activity; if the apparatus drives them, the coordinator observes and verifies rather than duplicating | Two uncoordinated drivers on one rundir cause optimizer-state collisions and lock contention (the Flag-C checker exists precisely to catch the resulting corruption); the registered cell/config is identical under either driver, so the scientific read is preserved by letting one driver finish |
| X-5 | 2026-12-01 | **ROOT CAUSE FOUND for the scope-cell kills; SC-LORA64 determined ENVIRONMENT-BLOCKED pending a named external fix; floor-ruling reconciliation recorded.** Evidence chain (all read at source 2026-12-01 ~14:50–15:00 CT): (1) the fresh SC-LORA64 run's Ray driver log records its client actor's death at 14:24:13 as "The process receives a SIGTERM", exit code 1, not OOM; the run then exited rc=0 (the simulation-thread swallow), so the "live run" the coordinator monitored after 14:24 was already dead. (2) The fleet caretaker's own alert (<home>/fleet/alerts/20261201T141534-computer-care-memfloor.json, 14:15:34, "Alert only, nothing killed") snapshots MemAvailable at 27.1 GB and falling, with the LORA64 tree holding ~50 GB RSS (flower-simulation 33.4 GB + ClientApp actor 16.7 GB). (3) **The live earlyoom process (pid 1619, up since Nov 26) still runs the OLD thresholds `-M 26214400,23068672` (SIGTERM at 25 GiB / SIGKILL at 22 GiB MemAvailable) with a `--prefer` pattern that targets python processes.** The founder's 2026-12-01 09:26 CT re-alignment (SIGTERM 14 GiB / SIGKILL 12 GiB, just below the 16 GB guard floor) was asked of Cos at 09:27 CT and, per the live process args, **has not been applied**. Mechanism: scope cells (FULLFT, LORA64) pin MemAvailable in the mid-20s GiB during rounds; earlyoom SIGTERMs the largest python process — the Flower client actor — before the job guard's floor is reached; the server exits rc=0 and masks the kill. This mechanism retro-explains FULLFT seg2's 08:27 five-client SIGTERM (MemAvailable 24,699 MB, below the 25 GiB line) — X-1's "consistent but unverified" earlyoom note is now verified as a mechanism class (FULLFT's X-3 determination stands on its own guard-wall record). Two full SC-LORA64 attempts (coordinator 11:08, apparatus fresh 12:56) died identically in round 2; a third attempt without the fix is predictable waste. **Determination: SC-LORA64 is ENVIRONMENT-BLOCKED, completable immediately once the founder-ruled earlyoom re-alignment is applied (Cos, asked 2026-12-01 09:27 CT); no further Stage 1 attempt until then. The scope screen will report FULLFT void (X-3) and LORA64 blocked-by-named-cause; D-6 graduation is judged on the cells that could run, with this cause stated.** The six step cells use the expert scope/shape of the six completed cosine cells, whose residency never approached the line under the same earlyoom — they proceed. **Floor reconciliation:** the founder ruled at 07:35 CT today (MEMORY.md) that the DGX MemAvailable floor is **16 GB**, superseding the 28 GB premise under which X-1/X-2 were written; the apparatus's 16000 MB floor (dgx-fl-env.sh) is therefore the floor of record, and the X-1 "deviation" framing is superseded by that ruling (X-1/X-2 stand as written for the record; this entry reconciles them). The remaining live hazard is solely earlyoom's stale thresholds sitting ABOVE the 16 GB floor | Verify-before-asserting: the kill mechanism is now read from the killer's own live configuration and the victim's own death record, not inferred from timing; retrying into a verified wall burns the hard-capped envelope |
| X-6 | 2026-12-02 | **Correction to X-5's step-cell exemption + mitigation plan.** S2-K100-QA-STEP was killed identically at 2026-12-02 00:23 CT (round 26 of 30; client actor SIGTERM per its Ray driver log; run exited rc=0): the fleet caretaker's 00:17:34 alert snapshots MemAvailable at 27.5 GB with the run's tree at ~52 GB RSS plus another tenant's fresh ~11 GB of python processes — the dip across earlyoom's 25 GiB line is driven by TOTAL box load, not by the cell's scope class, so **no cell is exempt**; the cosine cells survived Nov 28–30 under lower box pressure. X-5's "step cells proceed unaffected" is corrected: they proceed under a **resume-based mitigation** — checkpoints + Flag-C optimizer states make any kill recoverable at ≤1 round of lost work; cells run, and on an earlyoom kill the coordinator resumes from the newest checkpoint (shorter remaining exposure each time). S2-K100-QA-STEP resumed 2026-12-02 ~01:40 CT from checkpoint_round_25 (round_offset=25, 5 rounds). The durable fix remains the founder-ruled earlyoom re-alignment (Cos, asked 2026-12-01 09:27 CT, still unapplied at the live process check 2026-12-01 ~15:00 CT; now ~16 h and four killed runs). Envelope note: killed segments' fit time counts toward the cap per X-2 | The kill mechanism is verified at source three independent ways (victim death records, killer's live config, caretaker snapshots); with per-round checkpoints the expected loss per kill is bounded and the alternative — halting the study until an external fix of unknown timing lands — forfeits the envelope window entirely |
| X-7 | 2026-12-02 | **Stage 1 close-out determination (coordinator).** (1) **S2-K100-QA-STEP is INCOMPLETE and not scored**: terminated at round 26/30 by the X-5/X-6 earlyoom mechanism (25 checkpoints + Flag-C optimizer states preserved on disk); four subsequent resume attempts failed without completing a round — three wedged at Ray startup after "Fit configuration complete for round 26" with no client spawn (SEG2/SEG3/SEG5, controlled pattern variations recorded in the progress log), one refused by the guard load preflight (SEG4, box load1 48.5), one SIGTERMed 10 min after launch by a sender no log identifies (SEG6). A 25-round read is not the registered 3,000-step cell and is not reported as one. (2) **The five unstarted step cells (S2-K100-INC-STEP, S2-K50-QA-STEP, S2-K50-INC-STEP, S2-K25-QA-STEP, S2-K25-INC-STEP) are TRIMMED at this boundary**: fit-time accounting from the DGX ledger + segment timestamps = ≈85.1 h consumed of the ≈115 h hard cap (six scored cells 67.02 h; SC-FULLFT segments ≈2.8 h; SC-LORA64 attempts ≈3.9 h; S2-K100-QA-STEP all segments ≈11.4 h; eval excluded per ledger convention), leaving ≈29.9 h — less than the K100 step pair + K50 survivor the trim order would protect (34.4 h at realized rates), before any failure overhead in an environment currently killing or wedging long runs. Starting cells that predictably strand mid-run converts envelope into partial checkpoints, not results; the founder's trim instruction (record, never silently drop) is executed here for all five, superseding the protected-pair clause on arithmetic, and the step-shape factor is carried to the Stage 2 plan as environment-deferred with this evidence trail. (3) Stage 1 therefore closes with **7 scored cells** (S1-K100-QA artifact read, S1-K100-INC, S1-K50-QA, S1-K50-INC, S1-K25-QA, S1-K25-INC, SC-EXPERT), SC-FULLFT void (X-3), SC-LORA64 environment-blocked (X-5), S2-K100-QA-STEP incomplete (this entry), five step cells trimmed (this entry). The best screened configuration for the A-1 EXT-MATCHED gate is unaffected: **S1-K25-QA (28.86)** | The hard cap is the founder's; a coordinator who starts runs he cannot finish inside it manufactures deviations, not data. Every non-completion above carries a named, evidenced cause in §12 — none is silent |
| A-1 | 2026-11-30 | **Amendment — extended-budget (centralized-matched) arm APPROVED and registered** (founder approval 2026-11-30 08:07 CT, decision card, zk0 chat; drafted in `AMENDMENT-EXTENDED-BUDGET-DRAFT-20261130.md`; full registration in the progress log entry of the same date; launch package `LAUNCH_PACKAGE_EXTENDED_ARM.md`): one new run (cell id EXT-MATCHED) of the §7.2 best screened configuration at **15,000 steps/node** (rounds = 15,000/K at the winning slice: 150 @ K=100 · 300 @ K=50 · 600 @ K=25), the winning cell's full recipe otherwise unchanged, LR horizon re-registered to 15,000 in the arm's config (§3.7 hard rule), per-round checkpoint saves as the winning cell with offline 88-pool evals on the every-10-round checkpoints; **own envelope ≈56.0–68.2 DGX-hours by slice, OUTSIDE the D-8 ≈115 h Stages 1–2 cap**; Stage 2 cells deferred by its duration, their pre-authorization and trim order unchanged; **conditional extension** past the matched point in +10-round blocks under the D-1 plateau read (two consecutive 10-round blocks each <2% relative improvement = flattened), each block's read logged before the next begins, **no founder-set block cap** — the plateau rule is the stop; launch gated on (a) the Stage 1 hand-back, (b) detached-guard launch (`JOB_DETACH=1`, guard lifetime = job lifetime stated in the launch record; fix drill-verified 2026-11-30), (c) the §5 gate PASS for this arm, (d) the §5.1 smoke + kill-and-resume drill PASS on the arm's shape. This arm absorbs §3.7's ladder for the winning configuration; §3.7 stands for all others. Phase 3 (parameter mixing on the tuned configuration, then push further) is named as a follow-on only — not designed or registered here | Founder direction 2026-11-30 ~07:59–08:03 CT (more total training; per-node total matched to the centralized run's 15,000 steps; extend if the curve has not flattened; best parameters from the cells) and his approval of the costed amendment at 08:07 CT. The arm exceeds every registered cell budget (§4), so it enters by amendment before the affected run, per this section's rule; OPEN-1's per-node reading was stated on the approval card and approved with it |

| C-1 | 2026-12-02 | **New composed cell S2-COMP10 registered (founder directive, voice call 2026-12-02 ~07:19 CT, as corrected on the same call — the earlier checkpoint-extension form of the instruction was cancelled before any launch).** The cell composes the best-supported settings from the finished Stage 1 cells (design + per-axis evidence filed in the progress log entry of 2026-12-02 ~07:22 CT, BEFORE the run): K=25 (local-epochs 25), the Q-A configuration (fixed_fedprox, μ=0.1 constant, example-count weighting, no dynamic decay), expert scope, cosine schedule, AdamW carry (undiscriminated axis — §3.8 never ran; winning cell's mechanism kept and flagged as such), seed 1000, fresh start from the pinned base snapshot. **Deviations from §§3–4, registered here before the run:** (1) budget — 10 rounds × 25 steps = **250 steps/node**, a new budget class outside §4's 3,000-step full cells and 1,000-step scope screen; the cell is a short composed-configuration probe, not a budget-matched screen cell, and its reads must not be quoted as budget-matched to the §4 cells. (2) LR horizon — registered at 250 per §5 check 6 (horizon == the cell's total steps/node; scope-cell precedent), with the schedule code's fixed 100-step warmup unchanged, so the warmup fraction is materially larger than in the 3,000-step cells; recorded for interpretation. (3) Gate — `gate/check_cell.py` check 5 hard-codes the §4 budget classes; it is extended by this amendment with a single explicit registered-budget entry (S2-COMP10 → 250 steps), failing closed for any other unregistered cell; checks 1–4 and 6–8 run unmodified (backup + diff recorded in the progress log's launch entry). Envelope: the cell's fit time (~1.2 h at the realized K=25 rate) draws on the ≈29.9 h Stage 1 remainder carried as the Stage 2 plan's opening balance (X-7), under the founder's direct order | Founder direction 2026-12-02 ~07:18–07:19 CT (voice call): first an extension of the winning checkpoint, corrected on the same call to a NEW cell composed from the finished cells' evidence, run for 10 rounds. The grid's registered cells are exhausted (Stage 1 closed, X-7) and the step series is trimmed, so the composed cell enters by amendment before its run, per this section's rule |

## 13. Thin-source register (values this registration could not pin from sources)

1. **Incumbent initial μ** — sources conflict (0.01 shipped run vs 0.1 certified configuration). → D-4 **RESOLVED 2026-11-28: 0.1** (founder approval of recommended defaults).
2. **T1 parity margin** — the precedent bar exists only on the judged metric (points); no trajectory-error margin exists in any prior registration. → D-2 **RESOLVED 2026-11-28: within 10% relative** of the 88-pool centralized reference.
3. **Plateau definition for §3.7** — "until the error stops dropping" is the founder's direction (2026-11-28); no numeric form exists in the record. → D-1 **RESOLVED 2026-11-28: two consecutive 10-round blocks, each <2% relative improvement**.
4. **LoRA rank for §3.6 cell 3** — the only sourced value is the mirror study's 64, from a different (expert-centric) configuration. → D-7 **RESOLVED 2026-11-28: rank 64**.
5. **Per-cell wall-clock** — §4's hours are arithmetic on sourced step rates, labelled ESTIMATE; the first cell's realized rate replaces them in §12 when recorded.

**Envelope ruling (founder, 2026-11-28 22:50 CT; §8/§3.8 founder card):** the Stages 1–2 envelope of ~115 DGX-hours (D-8) is a hard cap. First cell realized 11.20 h (S1-K100-INC) vs the §4 estimate band 8.5–10.3 h, projecting ~140 h. Pre-agreed trim order, executed only if the projection at a stage boundary still exceeds the envelope, each trim recorded in the progress log when it fires: protected — all Stage 1 K-series cells, the §3.6 scope screen (all three cells), the S2 K=100 step pair; trim (1) S2-K25-QA-STEP + S2-K25-INC-STEP, (2) S2-K50-QA-STEP, (3) S2-K50-INC-STEP. Trimmed cells are reported as trimmed-by-ruling, never silently dropped.
**Reprioritization (founder, 2026-11-28 22:52 CT):** execution order (§3.8, an [OURS] ordering choice; no cell changed) re-sequenced by effort/expected-impact: after the in-flight S1-K50-QA — scope screen (§3.6, all three cells) → S1-K50-INC → S2 K=100 step pair → S1-K25 pair → S2 K=50 step pair → S2 K=25 step pair. Recorded in full in the progress log; consistent with the 22:50 envelope ruling (execution tail = trim head).

---

## CORRECTION NOTE — 2026-12-02: the 2026-11-28 "per-task clients" ruling is SUPERSEDED

**This note is appended, not edited in: the original §1 registration text and the 2026-11-28 ruling stand in the record as written; this correction governs their reading from 2026-12-02 forward.**

The founder's 2026-11-28 ruling recorded in this preregistration — that per-task clients are "the realistic node-operator scenario" — is **SUPERSEDED** by the founder's canonical mapping of 2026-12-02 ~07:27 CT:

> "one bench = one dataset = one set of episodes = one node operator; nodes sit across benches. It does not work to take one task whose episodes were collected on one bench and spread them around multiple operators; that breaks the privacy premise."

Under that mapping, this grid's construction — one bench's single collection (239 certified episodes of `armnet/armnetbench_v01_lerobot_so101`) partitioned by task across five simulated clients on one machine, with preprocessor statistics pooled globally across all 239 episodes — is **not bench-equivalent**, and no cell in this grid may be framed as federation across distinct operators or as privacy-preserving federation. The supportable description is a Flower multi-client simulation over task-disjoint partitions of a single centrally collected dataset. Every FL cell is classified NOT BENCH-EQUIVALENT / premise-breaking and deprioritized; the only premise-clean entries are the non-federated references (centralized, base). Full per-cell classification, the settled facts (K = local steps per round, 5 clients in every cell; disjointness and train/eval separation proven on the real lists; pooled preprocessor as cross-client information flow), and the consequences are recorded in the audit-annotation entry of 2026-12-02 in this study's PROGRESS_LOG.md.

**Evidence:** the independent FL client-construction audit, two legs in separate contexts, read-only at the source — `<workspace>/research_notes/fl-client-audit-20261202/AUDIT_LEG_A.md` (data provenance & episode-set forensics) and `<workspace>/research_notes/fl-client-audit-20261202/AUDIT_LEG_B.md` (code, config & leakage surface).
