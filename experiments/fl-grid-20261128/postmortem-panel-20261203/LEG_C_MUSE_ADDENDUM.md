# FL-GRID-20261128 Postmortem — LEG C (Muse) OPEN-QUESTIONS ADDENDUM

**Scope and sources.** This is a supplementary pass, written only from the raw records:
`PROGRESS_LOG.md`, `LAUNCH_LEDGER.md`, `PREREGISTRATION.md`, and `EXT_EVAL_LOG.md` in
`<workspace>/research_notes/fl-grid-20261128/`, plus
`<workspace>/research_notes/closed-loop-checkpoint-eval-20261201/RESULTS.md`.
No panel leg's output and no postmortem draft was read. Every figure below traces to a field in
one of those records; where a needed number has no source in them, it is marked **to-be-derived**
rather than filled in. Budget classes are named using the classes the records themselves define:
the §4 full cell (3,000 steps/node), the §3.6 scope-screen short run (1,000 steps/node), the
C-1 probe class (250 steps/node), and the A-1 EXT-MATCHED arm's own separate envelope.

**Reference frame used throughout (from the records).** Training data fixed at 239 certified
episodes (block 49 · eye 50 · ring 50 · tool 50 · cable 40); held-out pool fixed at 88 episodes
(block 18 · eye 20 · ring 20 · tool 20 · cable 10); 5 clients, each holding exactly one task's
episodes, all 5 participating in every round (PREREGISTRATION §1, §2.3). Final scored reads
(88-pool mean_err, lower is better): centralized reference 19.85, base 102.35, best federated cell
S1-K25-QA 28.86; K-series QA 36.40 (K=100, artifact read) → 30.91 (K=50) → 28.86 (K=25);
incumbent (INC) 35.51 / 31.63 / 30.24 at K=100/50/25 respectively; SC-EXPERT 42.54 at
1,000 steps/node; SC-LORA64 fresh restart 41.53; S2-COMP10 44.4335; EXT-MATCHED cut at
round 200 at 32.2948 (curve R50 34.43 · R100 32.61 · R150 32.63 · R200 32.29)
(PROGRESS_LOG, "FL GRID COMPLETE" table, 2026-12-03; EXT_EVAL_LOG round-200 determination).
Closed-loop eval (RESULTS.md): 300/300 episodes judged, 4 PASS total — centralized 2/100,
S1-K25-INC 1/100, S1-K25-QA 1/100, every pass in the eye family.

---

## FOUNDER'S FIVE

### 1. What type of training data helps the driver generalize?

**(i) What the grid's evidence says: the grid is silent on data type as a variable.**
Data composition was a fixed setup element, not an arm: one certified dataset (239 episodes,
census above), whole-task instructions only, sim twins/spec scenes as validators only and never
as training contributors, and a scope fence limiting claims to "simple path execution + simple
instruction following on static, unoccluded, single-attempt tasks" (PREREGISTRATION §1).
No cell varied data type, data mixture, instruction form, or scene diversity, so no scored read
can be attributed to a data property. Three adjacent facts are on record but do not answer the
question: (a) the gated subtask-conditioning screen — the one registered data-form hypothesis,
that tasks "share primitives (reach/grasp/lift/carry/place/insert)" and a shared sub-language
might reduce non-IID interference — was authorized for Stage 2 only after annotations land and
was not run in this grid (PROGRESS_LOG, 2026-11-28 17:24); (b) generalization in the closed-loop
sense was poor for every checkpoint, FL and centralized alike — 96 of 100 scenes were failed by
all three checkpoints, and every pass was an eye scene (RESULTS.md) — which bounds what the
*current* data buys, without identifying which data change would improve it; (c) the offline
ranking did not invert closed-loop at the top (centralized led on both), so the records give no
evidence that a different data type was the FL cells' specific deficit as opposed to a shared one.

**(ii) Experiment that would settle it.** A data-type screen on a single frozen FL configuration
(the best screened configuration of record, S1-K25-QA's recipe, held identical across arms):
arms differ only in the training-data treatment — e.g. (A) whole-task instructions as run
(control), (B) the already-authorized oracle subtask-conditioning screen, (C) sim/spec-scene
episodes admitted as training data (a change to the §1 "validators only" ruling, so this arm
needs its own founder ruling before it exists), and (D) any further data type the founder names
at registration. Metric: 88-pool mean_err **and** worst-task mean_err (the §6 reporting pair),
plus the closed-loop leg (Amendment D form) on finalists, split twin vs spec — because the
closed-loop record shows offline error alone does not establish generalization. Budget class:
§3.6-style short runs (1,000 steps/node) for the screen, full §4 cells only for a graduating arm,
with the graduation bar either re-using D-6's form (≥10% relative improvement over the control
at the same budget, no worst-task regression — source: PREREGISTRATION §3.6/D-6) or a new bar
registered before launch; any other threshold is **to-be-derived** at registration, not here.

### 2. How many simultaneous clients are optimal?

**(i) What the grid's evidence says: the grid is silent.**
Client count was never varied. §1 fixes 5 clients — one per task — and the round-completeness
rule voids any round aggregating fewer than 5/5 fits (PREREGISTRATION §1, §8). The grid's
K axis is *local steps per round* (K ∈ {25, 50, 100} at a fixed 3,000 steps/node), not client
count; the K result (more, shorter rounds helped monotonically under the Q-A configuration:
36.40 → 30.91 → 28.86) is a statement about round structure at 5 clients and must not be
re-read as a statement about client number. No record in the five sources reports a run at
any other client count, a client-subset round, or a participation-rate variation.
**Unverifiable from these records:** any claim that 5 is optimal, sufficient, or limiting.

**(ii) Experiment that would settle it.** A client-count axis crossed with the partition question
it is confounded with in this grid: because §1's clients are per-task, changing the count either
splits tasks across clients or merges tasks onto clients, and those are different interventions.
Design: hold total steps/node, aggregate step budget (§4 accounting), data, and configuration
fixed; arms = the as-run 5-client per-task partition (control) vs the alternative partitions the
founder is willing to register (the registration records that "mixed/IID shard partitions are
out — not a variable of this study" under the founder ruling in §1, so any mixed-partition arm
requires a new ruling, recorded before launch). Metric: 88-pool mean + worst-task, plus a
per-task read for every task, since adding/removing a client in a per-task federation directly
adds/removes a task's voice in aggregation. Budget class: full §4 cells; the number of arms and
any "optimal" decision criterion (best mean subject to the D-9 worst-task guard is the existing
form — source: §7.2) to be fixed at registration. No optimum count is asserted here.

### 3. When new clients join with local data, how do we check whether the updated shared model preserves or forgets learning from previous client rounds?

**(i) What the grid's evidence says: the grid is silent on client joining — no join event exists in it.**
Every run started with all 5 clients present from round 1 and a fixed 239-episode training
census; no client joined, left, or brought new data mid-run in any record. The grid does,
however, leave two reusable instruments on record: (a) a fixed, non-adaptive held-out pool —
the 88 episodes were never trained on and never fed back (the hygiene record confirms
"server eval invoked at round 0/31 and skipped… 88-pool non-adaptive", PROGRESS_LOG
2026-11-29 ~13:45), with per-task means always reported beside the pool mean (§6: "a cell is
never summarized by its mean alone"); and (b) per-round checkpointing with offline re-scoring of
banked checkpoints — the EXT_EVAL_LOG procedure scored rounds 50/100/150/200 of a live run
without disturbing it, with a measured noise floor of 0.00 on its seat (two independent reads of
round 50 identical on 88/88 episodes) and a measured cross-device delta of −0.0348 on the
control checkpoint. Those are measurement properties of this eval, on this pool — they are not
a forgetting measurement, and no before/after-join comparison exists to cite.

**(ii) Experiment that would settle it.** A join-event protocol built on those two instruments:
freeze a versioned regression pool before the join (the 88-pool as the first stratum, extended
per Question 5), score the pre-join global checkpoint on it (pool mean + every per-task mean),
then admit the new client/data and continue training for a registered number of rounds, then
re-score the *same* pool with the *same* harness. Forgetting is read as the per-task/per-stratum
delta between the two reads, judged against the measured noise floor of the scoring seat
(EXT_EVAL_LOG's duplicate-read method; the floor value itself is seat-specific and must be
re-measured, not imported). Arms: join-with-new-task vs join-with-more-of-an-existing-task, and
a no-join continuation control at the same added step count, so the join effect is separated
from the effect of simply training longer — a separation this grid shows is necessary, since
EXT-MATCHED trained far longer and got *worse* relative to its ancestor (32.29 at R200 vs
28.86). Metric: per-task mean_err deltas and worst-task delta; the pass/fail bar for "preserves"
is **to-be-derived** at registration (the D-9 worst-task guard — >10% relative worse than the
reference worst task disqualifies — is the nearest registered form, source: §7.2, but applying
it to join deltas is a new registration decision). Budget class: continuation segments costed
in the A-1 per-block form (added rounds × K), not a new full grid.

### 4. How to stabilize driver training so it incrementally learns from new datasets/clients without forgetting prior knowledge?

**(i) What the grid's evidence says: partial and indirect — the grid tested stability levers inside a fixed federation, never incremental learning across datasets.**
What it does say: (a) round structure was "the large, consistent lever" — re-slicing from
K=100 to K=25 at fixed total steps improved the Q-A configuration monotonically
(36.40 → 30.91 → 28.86) (PROGRESS_LOG, 2026-12-01 02:31); (b) the incumbent recipe's
stabilizers as a bundle (dynamic-μ FedProx halving, dynamic LR, loss-based weighting) did
**not** consistently help: INC beat QA only at K=100 (35.51 vs 36.40) and was worse at K=50
(31.63 vs 30.91) and K=25 (30.24 vs 28.86), and the registration states this contrast is
recipe-level, with single-variable decomposition explicitly not part of the study (R-1);
(c) simply extending training did not stabilize or improve: EXT-MATCHED, the best configuration
re-run at 15,000 steps/node with the horizon re-registered, read 32.29 at round 200 — worse
than the 3,000-step ancestor's 28.86 — and was cut under the founder's stop rule
(EXT_EVAL_LOG); (d) the two registered arms aimed most directly at drift/stability never ran:
SCAFFOLD (Arm 4, §3.4) and the carry-vs-reset ablation (Arm 8, §3.8 — the log records it
"never ran — Stage 1 closed before Stage 6", and that AdamW carry was present in every
finished cell, so carry's contribution is unisolated in either direction). No arm trained
sequentially on dataset A then dataset B, so nothing in the grid measures forgetting or its
prevention directly.

**(ii) Experiment that would settle it.** A sequential-arrival study: train on the current
239-episode federation to the best screened configuration, bank the checkpoint, then continue
on a newly arriving dataset/client set, with arms = (A) plain continuation (control),
(B) the registered-but-unrun SCAFFOLD cell (§3.4 form: layered on the identical base
configuration), (C) carry vs reset at the arrival boundary (§3.8 form), (D) FedProx-μ as a
*single* variable (the decomposition R-1 deferred — μ fixed vs the halving schedule, all else
identical), and (E) a replay/regularization arm only if the founder registers one — no such
arm exists in these records and none is designed here. Metric: the Question-3 join protocol —
post-arrival score on the frozen pre-arrival pool (forgetting read, per task) *and* on a held-out
pool for the new data (learning read), reported as the pair, never either alone. Budget class:
short continuation segments in the A-1 block form for screening, a full §4 cell for any arm
carried forward; the stability criterion (how much pre-arrival regression is acceptable for how
much new-data gain) is **to-be-derived** and registered before the first arrival run.

### 5. How to eval expanded knowledge as datasets and clients grow — a reliable, stable regression-detection eval whose workload stays roughly constant?

**(i) What the grid's evidence says: partial — the grid demonstrates a fixed-pool eval with measured stability properties, but never tests a growing pool or a subsampled one.**
In its favour, on record: the 88-pool stayed fixed and non-adaptive across the whole study
while the training side changed, and every cell was reported on it with mean + worst-task (§6);
the EXT scoring seat measured its own noise floor at 0.00 by duplicate scoring (88/88 episodes
identical) and quantified its cross-device offset (−0.0348, the desktop vs DGX on the same
checkpoint) before comparing reads across seats (EXT_EVAL_LOG); one 88-episode scoring run
took ~150 s of guard wall on that seat (EXT_EVAL_LOG results tables), i.e. the offline read is
cheap at this pool size. Against simple extrapolation: the expensive eval is the judged/
closed-loop one — 300 episodes, two judges, full video+telemetry (RESULTS.md) — and that
record also shows eval *design* sensitivity: the headline ranking was limit-dependent
(centralized led 2–1–1 only at the 60 s cap; tied 1–1–1 at 30 s and 45 s virtual caps), and
23 of 100 scenes had certified durations above the applied budget (CAP_BELOW_CERTIFIED).
No record tests random subsampling of a historic pool, stratified sampling, or any
constant-workload scheme; the founder's example mechanism in the question is untested by
this grid, and no sampling-error figure can be quoted from these sources.

**(ii) Experiment that would settle it.** An eval-methodology study, run offline against
checkpoints already banked (no training required for the first pass): assemble a historic pool
larger than the current 88 (the 88 plus every future held-out stratum, versioned), then compare
candidate constant-workload reads of the *same* set of checkpoints — (A) the full pool
(control), (B) a fixed-size random subsample drawn per stratum (per task, preserving the §6
per-task reporting), (C) a fixed rotating panel — measuring, per candidate: agreement with the
full-pool ranking of checkpoints whose full-pool reads are already on record (the grid's scored
cells provide the test set), the smallest true regression each candidate detects (using
checkpoint pairs with known deltas from the records, e.g. the EXT curve's R150→R200 step of
0.34 and the K-series gaps), and scoring wall time. The subsample size, the detection bar, and
the agreement criterion are all **to-be-derived** — the natural derivation source is the
per-episode variance in the existing per-episode records, computed at registration, not a
number asserted here. Budget class: eval-only (the EXT log's per-read wall times are the cost
precedent); a candidate graduates to the standing regression eval only after it reproduces the
full-pool verdicts on the banked-checkpoint test set, and judged/closed-loop eval stays
finalist-only per §7.3/Amendment D rather than being subsampled by this scheme.

---

## MUSE'S ADDITIONS (labelled as such — put to the founder, pending his reaction)

### 6. Pooled vs per-client preprocessor statistics (still open from the audit)

**(i) What the grid's evidence says: the comparison was never run; the grid speaks only to whether pooled stats were a defect, and there it speaks clearly.**
The Stage-0 audit's check 3 CLEARED the pooled preprocessor: all Q-A clients used the one
pooled preprocessor and "cable's collapse is not a stats artifact" (PREREGISTRATION §10.1).
Flag B was a hygiene item — Q-A's pooled stats included 10 held-out cable episodes'
statistics — and this study's disposition was to rebuild pooled stats from the 239-episode
training split only and hash-pin them (§5.2); the hygiene audit then confirmed the as-run
stats hash matched the rebuilt train-only set in every scored cell (PROGRESS_LOG,
2026-11-29 ~13:45). Per-client statistics were used in **no** cell. The PROGRESS_LOG
(2026-12-02 design note) records that a per-client variant has since been *designed* (per-client
builds from each client's own episode list; a named trap that removing the pooled path falls
back to dataset-global stats, not per-client) and proposes one bridging arm — S1-K25-QA's
configuration with statistics provenance as the only change — with the decision put to the
founder. That is a design note in the record, not a result.

**(ii) Experiment that would settle it.** Exactly the bridging arm the record already proposes,
run as a pair: S1-K25-QA's configuration unchanged except (A) pooled train-only stats
(the as-run control — its 28.86 read already exists, so arguably only arm B needs new compute)
vs (B) per-client stats built from each client's own training episodes only. Metric: 88-pool
mean + worst-task, with the explicit caveat already in the design note that scores under
per-client stats are not directly comparable to pooled-stats cells without this bridge.
Budget class: one full §4 cell for arm B. Any decision rule beyond the §7.2 best-configuration
form is **to-be-derived** at registration.

### 7. Aggregation method A/B (FedAvg/FedProx vs ADMM)

**(i) What the grid's evidence says: silent on ADMM; only bundled, recipe-level evidence on the averaging family it did run.**
ADMM appears nowhere in the five source records — **unverifiable from these records** whether
it was ever considered, and no ADMM cell was registered or run. What ran: the Q-A control
(FedAvg example-count weighting + fixed-μ FedProx local objective, μ = 0.1 — §2.2, with the
registered warning that Q-A's FL arm "is not a plain-FedAvg read") vs the incumbent bundle
(loss-based weighting with factors clipped to [0.5, 2.0] per §3.1, dynamic μ, dynamic LR).
Because the contrast is recipe-level by registration (R-1: μ dynamics, LR handling, and
weighting "differ together"), the mixed result (INC better at K=100 by 0.89, worse at K=50
by 0.72 and at K=25 by 1.38, per the scored table) cannot be attributed to aggregation alone.
The one registered pure-aggregation arm, TIES (Arm 5, §3.5 — a drop-in replacement for plain
averaging on the best configuration, clients and schedule unchanged), never ran: Stage 1
closed at X-7 before Stage 3.

**(ii) Experiment that would settle it.** A true single-variable aggregation A/B on one frozen
base configuration (the best screened configuration of record): arms = (A) FedAvg
example-count averaging (control), (B) the incumbent's loss-based weighting alone,
(C) TIES in its registered §3.5 form, (D) ADMM — which enters only by a new registration
defining its local objective, dual-variable handling across the averaging boundary, and its
interaction with the registered AdamW-carry mechanism; none of those parameters exists in
these records and none is invented here. Metric: 88-pool mean + worst-task per §6.
Budget class: full §4 cells (aggregation effects at the scope-screen's 1,000 steps/node would
need a registered justification, since the grid's own recipe contrast was read at full budget).

### 8. Contribution quality gating / bad-client detection for open federation

**(i) What the grid's evidence says: the grid is silent — the question's preconditions were excluded by design.**
This was a closed, trusted federation: 5 known clients, certified data only, all-5 participation
required, and any round aggregating fewer than 5/5 fits voided the run (§1, §8). No client was
ever faulty, stale, adversarial, or low-quality, and no gating, rejection, or detection
mechanism was registered or exercised. The nearest mechanisms on record are not gates:
loss-based aggregation weighting (incumbent only, factors clipped to [0.5, 2.0], §3.1) reweights
by reported loss but accepts every client every round, and the per-round training-side records
§6 mandates (per-client policy losses, weights actually applied) are logging, not detection.
No false-accept/false-reject figure of any kind exists in these records.

**(ii) Experiment that would settle it.** A fault-injection screen, which needs its own
registration and founder ruling (it deliberately violates the certified-data premise of §1):
on the frozen best configuration, inject one degraded client at a time — candidate degradation
classes to be named at registration (e.g. corrupted labels/actions, duplicated data, stale
checkpoint replay are *classes to define*, not designs asserted here) — with arms =
(A) no gating (control: measure how much one bad client moves the global model),
(B) gating on the §6 per-round per-client records (loss/weight signals already logged),
(C) any further detector registered at the time. Metric: 88-pool mean + worst-task of the
global model with the bad client present, the detector's catch/miss record per injected class,
and the cost when the flagged client is in fact good (a good-client-excluded control arm,
since §8's 5/5 rule means exclusion changes the federation being measured). Budget class:
§3.6-style short runs for the screen. All thresholds (what loss deviation counts as "bad")
are **to-be-derived** from the per-client loss distributions in the existing cells' records,
computed at registration.

### 9. Under what data conditions FL beats centralized at all

**(i) What the grid's evidence says: it speaks — negatively — for exactly one point in condition space, and is silent everywhere else.**
The one condition tested: the maximally non-IID partition (each client holds exactly one task),
239 certified episodes, aggregate-step-matched budgets (§4: 15,000 step-equivalents each side),
one shared model, expert-only scope. There, FL did not beat or match centralized on any read:
best FL 28.86 vs centralized 19.85 on the 88-pool (the log's own summary: "still 1.45×");
T1 parity under D-2 would have required within 10% relative of 19.85, which no cell approached;
giving FL the centralized arm's *per-node* budget instead (EXT-MATCHED, 15,000 steps/node)
still read 32.29 at round 200 and was cut; closed-loop, centralized completed 2/100 vs 1/100
for each FL checkpoint (RESULTS.md, with its limit-dependence disclosure). The audit also
established the gap is not explained by the four pipeline-defect classes checked (§10.1, all
CLEARED) — it is, in the registration's words, "treated in this study as a federation effect
under the Q-A configuration." But the condition axes that would locate a boundary — partition
heterogeneity, per-client data volume, number of tasks per client, task relatedness — were
never varied: mixed/IID partitions were ruled out as a variable (§1), data volume was fixed,
and the specialists' own-task diagonal (17.02–35.15 on the 90-pool, §2.1, context only) is the
only record hint that per-task training behaves differently, which is not an FL-vs-centralized
condition result. Any claim of the form "FL wins when …" is **unsupported by these records**.

**(ii) Experiment that would settle it.** A condition-boundary study: cross the best FL
configuration against a centralized control *retrained per condition* (the existing 19.85
reference is valid only for the as-run condition) over a small registered grid of conditions —
partition heterogeneity (per-task as run vs the mixed partitions §1 currently excludes, which
therefore need a new founder ruling), per-client data volume (subsets of the certified census,
fractions chosen at registration), and tasks-per-client. Metric: the T1 read as registered
(mean_err vs the same-condition centralized reference, D-2's 10%-relative parity definition —
source: header/D-2), plus worst-task, plus the closed-loop leg on the boundary cells, since
RESULTS.md shows the two reads can diverge per scene even when the headline order agrees.
Budget class: full §4 cells with aggregate-matched centralized controls (the §4 accounting
form); the number of condition points is set by the envelope at registration — no count is
asserted here. The deliverable is a boundary statement ("beats/matches/loses, per condition"),
not a single verdict.

### 10. Global model vs per-node personalization on a shared backbone

**(i) What the grid's evidence says: the grid is silent — personalization was excluded by a standing ruling, not tested and found wanting.**
§1 registers: "Personalization: None — one shared global model is the only deliverable"
[FOUNDER RULING, standing]. No cell trained a per-node head, adapter, or fine-tune on top of
the shared model, and no per-node evaluation of a global checkpoint (e.g. scoring S1-K25-QA
only on each client's own task) is reported in these records. The scope screen varied *how much
of the shared model trains* (expert-only 42.54; full fine-tune void under X-3; LoRA-full
41.53 on the fresh restart) — that is a trainable-scope axis for one global model, not
personalization, and its reads must not be quoted as personalization evidence. The LoRA result
does establish one enabling fact for a future personalization arm: the frozen-A/train-B adapter
form trains and averages in this substrate and its merged model scores (41.53) — as a global
model, at the 1,000-step scope budget, not beating the K=100 bar (PROGRESS_LOG grid-complete
table). Whether a per-node adapter on the shared backbone beats the global model on that
node's own task is **unmeasured in every source here**.

**(ii) Experiment that would settle it.** A personalization screen layered on a banked global
checkpoint (no new federation training needed for the first pass): take the best global
checkpoint of record (S1-K25-QA) and, per client, arms = (A) the global model as-is (control),
(B) per-node LoRA adapters (the §3.6 cell-3 form, rank 64 per D-7 — source for the form, not
a claim it is the right personalization size) trained on that node's own training episodes
only, (C) per-node expert-only fine-tune if registered. Metric: per-task held-out mean_err
(each node's own-task slice of the 88-pool) for the personalized model vs the global model's
read on the same slice, **and** the global model's pooled read retained alongside — because
the standing deliverable is one shared model, the experiment must also record what
personalization costs the pooled read, or state that personalized copies replace the
deliverable (a founder decision, not an experimental result). Budget class: per-node short
runs at or below the §3.6 class; the local step count is **to-be-derived** at registration
from the node's episode count and the §4 accounting form. Adoption criteria are likewise
registered before the run, not set here.

---

*Addendum ends. Summary of the grid's posture, per question: Q1 silent · Q2 silent ·
Q3 silent (instruments on record, no join event) · Q4 partial/indirect · Q5 partial ·
Q6 comparison unrun, defect question answered · Q7 silent on ADMM, bundled-only on averaging ·
Q8 silent · Q9 speaks negatively for the one tested condition, silent elsewhere ·
Q10 silent (excluded by ruling).*
