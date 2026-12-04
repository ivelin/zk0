# FL RESEARCH AGENDA — open questions from the FL-GRID-20261128 close-out

Filed 2026-12-04 as the companion to `POSTMORTEM.md` (panel-consolidated). Each question was
put to all three postmortem panel legs (agy, Grok Build, Muse — supplementary addendum
passes, briefed only with the five raw records; addenda filed in
`postmortem-panel-20261203/LEG_*_ADDENDUM.md`). Per question: what the closed grid's
evidence already says (panel consensus — the legs agreed on the evidence posture for all
ten questions) and the experiment that would settle it (design sketch; no invented
constants — thresholds are marked to-be-derived at registration).

**Questions 1–5 are the founder's** (2026-12-03 23:56 CT). **Questions 6–10 are Muse's
additions, put to the founder in the main chat and pending his reaction — labelled as such.**

---

## Founder's five

### 1. What type of training data helps the driver generalize?
**Grid evidence: SILENT.** Data composition was a fixed setup element, never an arm: one
certified dataset (239 episodes), whole-task instructions only, sim scenes as validators
only, scope fenced to simple path execution + instruction following on static, unoccluded,
single-attempt tasks. The one registered data-form hypothesis — the subtask-conditioning
screen (shared primitives: reach/grasp/lift/carry/place/insert) — was gated and never ran.
Adjacent bound: every checkpoint, centralized included, failed 96/100 closed-loop scenes
(all passes eye), so the current data buys little generalization — without identifying
which data change would improve it.
**Settling experiment:** a data-type screen on one frozen FL configuration (S1-K25-QA's
recipe held identical): arms = whole-task instructions (control) vs the pre-authorized
oracle subtask-conditioning screen vs sim/spec episodes admitted as training data (needs
its own founder ruling — currently validators-only) vs any further type named at
registration. Metric: 88-pool mean + worst-task **and** the closed-loop leg on finalists
(offline error alone does not establish generalization). Budget class: scope-screen short
runs (1,000 steps/node); full cells only for a graduating arm, under a D-6-form bar or a
new bar registered before launch.

### 2. How many simultaneous clients are optimal?
**Grid evidence: SILENT.** Client count was never varied: §1 fixes 5 clients, one per
task, 5/5 participation required (a round aggregating fewer voids the run). The grid's K
axis is local steps per round, **not** client count — the K result must not be re-read as
a statement about client number.
**Settling experiment:** a client-count axis crossed with the partition question it is
confounded with here (in a per-task federation, changing the count splits or merges
tasks — different interventions). Hold configuration, data, and budget rule fixed; the
budget-invariance choice (per-node steps fixed vs aggregate matched to centralized) must
be ruled before launch — the grid used per-node 3,000 with aggregate 15,000 only because
N was 5. Mixed/IID partition arms require a new founder ruling (§1 excludes them).
Metric: pool mean + worst-task + per-task reads (adding/removing a per-task client
adds/removes a task's voice in aggregation). Decision criterion in the §7.2 form (best
mean subject to the worst-task guard), fixed at registration.

### 3. When new clients join with local data, how do we check whether the updated shared model preserves or forgets learning from previous client rounds?
**Grid evidence: SILENT on joining — no join event exists.** Every run started with all
5 clients and a fixed census. But the grid leaves two reusable instruments: (a) a fixed,
non-adaptive held-out pool (the 88) never trained on and never fed back, always reported
as mean + per-task means; (b) per-round checkpointing with offline re-scoring of banked
checkpoints on a live run (EXT procedure), with a measured seat noise floor of 0.00 by
duplicate read and a measured cross-device delta of −0.0348.
**Settling experiment:** a join-event protocol on those instruments: freeze a versioned
regression pool before the join; score the pre-join checkpoint (pool + per-task); admit
the new client/data for a registered number of rounds; re-score the same pool with the
same harness. Forgetting = per-task/per-stratum deltas judged against the seat's
re-measured noise floor. Arms: join-with-new-task vs join-with-more-of-an-existing-task
vs a no-join continuation control at the same added step count (necessary separation —
EXT-MATCHED trained longer and got *worse* than its ancestor, 32.29 vs 28.86). The
"preserves" bar is to-be-derived at registration (the D-9 worst-task guard is the nearest
registered form). Budget class: continuation segments in the A-1 per-block form.

### 4. How to stabilize driver training so it incrementally learns from new datasets/clients without forgetting prior knowledge?
**Grid evidence: PARTIAL and indirect.** Stability levers were tested only inside a fixed
federation, never across sequential datasets. What it says: (a) round structure was the
large, consistent lever (K 100→25 monotone improvement at fixed total steps); (b) the
incumbent stabilizer bundle (dynamic-μ FedProx + dynamic LR + loss weighting) did not
consistently help (better only at K=100) and was never de-bundled (R-1); (c) simply
training longer did not stabilize or improve (EXT-MATCHED); (d) the two arms aimed most
directly at drift — SCAFFOLD (§3.4) and carry-vs-reset (§3.8) — **never ran**, so AdamW
carry's contribution is unisolated in either direction. No arm trained sequentially on
dataset A then B; nothing measures forgetting directly.
**Settling experiment:** a sequential-arrival study on the Q3 protocol: train to the best
screened configuration, bank it, then continue on an arriving dataset/client set with
arms = plain continuation (control) vs SCAFFOLD in its registered §3.4 form vs
carry-vs-reset at the arrival boundary (§3.8 form) vs FedProx-μ as a single variable
(the decomposition R-1 deferred) vs a replay/regularization arm only if registered (none
exists in the record). Metric: the pair — post-arrival score on the frozen pre-arrival
pool (forgetting read) **and** on held-out new data (learning read), never either alone.
The acceptable-regression-for-gain criterion is to-be-derived and registered first.

### 5. How to eval expanded knowledge as datasets and clients grow — a reliable, stable regression-detection eval whose workload stays roughly constant?
**Grid evidence: PARTIAL.** In favour: a fixed non-adaptive 88-pool with mean +
worst-task reporting across the whole study; a scoring seat that measured its own noise
floor (0.00, duplicate reads) and cross-device offset (−0.0348) before comparing reads;
an offline read is cheap (~150 s of guard wall per 88-episode scoring on that seat).
Against simple extrapolation: the judged/closed-loop eval is the expensive one (300
episodes, two judges) and its headline ranking was limit-dependent (2–1–1 only at the
60 s cap; 1–1–1 at 30 s/45 s), with 23/100 scenes CAP_BELOW_CERTIFIED. **No record tests
random subsampling of a historic pool, stratified sampling, or any constant-workload
scheme** — the founder's example mechanism is untested by this grid.
**Settling experiment:** an eval-methodology study run offline against already-banked
checkpoints (no training needed for pass 1): assemble a versioned historic pool (the 88
plus every future held-out stratum); compare candidate constant-workload reads of the
same checkpoints — full pool (control) vs fixed-size per-stratum random subsample
(preserving per-task reporting; Leg B sketches the draw at the current 18/20/20/20/10
stratum sizes) vs a fixed rotating panel. Measure per candidate: agreement with the
full-pool ranking on checkpoints whose full-pool reads are on record, the smallest true
regression detected (test pairs with known deltas, e.g. EXT R150→R200 = 0.34), and
scoring wall time. Subsample size, detection bar, and agreement criterion are
to-be-derived from the per-episode variance in the existing records, at registration.
Judged/closed-loop eval stays finalist-only rather than being subsampled by this scheme.

---

## Muse's additions (put to the founder, pending his reaction)

### 6. Pooled vs per-client preprocessor statistics (still open from the audit)
**Grid evidence: the comparison was never run.** The Stage-0 audit *cleared* pooled stats
as a defect ("cable's collapse is not a stats artifact"); Flag B was hygiene (Q-A's stats
included 10 held-out cable episodes) and this study rebuilt pooled stats from the
239-episode training split only, hash-pinned. Per-client stats were used in **no** cell.
The record carries a design note: per-client builds are designed, with a named trap
(removing the pooled path silently falls back to dataset-global stats), and the Dec-2
re-scoping folded per-client stats into the Tier-2 build, mooting an old-data bridging
arm. The optimization impact remains unmeasured.
**Settling experiment:** the bridging pair the record proposes: S1-K25-QA's configuration
unchanged except (A) pooled train-only stats (control — the 28.86 read already exists)
vs (B) per-client stats from each client's own episodes only, hashes gated, fallback trap
closed. Metric: pool mean + worst-task, with the design note's caveat that cross-stats
scores are not directly comparable without this bridge. Budget class: one full cell (arm B).

### 7. Aggregation method A/B (FedAvg/FedProx vs ADMM)
**Grid evidence: SILENT on ADMM** (it appears nowhere in the records); bundled-only on
the averaging family. What ran: Q-A (FedAvg example-count weighting + fixed-μ FedProx
local objective, μ=0.1 — registered as *not* a plain-FedAvg read) vs the incumbent bundle.
The recipe-level contrast (R-1) cannot be attributed to aggregation alone. The one
registered pure-aggregation arm, TIES (§3.5), never ran.
**Settling experiment:** a single-variable aggregation A/B on one frozen base
configuration: arms = FedAvg example-count averaging (control) vs loss-based weighting
alone vs TIES in its registered §3.5 form vs ADMM — ADMM enters only by a new
registration defining its local objective, dual-variable handling across the averaging
boundary, and interaction with AdamW carry (none exists in the record). Metric: pool mean
+ worst-task. Budget class: full cells.

### 8. Contribution quality gating / bad-client detection for open federation
**Grid evidence: SILENT — the preconditions were excluded by design.** A closed, trusted
federation: 5 known clients, certified data only, 5/5 participation required. No client
was ever faulty, stale, adversarial, or low-quality; no gating mechanism was registered
or exercised. The nearest mechanisms are not gates: loss-based weighting reweights but
accepts every client every round; §6's per-client loss/weight records are logging, not
detection. No false-accept/false-reject figure exists.
**Settling experiment:** a fault-injection screen (own registration + founder ruling —
it deliberately violates the certified-data premise): on the frozen best configuration,
inject one degraded client at a time (degradation classes named at registration) with
arms = no gating (control: how much one bad client moves the global model) vs gating on
the §6 per-round per-client records vs any further registered detector. Metric: global
pool mean + worst-task with the bad client present; detector catch/miss per class; and
the cost when a flagged client is in fact good (good-client-excluded control, since
exclusion changes the federation under the 5/5 rule). Thresholds to-be-derived from the
existing cells' per-client loss distributions. Budget class: scope-screen short runs.

### 9. Under what data conditions FL beats centralized at all
**Grid evidence: speaks — negatively — for exactly one point in condition space, silent
everywhere else.** The one tested condition: maximally non-IID per-task partition, 239
certified episodes, aggregate-step-matched budgets, one shared model, expert scope.
There FL did not beat or match centralized on any read (28.86 vs 19.85; T1 parity never
approached; EXT-MATCHED at the centralized arm's per-node budget still cut at 32.29;
closed-loop 1/100 vs 2/100). The audit cleared the four pipeline-defect classes checked —
the gap is treated in the record as a federation effect under the Q-A configuration. The
boundary axes were never varied: partition heterogeneity, per-client data volume,
tasks-per-client, task relatedness (mixed/IID partitions ruled out as a variable, §1).
Leg A adds the untested privacy-constrained scale condition: FL accessing N benches'
combined data vs a centralized operator restricted to its own bench. Any "FL wins when…"
claim is unsupported by these records.
**Settling experiment:** a condition-boundary study: the best FL configuration vs a
centralized control **retrained per condition** (19.85 is valid only for the as-run
condition) over a small registered grid — partition heterogeneity (per-task vs mixed,
the latter needing a new founder ruling), per-client data volume (registered fractions
of the certified census), tasks-per-client. Metric: the T1 read as registered (D-2
10%-relative parity vs the same-condition reference) + worst-task + the closed-loop leg
on boundary cells. Deliverable: a boundary statement (beats/matches/loses per condition),
not a single verdict. Budget class: full cells with aggregate-matched controls; condition
count set by the envelope at registration. (Leg A notes: new centralized training on the
old setup is barred by the founder's 2026-12-03 ruling, so comparator arms need explicit
founder authorization.)

### 10. Global model vs per-node personalization on a shared backbone
**Grid evidence: SILENT — personalization was excluded by standing founder ruling**
(§1: "Personalization: None — one shared global model is the only deliverable"), not
tested and found wanting. No per-node head/adapter/fine-tune cell ran, and no per-node
evaluation of a global checkpoint is reported. The scope screen varied how much of the
*shared* model trains — not personalization, and its reads must not be quoted as such.
One enabling fact: the LoRA adapter form trains and averages in this substrate and its
merged model scores (41.53, as a global model at scope budget).
**Settling experiment:** a personalization screen layered on a banked global checkpoint
(no new federation training for pass 1): per client, arms = the global model as-is
(control) vs per-node LoRA adapters (the §3.6 cell-3 form, rank 64 per D-7) trained on
that node's own episodes only vs per-node expert-only fine-tune if registered. Metric:
per-task held-out mean_err (each node's own-task slice of the 88) personalized vs global
on the same slice, **with the pooled read retained alongside** — the standing deliverable
is one shared model, so the experiment must record what personalization costs the pooled
read, or state that personalized copies replace the deliverable (a founder decision, not
an experimental result). Budget class: per-node short runs at or below the scope-screen
class; local step counts to-be-derived at registration.

---

*Agenda status at filing: all ten questions carry a panel-consensus evidence posture and
a settling-experiment sketch. None is answered by the closed grid beyond the postures
stated. Questions 6–10 await the founder's reaction (pending since 2026-12-03 23:56 CT).*
