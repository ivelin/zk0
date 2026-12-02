# PRIM-001 · Subtask Primitive Optimization — PREREGISTRATION

**Experiment:** PRIM-001 · Subtask Primitive Optimization
**Status:** PRE-REGISTERED — DESIGN AND VERIFICATION OF RECORD FILED; NO RUNS LAUNCHED. Launch is blocked on founder decisions D1–D8 (below).
**Formalized:** 2026-12-02 11:40 CT (founder direction, voice — the experiment gets a proper name, a stated thesis document, and progress tracking).
**Design of record:** `DESIGN.md` (this folder) — design + one-page summary with decisions D1–D8.
**Verification of record:** `EXPERT_VERIFICATION.md` (this folder) — three blind expert lenses + §5a addendum; reconciled verdict: **sound as revised, not as stated**.
**Progress log of record:** `PROGRESS_LOG.md` (this folder).
**Trigger record:** closed-loop checkpoint eval, FINAL 4/300 PASS — `~/workspace/research_notes/closed-loop-checkpoint-eval-20261201/RESULTS.md`.

---

## Thesis (as registered)

Cited from the design of record (`DESIGN.md`, One-Page Summary — "Thesis"), not rewritten:

> "The eval's failure is not one failure. The two FL checkpoints (S1-K25-INC, S1-K25-QA) mostly never engage the task object at all; the centralized checkpoint engages, lifts and carries, then fails alignment or release (RESULTS, behavioural summary). A granularity search that ignores that split will measure the wrong thing for at least one driver class. Run as designed here — precondition probes first, failure-stratified scene order, chunks cut mechanically from certified trajectories, **chained execution as the primary endpoint with isolated-chunk scores as diagnostics only**, a sealed lockbox the search never touches, and a frozen primitive ontology — the search produces, per (checkpoint × task family), the longest subtask each driver completes reliably *in sequence*, and the smallest primitive set that covers the five families under that evidence. That set, written into the existing primitive ledger, is what the planner plans with, the navigator hands over, and future FL training targets."

## Governing statements (founder, 2026-12-02)

**Optimization goal** (founder, restated on the 2026-12-02 call, ~11:39 CT):

> The smallest set of primitives that lets the driver finish each task in the fewest reliable chunks — primitives cut at real contact/telemetry events from certified solved runs, merged up to the longest subtask that still completes reliably, proven chained under the real navigator bridge on scenes never seen in the search.

**Task-agnostic constraint** (founder, confirmed on the 2026-12-02 call, ~11:39–11:40 CT — the founder's own framing; Muse is charged with keeping him honest on it):

> Primitives must be carefully crafted so they are not task-specific — generic physical events (grip change, lift onset, contact change, release), derived across tasks. A primitive that only works on one scene or task counts as a failure of the set: the pressure is toward transfer, not memorization.

These two statements govern the experiment. Where any later plan, brief, or result conflicts with them, the conflict is surfaced, not smoothed over.

## Scope

- **Substrate:** the certified sim scenes only (the 100 scenes of the closed-loop eval, with their certified solution trajectories and durations). Sim scenes are the scenes the program controls entirely.
- **Excluded:** the 88-episode offline trajectory-matching pool — annotating or searching on that pool is dropped (founder ruling, 2026-12-02; its camera resets/realignments make pass/fail unclean).
- **Training unchanged:** this experiment measures and specifies; it does not train. For never-engage (F0) families its output is a training-data *specification* handed to the FL lane, not a training launch (decision D3).
- **Drivers under probe:** the three eval checkpoints — centralized, S1-K25-INC, S1-K25-QA — identified in every record by the full version tuple (DESIGN §13).
- **Endpoint discipline:** chained execution under the real navigator bridge is the primary endpoint; isolated-chunk scores are diagnostics only, and the isolation gap is reported per primitive.

## Preconditions (each can stop the experiment)

- **P0 — Subgoal addressability.** The eval checkpoints were trained and evaluated under a single whole-task instruction string per family. P0 tests whether each checkpoint's behaviour separates by subgoal at all; if it does not, there is no granularity to measure for that checkpoint (outcome governed by D2).
- **P1 — Determinism and serving-path pin.** Checkpoint hash, quantization/serving configuration, sampler settings, sim build and physics configuration pinned and recorded; same-seat replay determinism demonstrated before any rate is quoted.
- **P2 — Measured pilot.** One pilot cell (eye family, machinery validation only — no cross-family claim) measures true per-probe wall time and judging throughput. The full grid's size and schedule are computed from P2's measurements, never estimated in advance.

## Standing rules of the experiment

- **Sealed lockbox.** Before any search activity, the 100 scenes are split into a search set and a sealed lockbox (composition = D4). The lockbox is never chunk-tuned, never written to memory, and is touched only by chained end-to-end validation runs. All headline claims are lockbox claims.
- **Frozen ontology.** The primitive ontology (definitions, entry/exit conditions, parameter bounds) is frozen at pre-registration with a public change log. Broadening a definition counts as adding a primitive, and any broadening restarts the affected count. "New primitive needed" is counted by a context that did not do the chunking (builder ≠ verifier).
- **Mechanical chunking.** Chunks are cut from the scene's certified solution trajectory by the pre-registered telemetry-event rule (gripper close/open transitions, lift onset, first/last contact changes per object pair, placement settle, release) — applied by code, never hand-placed, never cut from a failing trajectory.
- **Certification discipline (unchanged).** Replay-verification, two-judge blind panels, Gates S-0/S-1/S-2, and the gripper-release standard for terminal states apply to every probe package, exactly as in the eval program.

## Pre-registered kill criteria

Named here as registered; **all margins are FOUNDER-DECISION (D7)** — no margin is asserted by this document. Evaluated by a context that did not run the search.

1. **Composition kill** — chained lockbox success has not improved over the whole-task baseline (eval FINAL: 4/300 program-wide) by the pre-registered margin after the pre-registered search budget → stop; the primitive set is an artifact.
2. **Gap kill** — the isolation gap for flagship primitives stays above the pre-registered bound → halt and redesign the protocol before further chunking.
3. **Memory kill** — the with/without-memory ablation shows no memory advantage on post-snapshot novel scenes, or advantage on familiar scenes with disadvantage on novel ones → freeze memory writes and audit stored entries.
4. **Ontology kill** — primitive count falls while audited parameter/conditioning complexity rises → the "reduction" is declared relabelling and the trend claim withdrawn.
5. **Novelty kill** — the new-primitive rate on successive unseen scene batches does not decline → the "toward zero" claim is reported as falsified for this driver generation, not re-scoped.
6. **Transfer kill** — a spot check on independently built scenes (outside the 100) fails the pre-registered criterion → all transfer language is removed from program reporting until re-earned.

## Open founder decisions — launch blockers

Launch requires all of D1–D8 ruled and filed. Full text and the design's recommendation for each: `DESIGN.md` (One-Page Summary and the sections cited there).

| # | Decision | Status |
|---|---|---|
| D1 | The reliability criterion: per-primitive success rate, trial count, and the chained whole-task target it derives from | OPEN |
| D2 | If P0 shows a checkpoint is not subgoal-addressable: stop-and-report vs any scope expansion | OPEN |
| D3 | Scope for never-engage (F0) scenes: measurement-only, output = training-data specification | OPEN |
| D4 | Lockbox composition (size DERIVE-FROM-PILOT, ratified at pre-registration) | OPEN |
| D5 | Per-chunk time budget (design proposes the founder's certified-duration × 1.2 formula) | OPEN |
| D6 | Who may declare "no solution exists" for a scene, and the explore-budget that precedes it | OPEN |
| D7 | Kill-criteria margins (the six criteria above) | OPEN |
| D8 | Memory write gate: only panel-certified outcomes write back as solution records | OPEN |

## Current state

**AWAITING founder decisions D1–D8. No runs launched.** Design and independent expert verification are complete; the experiment is formalized and named as of 2026-12-02 11:40 CT. Progress is tracked in `PROGRESS_LOG.md` (this folder).

*End of preregistration. Amendments are appended as dated entries in the progress log and noted here; this document's registered statements are not silently edited.*

---

## Amendments

### Amendment 2026-12-02 ~11:44 CT — D1 RULED

Founder ruling on voice (2026-12-02 ~11:44 CT): **D1 is ruled — chained whole-task reliability target = 80% to start, explicitly provisional** ("let's start there and then we'll tweak it later"). The D1 row in the table above therefore reads RULED (80% provisional); the table itself is part of the registered text and is not edited — this note is the amendment of record. The per-primitive bar (derived from the target via the conservative independence bound) and trial counts (sized from the accepted confidence width) are computed at P2 / pre-registration finalization and are not asserted here. **D2–D8 remain OPEN.** Launch remains blocked on the remaining rulings. Full entry: `PROGRESS_LOG.md`, 2026-12-02 ~11:44 CT.

### Amendment 2026-12-02 ~11:49 CT — D2 RULED + founder hypothesis + grid scope directive

Founder rulings and statements on voice (2026-12-02 ~11:49 CT):

1. **D2 is ruled — stop-and-report.** If the P0 probe shows a checkpoint is not subgoal-addressable, we stop for that checkpoint and acknowledge/report it. There is no silent scope expansion into training or architecture changes (no conditioning head) without a separate founder ruling. The D2 row in the table above therefore reads RULED (stop-and-report); the table itself is part of the registered text and is not edited — this note is the amendment of record.
2. **Founder hypothesis registered.** Full-task trajectory matching remains valuable because it teaches the driver skill at pieces of a trajectory within a bigger task; the model's language component should understand text decently; therefore, given a subgoal — a simpler task expressed in words — the hypothesis is that the driver can perform that simpler task from what it learned on full tasks. This hypothesis is what P0 and the grid measure; it is registered as a hypothesis and is **not assumed true**.
3. **Grid scope directive.** Before any change to training, model architecture, or conditioning, a grid search runs on the existing checkpoints (centralized, S1-K25-INC, S1-K25-QA) whose cells vary how subtasks/primitives are packaged: different primitive/subtask types, different lengths, and — the founder's emphasis — the wording/packaging of the subgoal text itself. The grid is an inference-time packaging search over existing checkpoints only.

**D1 (80% provisional) and D2 (stop-and-report) are RULED. D3–D8 remain OPEN.** Launch remains blocked on the remaining rulings. Full entry: `PROGRESS_LOG.md`, 2026-12-02 ~11:49 CT.

### Amendment 2026-12-02 ~13:31 CT — Measurement unit: a single subgoal (founder clarification)

Founder clarification on voice (2026-12-02 ~13:31 CT): **the experiment must NOT feed multiple subgoals as one prompt to the driver. One subgoal is fed at a time, and success/completion is measured on ONE subgoal at a time.**

Registered terms of the amendment:

1. **Measurement unit = a single subgoal.** Every completion measurement in this experiment — screening, pilot (P2), grid, and lockbox phases alike — is the success or failure of one subgoal, handed alone.
2. **Prompts to the driver carry exactly one subgoal.** No batched or multi-subgoal prompt exists anywhere in the experiment, in any phase. A merged subtask (§5/§7 of the design) is itself a single subgoal — one instruction — never several subgoals delivered together.
3. **Roles stay separate (founder's rationale).** Planner, Navigator, and Driver have different roles: the Navigator hands subgoals to the Driver one at a time, and the Driver executes only the current one. This is the standing architecture contract (Decisions 132–134, zk0 decisions SSOT): the next subgoal is queued but NOT released until the frontier side confirms the current one complete/on-plan. Chained execution under this amendment is therefore a **sequence of single-subgoal handoffs and single-subgoal measurements** under the navigator bridge — never a multi-subgoal prompt and never a multi-subgoal measurement.
4. **Design conformance.** `DESIGN.md` was checked against this amendment the same date: its architecture contract (§1) and record format (§13) already state the single-subgoal unit; the subtask definition (§2) and the chained-mode description (§6) were amended to make the unit explicit and unambiguous. Full entry: `PROGRESS_LOG.md`, 2026-12-02 ~13:31 CT.

**D1 (80% provisional) and D2 (stop-and-report) remain RULED as above. D3–D8 remain OPEN.** This amendment changes no ruled text and no decision; launch remains blocked on the remaining rulings.

### Amendment 2026-12-02 ~13:32 CT — Navigator replan rule + decision-trace requirement (founder refinement)

Founder refinement on voice (2026-12-02 ~13:32 CT), building on the single-subgoal amendment above (~13:31 CT):

1. **Proceed-on-complete / replan-on-failure is the Navigator's standing behaviour inside this experiment.** After each single subgoal is fed: if it completes, the Navigator proceeds to the next subgoal. If it does NOT complete, the Navigator may replan or feed a different subgoal instead. A replan or substitution is a Navigator decision taken at a specific point in the trajectory — it is not an invisible retry, and it does not relax the single-subgoal rule: whatever is fed next is still exactly one subgoal, measured on its own.
2. **Decision-trace requirement (measurement obligation of the experiment).** Every chained run must meticulously document its decision trace. Required trace fields, per subgoal attempt: **the subgoal fed · its outcome · every backtrack/replan decision, with its point in the trajectory** (which subgoal attempt it followed and what it replaced or changed). A run without a complete decision trace does not count as a measured chained run.
3. **Derived quantities the traces must support.** From the traces, the experiment must be able to report, per task solution: the number of replans/backtracks, and the steps and effort spent on backtracking and replanning. **"Effort" is defined only from quantities the harness already records** — steps, frames / sim time (and wall time, as recorded in the eval record), and replan count (the design's record format, DESIGN §13, already records plan rewrites). No new metric is invented by this amendment. Effort spent on backtracking/replanning for a task = the steps and frames/time consumed by subgoal attempts that did not complete plus the attempts issued under a replan, reported alongside the task's completion outcome — a task completed after replans is still a completion, with its replan cost reported next to it, never absorbed silently into the completion figure.
4. **Design gap flagged (not assumed away).** The eval harness records steps, frames/sim time, and wall time per *episode* (whole task), and DESIGN §13 requires per-subgoal completion/failure class and plan rewrites — but §13 does not yet explicitly require **per-attempt step/frame consumption** (the steps and frames each individual subgoal attempt used). Without that field, backtracking effort can be counted in replans but not fully costed in steps/frames per attempt. This is recorded here as a design gap for the design's next revision / pre-registration finalization to close; this amendment does not pretend the field already exists.

**D1 (80% provisional) and D2 (stop-and-report) remain RULED as above. D3–D8 remain OPEN.** This amendment changes no ruled text and no decision; launch remains blocked on the remaining rulings. Full entry: `PROGRESS_LOG.md`, 2026-12-02 ~13:32 CT.

### Amendment 2026-12-02 ~13:38 CT — D3 RULED

Founder ruling on voice (2026-12-02 ~13:38 CT): **D3 is ruled as recommended — for never-engage (F0) scenes, PRIM-001 stays measurement-only; its output is a training-data specification handed to the FL lane, not a search result and not a training launch.** In the ruling's terms: for F0 families the experiment measures and specifies what is missing; it does not invent chunks for scenes the driver never engages, and it launches no training from inside PRIM-001 — any training on the specification is the FL lane's work under its own governance. The D3 row in the table above therefore reads RULED (measurement-only; output = training-data specification to the FL lane); the table itself is part of the registered text and is not edited — this note is the amendment of record. `DESIGN.md` §4 (F0 stratum) is aligned to this ruling the same date. **D1 (80% provisional), D2 (stop-and-report), and D3 (measurement-only for F0) are RULED. D4–D8 remain OPEN.** Launch remains blocked on the remaining rulings. Full entry: `PROGRESS_LOG.md`, 2026-12-02 ~13:38 CT.

### Amendment 2026-12-02 ~13:38 CT — D4 RULED

Founder ruling on voice (2026-12-02 ~13:38 CT): **D4 is ruled as recommended — seal a stratified per-family lockbox subset chosen by lot before the search starts, including photoreal variants; lockbox scenes are touched only by chained end-to-end runs, never by chunk tuning or memory writes; lockbox size is DERIVE-FROM-PILOT (from the variance of chained outcomes), ratified by the founder at pre-registration.** The lockbox **size is not yet a number**: it is a derive-from-pilot quantity — computed from the variance of chained outcomes measured in the pilot (P2) — and it becomes a number only when the founder ratifies it at pre-registration finalization. No size is asserted by this amendment or anywhere in the registered text. The D4 row in the table above therefore reads RULED (sealed stratified per-family lockbox, chosen by lot pre-search, photoreal variants included; chained-runs-only contact; size derive-from-pilot, founder-ratified at pre-registration); the table itself is part of the registered text and is not edited — this note is the amendment of record. `DESIGN.md` §4 (split / lockbox) is aligned to this ruling the same date; the D4 recommendation row in the design's One-Page Summary stands as written (the ruling adopted it). **D1 (80% provisional), D2 (stop-and-report), D3 (measurement-only for F0), and D4 (sealed lockbox, size derive-from-pilot) are RULED. D5–D8 remain OPEN.** Launch remains blocked on the remaining rulings. Full entry: `PROGRESS_LOG.md`, 2026-12-02 ~13:38 CT.

### Amendment 2026-12-02 ~13:39 CT — D5 RULED (with modification)

Founder ruling on voice (2026-12-02 ~13:39 CT): **D5 is ruled with a modification — the per-chunk budget uses the certified-duration × 1.2 formula, but be more generous at the start for measurement, because the timings are not known well yet.** Registered terms:

1. **Budget rule.** Per-chunk budget = the chunk's certified duration × 1.2 (the founder's formula, as proposed in the design).
2. **Early-measurement allowance (flagged).** At the start of the experiment, budgets are set **more generously than the formula**, for measurement, because chunk timings are not yet known well. This generosity is an **early-measurement allowance**: a temporary loosening while timings are poorly known, to be tightened to the × 1.2 formula once timings are measured. Its magnitude is **set at run setup and reported with each result**; no generosity factor and no tightening date are asserted by this amendment.
3. **Hard ceiling (founder).** A primitive cannot take longer than the total task solution: a single primitive is capped at **1 minute** — the task budget. No chunk budget, whether from the formula or the allowance, may exceed it.
4. **Total-task accounting.** Total-task time accounting is still reported on every result (Σ chunk budgets vs the whole-task budget), so chunking cannot win by silently spending more time.

The D5 row in the table above therefore reads RULED (certified-duration × 1.2; early-measurement allowance as flagged; 1-minute per-primitive ceiling; total-task accounting on every result); the table itself is part of the registered text and is not edited — this note is the amendment of record. `DESIGN.md` is aligned to this ruling the same date (head amendment note; §5 chunk budget; §14 register; and the D5 row of the One-Page Summary — amended to the ruled terms, since the ruling modified the recommendation rather than adopting it as written). **D1 (80% provisional), D2 (stop-and-report), D3 (measurement-only for F0), D4 (sealed lockbox, size derive-from-pilot), and D5 (× 1.2 budget with early-measurement allowance and 1-minute ceiling) are RULED. D6–D8 remain OPEN.** Launch remains blocked on the remaining rulings. Full entry: `PROGRESS_LOG.md`, 2026-12-02 ~13:39 CT.

### Amendment 2026-12-02 ~13:41 CT — D6 RULED (substantive modification)

Founder ruling on voice (2026-12-02 ~13:41 CT): **D6 is ruled with a substantive modification — PRIM-001 works only with the 100 scenes that already have certified solutions, so a scene is NEVER declared unsolvable.** Registered terms:

1. **Scene universe.** The experiment's scenes are the 100 scenes of the closed-loop eval, each of which already has a certified solution (Scope, above). A solution for every scene in the universe is therefore known to exist.
2. **"Unsolvable" is not an available verdict.** Nowhere in PRIM-001 — no endpoint, kill criterion, stratum, or record — may a scene be declared unsolvable, and no equivalent scene-level impossibility declaration ("no solution exists") is available.
3. **The only failure declaration.** The strongest declaration this experiment can make about a scene is that **the primitive approach could not find a solution (or an alternative solution) for that scene** — a statement about the approach, not about the scene.
4. **Requirements for that declaration.** It is made only when **(a) the explore budget is exhausted** (budget set at pre-registration) **and (b) a two-judge panel certifies the failure** from the exploration record — certifying **the approach's failure, not the absence of a solution**.

The D6 row in the table above therefore reads RULED with substantive modification (no scene is ever declared unsolvable; the only declaration is a panel-certified primitive-approach failure after the explore budget is exhausted); the table itself is part of the registered text and is not edited — this note is the amendment of record. `DESIGN.md` is aligned to this ruling the same date (head amendment note; §12; the D6 row of the One-Page Summary — amended to the ruled terms, since the ruling modified the recommendation; plus a full-design wording sweep for scene-level impossibility language, whose only carriers were those same two locations). **D1 (80% provisional), D2 (stop-and-report), D3 (measurement-only for F0), D4 (sealed lockbox, size derive-from-pilot), D5 (× 1.2 budget with early-measurement allowance and 1-minute ceiling), and D6 (approach-failure declarations only; no unsolvable verdicts) are RULED. D7–D8 remain OPEN.** Launch remains blocked on the remaining rulings. Full entry: `PROGRESS_LOG.md`, 2026-12-02 ~13:41 CT.

### Amendment 2026-12-02 ~13:42 CT — D6 CORRECTION (level of the failure declaration)

Founder correction on voice (2026-12-02 ~13:42 CT), minutes after the D6 ruling above: **the failure declaration is at the level of the WHOLE PIPELINE — the Planner → Navigator → Driver loop, plan to primitives — not a single primitive, and not "the primitive approach."** A single primitive is never expected to find a full solution, so no primitive and no primitive-level approach is the unit that can be declared to have failed to find one.

**Supersession.** This correction **supersedes the level wording of the ~13:41 CT D6 amendment above** — specifically its item 3 ("the primitive approach could not find a solution (or an alternative solution) for that scene") and every equivalent phrasing. The rest of the D6 ruling stands unchanged: a scene is NEVER declared unsolvable (all 100 scenes have certified solutions), and the declaration still requires **(a) the explore budget exhausted** and **(b) a two-judge panel certifying the failure** — what changes is the certified object: the panel certifies **the pipeline's failure**, not an approach's failure and not the absence of a solution.

**Wording of record.** The declaration, where made, reads: **"the pipeline (plan–navigator–driver loop) did not find a solution"** for that scene.

`DESIGN.md` is aligned to this correction the same date (correction amendment note; §12; the D6 row of the One-Page Summary; plus a sweep for phrasing attributing solution-finding to a single primitive or to "the primitive approach" as the failing unit — the aligned locations were the only carriers). **D1–D6 remain RULED, D6 as corrected. D7–D8 remain OPEN.** Launch remains blocked on the remaining rulings. Full entry: `PROGRESS_LOG.md`, 2026-12-02 ~13:42 CT.

### Amendment 2026-12-02 ~13:43 CT — D7 RULED

Founder ruling on voice (2026-12-02 ~13:43 CT): **D7 is ruled as recommended — the six kill criteria (Pre-registered kill criteria, above) are adopted as written; their margins are NOT set by invented numbers today.** Registered terms:

1. **Criteria adopted as written.** Composition, gap, memory, ontology, novelty, transfer — the six criteria stand in the form registered above.
2. **Margins derive from measurement.** Every margin the criteria reference (the composition improvement margin, the isolation-gap bound, the transfer spot-check criterion, and the search budget they are evaluated against) is **derived from the P2 pilot measurements** and **ratified by the founder at pre-registration finalization**. No margin number is registered today.
3. **Defect rule.** Any margin figure appearing anywhere — in any record, brief, plan, or result — before that P2 derivation and founder ratification is a **defect**, to be flagged and removed, never copied forward.

The D7 row in the table above therefore reads RULED (six criteria adopted as written; margins derive-from-P2, founder-ratified at pre-registration finalization; no numbers today); the table itself is part of the registered text and is not edited — this note is the amendment of record. `DESIGN.md` is aligned to this ruling the same date (head amendment note; §8; the D7 row of the One-Page Summary; §14 register). **D1 (80% provisional), D2 (stop-and-report), D3 (measurement-only for F0), D4 (sealed lockbox, size derive-from-pilot), D5 (× 1.2 budget with early-measurement allowance and 1-minute ceiling), D6 (pipeline-failure declarations only; no unsolvable verdicts — as corrected ~13:42 CT), and D7 (kill criteria adopted as written; margins derive-from-P2) are RULED. D8 remains OPEN.** Launch remains blocked on the remaining ruling. Full entry: `PROGRESS_LOG.md`, 2026-12-02 ~13:43 CT.

### Amendment 2026-12-02 ~13:44 CT — D8 RULED; DECISION SET D1–D8 COMPLETE

Founder ruling on voice (2026-12-02 ~13:44 CT): **D8 is ruled as recommended — only panel-certified outcomes write back to memory as solution records; explore-and-learn output writes only as flagged advisory lessons, never as solutions.** The D8 row in the table above therefore reads RULED (certified-only memory writes; explore-and-learn output = flagged advisory lessons only, never solutions); the table itself is part of the registered text and is not edited — this note is the amendment of record. `DESIGN.md` is aligned the same date (head amendment note; §11 step 5 confirmed as the ruled text; the D8 row of the One-Page Summary stands as written — the ruling adopted it).

**DECISION SET COMPLETE.** With this ruling, all eight founder decisions are RULED:

- **D1** — 80% chained whole-task reliability bar, provisional.
- **D2** — stop-and-report on P0 failure; no scope expansion without a separate founder ruling.
- **D3** — F0 measurement-only; output = training-data specification to the FL lane.
- **D4** — sealed stratified per-family lockbox, chosen by lot pre-search; size DERIVE-FROM-PILOT, founder-ratified at pre-registration finalization.
- **D5** — per-chunk budget = certified duration × 1.2, with the early-measurement allowance; 1-minute per-primitive ceiling; total-task accounting on every result.
- **D6** — pipeline-level failure declaration only ("the pipeline (plan–navigator–driver loop) did not find a solution"), as corrected ~13:42 CT; a scene is never declared unsolvable.
- **D7** — six kill criteria adopted as written; margins DERIVE-FROM-PILOT (P2), founder-ratified at pre-registration finalization; no margin numbers today.
- **D8** — certified-only memory writes; explore-and-learn output writes only as flagged advisory lessons, never as solutions.

**What remains before launch:** (i) precondition probes P0–P2 — scoped in `P0-P2_SCOPING.md` (this folder), then run under the FL launch ledger's governance; (ii) founder ratification of the derived quantities — the D4 lockbox size and the D7 kill-criteria margins — at pre-registration finalization, from P2's measurements; (iii) the per-primitive bar and trial counts derived under D1 at finalization. Launch remains blocked until all three are filed. Full entry: `PROGRESS_LOG.md`, 2026-12-02 ~13:44 CT.

### Amendment 2026-12-02 ~13:45 CT — Standing instruction: logging and reproducibility (founder, voice)

Founder standing instruction (voice, 2026-12-02 ~13:45 CT), applying to this experiment from the P0–P2 scoping onward: **meticulously measure, log, and save EVERYTHING — all experiment steps and all decision traces — so the experiment can be completely reproduced, and so the traces can be used in the future as training data.** Registered terms:

1. **Persistence obligation.** Every step, measurement, and decision trace of the experiment is persisted. No phase of PRIM-001 runs on throwaway logging that would have to be reconstructed later.
2. **Standard (a) — complete reproducibility.** The saved record must be sufficient for an independent party to re-run the experiment from the record alone: inputs, configurations, hashes, seeds, environment and serving pins (the P1 pin set), and per-step records.
3. **Standard (b) — training-data usability.** Traces are saved in a structured, machine-readable form suitable for future use as training data — not only as human-readable logs. The decision traces (subgoal fed · outcome · every backtrack/replan decision, per the ~13:32 CT amendment) are first-class records in that structured form.
4. **Scoping consequence.** The concrete record schema and storage layout satisfying both standards are an explicit output of the P0–P2 scoping (`P0-P2_SCOPING.md`), in force from P0 onward. This amendment sets the requirement; it does not itself assert a schema.

This instruction changes no ruled decision (D1–D8 stand as ruled). Full entry: `PROGRESS_LOG.md`, 2026-12-02 ~13:45 CT.
