# PRIM-001 — P0–P2 Precondition Probes: SCOPING

**Status: SCOPING ONLY — nothing in this document has been run.** Prepared 2026-12-02 (~13:45 CT) under the founder's direction of the same date, after the D1–D8 decision set was completed (~13:44 CT). Design of record: `DESIGN.md` §3 (probe definitions), read together with all registered amendments (D1–D8; single-subgoal measurement unit, ~13:31 CT; Navigator replan rule + decision trace, ~13:32 CT; logging-and-reproducibility standing instruction, ~13:45 CT). Preregistration: `PREREGISTRATION.md`. Progress log: `PROGRESS_LOG.md`.

**Number discipline:** this scoping asserts no grid size, no lockbox size, no kill margin, no trial count, and no probe duration. Every such quantity is either measured by the probes below or derived from their measurements and ratified by the founder at pre-registration finalization.

## 0. Cross-cutting constraints (apply to P0, P1, P2 alike)

- **Compute class.** All three probes are sim/eval work on the DGX (the sim stack, scenes, and checkpoints live there), serving on CPU as the eval ran (DESIGN §10). DGX standing rules bind: job guard only, whole-box ≤70%, 16 GB MemAvailable floor.
- **Live constraint — FL priority and the ledger.** EXT-MATCHED (FL Stage-2 cell) is live and holds the DGX fleet lock; its registered expectation is ~56–68 h from 2026-12-02 ~11:13 CT — roughly two-plus days. FL training has absolute priority. Probe launches are governed by the FL LAUNCH_LEDGER (single named launcher lane; ledger entry before any launch): **probes queue behind the FL ledger — they do not preempt, displace, delay, or GPU-share with EXT-MATCHED or any FL cell.** A probe runs only in a lawful ledger slot/gap; a guard preflight refusal defers the probe at unchanged settings (eval precedent, DESIGN §10) — a deferred probe loses time, never validity.
- **Order.** P1's pin precedes any measurement that counts (P0's read and all of P2 are quoted only under a verified pin). P0 and P2 run on search-set eye scenes only; the sealed lockbox (D4) is drawn before search activity and is never touched by any probe.
- **Certification discipline.** Standing discipline applies to probe packages unchanged (DESIGN §9): replay-verification, two-judge blind panels, Gates S-0/S-1/S-2, gripper-release standard. Judges are blind to checkpoint identity (codes only).
- **Logging from the first probe.** The §5 logging/reproducibility implementation is in force from P0 onward; no probe runs on throwaway logging.

## 1. P0 — Subgoal-addressability probe (DESIGN §3)

**Question.** Do the three eval checkpoints' behaviours separate by subgoal at all? They were trained and evaluated under a single whole-task instruction string per family (scene inventory `task_string`); if a text subgoal does not steer a checkpoint, there is no granularity to measure for that checkpoint and the packaging grid has nothing to act on.

**What it runs.** On a small set of pilot scenes (DESIGN §4: eye search-set scenes — the only family with positive controls), each checkpoint is handed subgoals that differ only in the requested end state for the same start state (the design's example: grasp-and-lift vs reach-only), one subgoal at a time (single-subgoal unit, ~13:31 CT amendment). Checkpoints under probe — the existing set named under D2: **centralized, S1-K25-INC, S1-K25-QA** — each identified by the full §13 version tuple. No training, no architecture change, no conditioning head: inference-time probing of the checkpoints exactly as they exist.

**What it measures.** Per checkpoint: whether behaviour and end states (physics telemetry) separate by the subgoal handed — per-subgoal completion/failure class under the §13 record format, with staged-state evidence for the comparison. The measurement is the separation itself, per checkpoint; checkpoints are never pooled into a single read.

**Pass/fail read.** PASS (per checkpoint): behaviour/end states separate by subgoal → that checkpoint is subgoal-addressable and enters the packaging grid and the search. FAIL (per checkpoint): behaviour does not separate → that checkpoint is not subgoal-addressable. The read is per checkpoint, not program-wide: one checkpoint's failure does not stop the others.

**D2 consequence (RULED).** On a FAIL read for a checkpoint: **stop for that checkpoint and acknowledge/report it** (stop-and-report, D2). There is no workaround inside PRIM-001 — no silent scope expansion into training, architecture changes, or a conditioning head; any such step needs a separate founder ruling. The founder hypothesis registered under D2 (full-task training teaches trajectory pieces, and the model's language component should let a simpler subgoal be performed from full-task learning) is exactly what this probe tests; it is not assumed true.

**Inputs needed.** The three checkpoints (paths per RESULTS §b, hashes under the P1 pin); eye search-set pilot scenes with their certified trajectories/states; the contrasting subgoal statements (ledger vocabulary + object references, per DESIGN §5.3, reviewed and frozen for the probe); the §13 record machinery including the §5 logging implementation.

**Expected outputs.** Per checkpoint: an addressability verdict with the staged-state/telemetry evidence behind it; the per-subgoal records (which also seed the packaging-grid design for passing checkpoints). **Decision fed:** per checkpoint, grid/search eligibility — and, on any FAIL, the D2 stop-and-report to the founder.

## 2. P1 — Determinism and serving-path pin (DESIGN §3)

**What must be pinned and recorded** (the pin set; every later record carries it via the §13 version tuple):

- checkpoint hash for each of the three checkpoints;
- quantization / serving configuration (the eval's CPU serving path as run — `CLEVAL_DEVICE=cpu` precedent);
- sampler settings;
- sim build and physics configuration — collisions/contact settings in the certified configuration (the named prior failure mode);
- seat (probe-seat identity; seats are never mixed inside a cell).

**What must be verified before any measurement counts.** Same-seat replay determinism demonstrated on probe packages: the same package replayed on the pinned seat reproduces its recorded outcome. Cross-seat deviations are a known, filed finding class (replay-verification backfills); therefore rates are quoted per seat, and no rate from an unpinned or mixed-seat run counts. P0's read is provisional until the pin it ran under is verified; P2 runs only under a verified pin.

**Inputs needed.** Checkpoint files + hashes; the serving-stack configuration as run in the eval; sim build identity; a probe-package set suitable for repeat replay.

**Expected outputs.** The filed pin record (the pin set above, with hashes); the determinism demonstration record (packages replayed, outcomes compared). **Decision fed:** whether any P0/P2 measurement is quotable at all — the gate every later number passes through.

## 3. P2 — Measured pilot (DESIGN §§3–4)

**What it runs.** The full §5–§6 machinery — mechanical chunking from certified trajectories, isolated-mode probing (diagnostic), chained-mode execution under the real navigator bridge (primary endpoint; single-subgoal handoffs; replan rule + decision trace active) — on the **eye family search-set scenes only**. Machinery validation only: **no cross-family claim is drawn from the pilot** [EV]. Budgets under D5 as ruled (× 1.2 formula with the early-measurement allowance in force at the start; 1-minute per-primitive ceiling; total-task time accounting on every result).

**What it measures — the three registered outputs:**

- **(a) Per-probe cost.** True per-probe wall time by mode (isolated / chained), judging throughput, staging overhead. *Feeds:* the full grid's cell count and schedule, computed from these measurements — never estimated in advance — and pre-registered. **Founder-ratification item: the grid size/schedule as computed.**
- **(b) Chained-outcome variance → D4 lockbox size.** The variance of chained outcomes across the pilot's chained runs, from which the lockbox size is derived (D4: DERIVE-FROM-PILOT). The pilot's chained runs are search-set runs; the derivation consumes their variance. The lockbox itself is drawn by lot (stratified per family, including photoreal variants) before search activity and is not touched by the pilot. **Founder-ratification item: the lockbox size (scenes per family / total) as derived.**
- **(c) D7 margin inputs.** The measurement inputs from which the six kill criteria's margins are derived: the chained behaviour the composition margin is measured against (read against the eval's whole-task baseline, 4/300 program-wide), the isolation-gap distribution the gap bound is set from, and the pilot behaviour the memory, ontology, novelty, and transfer criteria read — each as measured in the pilot, with the derivation stated, not just the resulting number. **Founder-ratification item: each of the six margins, as derived.**

**Also sized by P2 (D1 completion).** The per-primitive success bar (derived from the ruled 80% chained target via the conservative independence bound) and trial counts (sized from the accepted confidence width) are computed at finalization from pilot measurements. **Founder-ratification item: per-primitive bar + trial counts as derived.**

**Record-format gap P2 must close (flagged, from the ~13:32 CT amendment).** Per-attempt step/frame consumption — the steps and frames each individual subgoal attempt used — is not yet an explicit required field in the §13 record format; without it, backtracking/replanning effort is countable in replans but not fully costed per attempt. **Scoping decision: the field is added to the §13 record format as part of the §5 schema work, before P0 runs** — P0's and P2's own traces are the first records that must carry it, and retrofitting after the pilot would leave the pilot's replan costs uncosted. The schema change is filed as a design revision note, not silently absorbed.

**Inputs needed.** Eye search-set scenes + certified trajectories/durations (`scene_inventory.csv`); the three checkpoints under the verified P1 pin; the frozen ontology and segmentation rule (DESIGN §§7, 5); the §13 record machinery including §5 logging; judging-panel capacity (throughput is itself a measured output).

**Expected outputs.** The three registered outputs (a)–(c), each with its derivation; the D1 bar/trial-count derivation; the pilot's own complete record set under §5. **Decisions fed:** pre-registration finalization — the founder ratifies the derived quantities (§6 checklist), and the experiment's launch is unblocked or sent back.

## 4. Probe summary

| Probe | Runs | Measures | Decision it feeds |
|---|---|---|---|
| P0 | Contrasting single subgoals, same start state, eye pilot scenes × 3 checkpoints | Per-checkpoint behavioural separation by subgoal | Per-checkpoint grid eligibility; on FAIL, D2 stop-and-report |
| P1 | Pin + same-seat replay of probe packages | Determinism under the pinned serving path | Whether any measurement counts |
| P2 | Full §5–§6 machinery, eye search-set only | (a) per-probe cost · (b) chained-outcome variance · (c) D7 margin inputs (+ D1 bar/trials) | Grid size/schedule; lockbox size; kill margins — all founder-ratified at finalization |

## 5. Logging and reproducibility implementation (founder standing instruction, 2026-12-02 ~13:45 CT)

**Requirement (founder, standing).** Meticulously measure, log, and save EVERYTHING — all experiment steps and all decision traces — so the experiment can be completely reproduced, and so the traces can be used in the future as training data. Two standards, both binding from P0 onward:

- **(a) Complete reproducibility.** An independent party can re-run the experiment from the saved record alone: inputs, configs, hashes, seeds, environment/serving pins (the P1 pin set), per-step records.
- **(b) Training-data usability.** Traces saved in a structured, machine-readable form suitable for future use as training data — not only human-readable logs. Decision traces (subgoal fed · outcome · every backtrack/replan decision with its point in the trajectory) are first-class records in that structured form.

**Scoping item (explicit output of this scoping).** Before P0 runs, the scoping produces — and the run setup implements — a **record schema and storage layout** meeting both standards, covering: every probe/grid/chained step; every measurement; decision traces and replans; budgets consumed (chunk-level and total-task); verdicts and panel identity; the full §13 version tuple per record; and the per-attempt step/frame field of §3 above. Storage follows the append-only, index-of-record discipline of DESIGN §11 step 2 (the index of record lives locally under version control; mirrors are snapshots, never the database). **No phase — P0 included — may run on throwaway logging and be reconstructed later**; a run whose records do not meet both standards is not a measured run (extending the decision-trace rule of DESIGN §§6/13).

**Not asserted here.** The concrete schema (field list, formats, file layout) is the scoping output named above, produced at run setup and filed with the P1 pin record; this document names the coverage and the standards, and invents no schema.

## 6. Ratification package checklist (what P2 hands the founder at pre-registration finalization)

- [ ] P0 per-checkpoint addressability verdicts + evidence (and, for any FAIL, the D2 stop-and-report as filed)
- [ ] P1 pin record (pin set + hashes) and the same-seat determinism demonstration record
- [ ] (a) Per-probe cost measurements (isolated/chained wall time, judging throughput, staging overhead) → computed grid cell count and schedule, for ratification
- [ ] (b) Chained-outcome variance from the pilot → derived D4 lockbox size (per family / total), for ratification
- [ ] (c) D7 margin inputs → the six derived kill-criteria margins, each with its derivation stated, for ratification
- [ ] D1 completion: per-primitive bar (from the 80% chained target via the independence bound) and trial counts (from the accepted confidence width), as derived, for ratification
- [ ] §13 record-format revision filed: per-attempt step/frame consumption field added
- [ ] Record schema + storage layout (§5) as implemented from P0, with a sample record set demonstrating both standards (reproducibility + machine-readable traces)
- [ ] Updated LAUNCH_LEDGER entry prepared for the grid launch (single named launcher lane; probes' ledger history attached)

*End of scoping. No probe is launched by this document; launches occur only through the FL LAUNCH_LEDGER when a lawful slot exists.*
