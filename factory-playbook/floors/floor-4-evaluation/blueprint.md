# Floor 4 — Evaluation

## Charter

Floor 4 is measurement. It owns:

- Holdout partitions and their lineage.
- Registered readouts: the factory's scored results of record.
- Eval-set production.
- Repetition batteries and the determinism statistics they produce.
- Chained end-to-end evaluation: whole tasks, run through every stage
  together.
- Per-class attribution: which classes or components a result comes
  from, traced through decision records.

The floor's statistics are measurements, never certifications. A score
says what was measured, on which episodes, under which registered
design — nothing more.

## Inputs

- Trained checkpoints from Floor 3 (training), each with its run record
  and the freeze record it cites.
- Certified episode pools from Floor 1 (data sourcing and
  certification), from which holdout partitions are drawn.
- Registered designs for comparative evaluations, preregistered before
  measuring (see `rules/PREREGISTER-BEFORE-MEASURING.md`).

## Outputs

- Registered readouts: headline scores, per-class breakdowns, and the
  partition lineage that lets any score be traced to the exact episodes
  scored.
- Battery statistics: distributions over repeated attempts, not single
  runs.
- Chained end-to-end results against the registered qualification bar
  (`rules/FULL-TASK-QUALIFICATION-STANDARD.md`: ordered back-to-back
  segment prompts executed continuously with zero resets, whole-task
  PASS, ≥50% pooled over ≥500 chains and ≥40% per-task floor), with
  mandatory per-segment boundary attribution (which transition failed
  and the re-entry state at each boundary).
- Segment-thesis ceiling QA readouts (`rules/SEGMENT-THESIS-AND-CEILING-QA.md`):
  frontier virtual-driver ceiling scores over the identical full-task
  plans (one segment at a time, strict interface parity, per-segment
  recording, stitched continuous replay, judged end to end by an
  independent two-family panel), with per-scene three-way splits
  (both pass / ceiling-only / neither) and boundary attribution routing
  plan or segmentation defects back to the cutter repair loop.
- Segment-completion scores: trained drivers scored on isolated or
  individual segments. **Diagnostic only** — used for training signal,
  boundary attribution, and failure localization, and **never**
  presented as qualification, passing, or certification on any surface
  (playbook, cell specs, readouts, or status pages). Prior segment-only
  results are never grandfathered into qualification; any checkpoint
  without a chained readout under this standard is **UNQUALIFIED**.
  Architecture and training cells that improve segment scores without
  improving chained whole-task completion are not a KEEP (founder
  ruling, 2026-12-25; see `rules/FULL-TASK-QUALIFICATION-STANDARD.md`
  and `key-metrics.md`, "Chained-run pass rate against the bar").
- Holdout integrity audit results.

## Workstreams

1. **Holdout governance.** Seeded, registered draws with an eligibility
   audit; the holdout fence kept; partition lineage recorded.
2. **Registered readouts.** Scoring runs executed exactly as
   preregistered, reported with episode counts and segment counts as
   separate lines, always.
3. **Repetition batteries.** Closed-loop evaluations repeated to produce
   determinism statistics, with per-attempt fault isolation so one
   attempt's crash never halts the battery.
4. **Chained evaluation (the qualification standard).** Whole-task
   plan-following runs — a Driver executing the ordered, back-to-back
   segment prompts representing a task solution continuously with zero
   resets, judged against the registered qualification bar with
   mandatory per-segment boundary attribution. Planner and Navigator
   claims that depend on Driver execution inherit this standard.
5. **Segment-thesis ceiling QA.** Frontier virtual-driver ceiling runs
   testing both clauses of the segment thesis (finite primitives and
   one-at-a-time composability) under strict interface parity: one
   segment at a time with no lookahead and no privileged state, full
   per-segment video and telemetry recording, continuous stitched
   replay, and independent two-family panel judging as the verdict of
   record (`rules/SEGMENT-THESIS-AND-CEILING-QA.md`). Re-run whenever
   the segment vocabulary, cutter, or judging brief changes materially
   (auditor rules on materiality per the seal registry).
6. **Eval-set production.** New evaluation sets built and registered
   with the same governance as holdouts.

## Assets the floor owns

- Holdout partitions and their draw records.
- Scoring code and metric definitions of record.
- Readout archive, with lineage for every published score.
- Battery harnesses with per-attempt fault isolation.

## Boundaries

- Floor 4 trains nothing. Checkpoints arrive from Floor 3; this floor
  only measures them.
- Floor 4 certifies no training data. Certification belongs to Floor 1;
  this floor's statistics never upgrade a measurement into a data
  certification.
- Component and segment diagnostics keep their standalone debugging
  role, but they are never qualification or composability evidence.
  Driver qualification and composability are judged **only** by
  continuous end-to-end chained whole-task completion
  (`rules/FULL-TASK-QUALIFICATION-STANDARD.md` and `key-metrics.md`).
  Planner/Navigator claims that depend on Driver execution inherit this
  standard, and no architecture or training cell is a KEEP unless it
  improves chained completion.
- Scoring never proceeds on an unverified staged copy: a checkpoint
  found corrupt in staging is restored from the canonical store's
  pinned copy and re-scored.
- Every segment prompt served in chained evaluation or ceiling QA must
  be self-contained and human-executable from prompt plus camera views
  alone (`rules/SELF-CONTAINED-SEGMENT-PROMPTS.md`, enforced inside
  three-leg certification by blocking Leg 0 blind ambiguity screening
  under `../../factory/rules/LEG0-AMBIGUITY-SCREEN.md` and blocking
  Leg 2 blind execution under
  `../../factory/rules/TWO-LEG-SEGMENT-CERTIFICATION.md`; includes the
  canonical simplified-prompt Garbage Register anti-example). Segment
  certification (`Leg 0 + Leg 1 + Leg 2`) and **composition-thesis
  validation** (`rules/SEGMENT-THESIS-AND-CEILING-QA.md`) are distinct
  claims. Runs
  discovered to have served non-self-contained prompts have capability
  attribution suspended until re-run under valid prompts.
