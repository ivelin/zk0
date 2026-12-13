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
- Chained end-to-end results against the registered bar, with chain
  failures attributed back to components through the decision traces.
- Segment-completion scores: trained drivers scored on the recorded,
  ordered segment list of record — a cheaper readout that complements
  holdout trajectory scoring. Diagnostic only: not the headline of a
  readout and not composability evidence; the headline is chained
  whole-task completion (see `key-metrics.md`, "Chained-run pass rate
  against the bar"; CurrentDojo panel consensus C1, 2026-12-12).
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
4. **Chained evaluation.** Whole-task runs — planning, navigation, and
   driving together — judged against the registered bar, with failures
   attributed through decision traces.
5. **Eval-set production.** New evaluation sets built and registered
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
  this floor's statistics never upgrade a measurement into a
  certification.
- Component certification keeps its standalone role, but it is not
  evidence of composability. Composability is judged only by chained
  whole-task performance (see the chained evaluation section of
  `key-metrics.md` and the readout rules in this pack).
- Scoring never proceeds on an unverified staged copy: a checkpoint
  found corrupt in staging is restored from the canonical store's
  pinned copy and re-scored.
