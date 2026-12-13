# Floor 4 — Evaluation: Key Metrics

Metrics of record for the floor. Each metric states how it is computed
and where its source data lives. Targets are stated only where a rule
has set them; otherwise the target is marked not yet ruled.

## Readouts delivered per registered design

- **Computation:** count of readouts delivered that match their
  preregistered design exactly — arms, budgets, scoring rule, and
  partition — with any deviation named in the readout itself.
- **Source:** readout archive and preregistration records.
- **Target:** every readout matches its registered design or names its
  deviation (procedure of record; see
  `rules/PREREGISTER-BEFORE-MEASURING.md`). A numeric delivery-rate
  target beyond that: not yet ruled.

## Holdout integrity

- **Computation:** count of holdout episodes found in any training pool,
  checked by audit against partition lineage records.
- **Source:** holdout draw records, partition lineage, and training
  snapshot freeze records.
- **Target:** zero. The holdout is evaluation-only; a holdout episode
  found in a training pool is a stop-and-report defect (see
  `rules/HOLDOUT-INTEGRITY.md`).

## Scored-class separation

- **Computation:** share of readouts whose headline covers
  camera-checkable episodes only, with record-only episodes scored by
  the same metric and reported separately in the same readout, and with
  episode counts and segment counts reported as separate lines.
- **Source:** readout archive.
- **Target:** every readout (founder ruling, 2026-12-07).

## Repetition counts and distribution widths

- **Computation:** for each closed-loop battery: number of attempts,
  and the spread of outcomes across attempts (reported as a
  distribution, not a single run).
- **Source:** battery reports.
- **Target:** not yet ruled. Battery sizes follow their preregistered
  designs; no factory-wide repetition count has been ruled.

## Chained-run pass rate against the bar

- **Computation:** share of chained whole-task runs — planning,
  navigation, and driving together — that succeed end to end.
- **Source:** chained evaluation reports, with decision traces for
  failure attribution.
- **Target (the bar):** 80% chained whole-task success (source: the
  PRIM-001 decision set, ruling of 2026-12-02; status: provisional).
  Component results do not substitute for this measure.
- **Headline rule:** in every Floor 4 readout, the headline is this
  chained whole-task completion figure, on camera-checkable episodes.
  A highest-milestone, mean-progress, or segment-completion number is
  not the headline and is not composability evidence; where one of
  those numbers is printed, it is labelled diagnostic, and the
  completion figure appears in the same readout. (CurrentDojo panel
  consensus C1, 2026-12-12; the bar above is unchanged — no external
  figure is adopted in its place.)

## Skeleton items

- Readout turnaround: time from checkpoint handover to delivered
  readout. Target: not yet ruled.
- Battery fault-isolation coverage: share of batteries whose harness
  isolates a single attempt's crash without halting the battery.
  Expected practice since the battery-halt incident of 2026-12-08
  (a battery stopped partway through its attempts because one attempt's
  missing-texture error had no isolation; source: incident record).
  A numeric target: not yet ruled.
