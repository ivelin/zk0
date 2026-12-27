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

## Chained-run pass rate against the bar (Qualification Standard)

- **Computation:** share of continuous whole-task plan-following runs —
  a Driver executing the ordered, back-to-back segment prompts that
  represent a task's solution in one scene with **zero resets between
  segments** — that achieve whole-task PASS under the governing
  whole-task judging brief (clean seating/engagement, gripper
  open/released, clean disengagement, contact-free settle tail, no
  post-release undo), reported alongside **mandatory per-segment
  boundary attribution** (which transition failed and the re-entry state
  at each boundary).
- **Source:** chained evaluation reports, with per-segment boundary
  attribution and decision traces for failure localization.
- **Target (the qualification bar):** **≥50% pooled chained whole-task
  completion over ≥500 chains**, with **≥40% per-task floor** (source:
  founder ruling, 2026-12-25,
  `rules/FULL-TASK-QUALIFICATION-STANDARD.md`; supersedes the earlier
  provisional 80% PRIM-001 figure of 2026-12-02 until revised through a
  formal panel and preregistration update).
- **Qualification & diagnostics rule:** this chained whole-task
  completion figure is **THE sole qualification standard** for Driver
  checkpoints, Planner/Navigator claims that depend on Driver execution,
  and architecture/training cell KEEP decisions. Segment-level,
  per-primitive, highest-milestone, or mean-progress numbers are
  **diagnostics only** — never presented as qualification, passing, or
  certification on any surface, never grandfathered, and always
  explicitly labelled diagnostic alongside the chained completion figure
  (or **UNQUALIFIED** when no chained readout exists yet). A cell that
  improves segment scores without improving chained whole-task
  completion is **not a KEEP**.

## Frontier virtual-driver ceiling pass rate (Segment Thesis QA)

- **Computation:** intent-to-treat (ITT) share of stitched end-to-end
  full-task replays excluding unresolved infrastructure-class exits
  (`whole_task_PASS / (scenes_attempted − INFRA_EXHAUSTED − INCOMPLETE_TIME)`)
  — produced by a frontier virtual driver executing the identical
  qualification plans **one segment at a time** under strict interface
  parity (current camera views — plus robot-intrinsic proprioception
  where the real Driver receives it — and current segment prompt only,
  memoryless, no privileged scene or object state, zero resets,
  achieved-state chaining across borders,
  per-segment video and telemetry recorded and stitched continuously) —
  ruled whole-task PASS by an **independent two-family judging panel**
  reading full video (and required end-state telemetry where configured)
  under the governing whole-task brief (including the no-undo settle
  tail). Published alongside the strict sensitivity bound retaining both
  `INFRA_EXHAUSTED` voids and `INCOMPLETE_TIME` wall-guard exits as
  failures (`whole_task_PASS / scenes_attempted`), the three-way
  per-border attribution breakdown (`Infrastructure` / `Plan/Contract`
  / `Subject/Execution`, plus secondary scene-level `mixed`
  compound-cause annotations when distinct infrastructure and execution
  failures co-occur), border-failure and recovery co-statistics when
  continuation mode is active, the per-scene **three-way split** against
  candidate Driver panel verdicts (both pass / ceiling-only / neither),
  and per-segment boundary attribution logs. Every ceiling readout must
  explicitly distinguish a **segment-contract ceiling** from a
  **whole-task search ceiling**, label any cap- or timeout-starved run
  as a **starved lower bound** rather than a ceiling, and publish
  mandatory funnel telemetry (turns and steps consumed vs. caps,
  cap/stall/wall-guard/timeout termination rates, false completion
  declarations, attempt counts with `pass@1` vs. `pass@k` where resets
  are permitted, and stage-by-stage capture conversion funnels)
  alongside headline rates. Border verdicts are
  diagnostics/process gates only — never headline qualification rates and
  never a substitute for standalone `Leg 2` segment certification.
  Mechanical scorer outputs are supporting evidence only; the whole-task
  panel's verdict is the result of record.
- **Source:** frontier ceiling QA reports, stitched replay blind packs,
  independent two-family panel verdict records, start-state-blind
  adjudication logs, and per-segment boundary attribution logs
  (`rules/SEGMENT-THESIS-AND-CEILING-QA.md`).
- **Target:** diagnostic ceiling bar (not a checkpoint qualification
  score); separates plan/segmentation defects (`neither pass`) from
  Driver capability gaps (`ceiling-only pass`). **Standing re-run
  rule:** re-run whenever the segment vocabulary, cutter, or judging
  brief changes materially (auditor rules on materiality per the seal
  registry; founder rulings, 2026-12-25 & 2026-12-26).

## Skeleton items

- Readout turnaround: time from checkpoint handover to delivered
  readout. Target: not yet ruled.
- Battery fault-isolation coverage: share of batteries whose harness
  isolates a single attempt's crash without halting the battery.
  Expected practice since the battery-halt incident of 2026-12-08
  (a battery stopped partway through its attempts because one attempt's
  missing-texture error had no isolation; source: incident record).
  A numeric target: not yet ruled.
