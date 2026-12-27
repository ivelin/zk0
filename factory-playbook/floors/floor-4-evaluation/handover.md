# Floor 4 — Evaluation: Handover

## Receives

### From Floor 3 (training)

- **What:** trained checkpoints for scoring, each with its run record:
  the corpus freeze record cited, full configuration, and budget
  accounting.
- **Gate:** the checkpoint is hash-verified against the pinned canonical
  copy before scoring. A staged copy found corrupt is restored from the
  canonical store's pinned copy, the corruption is reported to Floor 3,
  and scoring proceeds only on the restored copy.

### From Floor 1 (data sourcing and certification)

- **What:** certified episode pools eligible for holdout draws.
- **Gate:** holdout governance (`rules/HOLDOUT-INTEGRITY.md`) — draws
  are seeded and registered, with an eligibility audit, and partition
  lineage is recorded at draw time. Episodes drawn into a holdout leave
  the eligible training population permanently.

### From a preregistration

- **What:** the registered design for any comparative evaluation:
  design, arms, budget accounting, and scoring rule, plus the signal
  bar derived from measured variance and ratified before measuring.
- **Gate:** `rules/PREREGISTER-BEFORE-MEASURING.md`. No design, no
  measuring.

## Delivers

### To Floor 3 (training) and the factory record

- **What:** registered readouts: headline scores over camera-checkable
  episodes only; record-only episodes scored with the same metric and
  reported separately in the same readout; per-class attribution;
  episode counts and segment counts as separate lines; and the
  partition lineage behind every score.
- **Gate:** the scored-classes ruling (founder ruling, 2026-12-07).
  A readout that blends the classes, or merges episode and segment
  counts, is not delivered — it is corrected first.

### To the continuous training loop

- **What:** interim and final readouts that Floor 3's adjust step acts
  on, including the readout that judges whether a centralized arm has
  cleared its registered signal bar under the centralized-first gate.
- **Gate:** readouts follow the preregistered design; an interim readout
  is labelled interim and states exactly which checkpoints and episodes
  it covers.

### To decision-makers

- **What:** continuous chained whole-task plan-following results against
  the registered qualification bar (≥50% pooled over ≥500 chains, ≥40%
  per task, zero resets, mandatory per-segment boundary attribution),
  frontier virtual-driver ceiling QA verdicts and three-way splits
  (`rules/SEGMENT-THESIS-AND-CEILING-QA.md`), plus battery statistics
  and diagnostic-labelled segment breakdowns.
- **Gate:** `rules/FULL-TASK-QUALIFICATION-STANDARD.md`,
  `rules/SEGMENT-THESIS-AND-CEILING-QA.md`, and
  `rules/SELF-CONTAINED-SEGMENT-PROMPTS.md` (founder rulings,
  2026-12-25). No checkpoint, cell, or Planner/Navigator claim depending
  on Driver execution is called qualified or KEEP on segment evidence
  alone; checkpoints without a chained readout are labelled
  **UNQUALIFIED**; ceiling QA verdicts rest on independent two-family
  panel reads of stitched full-video replays and re-trigger on any
  material vocabulary, cutter, or brief change (auditor rules on
  materiality per the seal registry); any readout served under
  non-self-contained prompts carries suspended capability attribution
  until re-run under valid prompts; no readout is worded as a data
  certification.
