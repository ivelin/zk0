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

- **What:** chained end-to-end results against the registered bar, and
  battery statistics, each labelled as measurement.
- **Gate:** no readout from this floor is worded as a certification.
  Battery results are statistics; chained results judge composability;
  neither certifies training data or a component.
