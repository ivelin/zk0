---
id: PREREGISTER-BEFORE-MEASURING
kind: procedure
state: ruled
source: founder-ruling
source_ref: "Founder practice of record, 2026-12: preregistration of comparative evaluations"
scope: [floor-4-evaluation, floor-3-training, comparative-evaluations]
owner: floor-4-evaluation
implementation: none
operative: "Comparative evaluations are preregistered — design, arms, budget accounting, and scoring rule — before measuring, and the signal bar is derived from measured variance and ratified before the numbers it judges are seen."
---

# Preregister Before Measuring

Before any comparative evaluation measures anything, register:

- The design: what question the evaluation answers.
- The arms: what is compared, and what differs between them.
- The budget accounting for every arm, in the same units the training
  floor uses (steps × batch size × views = total images seen, where
  applicable).
- The scoring rule: the metric, the partition it runs on, and how the
  scored classes are reported.

The sufficiency or signal bar is part of the registration. It is
derived from measured variance — the spread actually observed in prior
measurements — and it is ratified before the numbers it will judge are
seen. A bar invented after seeing results, or set as an unexamined
round count, is not a bar.

Deviations happen; hiding them is the defect. If an executed evaluation
departs from its registration, the readout names the departure plainly,
and any claim drawn from the readout is limited accordingly.
