---
id: JUDGE-PANEL-STANDARD
kind: outcome-policy
state: ruled
source: founder-ruling
source_ref: founder ruling, panel standard of record, 2026-12 (certification panel composition and evidence)
scope: [panel-seating, certification, verdicts, split-resolution]
owner: quality control lead
implementation: none
operative: Certification panels run two blind judges from different model families on the full evidence, with engines named in every verdict.
---

## What the rule requires

- Certification panels run two judges from different model families.
- The engine behind each judge is named in every verdict.
- Judges see the full evidence: all camera views' video plus full
  physics telemetry.
- Judges are blind to each other and to prior verdicts.
- A camera-checkable PASS requires the gripper visibly open at the
  end of the trajectory.
- Scope of the gripper condition: for segment certification, the
  segment brief's completion text governs; the gripper-visibly-open
  end requirement applies to whole-task and episode end states,
  not to segment sheets. (Founder ruling 2026-12-13, on the
  judge-disagreement panel DIAGNOSIS amendment B.)
- Segments that cannot be camera-checked are certified on the
  telemetry path. The rubric states both paths explicitly.
- A single-judge verdict is never final.
- **Tiered Judging at Scale:** For large, rate-tolerant repetitive pools that meet the trigger and census carve-out rules (excluding evaluation/holdout sets, safety-shaped gates, provenance-broken strata, and new-line qualification lots), cross-family verification may operate under the calibrated tiered-sampling standard in [TIERED-JUDGING-STANDARD.md](TIERED-JUDGING-STANDARD.md).

## Advisory screener

- Hydrogen High may screen and order queues. Its verdicts are
  advisory, settle nothing, and are never a certifying leg. Any
  disagreement or uncertainty escalates to the two certifying
  legs. (Founder ruling 2026-12-13.)

## Scene integrity before merits

- Before merits judging, the scene is checked for integrity: the
  delivered camera views are live and complete, the scene matches
  its certified source record, and the judge inputs are complete
  (full video plus full telemetry, per the evidence rule above).
  (Plain-language replacement, factory cleaning crew 2026-12-11:
  the earlier labels for these checks were struck by founder
  ruling 2026-12-09, Card 15, because no definition of them
  existed anywhere in the record.)
- A scene defect routes the work to repair and re-render, not to a
  merits verdict. Judges do not score a defective scene.

## Standing caveats and splits

- One judge family — the Grok family — carries a standing
  grain-of-salt caveat: its certification legs are subject to a
  scheduled blind audit, first sitting 2026-12-23.
- A split between legs is resolved by a fresh independent re-panel.
- A re-split goes to the founder as tiebreak. It never defaults to
  either leg.

## Why

Certification decides what counts as passing data and passing
results. Two blind judges from different families, on complete
evidence, are what make a verdict more than one model's opinion,
and named engines make every verdict auditable after the fact.

## What this rule does not do

- It does not seat panels when capacity fails; the judge fallback
  rule governs routes.
- It does not certify anything by itself; it sets the standard a
  panel must meet for its verdict to count.
- It does not permit partial evidence for convenience — a missing
  camera view or missing telemetry is stated, not silently judged
  around.
