---
id: JUDGE-PANEL-STANDARD
kind: outcome-policy
state: ruled
source: founder-ruling
source_ref: founder ruling, panel standard of record, 2026-12 (certification panel composition and evidence)
scope: [certification panels, verdicts, split resolution]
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
- A camera-checkable PASS requires the task's finish condition to
  be visibly met at the end of the trajectory. The default finish
  condition is the gripper visibly open at the end. Each task's own
  record defines its finish before judging (rule `SCENE-CONTRACT`);
  a task whose correct finish is closed or in contact — a hold, an
  insert — carries its own end-state predicate in its record, and
  that predicate governs (founder ruling, 2026-12-09 18:08 CT).
- Segments that cannot be camera-checked are certified on the
  telemetry path. The rubric states both paths explicitly.
- A single-judge verdict is never final.
- A panel seated under the judge fallback rule whose composition is
  not two judges from different families issues a provisional
  certification (founder ruling, 2026-12-09 17:53 CT). The
  different-families composition in this standard is what a final
  seal requires; a fallback panel's verdict is confirmed by a
  different-family panel before its seal is final.

## Scene integrity check before merits

- Before merits judging, the scene passes a scene-integrity check,
  in the lane's verdict format: the scene is complete, renders as
  built, and matches its scene contract. (This check carried the
  labels S-0, S-1, and S-2 until 2026-12-09. No definition of those
  labels exists anywhere in the record, and the founder struck
  them on 2026-12-09 20:10 CT: undefined labels are dropped, and
  the checks they pointed at are named in plain language.)
- A scene defect routes the work to repair and re-render, not to a
  merits verdict. Judges do not score a defective scene.

## Standing caveats and splits

- One judge family — the Grok family — carries a standing
  grain-of-salt caveat: its certification legs are subject to a
  scheduled blind audit, first sitting 2026-12-23.
- A split between legs is resolved by a fresh independent re-panel.
- Human eyes enter only on disputes (founder ruling, 2026-12-09
  19:33 CT): a unanimous verdict certifies on its own, with no
  human look required; split, indeterminate, and flagged items,
  and the adjudication queue, are what human reviewers see.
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
