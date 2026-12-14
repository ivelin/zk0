# Loop Blueprint: Segmentation Belt Loop

## Purpose

Move data packages along one belt — fed packages → segmentation → disposition → panel queue → verdicts → certified segments — with no package ever unaccounted for. The belt's invariant is arithmetic: at any moment, fed = dispositioned + undispositioned, and every package's place on the belt is known from the belt record. Packages that fall off the belt silently are how corpora quietly shrink; this loop exists so that never happens unnoticed.

## Trigger and cadence

- **Cadence:** cycles run hourly, aligned with routine quality control, which reports belt status in the factory status report.
- **Triggers:** a new package fed to the belt starts its progression immediately; the hourly cycle reconciles, advances anything stalled, and reports.

## Inputs

- Packages fed from Floor 1 certified episodes and Floor 2 scene work, each with its source record.
- Segmentation tooling and its per-package output.
- Judge-panel capacity, checked live before verdict batches are queued.
- Verdicts returned from panels, with the judges and input sets named.

## State it persists (and where)

- **The belt record:** the belt's counts — fed, dispositioned, undispositioned — plus the per-package state: where each package is on the belt, its disposition, and its verdict state.
- Disposition records, one per package.
- The panel queue record: packages awaiting verdicts, their age in the queue, and the panel each is assigned to.

## Checkpoint and resume procedure

- Belt progression is per package and per stage: each stage transition (segmented, dispositioned, queued, judged) is written to the belt record as it happens.
- **Kill-and-resume expectation:** a killed cycle resumes from the belt record: packages mid-stage are re-driven from their last recorded transition, never from memory. Because counts are reconciled from per-package records, a kill cannot lose or duplicate a package — the reconciliation at the next cycle would expose either, and exposing it is the drill's pass condition.
- Before a change to belt tooling runs on the full belt, a miniature pass over a small package set is killed mid-stage and resumed, and the reconciled counts are shown to match the pre-change counts exactly.

## Sandbox bounds

- The belt works in its own working area under the job guard; segmentation jobs are capped and never run outside the guard.
- Panel seats run sandboxed and blind, in separate contexts, per the judging standard.
- The belt writes only its own records and its output area for certified segments. Corpus entry creation belongs to the corpus build loop; the belt hands over, it does not enter.

## Quality gate

- **No package advances without its disposition record.** Disposition states what the segmentation produced for that package and what happens to it next — kept, returned for re-segmentation, or rejected with the reason. A package with output but no disposition is stopped at the gate, not waved through.
- **Certification gate on exit:** a segment leaves the belt as *certified* only on a panel verdict to the two-judge standard — two judges from different model families, separate contexts, unanimous — recorded against the segment's exact input set.
- **Reconciliation gate, every cycle:** fed = dispositioned + undispositioned, computed from per-package records. A mismatch halts advancement for the affected packages until the belt record is corrected at the source records; the mismatch is reported in the same cycle, with the packages named.

## Escalation exits

- A reconciliation mismatch that source records cannot resolve in one cycle: exits to routine quality control and the drift audit (counts class) the same cycle.
- Panel queue ageing because all judge pools are live-verified walled: reported as gated, with per-pool evidence. A wall on one pool re-routes; it does not stall the belt's other stages — segmentation and disposition continue, because the queue is downstream of them.
- A package repeatedly failing disposition for the same reason: exits to the owning lane coordinator as a tooling or input defect, with the repetitions counted — the belt does not loop a package forever.

## Records it writes

- The belt record, updated per transition and reconciled per cycle.
- Disposition records, per package.
- Cycle records: counts before and after, reconciliation result, packages advanced per stage, queue ages, verdicts received, and any gate stops with reasons.
