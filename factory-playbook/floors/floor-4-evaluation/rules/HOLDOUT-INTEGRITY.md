---
id: HOLDOUT-INTEGRITY
kind: ruling
state: ruled
source: founder-ruling
source_ref: "Floor charter of record, 2026-12: holdout governance"
scope: [floor-4-evaluation, holdout-sets, all-training-pools]
owner: floor-4-evaluation
implementation: none
operative: "Holdout sets are drawn by seeded, registered draws with an eligibility audit, are fenced as evaluation-only, and have their partition lineage recorded so any score traces to the exact episodes scored."
---

# Holdout Integrity

A holdout set is the factory's measuring instrument. It stays honest
only if it is never trained on.

- **Seeded, registered draws.** Holdout partitions are drawn by seeded
  draws, and each draw is registered: the seed, the source pool, and the
  eligibility criteria are part of the record.
- **Eligibility audit.** Every draw is audited for eligibility — an
  episode that should not have been eligible does not enter the holdout
  silently.
- **The fence.** The holdout is evaluation-only. It never enters any
  training pool, in any form, under any schedule pressure.
- **Partition lineage.** Lineage is recorded for every partition, so any
  published score can be traced to the exact episodes scored.

A holdout episode found in a training pool is a stop-and-report defect:
scoring and training claims that touch the contaminated pool are held,
the finding is reported, and the affected lineage is corrected before
work that depends on it resumes.
