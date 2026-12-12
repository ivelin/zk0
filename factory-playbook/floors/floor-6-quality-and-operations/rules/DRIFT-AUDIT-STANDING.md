---
id: DRIFT-AUDIT-STANDING
kind: procedure
state: ruled
source: founder-ruling
source_ref: "Founder order, 2026-12-05"
scope: [all-floors, floor-6-quality-and-operations]
owner: floor-6-quality-and-operations
implementation: none
operative: "An hourly audit checks every floor for drift in five classes at the primary source, corrects in line inside standing approvals, escalates founder-domain drift as one decision, and re-reports unresolved items with their age until cleared."
---

# Standing Drift Audit

The drift audit runs hourly. It supervises every floor and conveyor belt for drift in five classes:

1. **Counts** — numbers that no longer match the primary source.
2. **States** — recorded states that no longer match reality.
3. **Rulings** — work proceeding on a ruling that has been superseded, or ignoring one that stands.
4. **Chains** — a completed step whose recorded successor never fired.
5. **Records** — records missing, duplicated, or in the wrong canonical home.

Every check is made at the primary source, not from a summary or a second-hand report.

## Disposition

- **Inside standing approvals:** correct the drift in the same run, and verify the correction.
- **Needing the founder:** surface it as one decision, with evidence. Founder-domain items are batched into a single decision, not dripped out one by one.
- **Unresolved:** re-report the item every run, with its age, until it clears. An item is never dropped for having been reported before.
- **Clean runs:** stay silent. No report is owed for a run that found nothing; the ledger records that the run happened.

## The independent panel

Every 72 hours, an independent three-family expert panel, convened by the oversight runtime, audits the drift ledger and sampled records, blind. Source: founder order, 2026-12-05. The panel checks the audit itself: coverage, correction quality, and whether the ledger's record of drift matches the sampled primary sources.

## Companion routines on this floor

The drift audit is one of three hourly watches. Routine quality control audits the unblock loop in the same cadence — no blocker unchanged across three hourly cycles without a workaround attempt on record — and the stop-risk watch watches for any danger of production stopping. The three watches share one discipline: check at the source, act inside standing approvals, escalate once with evidence.
