# Loop Blueprint: Drift Audit Loop

## Purpose

Detect and correct the slow divergence between what the factory's records say and what is actually true — before a decision is made on a stale count, a superseded ruling, or a chain everyone assumed had fired. The audit covers five drift classes and corrects in line, inside standing approvals, in the same run it finds drift. A separate, independent panel periodically audits the auditor.

## Trigger and cadence

- **Hourly limb:** every hour, auditing all five drift classes across every floor.
- **Panel limb:** every 72 hours, an independent three-family expert panel, convened by the oversight runtime, audits the drift ledger and a sample of the underlying records, blind — the panel is briefed with the records, not with the hourly limb's conclusions.

(Cadence of record: founder order, 2026-12-05 — the hourly audit with the independent panel as part of the audit process.)

## Inputs

- The authoritative records for each class, at the source: lane registers and counts, run and chain records, the ruling record, seal records, and handover logs.
- The drift ledger itself, for the panel limb and for ageing open drift items.
- The previous cycle's findings, so corrected drift is verified as corrected and uncorrected drift ages visibly.

## State it persists (and where)

- **The append-only drift ledger:** every finding, its class, its evidence at the source, the correction made or the escalation raised, and its age until closed. Entries are never edited or deleted; a correction is a new entry that closes an earlier one by reference.
- Panel reports, filed against the ledger entries they examined.

## Checkpoint and resume procedure

- The hourly audit proceeds class by class, floor by floor; each completed class-and-floor check writes its ledger entries before the next begins.
- **Kill-and-resume expectation:** a killed audit resumes at the first class-and-floor check with no ledger entry for that cycle. Because the ledger is append-only and entries are written per check, a kill loses at most the check in flight and can never corrupt prior findings.
- The panel limb is a single bounded engagement per 72-hour period; if killed, it is re-run whole for that period — a partial blind audit is not evidence.

## Sandbox bounds

- The hourly limb runs in its own working area under the job guard, read-only against source records except for corrections it is authorised to make in line inside standing approvals — and those corrections are made to the drifting record through its owning lane, with the ledger entry as the trace.
- The panel limb runs sandboxed and blind: each of the three seats is a different frontier model family, in a separate context, with no access to the other seats' work or the hourly limb's conclusions until all seats have reported.
- The audit never certifies its own corrections. A correction that introduces a new claim follows the builder ≠ verifier rule: verification by a separate context, through Floor 6.

## Quality gate

The five classes, checked every hourly cycle:

1. **Counts** — numbers in reports and registers against a live recount at the source. A count copied from a specification or a previous report, rather than recounted, is drift when it differs — and suspect even when it matches.
2. **States** — claimed states of jobs, runs, handovers, and items against the authoritative field at the source (the label, the log, the manifest), never against a summary.
3. **Rulings** — workstreams still acting on a superseded ruling, parked items whose governing ruling has changed, and decisions about to be asked that the record already settles.
4. **Chains** — completed jobs whose recorded successor did not fire; triggers stored where their receiver cannot read them (chain drift); markers with no consumer or an ageing unconsumed state.
5. **Records** — missing, duplicated, or contradictory records: two canonical homes for one thing, a handover logged by one side only, a seal quoted outside its input set.

A cycle with no findings in a class writes that explicitly. Silence is never a finding.

## Escalation exits

- Drift inside standing approvals: corrected in line, same run, ledger entry filed. No escalation.
- Drift in the founder domain — a ruling itself in conflict with another ruling, a ratification needed, a publication affected: exits as **one decision** with the evidence, the ledger references, and what was already corrected. Founder-domain drift is never corrected unilaterally and never split across multiple asks.
- A coordinator whose lane drifts in the same class repeatedly: exits to the escalation ladder at the coordinator rung — fix, fire, or replace, through its own channel.
- Panel findings about the hourly limb itself: filed in the ledger and answered by correction in the next hourly cycle, or escalated if founder-domain.

## Records it writes

- Drift ledger entries per finding: class, source evidence, correction or escalation, age until closure.
- The hourly audit cycle record, including explicit no-finding statements per class.
- The 72-hour panel report: seats named by model family, records sampled, findings, and disagreements between seats stated as disagreements — never averaged away.
