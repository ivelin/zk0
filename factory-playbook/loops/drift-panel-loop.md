# Loop Blueprint: Drift Panel Loop

## Purpose

Independently audit the auditor. Every three days, a panel of experts from three different model families, working blind and in separate contexts, examines the drift audit's own ledger and a sample of the primary records beneath it — and answers whether the factory is actually in line with the founder's rulings and its own records, whether the hourly audit's corrections were the right corrections at the right scope, and what the hourly audit is not seeing. The panel corrects nothing and directs no work; it keeps the drift audit honest. Serves Floor 6 (quality and operations).

## Ownership

The oversight runtime convenes and runs this loop; the main runtime neither runs nor reviews it, because the panel audits the main runtime's own audit work. The main runtime's role is to supply the packet on request — the drift ledger for the window since the last panel and the sampled primary records beneath it — and to receive the filed panel record. The executing runtime chooses its own long-running mechanism for the loop, in its own native terms — this blueprint prescribes the routine, its cadence, its inputs and outputs, and its done conditions, never the mechanism.

## Trigger and cadence

- Every 72 hours.
- If a trigger fires while a previous panel is still seated, the new panel waits: two panels never sit on overlapping ledger windows.

## Inputs

- The drift ledger, for the window since the last panel — the primary record, read at the source.
- A sample of the underlying primary records the ledger cites, drawn by the coordinator: every escalated item, every corrected ruling-drift item, and a random sample of clean-floor entries.
- The panel is briefed blind: seats receive the ledger and the sampled records without the drift auditor's conclusions and without the coordinator's framing.

## State it persists (and where)

- The panel record for each sitting, filed in the factory's research records under the drift panel's home (`factory-drift-panel/` in the workspace research notes), named by date and time.
- The panel's findings enter the drift ledger as panel entries through the hourly drift audit's next run — the ledger is the state the next panel reads.

## Checkpoint and resume procedure

- A panel sitting is a single bounded engagement per 72-hour period. Seats report independently; a seat's verdict is filed as it lands.
- **Kill-and-resume expectation:** if a sitting is interrupted, it is re-run whole for that period — a partial blind audit is not evidence. Filed seat verdicts are kept and named as partial in the record.

## Sandbox bounds

- Three seats, each a different frontier model family, each in a separate sandboxed context, blind to the other seats' work until all have reported. A seat whose route is blocked is never substituted by a second seat from an already-seated family: the panel files as partial, with the gap and the capacity reset estimate recorded.
- No seat is ever drawn from the Codex line: the founder holds no subscription for it, and it is never routed to. This is a standing composition ruling recorded in the routine definition, not a mechanism prescription.
- Read-only against the ledger and the sampled records. The panel changes no ruling, certifies nothing, and spends no factory compute beyond the seats' own judging under the job guard and the shared-machine ceiling.

## Quality gate

- Every seat answers the same three questions independently: (1) where exactly is the factory not in line with the founder's rulings and its own records; (2) were the audit's corrections right, at the right scope; (3) what drift class or floor is the hourly audit not seeing.
- The synthesis surfaces per-seat verdicts, agreements, and disagreements — disagreements are stated as disagreements, never averaged.
- A correction the panel judges wrong is flagged in the record as a re-correction candidate for the hourly audit's next run.

## Escalation exits

- Every run reports to the founder's zk0 chat: the headline verdict (in line / drift found / audit blind spot found), the sharpest disagreement, and any item that needs the founder — one decision at a time, recommendation first.
- The panel itself escalates nothing else and directs no work; its findings reach the factory only as ledger entries through the hourly drift audit.

## Records it writes

- One panel record per sitting: seats and engines named exactly, per-seat verdicts, agreements, disagreements, blocked-seat gaps with reset estimates.
- Panel entries in the drift ledger, filed by the hourly drift audit's next run.

## Gaps and ambiguities

- None in the routine definition. The panel's relationship to the hourly drift audit loop is stated in both blueprints: this loop is the panel limb of the same audit process.
