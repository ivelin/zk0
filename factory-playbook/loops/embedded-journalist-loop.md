# Loop Blueprint: Embedded Journalist Loop

## Purpose

Keep the project's long-form memory: a chronicle of what actually happened — decisions, failures, mistakes, successes, harness changes, lessons — written from the primary records by a read-only observer, plus the register of major decisions kept as bets with their outcomes scored when their review points arrive. The chronicle is source material for later publication tracks; nothing is published from it without the founder's approval of final text. Serves every floor as its memory, and owns no floor's work.

## Ownership

The main runtime runs this loop; the oversight runtime reviews its records. The executing runtime chooses its own long-running mechanism for the loop, in its own native terms — this blueprint prescribes the routine, its cadence, its inputs and outputs, and its done conditions, never the mechanism.

## Trigger and cadence

- Every 2 hours.
- Passes are short and read-only; if a pass is still running when the next trigger fires, the new pass waits — two passes never read the same window at once.

## Inputs

- Only what changed since the watermark, read at the primary record: the daily memory logs (today and yesterday), the standing memory record's new or changed entries, the sim matrix progress log, the federated-learning grid progress log, any new postmortems, the drift-audit reports, the routine quality-control reports, unblock censuses, skill and harness changes, and the seal registry.

## State it persists (and where)

- The chronicle, the improvement-arc synthesis, and the decision-and-bet register — all in the project journal's home in the workspace (`~/workspace/journal/`).
- The watermark file in the same home: last pass, covered-through point, sources covered, and where the next pass reads from.

## Checkpoint and resume procedure

- The watermark is the checkpoint: a pass reads only what changed since it, and advances it only after its entries are written.
- **Kill-and-resume expectation:** a killed pass leaves the watermark unadvanced, so the next pass re-reads the same window; entries are append-only and dated, so a re-read window can be reconciled against what was already written.

## Sandbox bounds

- Read-only observer: this loop never directs work, never messages anyone about the work itself, and never edits the records it chronicles.
- Its only writes are the chronicle, the improvement-arc synthesis, the bet register, and the watermark, all inside the journal's home.
- It does not duplicate the daily operational log (it cites it), and does not duplicate the drift audit or routine quality control (they correct; this loop documents).
- Readiness gate: the founder has stated the project is not ready for publication. This loop only accumulates source material — it never drafts toward publication, never pitches, never publishes.

## Quality gate

- Every factual claim in an entry is verified against the primary record before it is written. Where records conflict, the entry chronicles the conflict and its resolution at the source, or marks it unresolved — never smoothed over. Interpretation is labelled as the journalist's reading.
- Chronicle entries are typed (decision, failure, mistake, success, harness change, lesson, improvement), sourced to their primary record, quote the founder's own words where they carry a decision, and state what changed as a result and why it matters for the long arc. Narrative, not transcript.
- Bet register discipline: a new major decision in the records becomes an open bet — date, the decision, rationale in the founder's terms, the outcome that would prove it right, and a review point tied to a real event or cadence in the record. When a review point arrives, the bet is scored from primary records — worked, did not work, still open — with evidence cited; a bet is never scored from the chronicle's own earlier optimism.

## Escalation exits

- This loop has no escalation channel by design: it observes and records. A pass that finds nothing new writes nothing and reports one line.
- A pass that fails (a source unreadable, a record in conflict it cannot resolve) reports the failure in one line to the zk0 chat.

## Records it writes

- Dated chronicle entries, typed and sourced.
- Bet register additions and scorings.
- Improvement-arc synthesis updates when the arc moved materially.
- The advanced watermark.
- A one-line report per pass to the zk0 chat: entries added (count and types) and bets scored or opened, or a failure.

## Gaps and ambiguities

- None in the routine definition.
