# Loop Blueprint: Factory Board Refresh Loop

## Purpose

Keep the factory status board — the founder's at-a-glance view of the floors and their work diagram — current, by refreshing it from the factory's live records every hour. The board is a view onto the record, never a record itself: this loop publishes the refresh, and every number on the board must trace to the record it was drawn from. Serves the founder's oversight of every floor.

## Ownership

The main runtime runs this loop; the oversight runtime reviews its records. The executing runtime chooses its own long-running mechanism for the loop, in its own native terms — this blueprint prescribes the routine, its cadence, its inputs and outputs, and its done conditions, never the mechanism.

## Trigger and cadence

- Every hour.
- One refresh at a time; a refresh is a bounded republish, and a missed hour is simply covered by the next refresh — refreshes never queue up.

## Inputs

- The factory's live records that the board displays: floor states, the pending-work diagram, and the utilization picture, each read from its home of record at refresh time — never from the board's own previous state.

## State it persists (and where)

- The board's own run history: each refresh and its outcome, kept with the board's records, so a stale board can be told from a failed refresh.

## Checkpoint and resume procedure

- A refresh is atomic from the reader's point of view: it either republishes the whole board from current records or leaves the previous board standing, marked by its refresh time.
- **Kill-and-resume expectation:** a killed refresh leaves the previous board and its timestamp intact; the next hourly refresh republishes whole. There is no partial board state to resume from, by design.

## Sandbox bounds

- This loop changes nothing in the factory: it reads the records and republishes the view. It never edits a floor record, a ledger, or the work diagram to make the board look right — a discrepancy between board and record is fixed in the record by its owning loop, or reported, never painted over here.

## Quality gate

- A refresh counts as done only when the republished board's figures trace to the records read in that same refresh. A refresh that cannot read a source record publishes the board with that section's staleness visible — the board shows its age per section rather than silently carrying old numbers forward as if new.

## Escalation exits

- Repeated refresh failures, or a source record unreadable across consecutive refreshes, exit to the oversight runtime's review as a named gap with the failing source identified. A single failed refresh is recorded in the run history and covered by the next hour.

## Records it writes

- The refreshed board itself, with its refresh time.
- The run history entry per refresh: time, outcome, and any source that could not be read.

## Gaps and ambiguities

- The routine definition of record is minimal: it names the trigger, the hourly cadence, and that the board's published refresh action is invoked and its run history retained. The refresh's internal procedure — which records it reads and how each board section is computed — lives in the board's own implementation, not in the routine definition, and is therefore not specified here. This blueprint records that boundary rather than inventing the procedure; the board's implementation record is the place to document it.
