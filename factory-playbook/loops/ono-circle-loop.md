# Loop Blueprint: Ōno Circle Loop

## Purpose

Watch the work itself flow, and find the waste no rule yet names. A fresh-context observer stands in the circle each day — not auditing compliance, not checking records against rulings, but observing the process: waiting, rework, overprocessing, handoff friction, aging inventory, overproduction, and underused capacity. The same pass keeps the factory's pending-work diagram current and re-derives its ready frontier, so ready work beside free capacity is named as waste the day it happens. Serves every floor.

## Ownership

The main runtime runs this loop; the oversight runtime reviews its records. The executing runtime chooses its own long-running mechanism for the loop, in its own native terms — this blueprint prescribes the routine, its cadence, its inputs and outputs, and its done conditions, never the mechanism.

## Trigger and cadence

- Daily, mid-morning (America/Chicago).
- Each run is a fresh-context observation; a run never inherits the previous run's conclusions, only its log.

## Inputs

- A live fleet census, read fresh at the source and sampled at least twice during the run so movement is visible, not a snapshot: load, memory, graphics processor, and the factory's jobs running by name on every machine.
- The lanes' working records as they move — recent entries since the last run: the corpus and training progress logs, the segmentation belt's progress log, the smoothing progress log, the federated-learning progress log, the unblock census, the drift ledger, and the last two routine quality-control reports. Read what the lanes did and how long it took — handoffs, waits, retries, rework — not just what they concluded.
- The pending-work diagram in the factory's research records, and the current founder rulings, for the diagram review.

## State it persists (and where)

- The circle's log in the factory's research records (`ono-circle-20261206/ONO_LOG.md`): a dated entry every run, with a running tally — findings to date, fixes applied to date, escalations to date, runs so far.
- The pending-work diagram, updated in place each run with a dated state-as-of line per node.

## Checkpoint and resume procedure

- The run's evidence is gathered before its log entry is written; the log entry and the diagram update are written together at the end.
- **Kill-and-resume expectation:** a killed run leaves the previous log and diagram untouched; the next daily run re-observes from fresh evidence. A miniature version of the run, killed mid-observation and resumed, must show no half-written log entry.

## Sandbox bounds

- Authority is inside standing approvals only. The observer may fix a small inefficiency on the spot when the fix is already-approved work — dispatch queued work onto an idle machine under the job guard and the whole-box ceiling, correct a stale record with a dated note, re-point a stalled chain — and must verify the fix took effect (fresh sample or re-read) before logging it as applied.
- The observer may not: change a founder ruling, kill or signal a job, spend money, publish, post anywhere, or create or edit any routine. Routine changes are proposed in the report as escalation candidates.
- No invented numbers: waste is quantified only from measured evidence (timestamps, counts, durations in the records); waste that is real but unquantifiable from the record is described and stated to be unquantified.

## Quality gate

Findings are named by waste class, each with evidence in source, field, and timestamp form:

1. **Waiting** — work, machines, or judges idle beside ready work; queues that move only when a summary lands; waiters keyed on the wrong signal.
2. **Rework** — the same item judged, built, or written twice; corrections of corrections.
3. **Overprocessing** — verification heavier than the risk it retires; panels convened for what a measurement settles; reports nobody acts on.
4. **Handoff friction** — work stalling at a boundary between lanes, agents, or routines; context re-derived from scratch that a record should have carried.
5. **Inventory** — queues of undispositioned, unpaneled, unpublished, or unmerged work aging in place; the oldest item and its age are named from the record.
6. **Overproduction** — artifacts or reports no consumer reads, claimed only with evidence about consumption checked first.
   A belt classified worked, with countable output, is overproduction when its census contribution token is ABSENT, or the only citation is the producer's own status, and the consumer record has been checked before the finding is logged. A re-run of a question the record already closed, and a later use of a measurement whose own contract says it is not the decision, are class 3, not a new class. The finding names the belt and the source, field, and time. It does not signal the job.
7. **Underused capacity** — skills, seats, or machine classes with a capability the schedule never uses.

The diagram review, every run, on the totality of the current evidence: re-derive each node's state (a state the current evidence cannot re-ground is flagged in the diagram as a gap, never inherited silently); recompute the ready frontier and compare it against what is actually running (a ready leaf not running beside free capacity is waiting waste, named with the leaf, the machine, and the measured reason); hunt serialization — the nodes with the largest blocked fan-out and any arc forcing one-at-a-time execution without a founder rule requiring it — and propose the concrete restructure as an escalation candidate (a serialization a founder rule mandates is named as intrinsic and left alone); add newly appeared pending work as nodes with their dependencies. The frontier width (ready leaves, running leaves) is logged in the run's tally evidence.

## Escalation exits

- Founder-domain findings escalate as one decision candidate in the report, with the remedy attached — never a bare status.
- Serialization restructures and proposed routine changes escalate as candidates with their evidence.

## Records it writes

- The dated log entry: findings by class with evidence, fixes applied with their verification, escalations, the run's own cost (wall time, machines touched), and the running tally line. A run that finds nothing says so in one log line.
- The updated pending-work diagram.
- A compact report to the zk0 chat: findings count by class, fixes applied, the single most valuable observation of the day, and any decision candidate — or one line when nothing was found and nothing fixed.

## Gaps and ambiguities

- This loop's own performance is itself a registered bet, assessed weekly by the bet board assessment loop from this log's tallies.
