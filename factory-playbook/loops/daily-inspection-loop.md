# Loop Blueprint: Daily Inspection Loop

## Purpose

The oversight runtime walks the factory once a day — from the record,
not from live sessions — and reports actionable insights for improving
operations: where the factory loses time, capacity, or quality, what
would fix it, who owns the fix, and what improvement to expect. This
is the proactive half of the advisory role: not a status narration
(the Plant Manager's published status already says what is), but a
daily, evidence-backed list of ways to run the factory better.
Serves all six floors.

## Ownership

The oversight runtime runs this loop: inspection is an oversight act,
and the Plant Manager neither grades nor edits the inspection of its
own factory. The Plant Manager's role is to supply its published
record — seating plan, live inventory, per-floor status — and to
receive the filed inspection. The executing runtime chooses its own
long-running mechanism for the loop, in its own native terms — this
blueprint prescribes the routine, its cadence, its inputs and
outputs, and its done conditions, never the mechanism.

## Trigger and cadence

- Daily.
- One inspection per day; a day whose inspection cannot be completed
  from the record is itself a finding (the record is incomplete) and
  is reported as such, not skipped silently.

## Inputs

- The Plant Manager's published record: the live-loop inventory, the
  seating plan, and the per-floor status, read at the source.
- The lane records beneath the status: launch ledgers and job-guard
  run directories (utilization is judged from these first, load
  samples second), the drift ledger, the unblock census, and the
  previous inspections — an insight repeated from yesterday without
  new evidence is a defect of this loop, not a finding.
- The playbook itself, including the handover register: the
  inspection judges the factory against what the playbook expects.

## State it persists (and where)

- One inspection record per day, filed in the factory's research
  records under the oversight runtime's inspection home, named by
  date.
- Open insights carry forward in the inspection record until each is
  dispositioned — adopted into the playbook, dispatched as work, or
  closed with its reason — so the series shows whether yesterday's
  insights changed anything.

## Checkpoint and resume procedure

- An inspection is a single bounded daily engagement. If interrupted,
  it is re-run for that day from the record; partial notes are kept
  and named partial.
- **Kill-and-resume expectation:** the day's inspection is complete
  only when its record is filed; an unfiled day is visible as a gap
  in the series.

## Sandbox bounds

- Read-only against the record and the machines. The inspection
  directs no work, seats nothing, and changes no ruling: its product
  is insights, filed where the Plant Manager and the supervisor act
  on them through their own channels.
- Every insight names its evidence (source, field, timestamp). No
  invented thresholds or bands: an improvement claim cites the
  measurement or the founder ruling it rests on.

## Quality gate

- Every insight is actionable: it names the loss (time, capacity,
  quality), the fix, the owner of the fix, and the expected effect.
  An observation with no fix is filed as an observation, clearly
  separated from the insights.
- The report distinguishes what changed since yesterday's inspection
  from what merely persists; persistence of an already-filed insight
  is reported as the insight's age, not as a new finding.

## Escalation exits

- The day's headline insights go to the founder's zk0 chat: the
  sharpest improvement first, one decision at a time where a decision
  is owed, recommendation first.
- Founder-domain items (filings, spending, external sends,
  ruling-level acts) surface as decisions, never as instructions the
  inspection issues itself.

## Records it writes

- The daily inspection record: per-floor findings, the insight list
  with owners and expected effects, carried-forward open insights
  with ages, and the evidence for each.

## Gaps and ambiguities

- The inspection home in the research records is named by the
  oversight runtime in its first filed inspection; until then the
  record lives in the oversight runtime's run home and is findable
  from the register's current-assignment note.
