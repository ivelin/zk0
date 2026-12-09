# Utilisation, End to End

The fleet is small and shared, and robot-learning work is compute
hungry. A box sitting idle beside dispatchable work is a defect, not
a neutral state — but utilisation is never bought by breaking the
shared-machine ceiling or the safety procedure. This procedure
defines how utilisation is measured, what the targets are, and what
happens when a box is idle.

## How utilisation is measured

Factory utilisation is the share of fleet boxes that are **WORKED**:
a factory job is actually running on the box.

Utilisation is judged from, in this order:

1. **The launch ledger and the job-guard run directories.** These
   show what was launched, when, and whether it is still running.
2. **Load samples.** A supporting signal only.

The order matters: many factory jobs run for one to three minutes,
and short jobs vanish between instantaneous load samples. A box that
looks idle on a load graph may have worked continuously through the
sampling gaps. Never judge a box — or a lane — idle from load samples
alone.

## Targets

- Ideal utilisation is **above 80%** of fleet boxes WORKED
  (founder ruling, 2026-12-07).
- **70% is the critical floor** the factory must never drop below
  (founder ruling, 2026-12-07).

These percentages are shares of boxes WORKED as defined above, not
shares of processor load — the shared-machine ceiling in the
[safety procedure](safety-end-to-end.md) separately caps how hard
any one box may be driven, across all tenants.

## When utilisation is low

Below 80%, the floor managers round up together with their waste
reports — what was observed idle, what work was available, what gate
(if any) stopped it — and they leave that round-up with a measurable
plan: named work, named boxes, named owners. A report that only
describes low utilisation, without the plan, has not done the job.
A quality fix or an unblock that sits for more than one
quality-control cycle becomes a direct order through the owning lane
coordinator, not another report.

## The standing compute backlog

The factory keeps a standing compute backlog of ready work, in this
priority order:

1. **Corpus thickening** — producing more certified data and segments
   for the training corpus.
2. **Evaluation repetitions** — additional scored repetitions that
   tighten the confidence in existing readouts.
3. **Gated items** — work whose gate has cleared and which is now
   dispatchable.

Routine quality control dispatches from the backlog onto idle boxes
**through the owning lane coordinator** — never by dispatching around
them. Dispatch is proven by a verified-running job in the launch
ledger, not by the act of dispatching.

## The escalation ladder for idle capacity

Idle beside dispatchable work escalates on a three-cycle ladder, one
step per quality-control cycle:

1. **Name the gate.** State precisely what stops the dispatch: which
   ruling, which quota, which missing record.
2. **Attempt a workaround.** Re-route, re-size, re-sequence, or use a
   fallback route that the rules already permit.
3. **Dispatch under standing approvals.** If the work falls inside
   approvals already given, dispatch it; do not wait for a fresh
   approval the rules do not require.

## What counts as a gate

Gated idleness must name its gate, and only these count:

- a **founder ruling** that holds the work;
- a **live-verified quota wall on all pools** of a needed resource —
  verified live, on every pool, not inferred from one pool's state;
- the **certified-data gate** — the work's inputs are not yet
  individually certified.

A plan preference, a habit, a wish to do something else first, or a
single route's unavailability where a fallback route exists is
**not** a gate. If the named gate would not convince a reader of the
launch ledger, it is not a gate; dispatch the work.
