---
id: NO-BYPASS
kind: ruling
state: ruled
source: founder-ruling
source_ref: founder ruling, 2026-12-06 (after a parallel dispatch recreated duplicate ownership)
scope: [lane tasking, coordinator management, dispatch]
owner: factory operations lead
implementation: none
operative: Work belonging to a lane is re-tasked only through its coordinator — never by a parallel dispatch around it.
---

## What the rule requires

- Work belonging to a lane is re-tasked only through its
  coordinator.
- If a coordinator underperforms, the remedies are exactly three:
  - fix it — steer it through its own channel;
  - fire it; or
  - replace it — close it and respawn with a full state handoff.
- A parallel direct dispatch around a coordinator is never a remedy.
- The rule governs **who** seats work, never **whether** it gets
  seated. Work does not wait because its coordinator is the route;
  the coordinator is fixed, fired, or replaced so the work moves.

## Companion disciplines

- Coordinators report at execution events — seat launched, seat
  completed — not only at stage boundaries.
- Utilization is never judged from instantaneous load samples alone;
  short jobs vanish between samples. The launch ledger and job-guard
  run directories are checked before a lane or a machine is called
  idle.

## Why

Ruled 2026-12-06 after a bypass recreated duplicate ownership: two
routes seating the same lane's work, each unaware of the other.
Duplicate ownership produces duplicated work, conflicting state,
and no single record of what was decided. One route per lane keeps
ownership, handoffs, and reporting unambiguous.

## What compliance looks like

- Every re-tasking request arrives through the lane's coordinator.
- A failing coordinator is visibly fixed, fired, or replaced, with
  the handoff recorded.
- Reports name the coordinator as the route for its lane's work.

## What this rule does not do

- It does not protect an underperforming coordinator from removal.
- It does not forbid reporting a coordinator's failure upward; it
  forbids routing around it.
- It does not make the coordinator a gate on whether work happens.
