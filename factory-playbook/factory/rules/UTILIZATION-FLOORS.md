---
id: UTILIZATION-FLOORS
kind: ruling
state: ruled
source: founder-ruling
source_ref: founder ruling, 2026-12-07 (factory utilization floors and the floor-managers round-up)
scope: [fleet utilization, idle-machine response, floor reporting]
owner: factory operations lead
implementation: none
operative: Factory utilization stays above 80% ideally and never below the 70% critical floor (both thresholds ruled 2026-12-07).
---

## What the rule requires

- Factory utilization is the share of fleet machines with factory
  work running.
- Two thresholds, both ruled 2026-12-07:
  - above 80% is the ideal operating level;
  - 70% is the critical floor the factory must never drop below.
- Below 80%:
  - flag a major problem;
  - name each idle machine's bottleneck from evidence; and
  - convene the floor-managers round-up — each floor brings its
    waste report, and all leave with an improved measurable plan.
- Below 70% is a breach, and is reported as one.
- Utilization is read from the launch ledger and job-guard run
  directories first, and from load samples second.

## Safety binds throughout

"Safe" binds throughout this rule. Chasing utilization never
breaches:
- the shared-machine ceiling,
- the job guard, or
- the memory floors that protect shared machines.

An idle machine beside a non-empty work backlog is a defect to be
fixed through the owning coordinator, not a statistic to report
and leave.

## Why

Ruled 2026-12-07. Idle fleet capacity beside queued factory work is
wasted throughput, and it persists when it is only reported. The
round-up turns a low reading into named bottlenecks and a measurable
plan in the same cycle.

## What this rule does not do

- It does not authorize launching work around a lane coordinator;
  the no-bypass rule governs the route.
- It does not rank utilization above safety, certification, or any
  other ruling in this set.
- It does not define utilization from instantaneous load samples;
  short jobs are invisible to them.
