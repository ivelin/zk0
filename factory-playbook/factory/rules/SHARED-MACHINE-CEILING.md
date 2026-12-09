---
id: SHARED-MACHINE-CEILING
kind: ruling
state: ruled
source: founder-ruling
source_ref: founder ruling, 2026-11-18 (shared-machine protection after a shared GPU server outage)
scope: [shared-machine use, job launch, capacity planning]
owner: factory operations lead
implementation: none
operative: Whole-box utilization across all tenants of a shared machine never exceeds 70%, enforced mechanically by a resource guard.
---

## What the rule requires

- Whole-box utilization is measured across **all** tenants of a shared
  machine, not only the factory's own jobs.
- Utilization on any shared resource — compute, memory, and GPU — never
  exceeds 70%.
- The ceiling is enforced mechanically by a resource guard. It is not
  a courtesy, a convention, or a request for tenants to be careful.
- A job that would push the box past the ceiling does not launch until
  capacity is available within the ceiling.
- Capacity checks happen before acting on a shared machine, not after
  a conflict or an overload appears.

## Why

The factory shares its machines with other teams and other agents.
One tenant's run must never starve, slow, or crash the box for
everyone else.

The ruling of 2026-11-18 followed an outage on the shared GPU server.
In a separate incident of record, a tenant background service wedged
that server so hard that it required a physical rescue-mode recovery.
Shared capacity is a shared risk, so the limit is structural.

## What compliance looks like

- Every launch is preceded by a whole-box state check.
- The guard, not individual judgment, enforces the 70% ceiling.
- Work queues or moves to another machine instead of breaching the
  ceiling.
- Conflicts with other tenants' work are surfaced, not forced through.
- Reports of machine use cite whole-box figures, not only the
  factory's share.

## What this rule does not do

- It does not allocate the 70% among tenants; allocation is an
  operational decision under the ceiling.
- It does not set per-job resource caps; the job guard rule does that.
- It does not forbid background services by itself; the safety
  procedure carries the separate no-boot-services clause.
- It does not relax for deadlines, long queues, or idle-looking boxes
  that other tenants are about to use.
