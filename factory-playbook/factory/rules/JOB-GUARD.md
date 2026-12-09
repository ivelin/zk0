---
id: JOB-GUARD
kind: ruling
state: ruled
source: founder-ruling
source_ref: founder ruling, 2026-11-18 (mechanism standardized 2026-11-20)
scope: [job launch, shared-machine use, run reporting]
owner: factory operations lead
implementation: none
operative: No factory job runs on a shared machine without the job guard, launched only through the documented guarded launch path.
---

## What the rule requires

- No job of the factory's runs on a shared machine without the job
  guard.
- Jobs launch only through the documented guarded launch path. There
  is no direct, unguarded launch route.
- The guarded path applies, for every job:
  - resource caps appropriate to the job,
  - memory floors that protect the box and other tenants,
  - a dedicated run directory for the job, and
  - an entry in the launch ledger.
- The guard is self-tested weekly.
- The guard is never reported as working without a passing self-test
  or a real run record.

## Why

The ruling of 2026-11-18 made shared-machine protection mechanical,
and the mechanism was standardized on 2026-11-20. Unguarded jobs are
how a single run can consume a shared box, evade accounting, and
leave no record from which utilization or failures can be audited.

The ledger and run directory are part of the protection, not
paperwork: they are how the factory knows what is running, what ran,
and what a job was allowed to use.

## What compliance looks like

- Every launch goes through the one documented guarded path.
- Every job leaves a ledger entry and a run directory.
- Weekly self-test results are recorded and available.
- Status reports about the guard cite a self-test result or a real
  run record by date.
- A job that cannot launch under the guard is queued, resized, or
  moved — never launched around the guard.

## What this rule does not do

- It does not set the whole-box ceiling; the shared-machine ceiling
  rule does that.
- It does not judge whether a job is worth running; it governs how
  jobs run, not which jobs run.
- It does not replace per-run pre-flight checks such as smoke tests
  or checkpoint verification.
