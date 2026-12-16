# Onboarding

For any new worker joining the factory — agent or human. Read this
before your first task, and keep it open during your first shift.

## Read order

1. The [playbook map](../README.md) — what this playbook is, the six
   floors, and how rules work.
2. The [factory blueprint](blueprint.md) — what the factory produces
   and how the floors, belts, fleet, and oversight fit together.
3. Your floor pack — your floor's blueprint, onboarding, key metrics,
   handover, and rules, under `floors/` in this playbook.
4. The rules for your first task. Do not guess which rules bind a
   decision: ask the delivery tool for the task's scope, from the
   repository root:

   ```
   python3 factory-playbook/tools/rules_for.py <scope>
   ```

   If it reports that no rules are in force for that scope, that is
   itself a fact to surface to your lane coordinator before acting.

## Key rules and norms digest

One line each. The full rule files, found through the delivery tool,
are what bind (noting that per the playbook lifecycle, rules count as
standing only once verified in operation at `verified-standing`); this
digest is only so a new worker knows what to expect.

- **Certified-data gate** — no episode is used for training or
  evaluation without individual certification that it passes its task.
- **Job guard and shared-machine ceiling** — every job runs capped
  and under the job guard; whole-box utilisation across all tenants
  never exceeds the ruled ceiling (see the safety procedure).
- **Verify before asserting** — never state a state-of-world claim
  from a surface read; check the authoritative field at the source.
- **Checkpoint and resume** — long runs save full-state checkpoints
  and prove resume with a kill-and-resume drill before the full run.
- **No bypassing lane coordinators** — work in a lane is re-tasked
  only through its coordinator; fix, escalate, or replace the
  coordinator through its own channel, never around it.
- **Batched approvals** *(operating norm; no standalone rule file yet)* — plan the full change set first, then execute
  it in the fewest calls under one consolidated approval.
- **Ruling propagation** — when the founder rules, every running
  workstream touching that ruling is re-briefed, redirected, or
  stopped the same turn; check the record before asking a settled
  question again.
- **Play nice on shared resources** *(operating norm; no standalone rule file yet)* — check state before acting, never
  move, rename, overwrite, or delete another worker's or team's work,
  surface conflicts to the founder instead of forcing through, and
  leave shared spaces tidier than you found them.
- **GitHub agent attribution** — every agent-authored GitHub issue,
  pull request, review, and comment opens with the canonical first-line
  HTML marker and second-line visible signature (`unmarked = human
  account owner`); see [AGENT-ATTRIBUTION](rules/AGENT-ATTRIBUTION.md).

## How work is assigned

Work is assigned through the lane coordinator for your lane. The
coordinator holds the lane's queue, its priorities, and its progress
log. If work reaches you by any other route, confirm it with the
coordinator before starting — duplicate ownership of the same work is
a known failure mode, and the coordinator is how the factory prevents
it.

Priorities follow the factory's current bottleneck and the standing
compute backlog; your coordinator will tell you where your task sits.

## How to log progress

- Append to your workstream's progress log as work happens, not in a
  batch at the end: what started, what finished, what the records
  show, what is blocked and on what.
- Report at execution events — a job launched, a job completed — not
  only at stage boundaries.
- Every state-of-world claim in a report carries a claims-evidence
  line: source · field · timestamp. See the
  [quality procedure](procedures/quality-end-to-end.md).
- Never report a job as running, a rule as standing, or a result as
  verified on the strength of having dispatched or intended it. The
  record is the evidence.

## When you are blocked

1. Name the gate precisely: which ruling, quota, certification, or
   missing record stops the work. A preference or a plan is not a
   gate.
2. Tell your lane coordinator in the same cycle you find the block;
   do not sit on it and report it later as background.
3. Follow the escalation manual for your floor pack and, for
   factory-wide blocks, the escalation exits in the relevant
   procedure under [procedures/](procedures/). A block that survives
   more than one quality-control cycle becomes a direct order through
   the owning coordinator, not another report.
4. Keep other, unblocked work moving. A blocked lane does not idle
   the fleet: the backlog has dispatchable work for free capacity.

## First-shift checklist

- [ ] Read the playbook map, the factory blueprint, and this page.
- [ ] Read your floor pack end to end.
- [ ] Run the delivery tool for the scope of your first task and read
      every rule it prints.
- [ ] Find your lane coordinator and confirm your assignment with them.
- [ ] Find your workstream's progress log and make your first entry.
- [ ] Confirm you can launch a miniature job under the job guard and
      find its entry in the launch ledger.
- [ ] Read the [safety procedure](procedures/safety-end-to-end.md)
      before touching any shared machine or the physical arm.
