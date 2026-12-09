---
id: JUDGE-FALLBACK
kind: ruling
state: implemented
source: founder-ruling
source_ref: founder ruling, 2026-12-07, restated 2026-12-09 (judging is never quota-blocked)
scope: [judging, certification, status-reports]
owner: main agent
implementation: factory-playbook/factory/procedures/judge-capacity-check.md
operative: When the primary judging tool is out of quota, panels run on the fallback routes in order — judging is never quota-blocked.
---

## What the rule requires

- When the Antigravity judging tool (agy) is out of quota, panels do not stop.
  They run on the fallback routes below, in order.
- Route order:
  1. Any agy account pool with headroom. There is more than one
     account pool; a wall on one pool is a reason to check the
     others, not a stop.
  2. Two sandboxed frontier models from the primary model family as
     the two judges, with the panel composition recorded in the
     verdict.
  3. Legs from the Grok model family as fallback.
- A quota wall is never a judging stop and must never be reported
  as one.
- A claim that judging is blocked is lawful only with evidence that
  all routes were tried and failed.

## Why

Ruled 2026-12-07 and restated with force on 2026-12-09. Judging is
on the critical path of certification, and certification gates all
training and evaluation. Treating one tool's quota as a stop lets a
billing limit idle the whole factory, and reporting it as a stop
hides the fallback capacity that was available all along.

## Implementation

This rule is implemented by an executable judge-capacity check,
specified in `factory/procedures/judge-capacity-check.md`. In the
operating factory the check runs in script form: it probes the
routes in order and records which route seated the panel.

## What compliance looks like

- A quota hit triggers the capacity check, not a stop report.
- Verdicts from fallback panels record the composition used.
- Block reports, when they occur, attach evidence for every route.

## What this rule does not do

- It does not lower the panel standard; fallback panels still meet
  the judge panel standard's evidence and naming requirements.
- It does not authorize reusing a judge's prior verdict as a leg.
- It does not make any single fallback route permanent; route order
  is re-evaluated as capacity changes.
