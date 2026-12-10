---
id: REPLAY-BUNDLE
kind: contract
state: ruled
source: founder-ruling
source_ref: founder ruling, 2026-12-09
scope: [floor-2-real-to-sim, certification]
owner: Floor 2 lane coordinator
implementation: none
operative: A certified full-task solution is one hashed replay bundle that reproduces the same subgoal sequence and the same certified end state, and an outcome that cannot be replayed from its bundle is an episode outcome, not a certified solution.
---

# Replay bundle

## The rule

Owner: the Floor 2 lane coordinator.

A certified full-task solution is a bundle. The bundle contains the
versioned plan (subgoals in order, each with its completion
condition), the harness version that executed it, the primitive
versions, the scene and asset versions, the physics parameters, the
driver checkpoint, the seeds, and the full decision trace. All of
those are hashed in one manifest.

Each subgoal in the bundle's plan must be a usable subgoal under
Floor 5 rule `SUBGOAL-CONTRACT` (which defines the required subgoal
fields and pass condition).

Certification requires a replay of the bundle that reproduces the
same subgoal sequence and the same certified end state, with each
completion condition checked the same way. What that replay's verdict
may rest on is rule `EVIDENCE-AND-INPUTS-SEPARATION`.

If a stochastic live re-run diverges, the recorded decision trace is
the canonical execution for training. The live re-run is a separate
claim with its own success rate. It is never a silent replacement of
the certified solution. The success rate of that separate claim is
whatever the re-run measures. This rule sets no numeric rate. A rate
threshold is not yet ruled.

A full-task outcome that cannot be replayed from its bundle is an
episode outcome, not a certified solution, and is recorded as such.

## Why

Founder ruling, 2026-12-09 (evidence/inputs doctrine). A full-task
result that cannot be replayed from a hashed bundle is one episode's
outcome. Treating a later live re-run as if it were that certified
solution replaces the certified trace without a record.

## What it governs, and what it does not

It governs what a certified full-task solution on this floor
contains, what replay must reproduce, and how a diverging live
re-run is recorded.

It does not define the subgoal fields. Rule `SUBGOAL-CONTRACT` does
that. It does not choose the evidence the replay verdict may use.
Rule `EVIDENCE-AND-INPUTS-SEPARATION` does that. It does not stamp
the evidence class. Rule `EVIDENCE-CLASSES` does that. It does not
set a success-rate threshold for the separate live re-run claim.

## Evidence and records

The bundle manifest is the certification record for a full-task
solution. It lists each component and its hash: plan, harness
version, primitive versions, scene and asset versions, physics
parameters, driver checkpoint, seeds, and decision trace. The replay
record states that the subgoal sequence and the certified end state
matched, and that each completion condition was checked the same
way. A live re-run that diverges is a separate claim record and does
not overwrite the bundle. An outcome with no successful replay is
recorded as an episode outcome.

## Provenance

- **Ruling date:** 2026-12-09
- **Decider:** the founder
- **Source:** founder ruling, 2026-12-09 (evidence/inputs doctrine)
- **Last verified:** not yet independently verified — the builder does not certify this entry
