---
id: EVIDENCE-CLASSES
kind: ruling
state: ruled
source: founder-ruling
source_ref: founder ruling, 2026-12-09
scope: [certification, evaluation readouts, headline scores]
owner: data certification lead
implementation: none
operative: Every certified item keeps one success definition, is stamped rig-reproducible or simulation-only, and a simulation-only predicate gates a shared corpus only with a validated rig-observable proxy.
---

# Evidence classes

## The rule

Owner: the data certification lead.

One success definition: the task predicates never change between
evidence classes. What changes is only how a predicate may be
established. The task's predicates — including its finish
predicate — are the ones in the task's own record, defined before
judging (rule `SCENE-CONTRACT`; founder ruling, 2026-12-09
18:08 CT): the classes change how a predicate may be established,
never which predicates the task has.

Every certified item is stamped with its evidence class.

- Rig-reproducible (stamp `RIG-REPRODUCIBLE`): established from
  cameras plus joint state, plus servo load if and when rule
  `SERVO-REGISTER-PROBE` admits it.
- Simulation-only (stamp `SIM-ONLY`): established from physics-engine
  ground truth, including contact forces, exact poses, and friction.

An item certified only on simulation-only evidence carries the stamp
and supports no real-world readiness claim.

Proxy rule: every simulation-only predicate used as a certification
gate needs a rig-observable proxy, validated on paired simulation and
real episodes of the same task, with the correspondence measured.
The correspondence is never assumed. Example form, from the founder
ruling of 2026-12-09: a contact-force predicate proxied by gripper
current rise, plus aperture stop, plus no slip over a short window.
The window length and any numeric correspondence bound are not yet
ruled. A simulation-only predicate with no validated proxy may inform
diagnosis. It may not gate a shared corpus.

The stamp lives in the item's certification record and travels with
it into every ledger that cites the item.

## Why

Founder ruling, 2026-12-09 (evidence/inputs doctrine). A predicate
that is proved only inside the physics engine is a different kind of
fact from one a rig can see. Using the engine fact as if it were a
real-world result, or as a gate with no measured proxy, publishes a
readiness the rig has not shown.

## What it governs, and what it does not

It governs the evidence-class stamp, the single success definition
across classes, and when a simulation-only predicate may gate a
shared corpus.

It does not change the task predicates between classes. It does not
decide the policy input whitelist (rule `OBSERVATION-CONTRACT`). It
does not bar a panel from using physics-engine evidence in a verdict
(rule `EVIDENCE-AND-INPUTS-SEPARATION`). It does not, by itself,
admit servo load as a policy input (rules `OBSERVATION-CONTRACT` and
`SERVO-REGISTER-PROBE`).

## Evidence and records

The item's certification record carries the stamp
`RIG-REPRODUCIBLE` or `SIM-ONLY`. Every ledger that cites the item
carries the same stamp. A simulation-only predicate used as a gate
cites the paired simulation and real episodes and the measured
correspondence. A simulation-only predicate with no such measurement
is marked diagnostic and is absent from the gate for the shared
corpus. No real-world readiness claim is attached to an item whose
only stamp is `SIM-ONLY`.

## Provenance

- **Ruling date:** 2026-12-09
- **Decider:** the founder
- **Source:** founder ruling, 2026-12-09 (evidence/inputs doctrine)
- **Last verified:** not yet independently verified — the builder does not certify this entry
