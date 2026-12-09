---
id: INPUT-DISTINGUISHABILITY
kind: ruling
state: ruled
source: founder-ruling
source_ref: founder ruling, 2026-12-09
scope: [training data admission, certification, scene design]
owner: data certification lead
implementation: none
operative: A pass or fail label on training-bound material must be separable from the cameras and onboard-observable state the policy receives, and the fact that decides success must be observable in those inputs when the policy has to act.
---

# Input distinguishability

## The rule

Owner: the data certification lead.

A pass or fail label on material that can enter training must be
separable from the inputs the policy actually receives. Those inputs
are cameras plus onboard-observable state (what that state may
contain is rule `OBSERVATION-CONTRACT`). The fact that decides
success must be inferable from those inputs at the time the policy
has to act.

Decisive events must be observable. The contact patch is visible on
some camera, including a settle or retreat after release so the final
state is observable, or a state signature distinguishes the outcomes.
A gripper-aperture stop is an example of such a signature.

Named defect class: a pass that only the physics engine can see. Two
episodes that are indistinguishable in camera and state and that
carry opposite labels are this defect. Such material teaches noise,
not the task. Name it and repair it. Repair is one of: re-scope the
predicate, change the trajectory or scene so the event is
observable, or exclude the material from training. Do not ship the
material silently.

The count of episodes in the named example is the pair in the founder
ruling of 2026-12-09. Any further count, similarity threshold, or
window length for this test is not yet ruled.

## Why

Founder ruling, 2026-12-09 (evidence/inputs doctrine). A label the
policy cannot infer from its inputs is not a training target. The
learner fits noise, and the certification story that used richer
evidence does not correct that.

## What it governs, and what it does not

It governs labels on training-bound material, and the design of
solution trajectories and scenes that produce that material.

It does not limit what a certification panel may consider.
Certification may still use full evidence (rule
`EVIDENCE-AND-INPUTS-SEPARATION`). It does not set the policy input
whitelist (rule `OBSERVATION-CONTRACT`). It does not stamp an item's
evidence class (rule `EVIDENCE-CLASSES`).

## Evidence and records

The training-admission record for the material states that the pass
or fail label is separable from the policy inputs, and names the
observable event (camera contact patch, including settle or retreat
after release, or a state signature). A hit on the named defect
class is written on that record with the repair taken: predicate
re-scoped, trajectory or scene changed, or material excluded. Silent
omission of the defect is itself a miss against this rule.

## Provenance

- **Ruling date:** 2026-12-09
- **Decider:** the founder
- **Source:** founder ruling, 2026-12-09 (evidence/inputs doctrine)
- **Last verified:** not yet independently verified — the builder does not certify this entry
