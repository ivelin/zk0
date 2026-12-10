---
id: OBSERVATION-CONTRACT
kind: contract
state: ruled
source: founder-ruling
source_ref: founder ruling, 2026-12-09
scope: [training data admission, policy inputs, floor-1-data-sourcing, floor-2-real-to-sim]
owner: data certification lead
implementation: none
operative: Policy inputs are camera images, measured joint positions, and gripper aperture, and nothing else is a policy input until this contract is amended.
---

# Observation contract

## The rule

Owner: the data certification lead.

The policy input whitelist is camera images, measured joint
positions, and gripper aperture. Nothing else is a policy input until
this contract is amended.

Velocity, and present current or load, are admitted only after rule
`SERVO-REGISTER-PROBE` proves them at frame rate. Until that proof,
they are certification-side evidence at most, and they are never a
policy input. The frame rate they must meet is not yet ruled. This
rule does not invent one.

Oracle state is never a policy input. Object poses, contact flags,
friction coefficients, and any physics-engine ground truth are
certification-side evidence only.

The state schema is versioned. Every state dimension carries a
recorded provenance: joint encoder, servo register, or simulated
servo model. A dimension whose provenance cannot be recorded does not
enter the schema.

In simulation, a state dimension is admissible only if it is produced
by the simulated servo model of a quantity the physical arm's servos
actually expose. It is never read from the physics engine's
ground-truth state.

## Why

Founder ruling, 2026-12-09 (evidence/inputs doctrine). A policy that
trains on engine ground truth, or on a servo signal that has not been
shown to exist at frame rate on the arm, learns inputs the deployed
policy will not have.

## What it governs, and what it does not

It governs the policy input whitelist, the provenance required of
each state dimension, and which simulated quantities may stand in for
servo readings.

It does not decide what evidence a certification may use (rule
`EVIDENCE-AND-INPUTS-SEPARATION`). It does not run the servo-register
probe. Rule `SERVO-REGISTER-PROBE` does that, and its results are
what an amendment of this contract is decided on. It does not define
the commanded action (rule `ACTION-AND-TIMESTAMP`).

## Evidence and records

The dataset record names the state-schema version. Each state
dimension in that schema carries its provenance: joint encoder, servo
register, or simulated servo model. A proposed dimension without that
provenance is absent from the schema. Velocity, present current, and
load appear as policy inputs only together with the probe record that
rule `SERVO-REGISTER-PROBE` requires and with an amendment of this
contract. Until that amendment, those channels appear only on the
certification-evidence side.

## Provenance

- **Ruling date:** 2026-12-09
- **Decider:** the founder
- **Source:** founder ruling, 2026-12-09 (evidence/inputs doctrine)
- **Last verified:** not yet independently verified — the builder does not certify this entry
