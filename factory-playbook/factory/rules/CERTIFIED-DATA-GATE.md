---
id: CERTIFIED-DATA-GATE
kind: ruling
state: ruled
source: founder-ruling
source_ref: founder ruling, 2026-11-23 (the founder's top-priority rule)
scope: [training data admission, held-out evaluation, any training or evaluation run]
owner: data certification lead
implementation: none
operative: No episode is used for training or evaluation without individual certification that it actually passes its task.
---

## What the rule requires

- No episode — training or held-out — is used for training or
  evaluation without individual certification.
- Certification is per episode, not per dataset, per batch, or by
  sampling. Each episode is certified on its own evidence.
- Certification requires both:
  - multi-frontier-model proof — two judges from different model
    families, under the judge panel standard, and
  - human eyes only on disputes (founder ruling, 2026-12-09
    19:33 CT; next bullet).
- A certification issued by a fallback panel that does not meet the
  different-families composition is provisional (founder ruling,
  2026-12-09 17:53 CT; rule `JUDGE-FALLBACK`): the episode is
  certified and usable, and its seal becomes final only when a
  different-family panel confirms it. Provisional names the seal's
  finality. It is not a pending state that allows use of uncertified
  data — no such state exists.
- Human eyes (founder ruling, 2026-12-09 19:33 CT): a unanimous
  two-judge verdict certifies on its own — no human look is
  required. Human eyes are reserved for split verdicts,
  indeterminate verdicts, flagged items, and the adjudication
  queue. This amends the original form of this gate (2026-11-23),
  which required human-eyes approval on every episode with no
  exceptions; that clause is superseded. The two-judge,
  different-families requirement above stands unchanged.
- Certification evidence is the evidence the dataset actually
  contains (founder ruling, 2026-12-09 20:20 CT). Floor 1 sources
  are community datasets the factory does not control: a typical
  LeRobot SO-101 dataset carries two to three camera streams, the
  action/state stream (joint positions, gripper commands),
  timestamps, and task metadata — and no physics telemetry (no
  force/torque traces, no dynamics model) exists to demand.
  Certification judges the video and the action/state stream that
  are there. The absence of physics telemetry is noted in the
  episode's closure record; it is never a bar to PASS. The
  full-video-plus-full-telemetry judging standard binds the
  factory's own sim and rig evidence, where telemetry exists by
  construction — not community intake.
- There are no exceptions and no shortcuts.
- This gate precedes every other gate for any run, including the
  config-equivalence and centralized-first checks.
- A run on uncertified data is stopped, not finished.

## Why

This is the founder's top-priority rule, ruled 2026-11-23. Training
and evaluation are only as trustworthy as the episodes behind them.
An episode that does not actually pass its task teaches the wrong
behaviour in training and reports the wrong number in evaluation,
and the error is invisible in aggregate statistics.

Individual certification is the only level at which "this episode
passes" is actually known.

## What compliance looks like

- Every episode in a training pool or a holdout carries its own
  certification record before the run starts.
- Run manifests list certified episodes only.
- Discovery of an uncertified episode in a pool stops the run; the
  episode is removed or certified, and the run restarts cleanly.
- Certification status is reported from the certification records,
  not inferred from dataset membership.
- Split, indeterminate, or flagged certifications carry a
  human-eyes adjudication record; unanimous certifications carry
  the two verdicts alone.

## What this rule does not do

- It does not define how judges score; the judge panel standard
  governs panels.
- It does not certify models, scenes, or results — only episodes.
- It does not permit provisional use "pending certification"; there
  is no pending state that allows use.
- It does not require human review of a unanimous certification;
  human eyes enter only on disputes (founder ruling, 2026-12-09
  19:33 CT).
- It does not make a fallback panel's provisional seal final;
  confirmation by a different-family panel does (founder ruling,
  2026-12-09 17:53 CT).
