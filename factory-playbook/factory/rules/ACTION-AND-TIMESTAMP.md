---
id: ACTION-AND-TIMESTAMP
kind: contract
state: ruled
source: founder-ruling
source_ref: founder ruling, 2026-12-09
scope: [training data admission, datasets]
owner: data certification lead
implementation: none
operative: A dataset record's action is the command written to the motors for the interval after the observation, achieved positions are diagnostics only, and frame, command, and measured-state timestamps are logged with a measured latency offset.
---

# Action and timestamp

## The rule

Owner: the data certification lead.

A dataset record's action is the exact command written to the motors
for the interval after the observation. In teleoperation, that
command is the leader arm's positions. In simulation, that command is
the actuator target sent to the physics engine. It is never the joint
positions measured after the physics step.

Achieved positions — the positions measured after the command — are
diagnostics and certification evidence. They are never the training
target.

Frame, command, and measured-state timestamps are all logged in the
record. The latency offset between them is measured and corrected. An
unmeasured offset is a defect, not a detail. The measurement method
and any numeric latency bound are not yet ruled.

Calibration governs coordinates only: zero offsets, directions, and
scale. Calibration is not a remedy for timing, backlash, load sag, or
control semantics. Those are separate defects with separate remedies.

## Why

Founder ruling, 2026-12-09 (evidence/inputs doctrine). Training on the
position the arm achieved, or on a clock whose offset was never
measured, teaches the record of what happened after the physics step
instead of the command the policy must emit. Using calibration to
paper over timing or backlash hides a different defect.

## What it governs, and what it does not

It governs the action field of a dataset record, which timestamps
that record logs, and the limited job of calibration.

It does not decide which observations are policy inputs (rule
`OBSERVATION-CONTRACT`). It does not decide which evidence a
certification may use (rule `EVIDENCE-AND-INPUTS-SEPARATION`). It
does not set a latency number. That number is not yet ruled.

## Evidence and records

The dataset record stores the commanded action, and it stores
achieved positions only as diagnostics. It stores the frame
timestamp, the command timestamp, and the measured-state timestamp,
and it stores the measured latency offset or a defect entry that the
offset is unmeasured. The calibration record lists zero offsets,
directions, and scale, and it does not claim to have corrected
timing, backlash, load sag, or control semantics.

## Provenance

- **Ruling date:** 2026-12-09
- **Decider:** the founder
- **Source:** founder ruling, 2026-12-09 (evidence/inputs doctrine)
- **Last verified:** not yet independently verified — the builder does not certify this entry
