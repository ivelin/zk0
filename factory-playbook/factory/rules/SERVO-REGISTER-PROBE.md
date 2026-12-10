---
id: SERVO-REGISTER-PROBE
kind: procedure
state: ruled
source: founder-ruling
source_ref: founder ruling, 2026-12-09
scope: [floor-1-data-sourcing, floor-2-real-to-sim, policy inputs]
owner: Floor 1 lead
implementation: none
operative: Two bounded studies measure non-positional servo signals and inter-arm calibration residuals before any of those signals can be proposed as policy inputs, and every number in either study is a dated measurement or is not yet ruled.
---

# Servo register probe

## The rule

Owner: the Floor 1 lead. This is a standing note-to-test. It is two
studies in one file. No constant in either study may be invented.
Every number is a measurement with its date, or is written "not yet
ruled".

### Study A — non-positional servo inputs

Record raw present current, load, and velocity alongside positional
data on a bounded set of episodes. The set size is not yet ruled.

Evaluate signal quality at frame rate, noise and drift against
voltage and temperature, and whether current or load supports contact
detection and coarse firmness classes on the arm's Feetech servos.
The frame rate, the noise bound, the drift bound, and the firmness
class boundaries are not yet ruled.

Current and load are a proxy: a current rise at gripper closure
against a recorded baseline. They are never a force measurement in
newtons.

### Study B — calibration across arm instances

Calibration aligns coordinates across arms. The residual inter-arm
inconsistency — backlash, load sag, and gain differences — is
measured per arm, as step-response and load curves. The arm
identifier is recorded in dataset metadata. Evaluations are
stratified by arm. The simulator's domain randomization ranges over
the measured inter-arm variation. It never ranges over invented
ranges. Until a residual has been measured and dated, its range is
not yet ruled.

### Outcome path

Results feed the decision to amend rule `OBSERVATION-CONTRACT`
(whether velocity, current, or load become policy inputs) and the
Floor 2 system-identification record. This file does not itself
amend the observation contract.

## Why

Founder ruling, 2026-12-09 (evidence/inputs doctrine). Velocity,
current, and load are useful only if the servos actually expose them
at the rate the record needs, and only as the proxy they are. Arm
differences that are not measured become invented randomization and
teach a fleet the factory does not have.

## What it governs, and what it does not

It governs the two studies, the records they must produce, and where
those records go next.

It does not admit velocity, current, or load as policy inputs. Only
an amendment of rule `OBSERVATION-CONTRACT` does that, after study A
has proved the signal at frame rate. It does not set calibration's
job. Rule `ACTION-AND-TIMESTAMP` limits calibration to coordinates.
It does not invent a sample size, a frame rate, a noise bound, or a
randomization range.

## Evidence and records

Study A records the raw present current, load, and velocity next to
the positional data, the episode set (size not yet ruled until a
ruled or measured size is written with its date), and the dated
findings on frame-rate quality, voltage and temperature drift, and
contact or firmness proxy behaviour. The record states that current
and load are not a force in newtons. Study B records, per arm, the
arm identifier, the step-response, the load curve, and the measured
residual used as the simulator's randomization range. The Floor 2
system-identification record cites those measurements. An
observation-contract amendment cites the study A proof it relies on.

## Provenance

- **Ruling date:** 2026-12-09
- **Decider:** the founder
- **Source:** founder ruling, 2026-12-09 (evidence/inputs doctrine)
- **Last verified:** not yet independently verified — the builder does not certify this entry
