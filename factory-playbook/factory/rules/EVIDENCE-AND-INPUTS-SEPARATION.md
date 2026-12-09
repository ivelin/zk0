---
id: EVIDENCE-AND-INPUTS-SEPARATION
kind: ruling
state: ruled
source: founder-ruling
source_ref: founder ruling, 2026-12-09
scope: [training data admission, certification, any training or evaluation run]
owner: data certification lead
implementation: none
operative: Certification may use all available evidence, and a training record carries only realistic inputs in LeRobot dataset format with the commanded action as the output.
---

# Evidence and inputs separation

## The rule

Owner: the data certification lead.

Certification of primitive completion and of full-task completion may
use camera views, physics telemetry, decision traces, and any other
supporting evidence. The verdict answers whether the item actually
completed, and it uses everything available.

Training data is strictly in LeRobot dataset format. The inputs are
cameras plus onboard-observable state. The output is the commanded
action. What counts as onboard-observable state for a policy input is
rule `OBSERVATION-CONTRACT`.

Rich evidence is for the verdict. Realistic inputs are for the
learning. The two are different jobs and are never traded against
each other. Evidence richness never licenses oracle inputs (rule
`OBSERVATION-CONTRACT`). Input realism never restricts what evidence
a panel may consider.

This rule sits under rule `CERTIFIED-DATA-GATE`. That gate decides
admission. This rule decides what evidence a certification may rest
on and what a training record may contain.

## Why

Founder ruling, 2026-12-09 (evidence/inputs doctrine). A verdict that
refuses available evidence can certify the wrong outcome. A training
record that includes information the policy will not have at action
time teaches a different problem from the one the arm will face.

## What it governs, and what it does not

It governs which evidence a primitive-completion or full-task
certification may rest on, and which fields a training record may
contain.

It does not decide whether an episode is admitted. Rule
`CERTIFIED-DATA-GATE` does that. It does not list the policy input
whitelist. Rule `OBSERVATION-CONTRACT` does that. It does not define
evidence-class stamps. Rule `EVIDENCE-CLASSES` does that. It does not
require a pass or fail label to be separable from policy inputs. Rule
`INPUT-DISTINGUISHABILITY` does that.

## Evidence and records

The certification record lists the evidence the verdict used. The
training dataset record shows LeRobot dataset format, camera and
onboard-observable-state inputs, and the commanded action as the
output. The data certification lead can read both records for the
same item and see that the verdict's evidence set and the training
record's inputs are not the same list.

## Provenance

- **Ruling date:** 2026-12-09
- **Decider:** the founder
- **Source:** founder ruling, 2026-12-09 (evidence/inputs doctrine)
- **Last verified:** not yet independently verified — the builder does not certify this entry
