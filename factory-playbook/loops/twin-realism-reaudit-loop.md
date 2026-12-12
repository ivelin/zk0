# Loop Blueprint: Twin Realism Re-Audit Loop

## Purpose

Re-audit, monthly, the real-world physics accuracy of every certified simulation scene suite — because a suite's certification is a claim about reality that can decay as engines, evidence, and models improve. Suites found unrealistic are fixed or retired only through a new suite version with full re-validation and fresh independent verification. Serves Floor 2 (real-to-sim).

## Ownership

The oversight runtime runs this loop. The main runtime's role is to supply inputs on request — every certified suite at its pinned revision, with its physics parameters, solver behaviour, and scene realism evidence — and to receive the filed record. The executing runtime chooses its own long-running mechanism for the loop, in its own native terms — this blueprint prescribes the routine, its cadence, its inputs and outputs, and its done conditions, never the mechanism.

## Trigger and cadence

- Monthly, on the 23rd (founder's timezone).
- One re-audit at a time, covering every certified suite then in force — spec-only suites join the set as they certify.

## Inputs

- The re-audit design of record, in the twin replay completion report in the factory's research records — the method this loop follows.
- Every certified suite at its pinned revision, with its physics parameters and their source labels (measured-estimate, property, default), its solver behaviour, and its scene realism evidence.
- Current frontier models and any new evidence bearing on the suites' accuracy.

## State it persists (and where)

- The dated re-audit report, filed in the bench design research records and committed to the study's repository branch under the standing output-minimized commit discipline.

## Checkpoint and resume procedure

- Suites are re-audited one at a time and each suite's section of the report is written before the next suite begins.
- **Kill-and-resume expectation:** a killed re-audit resumes at the first suite with no completed report section; findings already filed stand as filed and are re-read, not re-derived.

## Sandbox bounds

- A frozen or certified suite is never edited in place: a fix or retirement happens only through a new suite version with full re-validation and fresh independent verification.
- Independent verification in a separate context is required before any finding is reported as settled — the re-audit never certifies its own findings.
- Shared-machine rules bind any machine work: play nice, all work under the job guard, preflight never bypassed.

## Quality gate

Each certified suite is re-evaluated for real-world physics accuracy: physics parameters checked against their sources and labels, solver behaviour, and scene realism, using current frontier models and any new evidence.

## Escalation exits

- Scenes flagged by the re-audit exit in the report with the action taken or proposed; a new suite version, where one is warranted, is its own gated piece of work outside this loop.

## Records it writes

- The dated re-audit report.
- A short summary to the zk0 chat: suites audited, scenes flagged if any, actions taken or proposed — or, if nothing changed and no scene is flagged, one line saying so is the whole report.

## Gaps and ambiguities

- None in the routine definition.
