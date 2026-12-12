# Loop Blueprint: Navigator and Driver Assessment Loop

## Purpose

Assess, every three days and strictly from recorded evidence, whether the three-tier architecture's Navigator and Driver arrangement is working: subgoal completion, jamming and re-attempts, handoff smoothness, plan-rewrite behaviour, and case-library growth — each measure verdicted working, not working, or no evidence yet. Serves Floor 5 (inference) and the architecture's standing bet.

## Ownership

The oversight runtime runs this loop. The main runtime's role is to supply inputs on request — the assessment log and watermark and the measurement set's underlying records — and to receive the filed record. The executing runtime chooses its own long-running mechanism for the loop, in its own native terms — this blueprint prescribes the routine, its cadence, its inputs and outputs, and its done conditions, never the mechanism.

## Trigger and cadence

- Every 72 hours.
- One assessment at a time, covering only the period since the last assessment.

## Inputs

- The assessment measurement set, defined exactly in the Navigator and Driver section of the solution-finding harness skill — read first; it defines what to measure.
- The assessment log and watermark in the assessments home (`navigator-driver-assessments/` in the factory goal's working records): the assessment covers only the period since the watermark.
- New cases in the harness case library, new matrix-log entries, and the lane records the new cases point to.
- Architecture currency, per the founder's ruling of record: Planner, Navigator, Driver — the check function lives inside the Navigator as its fast gear, and older records naming a checker are assessed as that fast gear's evidence, never as a separate role's.

## State it persists (and where)

- The dated assessment, appended to the assessment log, and the updated watermark.

## Checkpoint and resume procedure

- The watermark bounds the period; measures are computed per measure and written as verdicted, so an interrupted assessment resumes at the first unassessed measure for the period.
- **Kill-and-resume expectation:** a killed assessment leaves the watermark unadvanced; the resumed assessment re-covers the same period and must show the same evidence base.

## Sandbox bounds

- The assessment alters no founder ruling; proposed changes are proposals in the report only.
- A measure with no recorded evidence is recorded as a recording gap — never an estimate.

## Quality gate

- Outcome evidence counts only where it rests on the two-judge sandboxed panel's read of the full video, with telemetry as supporting evidence. Telemetry-only reads are recorded as provisional telemetry, never as outcome evidence. Determinism and reproducibility measurements stay numeric — that boundary is the founder's own framing.
- The measures: subgoal completion evidence by model, task family, and subgoal type; jamming and re-attempt evidence; handoff smoothness incidents; plan-rewrite frequency and outcomes; case-library growth; granularity changes and their evidence.
- Each measure gets a verdict — working, not working, no evidence yet — plus one overall line and a delta against the previous assessment.

## Escalation exits

- The compact report to the zk0 chat is the escalation: overall verdict first, per-measure lines, recording gaps named. Nothing else is escalated and nothing is changed by this loop.

## Records it writes

- The dated assessment appended to the assessment log, with the watermark updated.
- The compact report to the zk0 chat.

## Gaps and ambiguities

- None in the routine definition.
