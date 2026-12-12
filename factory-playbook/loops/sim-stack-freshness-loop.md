# Loop Blueprint: Simulation Stack Freshness Loop

## Purpose

Keep the factory's adopted simulation stack current — never reinventing a wheel the field has already built. Once a month, scan every layer of the stack for newer or better-fitting tooling and deliver per-layer verdicts. Report only: a stack change is always the founder's decision. Serves Floor 2 (real-to-sim).

## Ownership

The main runtime runs this loop; the oversight runtime reviews its records. The executing runtime chooses its own long-running mechanism for the loop, in its own native terms — this blueprint prescribes the routine, its cadence, its inputs and outputs, and its done conditions, never the mechanism.

## Trigger and cadence

- Monthly, on the 16th (founder's timezone).
- One scan at a time, covering changes since the most recent previous scan.

## Inputs

- The adopted stack and its evidence base, in the scorecard report of record in the factory's research records.
- The constraints and decisions of record for the stack: fully-open licensing for the contributor path, inclusivity across operating systems with no top-end graphics hardware requirement for contributors, and the standing description-to-scene workflow stage.
- The most recent freshness scan — the newest stack tooling scan in the research records — as the starting point: the scan covers changes since it, never from scratch.
- Primary sources for the scan itself: repositories, release notes, and model and dataset hubs. Unreplicated vendor claims are labelled as vendor claims.

## State it persists (and where)

- The scan report, in a dated scan folder in the research records, mirrored to the factory's shared document folder for the zk0.bot records.

## Checkpoint and resume procedure

- The scan proceeds layer by layer; each layer's verdict is drafted from its sources before the next layer begins, and the report is assembled from those per-layer notes.
- **Kill-and-resume expectation:** a killed scan resumes at the first layer with no completed note; the dated folder is created at the start so partial work has a home and is never mistaken for a finished report.

## Sandbox bounds

- Report only, in the strongest form: this loop never changes the stack, adopts a tool, or submits anything externally.
- Under the founder's universal-verification rule, any adopt-candidate needs independent verification before it is presented as settled — the scan presents candidates as candidates.

## Quality gate

The scan covers every layer: physics engines and solvers; scene-format tooling and bridges; asset libraries and measured-object sources; scene generation; grasp planning, pilot, and controller tooling; servo and hardware realism modelling; teleoperation tooling; recording and dataset tooling; evaluation and verification tooling; rendering and evidence tooling. Each layer gets a verdict — adopt-candidate, watch, or no-change — grounded in its primary sources.

## Escalation exits

- The summary to the zk0 chat is the escalation: it leads with anything that would change the stack, or states plainly that nothing material changed. Stack changes themselves are the founder's decision, taken outside this loop.

## Records it writes

- The dated scan report with per-layer verdicts, mirrored to the shared document folder.
- The short summary to the zk0 chat.

## Gaps and ambiguities

- None in the routine definition.
