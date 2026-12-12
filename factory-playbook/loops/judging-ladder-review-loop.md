# Loop Blueprint: Judging Ladder Review Loop

## Purpose

Revisit, monthly, which models hold which judging jobs — the escalation ladder from bulk first-pass judging up to dispute-grade certification — because new models arrive that are better and more cost-efficient, and the ladder should reflect measured accuracy per unit of quota, not habit. The review measures and proposes; it changes nothing without the founder's yes. Serves Floor 4 (evaluation) and Floor 6 (quality and operations).

## Ownership

The oversight runtime runs this loop. The main runtime's role is to supply inputs on request — the baseline study of record and the ladder as recorded — and to receive the filed record. The executing runtime chooses its own long-running mechanism for the loop, in its own native terms — this blueprint prescribes the routine, its cadence, its inputs and outputs, and its done conditions, never the mechanism.

## Trigger and cadence

- Monthly, on the 24th (founder's timezone).
- One review at a time; the review's own measuring is bounded by the capacity rules below and stops rather than overrunning into the next cycle.

## Inputs

- The live model menu of the judging engine, read on its host machine, diffed against the menu recorded at the last review: new models, removed models, renamed or effort-tier changes.
- The baseline study of record (the quota and model-selection study in the factory's research records, with its records table) and the ladder as recorded in the founder's standing memory record.
- The founder-verified ground-truth episode set from the baseline study, judged under the same frozen criteria and the same input form as the baseline.
- Owed measurements carried from prior reviews, which are completed first.

## State it persists (and where)

- The review's outcome — menu state, measurements, and the owed-measurements list — recorded in the baseline study's notes folder, so the next review diffs against it.

## Checkpoint and resume procedure

- Measurements are filed per model as they complete; the owed list records what remains unmeasured and why.
- **Kill-and-resume expectation:** a killed review resumes from the filed measurements; no model is measured twice for the same review unless its first measurement was filed as invalid with the reason.

## Sandbox bounds

- Measuring is quota-aware: the review obeys the ladder itself for its own judging plumbing, respects the sustainable daily draw recorded in the study, and stops measuring — reporting menu changes only — if either capacity pool is low.
- Screening subsets are measured first; the full ground-truth set is used only if quota comfortably allows.
- The review changes nothing in the ladder, the rotation instructions, or any running programme without the founder's yes.

## Quality gate

- Each new or changed candidate is compared against the current ladder job by job (bulk first-pass, certifying second judge, dispute-grade, narrations, record reads): does it beat the incumbent on accuracy per quota for that job?
- Founder disqualifiers apply as recorded: a model wrong on the failure class, or returning a clean pass on the recorded gripper traps, is disqualified from dispute and certification work.
- Per-call quota cost is measured from the engine's own usage readout before and after each measurement.

## Escalation exits

- The review delivers one decision item to the zk0 chat: a short report (menu diff, measurements, cost table) ending in a single choice — keep the ladder, or the specific amendment with its evidence and expected saving. The founder's yes is the only route to a ladder change.

## Records it writes

- The review record in the study notes folder: menu state, measurements, cost table, owed list.
- The decision item delivered to the zk0 chat.

## Gaps and ambiguities

- The routine definition delivers its report to the zk0 chat but its schedule entry carries no delivery target; this blueprint follows the definition's body (report to the zk0 chat) and notes the discrepancy.
