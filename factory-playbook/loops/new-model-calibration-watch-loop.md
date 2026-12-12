# Loop Blueprint: New Model Calibration Watch Loop

## Purpose

Catch every new judging model the moment it becomes available on the factory's main judging engine, and calibrate it before anyone relies on it: a standard blind five-item judging calibration scored against recorded outcomes, filed into the running capability table that judging assignments are made from. Serves Floor 4 (evaluation) and Floor 6 (quality and operations).

## Ownership

The oversight runtime runs this loop. The main runtime's role is to supply inputs on request — the staged calibration items and the recorded outcomes held for them — and to receive the filed record. The executing runtime chooses its own long-running mechanism for the loop, in its own native terms — this blueprint prescribes the routine, its cadence, its inputs and outputs, and its done conditions, never the mechanism.

## Trigger and cadence

- Weekly, on Monday (America/Chicago).
- One pass at a time. When several new models arrive at once, calibrate the cheapest family first and defer the rest to the next window, reporting that.

## Inputs

- The live model catalogue of the judging engine, read on its host machine, diffed against the catalogue snapshot in the calibration records home.
- For a new model: the standard calibration set — five fixed judging items with full three-camera video and full telemetry per item, staged on the host machine — and the recorded outcomes for those items, held separately and never shown to the judge being calibrated.
- The capability table in the calibration records home (`agy-capability-calibration/` in the research records), whose existing rows set the columns a new row must match.

## State it persists (and where)

- The catalogue snapshot, updated to the live list whenever the catalogue changes.
- One calibration record per model, named by model and date, in the calibration records home.
- The capability table, with a row appended per calibrated model and dated notes for removals.

## Checkpoint and resume procedure

- During a calibration, each item's verdict is filed to the calibration record as it lands; on the first quota refusal, the run stops and files what it has — a completed prefix is the evidence, and the calibration is noted as partial.
- **Kill-and-resume expectation:** a killed run resumes from the filed verdicts; the snapshot is updated whenever a model has been detected, so a detected model is never re-detected as new on the next pass.

## Sandbox bounds

- Quota is spent deliberately — it is pooled and shared. The quota probe for a new model is one real, bounded judging turn on a small real input; a trivial one-line ping does not count as a probe.
- No retry loops on a refusal. Calibration judging runs under the job guard, and factory training work has absolute priority — a calibration never displaces it.
- Nothing a calibration finds certifies anything, and panel composition never changes on a calibration alone. A new model's verdicts are advisory until the founder rules otherwise; its role is assigned per the founder's cheapest-first policy.

## Quality gate

- The calibration is blind: recorded outcomes are never placed in the judge's briefs.
- All five items run in one persistent conversation, resumed across items, per the founder's persistent-session standing order.
- Scoring, against the recorded outcomes: agreement count out of five; the designated discriminator item's call; decisive-read errors and their class; per-item wall times, median, and total.

## Escalation exits

- Removals only: a dated note in the capability table, the snapshot updated, and a one-line report to the zk0 chat.
- New model detected but quota-refused: the fact is filed (model, timestamp, verbatim error), the snapshot updated, and the chat is told calibration is deferred to the next quota window.
- New model calibrated: report to the zk0 chat — model, score, discriminator call, median and total speed, and the calibration record's location.
- No change in the catalogue: a silent pass — nothing updated, nothing reported.

## Records it writes

- Calibration records per model, the updated capability table, and the updated catalogue snapshot.
- Chat reports only in the cases named above.

## Gaps and ambiguities

- None in the routine definition.
