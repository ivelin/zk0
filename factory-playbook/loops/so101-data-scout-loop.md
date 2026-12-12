# Loop Blueprint: Robot Data Scout Loop

## Purpose

Keep the factory's training-data horizon full: sweep the public dataset sources every week for new open datasets for the factory's robot arm platform, vet each find fully against the admission criteria of record, and keep the intake register and the hours ladder current — from the first hundred-hour bucket toward a thousand hours. The scout admits nothing into a training pool; it feeds the certification programme's clearing queue. Serves Floor 1 (data sourcing).

## Ownership

The main runtime runs this loop; the oversight runtime reviews its records. The executing runtime chooses its own long-running mechanism for the loop, in its own native terms — this blueprint prescribes the routine, its cadence, its inputs and outputs, and its done conditions, never the mechanism.

## Trigger and cadence

- Weekly, on Monday (founder's timezone).
- One sweep at a time. On a provider rate limit, the sweep stops and notes it in the register; the next week's sweep resumes from the register.

## Inputs

- The intake register in the scout's research-records home (`so101-data-scout-20261206/INTAKE_REGISTER.md`): everything already swept lives there — a registered dataset is never re-vetted except to note a revision change.
- The criteria of record in the baseline-dataset research records: the tier status ladder and admission requirements, the candidates file, the repository-list verification, the dedupe report (episode-identity dedupe against the evaluation tier is mandatory), and the benchmark tiers.
- Binding admission decisions of record: an unstated licence means excluded; named-list grade is admissible for clearing only; the named barred commercial terms stay barred; format conversion and new collection are deferred (conversion candidates are flagged separately, never admitted).

## State it persists (and where)

- The intake register itself: appended, dated entries per find, with vetting states never rewritten silently.
- The recomputed bucket ladder in the register: train-eligible hours by grade, dedupe-adjusted, and the shortfall to the hundred-hour and thousand-hour marks.

## Checkpoint and resume procedure

- Each vetted find is appended to the register as its vetting completes, so an interrupted sweep loses at most the find in flight.
- **Kill-and-resume expectation:** a resumed sweep re-reads the register first and sweeps only for datasets not already registered.

## Sandbox bounds

- Public reads and local register writes only. The scout downloads no episode data wholesale, judges nothing, and admits nothing into a training pool — the certified-data gate binds everything found.
- Provider rate limits are respected: on a rate-limit response, stop the sweep and note it in the register.

## Quality gate

Each new find is vetted fully before it is recorded as a candidate: the licence quoted verbatim from the source; provenance at the repository; episodes and hours measured from the dataset's own data files' metadata, never from readme claims; the task inventory; and contamination dedupe against the evaluation tier and the existing pool. A dataset counts in the ladder only at the grade its vetting supports — never padded.

## Escalation exits

- Admissible-for-clearing candidates join the clearing queue section of the register, for the certification programme.
- Report to the zk0 chat only when a sweep finds at least one new admissible-for-clearing candidate: the datasets named, their measured hours, and the updated shortfall. A sweep with no new admissible finds stays silent.

## Records it writes

- Register entries per find with full vetting, and the recomputed hours ladder.
- Chat reports only in the case named above.

## Gaps and ambiguities

- None in the routine definition.
