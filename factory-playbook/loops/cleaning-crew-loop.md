# Loop Blueprint: Cleaning Crew Loop

## Purpose

Keep the factory's rules, requirements, and metrics honest and lean. Once a week the crew works through the factory's rule surfaces in a fixed order — question every requirement's provenance, delete what is stale or unjustifiable, simplify what survives — and only then leaves acceleration and automation to the loops that own the surviving work. Serves every floor.

## Ownership

The main runtime runs this loop; the oversight runtime reviews its records. The executing runtime chooses its own long-running mechanism for the loop, in its own native terms — this blueprint prescribes the routine, its cadence, its inputs and outputs, and its done conditions, never the mechanism.

## Trigger and cadence

- Weekly, on Friday afternoon (America/Chicago).
- One sweep at a time; a sweep that overruns finishes before the next begins.

## Inputs

- The factory playbook and the standing-rules registry.
- The floor definition files and ledgers in the factory's research records.
- The criteria-provenance manifest in the factory's code repository: every number, metric, and rule must trace to a measurement or a founder decision.
- The standing routine definitions serving the factory, and open tracked work items whose only cause is a stale requirement or metric.

## State it persists (and where)

- The run report for each sweep, filed by date in the factory goal's working records (`factory-cleaning-crew-<date>.md`): every item found, its disposition, and every change made, verified at the source.
- The founder decision list, carried in the run report until the founder rules on it.

## Checkpoint and resume procedure

- The sweep proceeds surface by surface; each item's disposition is recorded in the run report as it is decided, so an interrupted sweep resumes at the first surface not yet recorded.
- **Kill-and-resume expectation:** a miniature sweep over one surface, killed and resumed, must show the report continuing from the recorded dispositions rather than re-deciding them.

## Sandbox bounds

- Inside standing approvals the crew may: strike undefined labels and superseded text, remove downstream work items whose sole cause is a struck item, and simplify wording — each change verified at the source and logged in the run report.
- The crew never deletes unilaterally anything whose deletion is a judgment call — a metric still in active use, a rule a lane depends on. Those are batched into one decision list for the founder.
- Cryptic labels with no definition anywhere are struck and, where the underlying check is real, replaced with plain language.

## Quality gate

Every item found is recorded with: what it is, where it lives, its provenance (or the absence of it), the downstream work it causes (jobs, checks, reports, ledger fields kept alive only by it), and the disposition. The working order is fixed: question, delete, simplify — never automate a step that should have been deleted.

## Escalation exits

- Judgment-call deletions exit as one batched decision list for the founder, each item with its provenance gap and the crew's recommendation.
- A sweep that finds nothing stale reports exactly that in one line — a clean sweep is a result.

## Records it writes

- The dated run report: what was deleted, what was simplified, what downstream work was removed, and the founder decision list if any.
- A compact report to the zk0 chat in the same terms.

## Gaps and ambiguities

- None in the routine definition.
