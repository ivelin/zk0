# Loop Blueprint: Slicing Grid Review Loop

## Purpose

Keep the primitive segmentation programme honest and moving: reconcile the slicing picture end to end, write the postmortem, improve the slicing harness, improve the grid design where the data supports it, and keep the open-cell priority list ranked lowest effort and highest expected impact first. The loop also carries a standing execution duty: the segmentation conveyor belt never stops — a run that finds undispositioned packages or unpaneled clips and no live belt run does the disposition and panel work itself, in that run. Serves Floor 1 (data sourcing) and Floor 2 (real-to-sim), feeding the Tier-2 corpus.

## Ownership

The main runtime runs this loop; the oversight runtime reviews its records. The executing runtime chooses its own long-running mechanism for the loop, in its own native terms — this blueprint prescribes the routine, its cadence, its inputs and outputs, and its done conditions, never the mechanism.

## Trigger and cadence

- Weekly, on Friday afternoon (America/Chicago). The routine's name keeps the word "hourly" from its original hourly form; the cadence of record was changed to weekly by founder ruling on 2026-12-11.
- If a belt disposition or panel run is live when a review starts, the review does its analysis and queues any harness change in the postmortem — it never runs a second belt job alongside a live one and never modifies harness code under a live run.

## Inputs

- The grid pilot's records, read fresh each run: its pre-registration, results, run record, amendments, registrations, design panel, and panel records with leg verdicts.
- The conveyor belt's records: intake manifest, procedure, progress log, segments file, and audit file.
- The intake feed: the smoothing lane's progress log — new certifications are fed to the belt as they land; the review checks for packages fed but not yet segmented and segments produced but not yet paneled.
- The Tier-2 segmentation handoff records.
- The loop's own prior output: the postmortem file, the cell priority file, and the watermark in the pilot's postmortem folder. What is new since the last run is analyzed in full, and standing conclusions are re-checked against the full dataset each run.

## State it persists (and where)

- The postmortem file and the cell priority file in the pilot's postmortem folder, plus the watermark there (what the last run covered).
- Belt state changes land in the belt's own records (progress log, segments file, audit file) through the belt procedure.

## Checkpoint and resume procedure

- Reconciliation counts are recomputed from the sources each run; the watermark bounds what is analyzed as new, and the full-dataset re-check bounds what conclusions stand.
- **Kill-and-resume expectation:** a killed run resumes from the watermark; belt execution performed before the kill is visible in the belt's own records, so a resumed run reconciles before acting and never dispositions the same package twice.

## Sandbox bounds

- Hard gates that never move: only two-judge panel-certified segments may be written as solution records; this loop certifies nothing itself and never writes solution records. Certification panels remain two judges from different model families, engines named exactly. Deterministic checks prioritize, never finally condemn. Certified-smooth-only intake stands.
- Packages awaiting a founder criteria ruling wait individually, package-scoped only: they never stall disposition or paneling of any other package, and interim reads already in use govern everything else.
- Harness changes are small and tested: built and tested locally on copies or miniature data first, and verified in a separate context before being relied on. Play nice on the shared belt folder: never overwrite, rename, or delete another lane's records; surface conflicts in the postmortem.
- Belt execution runs under the job guard, the whole-box ceiling, and the memory floors, seated on an idle machine.

## Quality gate

Each run: (1) analyze the full slicing picture — intake versus segmented versus paneled versus certified counts reconciled exactly, per-cell results re-derived rather than assumed, boundary-type performance, label-class outcomes, panel split patterns and their causes, the unsegmented backlog and what blocks it, belt throughput and stalls; (2) append the postmortem entry — what the data showed, what failed or surprised, root cause at the source, corrective action taken or proposed, blameless and evidence-first; (3) improve the harness where the analysis exposes defects; (4) register new grid cells where the data supports them, every numeric constant carrying a recorded derivation from the data beside it; (5) re-rank the cell priority list, closing any cell whose premise the data killed, with the evidence cited. A conclusion the fuller data no longer supports is corrected in the postmortem, never silently edited away.

## Escalation exits

- Anything that needs the founder is reported as one decision at a time, recommendation first.
- A run that observes a disposition backlog, dispatches nothing, and names no concrete impossibility is itself defective — the postmortem says so.

## Records it writes

- The dated postmortem entry and the re-ranked cell priority file.
- Belt records for any disposition and panel work executed in the run.
- A brief report to the zk0 chat each run: counts reconciled (including the watcher's before-and-after undispositioned counts), the postmortem's headline finding, harness and design changes made with their verification, the new top of the priority list, and anything needing the founder — or one line when a run finds nothing new and changes nothing.

## Gaps and ambiguities

- The routine definition's title still says "hourly" while its schedule is weekly; this blueprint follows the schedule and the founder's 2026-12-11 ruling, and notes the stale title rather than resolving it silently.
