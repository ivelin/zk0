# Loop Blueprint: Local Three-Tier Baseline Study Loop

## Purpose

Track, month by month, whether any local open model can hold a role in the three-tier architecture — Planner, Navigator, or Driver — at the factory's evidence bar, measured as intelligence per joule on the factory's own frozen test sets. The incumbent's measured numbers on the same set version are the bar; a candidate crosses only by matching or beating the incumbent's quality on the same set version. Serves Floor 3 (training) and Floor 4 (evaluation) as a standing measurement, and owns no production role assignment.

## Ownership

The main runtime runs this loop; the oversight runtime reviews its records. The executing runtime chooses its own long-running mechanism for the loop, in its own native terms — this blueprint prescribes the routine, its cadence, its inputs and outputs, and its done conditions, never the mechanism.

## Trigger and cadence

- Monthly, on the 11th (founder's timezone).
- The first run is the full baseline; later runs are incremental (see below). A run is long when it measures; it never overlaps the next month's run — an unfinished measurement finishes or is recorded as unfinished before the next cycle.

## Inputs

- The study's spec of record — the expert panel synthesis and brief in the study's research-records home (`local-3t-models-panel-20261211/`) — read before every run; the spec governs where any summary differs.
- The three frozen test sets, held as hash manifests (lineage-grouped, quarantine-screened); frozen sets change only by a recorded founder decision.
- The incumbent's measured numbers per role and set version.
- Release evidence for the scan: new generations of every tracked model family, entirely new open model families and architectures relevant to any role, the Driver execution-model lines as first-class citizens beside the recognition slate, and the founder's named watches: the π robot-policy line at version 0.7 or newer, the GR00T line at version 2.0 or newer, and newer-generation open robot-policy models generally. Candidates are tagged at intake under the independence filter: open code and open weights with licence class recorded; gated or noncommercial candidates are evaluation-only.

## State it persists (and where)

- The study's run record (`RUNS.md` in the study's home): date, set versions, per-role per-candidate quality, latency with prefill split from decode, joules per decision, intelligence per joule with both components printed, crossings, and new generations seen.
- The frozen-set hash manifests themselves.

## Checkpoint and resume procedure

- The baseline run proceeds in the spec's fixed order: zero-compute inventory of the frozen-set sources; freezing the sets as hash manifests; energy-instrument check per machine; a full-path miniature smoke that measures vision prefill and time-to-first-token at three-camera prompt shapes on the actual machines and reprices the run; the incumbent pass; then candidate passes, roomiest machine first, Driver-sequencer cells first.
- **Kill-and-resume expectation:** every pass writes its per-item results incrementally to the run record, so an interrupted run resumes at the first unmeasured item; the miniature smoke's kill-and-resume behaviour is proven before any full pass runs at length.

## Sandbox bounds

- All machine work goes through the owning lane coordinators, never around them, under the job guard, the whole-box ceiling, and the memory floors, under the bots-account environment standard.
- Whole-box wall-meter joules are the headline energy measure; a graphics-processor-only reading is never the headline.
- No invented thresholds or numbers: every figure is a measurement from the run or a cited source.
- Candidates under the restricted licence class named in the study record stay evaluation-only unless the founder's memory record classifies that licence as permissive.
- The certified-data gate is untouched: study candidates judge nothing and train on nothing certified. Navigator safety authority stays with the deterministic non-model guard regardless of study results.

## Quality gate

- A crossing is claimed only on the same set version, against the incumbent re-measured in the same battery conditions the spec requires.
- The scan recommends, it does not merely log: when a candidate plausibly changes a role verdict or enters a slate, the run's delivery includes the recommendation — candidate, role, why, and the test that would settle it.

## Escalation exits

- Report to the zk0 chat only when: a candidate crosses a role bar (as a decision card with the measured numbers); a new model generation lands that plausibly changes a verdict; or the study is blocked by something only the founder can settle.
- Otherwise the record is filed silently — no routine monthly report.

## Records it writes

- The appended run record for every run, including no-change records: a month with no new generation and no changed candidate is a quiet month — the no-change record is filed and the run stops; zero machine-hours is a valid outcome.

## Gaps and ambiguities

- None in the routine definition. Energy measurement depends on wall-meter availability per machine, which the baseline run's instrument check establishes and records.
