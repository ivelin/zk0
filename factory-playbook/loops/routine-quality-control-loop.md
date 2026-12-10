# Loop Blueprint: Routine Quality Control Loop

## Purpose

Be the factory's hourly guarantor: census the fleet, verify what lanes claim, check that chains fire and markers are consumed, and file the one factory status report every other role reads. Routine quality control owns the blocker census, guarantees marker consumption, and finalises the Floor 1 metrics ledger daily. Without this loop, blockers are reported but never cleared, markers age silently, and utilisation is guessed from load samples.

## Trigger and cadence

- **Cadence:** hourly, every hour the factory operates.
- **Additional daily trigger:** once per day, the cycle that finalises the Floor 1 metrics ledger for the previous day; weekly figures are finalised on the same cycle at week end (Monday–Sunday, factory local time).

## Inputs

- The launch ledger and job-guard run directories on every box — read first, before any load sample.
- Live load and capacity samples from every box — read second, as a cross-check on the ledgers.
- Lane records: blocker claims, chain records, marker register, parked-item register.
- Floor 1 fetch records and certification records, for the metrics ledger.
- The Floor 2 packs ledger `~/workspace/research_notes/floor2-sustainability-20261209/PACKS_LEDGER.md`, for the closure-window check.
- The marker registry `~/workspace/sop-registry/markers/`, for standing steps 2D and 2E.
- The previous cycle's report, for ageing: blockers, markers, and escalations carry their age from cycle to cycle.

## State it persists

- **Its run reports:** one per cycle, cumulative and append-only in effect — a cycle never rewrites a previous cycle's report.
- **The census record:** the current fleet census — which boxes worked, which were gated-idle (with the gate named), and which were empty-idle — with the evidence for each classification.
- **The blocker census:** every blocker, its owner, its age in cycles, and its workaround attempts on record.
- **The Floor 1 metrics ledger:** ingested hours and certified hours per day, computed from per-episode fetch records and certification records — ingested means fetched-into-custody, counted once per episode, durations from the source dataset's frame records. A discovery register is never used as the ingested source; discovered hours are a separate prospective indicator.

## Checkpoint and resume procedure

- Each cycle is a sequence of independent checks (census, blocked-claim verification, chain check, marker check, report). Each check writes its result as it completes.
- **Kill-and-resume expectation:** a cycle killed mid-way resumes by re-running only the checks with no written result for that cycle; written check results are never re-done within the same cycle. A killed cycle therefore loses at most the one check in flight.
- The daily metrics finalisation is idempotent: re-running it for the same day recomputes from the same fetch and certification records and must produce the same ledger entry, or the discrepancy is itself reported.

## Sandbox bounds

- Read access across lane and fleet records; write access only to its own reports, the census record, the blocker census, and the metrics ledger.
- Runs under the job guard with a modest cap. Its verification reads are short, bounded commands — never long interactive sessions on shared boxes.
- It corrects in line only inside standing approvals, and only through owning coordinators. It never dispatches around a coordinator, and never edits a lane's own records — it reports the correction for the lane to make, or orders it through the coordinator.

## Quality gate

- **Every state-of-world claim in a cycle report carries its source, the field checked, and the time.** A claim without that line fails the cycle's own gate and is either verified before filing or filed explicitly as unverified.
- **Blocked claims are verified, not relayed:** each cycle, every blocker claim in the census is either re-verified at its primary source or carries a live verification from a previous cycle with its age shown.
- **Utilisation classification rule:** a box is classified worked / gated-idle / empty-idle from the launch ledger and guard directories first. Empty-idle beside a non-empty dispatchable backlog is filed as a defect in the same report, not as a neutral observation.
- **Floor 2 closure window:** read the packs ledger. Any episode whose entered-processing date is set, whose disposition date is empty, and whose batch processing window has elapsed is filed as a defect in the same report. The defect is the missed closure. The episode is not given a FAIL disposition by this loop. Undecided episodes stay out of the efficiency figure. The counting rules are in Floor 2 `key-metrics.md`. The batch window and the field names in this bullet are superseded by the time box bullet below.
- **Floor 2 time box (founder ruling, 2026-12-09 13:55 CT):** read the packs ledger. The deadline is the processing-start timestamp plus 24 hours. The clock is wall-clock. It does not pause for panel waits, capacity, batching, or repairs. This loop still does not write the disposition. The Floor 2 lane coordinator closes the episode FAIL with reason class "time-box expiry" when the deadline passes without a PASS, unless the episode already closed FAIL under another recorded reason class. This loop flags a defect when the processing-start timestamp is set, the closure timestamp is empty, and the deadline has passed. Unstarted inputs are backlog, not efficiency. The procedure has no pause and no extend. Counting rules: Floor 2 `key-metrics.md`, Closure discipline, time box.
- **Standing marker steps 2D and 2E:** every run performs the checks in the standing-chains procedure ([standing-chains-and-markers.md](../factory/procedures/standing-chains-and-markers.md)). Step 2D matches a scene-fix return to a whole-package re-panel. Step 2E matches each open `UNPROMOTED_CERTIFIED` marker to a promotion record from the coordinator filing the reconciliation. A miss at max-age is dispatched through that consumer's coordinator and reported with its age.

Provenance for the closure-window bullet, the time box bullet, and the standing-marker bullet above: ruling date 2026-12-09; decider the founder; source the founder rulings of that date on closure discipline, the 13:55 CT time box, and standing marker steps. Last verified: not yet independently verified (entry recorded 2026-12-09; the builder does not certify this entry). The 13:50 CT closure-window bullet stays visible. The time box bullet governs where the two disagree.

## Escalation exits

- Blocker unchanged across three hourly cycles with no workaround attempt: exits as a direct order through the owning coordinator, per the teeth rule — not as a question.
- Idle capacity advancing down the idle-capacity ladder: handled per the ladder in the unblocking and escalation manual; the third cycle dispatches under standing approvals and this loop reports it as done.
- Marker unconsumed for more than one cycle: this loop is the guarantor — it dispatches consumption itself through the owning coordinator and reports the marker's age until consumed.
- Founder-domain findings only (ruling change, money, publication, ratification, conflicting rulings): exit as one decision with evidence. All other findings are corrected in line or stay in the census with their age.

## Records it writes

- The hourly factory status report: utilisation by box with its classification, factory output for the cycle, segmentation belt status, blockers with ages and attempts, markers with ages, chain defects found, and escalations raised or re-raised with ages.
- The census record and blocker census, updated each cycle.
- The Floor 1 metrics ledger entry, daily, with its computation sources named.
