# Floor 2 — Real-to-Sim: Key Metrics

Metrics of record for the real-to-sim floor. Each metric states how it is
computed and from what source. Targets appear only where ruled.

This file is the canonical home of the Floor 2 efficiency definition
(rule `DEFINITIONS-LIVE-IN-SOPS`: definitions live in the playbook's
procedures). The counting ledger is `PACKS_LEDGER.md` at
`~/workspace/research_notes/floor2-sustainability-20261209/PACKS_LEDGER.md`.
The earlier definition file in that folder,
`FLOOR2_EFFICIENCY_DEFINITION.md`, is a dated snapshot, not the
definition's home; where it still states a packs-based efficiency
formula, the episode-level formula in this file governs. (Canonical
home aligned in the panel reconciliation, 2026-12-09.)

## Dated correction — 2026-12-09 13:37 CT

Governing source: founder correction, 2026-12-09 13:37 CT. Decider: the
founder. "Record-only" names a simulation-corpus segment population. It
does not name a Floor 1 episode class. Every certified Floor 1 episode
owes the full pack obligation below. This note does not change
evaluation scoring of record-only segments under rule `SCORED-CLASSES`.

## Dated correction — 2026-12-09 13:50 CT

Governing source: founder correction, 2026-12-09 13:50 CT. Decider: the
founder. This note supersedes any packs-based Floor 2 efficiency
formula, including one still present in the definition file named
above. That file is flagged for the same correction. The packs figure
defined under "Coverage companion" is a labelled companion. It is never
the efficiency headline. Last verified: not yet independently verified
(entry recorded 2026-12-09; the builder does not certify this entry).

## Dated ruling — 2026-12-09 13:55 CT — time box

Governing source: founder ruling, 2026-12-09 13:55 CT. Decider: the
founder. Every Data Floor episode input is time-boxed from the moment
Floor 2 starts processing it. It must close PASS within 24 hours of
processing start, or it closes FAIL. The clock, the reason class, the
ledger fields, admission control, and the lines this ruling supersedes
in the 13:50 CT closure record are in "Closure discipline" below.
Last verified: not yet independently verified (entry recorded
2026-12-09; the builder does not certify this entry).

## Headline metric — episode-level efficiency

- **What it counts:** Floor 2 efficiency for a selected period.
- **Formula:** PASS ÷ (PASS + FAIL), at the episode level. Same logic
  as Floor 1: a rate over decided episodes, not over packs.
- **PASS:** the episode ended with all 20 certified segmented sim
  solution packs. That is 10 twin packs and 10 spec-scene packs,
  all 20 in the episode's single assigned bucket, training or eval
  (`rules/TRAIN-EVAL-SPLIT.md`; founder ruling, 2026-12-09
  18:00 CT). The base twin is slot 1 of its 10.
  Each certified episode carries at least 2 camera views.
- **FAIL:** processing completed and the episode did not end with
  the full 20. The closure records one reason class: quality
  rejection, infeasible to standard, or process failure. The
  13:50 CT list in this bullet stays. (The phrases "standard
  protocol" and "full retry protocol" that earlier versions of
  this bullet used are struck — they are defined nowhere in the
  record; founder ruling, 2026-12-09 20:19 CT. The procedure is
  the one stated in the closure discipline below: closure record,
  case-by-case review, at most one linked re-entry.) Dated ruling 2026-12-09 13:55 CT adds the reason class
  "time-box expiry" when the deadline passes without a PASS, unless
  the episode already closed FAIL under one of those three classes.
  That ruling is under "Closure discipline" below.
- **Who enters the formula:** episodes whose disposition date falls in
  the period. An episode enters only after Floor 2 has fully processed
  it and closed it with PASS or FAIL. Under the time box ruling, the
  closure timestamp is that disposition time.
- **Who stays out:** episodes queued, in production, or awaiting
  panels. They are on neither side of the ratio. An undecided episode
  is not a failure. Dated ruling 2026-12-09 13:55 CT: the clock does
  not pause for panel waits. When the deadline passes without a PASS,
  the episode closes FAIL and leaves this exclusion. When PASS + FAIL
  = 0 for the period, the efficiency is undefined and is reported as
  "—" (founder ruling, 2026-12-09 13:50 CT), with the reason stated:
  "no closures dated in the period". Do not fill the gap
  with zero or with the coverage figure.
- **What a counted pack is:** a pack counts toward the 20 only when it
  has both a certified end-to-end solution and a certified segmented
  solution. Segments are individually verified, and the whole plan is
  verified, by an independent expert panel.
- **Counting source:** the totals block of the packs ledger
  `~/workspace/research_notes/floor2-sustainability-20261209/PACKS_LEDGER.md`.
  That ledger is the only counting source for this figure. The status
  page reads the totals block. It does not recompute the ratio from
  anywhere else.
- **Period:** closures dated in the selected period (disposition date
  inside the period). Decided episodes only. Point-in-time queue
  counts are companions, not inputs to this ratio.
- **Owner:** the Floor 2 lane coordinator maintains the totals block
  (maintenance step below).
- **Last verified:** not yet independently verified (entry recorded
  2026-12-09; the builder does not certify this entry).
- **Provenance:** ruling date 2026-12-09 13:50 CT; decider the
  founder; source the founder correction of that time.

## Display rule — Floor 2 page tile

Owner: the Floor 2 lane coordinator, by keeping the totals block
current. The page reads that block.

For the selected period, the tile shows:

1. **Headline:** episode-level efficiency, PASS ÷ (PASS + FAIL), for
   closures dated in the period. Show the ratio and the PASS count and
   the FAIL count beside it.
2. **Coverage companion:** packs ÷ (20 × certified episodes), with the
   visible label "share of total obligation fulfilled". Coverage is
   cumulative over certified episodes. It is not a second efficiency
   and it is not restricted to the period's closures.
3. **Packs in production:** point-in-time count from the totals block
   at page read.
4. **Episodes in production / queued:** point-in-time count from the
   totals block at page read. These episodes are outside the headline
   ratio.
5. **Packs completed in the period:** packs whose certification date
   falls in the selected period.
6. **New packs owed in the period:** 20 × the number of episodes whose
   Floor 1 certification date falls in the period.

The page headline is this efficiency ratio. Belt disposition counts
and pack totals are not the headline. The phrase "segments reaching a
verdict" is not a page stat.

Provenance: ruling date 2026-12-09 13:50 CT; decider the founder;
source the founder correction of that time. Last verified: not yet
independently verified (entry recorded 2026-12-09; the builder does
not certify this entry).

## Coverage companion

- **Denominator (founder ruling, 2026-12-09 19:54 CT):** every
  episode that comes onto this floor after Floor 1 certification
  owes its 20 packs — train, dev, and test episodes alike; no
  bucket is excluded from owing. A package passes only at the full
  20 packs as designed, and fails if it cannot reach the full 20.
- **Formula:** packs ÷ (20 × certified episodes).
- **Label:** "share of total obligation fulfilled". Required on every
  display of the figure, including the page tile.
- **Counting source:** the packs-ledger totals block named above.
  A pack enters the numerator only when it has both certifications
  named in the headline metric.
- **Period:** cumulative over certified episodes. The period-scoped
  pack counts are the separate companions "packs completed in the
  period" and "new packs owed in the period".
- **Provenance:** ruling date 2026-12-09 13:50 CT; decider the
  founder; source the founder correction of that time. Denominator
  ruled 2026-12-09 19:54 CT (card 11). Last verified:
  not yet independently verified (entry recorded 2026-12-09; the
  builder does not certify this entry).

## Packs ledger — counting source of record

The packs ledger
`~/workspace/research_notes/floor2-sustainability-20261209/PACKS_LEDGER.md`
is the only counting source for the efficiency figure. The status page
reads its totals block.

Owner: the Floor 2 lane coordinator.

Maintenance step, run at every pack certification, in this order:

1. Update the pack's row before the certification is filed as final:
   outcome, slot, and the episode's bucket assignment (one
   assignment per episode; every pack row carries it), batch id, the pack's
   evidence-class stamp (`RIG-REPRODUCIBLE` or `SIM-ONLY`, rule
   `EVIDENCE-CLASSES` — the stamp travels into every ledger that cites
   the item), and the provenance fields required by
   `rules/BATCH-GROUPING.md`.
2. In the same edit, update the totals block: PASS count, FAIL count,
   coverage counts, packs in production, episodes in production,
   episodes queued, packs completed in the open reporting periods, and
   new packs owed.
3. Re-count the ledger rows and compare them to the totals block.
4. Hand the totals block to the status page only when the re-count
   matches. A mismatch is a defect. The page keeps the last matching
   block until the coordinator corrects it.

Check: after each certification, the totals block equals a fresh count
of the rows, and the certification record names the ledger revision it
updated.

Provenance: ruling date 2026-12-09; decider the founder; source the
founder ruling of that date naming this ledger as the counting source.
Last verified: not yet independently verified (entry recorded
2026-12-09; the builder does not certify this entry).

## Closure discipline

### Record of the 2026-12-09 13:50 CT correction

An episode that has entered processing closes inside the processing
window recorded for its batch in the packs ledger. The ledger carries
the episode's entered-processing date and its disposition date.

Owner: the Floor 2 lane coordinator closes the episode. Routine
quality control flags a miss.

1. Close with PASS when the episode ended with all 20 certified packs
   defined in the headline metric.
2. Otherwise, when processing has completed, close with FAIL and
   record one reason class: quality rejection, infeasible to
   standard, or process failure.
3. Do not leave the episode in "in production" past the window in
   order to protect the efficiency rate. A late closure is still a
   closure. The missed window is a defect whether the disposition is
   PASS or FAIL.
4. Queued episodes, episodes still inside their window, and episodes
   awaiting panels are not closures. They stay out of the efficiency
   figure.
5. On each routine quality-control run, flag every episode whose
   entered-processing date is set, whose disposition date is empty,
   and whose batch processing window has elapsed. File the flag as a
   defect in that run's report.

Check: every episode with an entered-processing date has either a
disposition date inside its window or an open defect on the current
quality-control report. The efficiency totals include only rows that
have a disposition date.

Provenance: ruling date 2026-12-09 13:50 CT; decider the founder;
source the founder correction of that time (closure discipline issued
with the efficiency correction). Counting source: the packs ledger.
Period: the batch processing window recorded on the episode's batch
row; the defect is raised on the first quality-control run after the
window elapses. Last verified: not yet independently verified (entry
recorded 2026-12-09; the builder does not certify this entry).

The time box ruling below supersedes, in this record: the batch
processing window, the ledger field pair (entered-processing date and
disposition date) as the complete field list, the step 3 sentences
"A late closure is still a closure" and "The missed window is a
defect whether the disposition is PASS or FAIL", and the batch
processing window named in step 5 and in the period line. Those lines
stay here as the record of the 13:50 CT correction. Step 1, step 2's
three reason classes, the ban on parking an episode to protect the
rate, and the exclusion of undecided episodes from the efficiency
figure stay operative, with the additions below.

### Time box — founder ruling, 2026-12-09 13:55 CT

Governing source: founder ruling, 2026-12-09 13:55 CT. Decider: the
founder. This ruling amends the closure discipline recorded above.
Where the two disagree, this ruling governs.

Every Data Floor episode input (a certified episode that enters
Floor 2) is time-boxed from the moment Floor 2 starts processing it.
It must close PASS within 24 hours of processing start, or it closes
FAIL. Processing start is the first production action on the
episode — the first scene build or the first replay run (founder
ruling, 2026-12-09 20:36 CT). Time the episode spends waiting in
the queue is not inside the box; queue time is governed by the
admission rule (founder ruling, 2026-12-09 18:09 CT), not by the
time box.

- The clock is wall-clock. It does not pause for panel waits,
  capacity, batching, or repairs.
- A FAIL at the deadline carries reason class "time-box expiry",
  unless the episode already closed FAIL earlier under another
  recorded reason class (quality rejection, infeasible to standard,
  or process failure).
- A PASS counts only when the closure timestamp is at or before the
  deadline. The deadline is the processing-start timestamp plus 24
  hours. The procedure has no pause and no extend.
- The packs ledger records, for every episode, the processing-start
  timestamp — the moment of the first production action, written
  when that action happens — the deadline (processing start + 24
  hours), and the closure timestamp. At processing start the coordinator writes the
  processing-start timestamp and the deadline. At closure the
  coordinator writes the closure timestamp and the disposition,
  including the reason class when the disposition is FAIL.
- Admission control: the floor starts only as many episodes as it
  can finish inside the box. Unstarted inputs are backlog. They are
  counted in the coverage companion. They never enter the efficiency
  figure. The start limit derives from the floor's measured closing
  rate over the packs ledger's closure timestamps (founder ruling,
  2026-12-09 18:09 CT); until a rate exists, admission is one
  episode at a time per production line. The ledger's closure
  timestamps are the measurement source.
- Queued episodes, and episodes still inside an open box, including
  episodes awaiting panels before the deadline, are not closures.
  They stay out of the efficiency figure. At the deadline an episode
  that is not yet PASS closes FAIL, including one still awaiting
  panels.
- On each routine quality-control run, flag every episode whose
  processing-start timestamp is set, whose closure timestamp is
  empty, and whose deadline has passed. File the flag as a defect in
  that run's report. The flag means the close was not recorded. The
  coordinator still records the FAIL at the deadline.

Check: every episode with a processing-start timestamp has either a
closure timestamp at or before its deadline, or an open defect on the
current quality-control report for a missed close. The efficiency
totals include only rows that have a closure timestamp. A row closed
FAIL for time-box expiry is a FAIL in those totals.

Owner: the Floor 2 lane coordinator. Counting source: the packs ledger
`~/workspace/research_notes/floor2-sustainability-20261209/PACKS_LEDGER.md`.
Period: the 24 hours of wall-clock time beginning at the episode's
processing-start timestamp. The closure counts in the period that
contains the closure timestamp. Last verified: not yet independently
verified (entry recorded 2026-12-09; the builder does not certify this
entry).

### FAIL-closure record — founder ruling, 2026-12-09 20:02 CT

Governing source: founder ruling, 2026-12-09 20:02 CT. Decider: the
founder.

Every closure — PASS or FAIL — is recorded in this ledger, the same
ledger the PASS/FAIL counts are drawn from. There is no separate
fail file. A failed package's closure record breaks down per
component: every episode and every scene (pack) inside the failed
package is individually written down with its own outcome. Each
entry carries: the judges (named, with engines and verdicts), the
fail-reason class, the closure date, the dispute and adjudication
status, and links to the evidence, the decision traces, and the
logs — enough for a later auditor to trace the failure to its root
cause without re-running the work. Floor 1 episode FAILs carry the
same fields at episode level (Floor 1 `key-metrics.md`).

A FAIL is a closure with a review, not a silent discard: failed
packages are reviewed case by case, with an attempt to fix them
(founder ruling, 2026-12-09 19:54 CT).

### Re-entry after a FAIL — founder ruling, 2026-12-09 20:18 CT

Governing source: founder ruling, 2026-12-09 20:18 CT. Decider: the
founder.

A FAIL closure stands and counts in its period; it is never
rewritten. The case-by-case review of a failed package may grant
one re-entry: a fresh production run, linked in the ledger to the
original FAIL record, with its own full 24-hour time box — no
extension of the original box. A re-entry that reaches the full
20 packs closes PASS in its own period. A failed re-entry makes
the FAIL final; there are no further re-entries.

## 1. Charter output per certified original

- **What it counts:** for each certified original, the number of
  physical-twin scenes and the number of task-only, camera-blind spec
  scenes produced from it.
- **How it is computed:** counted from the scene library, per original,
  using the bidirectional lineage records (rule `BIDIRECTIONAL-LINEAGE`).
- **Source records:** the annotated scene library.
- **Target (founder ruling, 2026-12-07):** at least 10 physical-twin scenes
  and at least 10 task-only spec scenes per certified original, plus a
  variation ladder and enrichments. Any target beyond these counts: not
  yet ruled.
- **Dated note (founder correction, 2026-12-09 13:50 CT):** the
  obligation counted by the headline metric is those 20 slots, 10 twin
  and 10 spec, assigned wholly to the episode's one bucket before
  generation (`rules/TRAIN-EVAL-SPLIT.md`; founder ruling,
  2026-12-09 18:00 CT, superseding the 8+2 slot pattern ruled
  earlier that day). The base twin is slot 1 of its 10.
  Each certified episode carries at least 2 camera views. There is no
  record-only carve-out (dated correction 2026-12-09 13:37 CT above).
  Pack counts for the efficiency figure come from the packs ledger,
  not from a separate library tally. Anything beyond the 20 slots
  remains not yet ruled.
- **Period:** cumulative per certified original, re-counted at
  reporting time.

## 2. Fidelity per scene family

- **What it counts:** certifiable yield per scene family — how much of a
  family's produced material is certified, family by family.
- **How it is computed:** certified packages divided by packages presented
  for certification, counted separately for each family from the panel and
  certification records.
- **Source records:** panel verdicts and certification records, grouped by
  family.
- **Target:** not yet ruled. A family measured at zero certifiable yield
  triggers the zero-yield circuit breaker (rule `THREE-LAYER-INTAKE`); the
  ring and cable families are the standing examples of families that have
  sat at zero (expert panel, 2026-12-09).

## 3. Segmentation belt state

- **What it counts:** recorded sim material in three states — fed (entered
  the belt), dispositioned (segmented, packaged, and given a
  disposition), and undispositioned (fed but not yet dispositioned).
- **How it is computed:** counted from the belt's own state records at
  reporting time. Packaged-but-unpaneled clips are counted and listed
  separately as visible backlog.
- **Source records:** segmentation belt state records; the
  packaged-but-unpaneled backlog list.
- **Target:** not yet ruled.

## 4. Lineage completeness

- **What it counts:** derived scenes whose lineage is complete in both
  directions — the scene names its certified source, and the source lists
  the scene — and packages whose solver-model provenance is recorded.
- **How it is computed:** counted from the library's lineage records.
  Missing solver provenance is counted as a marked gap, never as complete.
- **Source records:** the annotated scene library's lineage and provenance
  records.
- **Target:** not yet ruled.

## Reporting rules

- Counts from the library are re-counted from the records at reporting
  time, never copied from a previous report.
- Episode counts and segment counts are always separate lines, on this
  floor as on every floor.
- A metric the records cannot support is reported as unmeasured, with the
  reason — never estimated.
- **Period semantics for metrics 1–4.** Metrics 1, 2, and 4 are
  cumulative at reporting time. Metric 3 (segmentation belt state) is
  a point-in-time census at reporting time. The headline efficiency
  metric is the only one of these figures that uses closures dated in
  a selected period. Provenance for this bullet: ruling date
  2026-12-09 (period semantics required by the definitions rule);
  decider the founder; last verified not yet independently verified
  (entry recorded 2026-12-09; the builder does not certify this entry).
- Metrics 1–4 name their source records in the bullets above. A single
  filename for the scene library, the panel records, and the belt
  state records was not part of the 2026-12-09 rulings: those counting
  sources are flagged not yet ruled, per rule
  `DEFINITIONS-LIVE-IN-SOPS` (panel reconciliation, 2026-12-09). The
  packs ledger is the named counting file for the efficiency figure
  only.
