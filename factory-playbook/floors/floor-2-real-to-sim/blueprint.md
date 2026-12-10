# Floor 2 — Real-to-Sim: Blueprint

## Charter

Floor 2 turns certified real-world episodes into simulation material:

- physical-twin scenes (twins of the real setup),
- task-only spec scenes (the task specified without copying the original's
  appearance),
- a variation ladder and enrichments for each original,
- simulation solutions, found by solvers and judged by panels,
- certified training packages, segmented from recorded sim material,
- matched eval scenes for the evaluation floor.

It maintains the annotated scene library with bidirectional lineage: every
derived scene names its certified source, and every source lists its
derived scenes (rule `BIDIRECTIONAL-LINEAGE`).

## Charter output per certified original

For each certified original (founder ruling, 2026-12-07):

- at least 10 physical-twin scenes, and
- at least 10 task-only, camera-blind spec scenes,

plus a variation ladder and enrichments.

Target beyond the counts above: not yet ruled.

**Dated note (founder correction, 2026-12-09 13:37 CT and 13:50 CT).**
The obligation the efficiency figure uses is these 20 slots per
certified episode: 10 twins and 10 spec scenes, all 20 assigned to
the episode's single bucket — training or eval — before generation
(rule `TRAIN-EVAL-SPLIT`). The base
twin is slot 1 of its 10. Each certified episode carries at least 2
camera views. "Record-only" names a simulation-corpus segment
population, not a Floor 1 episode class, so no certified episode owes
fewer than 20 packs on that name. The formula, the period, and the
counting source are in `key-metrics.md`. Decider: the founder. Last
verified: not yet independently verified (entry recorded 2026-12-09;
the builder does not certify this entry).

**Dated note (founder ruling, 2026-12-09 18:00 CT).** The
per-episode 8+2 slot pattern recorded earlier the same day
(13:44 CT — 8 training + 2 eval on each ten) is superseded by this
ruling: lineage wins outright, there is no within-episode split,
and eval packs come only from whole episodes held out entirely.
The 8+2 pattern survives only as a historical reference. Decider:
the founder. Last verified: not yet independently verified (entry
recorded 2026-12-09; the builder does not certify this entry).

## Inputs

- Certified episodes from Floor 1's clean certified dataset. Only
  individually certified episodes are originals; nothing else enters this
  floor as a source.
- Externally produced or generated scenes, which enter only through the
  three-layer intake battery (rule `THREE-LAYER-INTAKE`).

## Outputs

- Twin scenes and spec scenes, each carrying a record-derived scene
  contract (rule `SCENE-CONTRACT`).
- Panel-judged sim solutions for those scenes.
- Certified segments and corpus entries, produced by the segmentation
  belt. Floor 3 owns the corpus snapshots as it consumes them; this floor
  produces the entries.
- Matched eval scenes, delivered to Floor 4 for scoring.
- Enrichment assets (for example per-episode appearance fits), produced as
  standing idle-fill work.

## Workstreams / lanes

1. **Twin building.** Each twin is built from its certified original, and
   its physics is fitted to that source (system identification). MuJoCo is
   the physics engine and the certification of record. The 3D authoring
   and rendering tool is an authoring station, never physics: a scene that
   merely renders correctly has not thereby passed any physics check.
2. **Spec scene building.** Task-only, camera-blind scenes: the task is
   specified from the certified record without copying the original's
   appearance.
3. **Scene contracts and structure guard.** Every scene carries a
   record-derived contract with immutable success predicates, and a
   structure guard diffs the generated scene against the certified
   original, including aperture invariants — openings the arm must pass
   through keep their measured dimensions (rule `SCENE-CONTRACT`).
4. **Intake battery.** Externally produced or generated scenes pass three
   layers, in order: manifest/rig lint, physics check, operability probe
   (rule `THREE-LAYER-INTAKE`).
5. **Solving and panels.** Work on a scene proceeds in this order: physics,
   then solver, then segmentation, then panels last. Panels judge finished
   packages; they are not a debugging tool for scenes that have not passed
   the earlier stages.
6. **Segmentation belt.** Recorded sim material is segmented into
   panel-ready packages. The belt's state is counted as fed versus
   dispositioned versus undispositioned, and packaged-but-unpaneled clips
   are visible backlog, not invisible inventory.
7. **Enrichments.** Per-episode appearance fits (for example Gaussian
   splats) run as standing idle-fill work on spare capacity. Enrichment
   assets are never training data directly.

## Evidence and inputs — founder ruling, 2026-12-09

**Dated note (founder ruling, 2026-12-09).** On this floor, scene,
solution, and pack production applies the evidence and inputs
doctrine. Decider: the founder. Last verified: not yet independently
verified — the builder does not certify this entry.

- Rule `EVIDENCE-AND-INPUTS-SEPARATION`: this floor records full
  evidence for the verdict and ships training records in LeRobot
  dataset format.
- Rule `INPUT-DISTINGUISHABILITY`: this floor applies that rule when
  it designs solution trajectories and scenes and when it ships
  training-bound labels.
- Rule `OBSERVATION-CONTRACT`: this floor admits a simulated state
  dimension into a training record only as that contract allows.
- Rule `DATA-BUCKET-SEALING`: this floor keeps every pack in its
  episode's bucket, assigned before generation.
- Rule `ACTION-AND-TIMESTAMP`: this floor ships training records whose
  action is the commanded actuator target, with timestamps logged.
- Rule `SERVO-REGISTER-PROBE`: this floor's system-identification
  record consumes that probe's measured inter-arm variation.
- Rule `EVIDENCE-CLASSES`: this floor stamps each certified item with
  its evidence class.
- Rule `REPLAY-BUNDLE`: this floor certifies a full-task solution only
  as that bundle.

## Pack-stage postconditions

**Dated note (consolidation-pass design record, 2026-12-09).** Every
pack stage's postcondition check must be runtime-observable — checked
from what the running system can observe at that stage, not from
physics-engine ground truth alone. Origin: the consolidation-pass
design record, 2026-12-09 (the long certified chains live in
record-only segments whose stages no camera checks). The note cites
rules `INPUT-DISTINGUISHABILITY`, `OBSERVATION-CONTRACT`,
`EVIDENCE-AND-INPUTS-SEPARATION`, and `EVIDENCE-CLASSES`. Last
verified: not yet independently verified — the builder does not
certify this entry.

**Dated note (founder ruling, 2026-12-09 20:34 CT).** The base twin
of every episode passes an action-replay postcondition before
variation sampling and before solving: the certified episode's
recorded action sequence is replayed on the base twin, and the
divergence from the recorded joint states, end state, and views is
measured and logged with the physics-engine and harness version
(rule `TWIN-STANDARD`). Variations are not replayed. Last
verified: not yet independently verified — the builder does not
certify this entry.

## Batch grouping

Episodes that share a real workbench share that workbench's
reconstruction. The binding steps are rule `BATCH-GROUPING`
(`rules/BATCH-GROUPING.md`). Owner: the Floor 2 lane coordinator.
Named file: the packs ledger
`~/workspace/research_notes/floor2-sustainability-20261209/PACKS_LEDGER.md`.

1. Group by contributor, task, and workbench fingerprint verified from
   the data (camera geometry, background, table geometry). Record the
   verification evidence on the batch. Contributor metadata alone does
   not make a batch.
2. Build shared artifacts once per batch: workbench and background
   reconstruction, camera geometry, lighting model, object asset
   library (dimensions, materials, physics parameters), and the
   canonical scene graph. Per-episode work is deltas only (object
   poses, arm start state, clutter, small background changes).
3. Sample twin variations from observed deltas across sibling episodes
   of the batch. Do not invent placements the siblings did not show.
   Sampling is fenced by bucket (founder ruling, 2026-12-09
   20:04 CT): variations and plan seeds draw only from siblings in
   the pack's own bucket — train from train, dev from dev, test
   from test.
4. Run blind indistinguishability tests leave-one-out. Exclude the
   target episode's held-out specifics from the variation distribution
   used for its test.
5. Use sibling trajectories as plan seeds only. Solve and verify every
   pack inside sim physics. A copied sibling motion earns nothing.
6. Reuse earns no pack credit. A pack counts only on its own
   episode-specific certification.
7. Record on each pack row: batch id, shared artifacts reused, the
   exact sibling episodes sampled from (each with its bucket), and
   held-out siblings.

Check: a counted pack has those four fields filled, and its batch
record contains the fingerprint verification. Provenance: ruling date
2026-12-09; decider the founder; source the founder ruling of that
date. Last verified: not yet independently verified (entry recorded
2026-12-09; the builder does not certify this entry).

## Packs ledger

The packs ledger
`~/workspace/research_notes/floor2-sustainability-20261209/PACKS_LEDGER.md`
is the only counting source for the Floor 2 efficiency figure. The
status page reads the ledger's totals block. The Floor 2 lane
coordinator updates the pack row and the totals block at every pack
certification, then re-counts the rows against the block before the
page uses it. The maintenance order and the fields are in
`key-metrics.md`.

Provenance: ruling date 2026-12-09; decider the founder; source the
founder ruling of that date. Last verified: not yet independently
verified (entry recorded 2026-12-09; the builder does not certify this
entry).

## Closure discipline

### Record of the 2026-12-09 13:50 CT correction

An episode that has entered processing closes inside the processing
window recorded for its batch in the packs ledger. The ledger stores
the entered-processing date and the disposition date. Owner: the
Floor 2 lane coordinator. Routine quality control flags a miss.

1. PASS means the episode ended with all 20 certified segmented sim
   solution packs (10 twins and 10 spec scenes, all in the
   episode's single assigned bucket). A pack counts only with both a certified end-to-end
   solution and a certified segmented solution (segments individually
   verified and the whole plan verified, independent expert panel).
2. FAIL means processing completed and the episode did not end with
   the full 20. Record one reason class: quality rejection,
   infeasible to standard, or process failure. (The phrases
   "standard protocol" and "full retry protocol" are struck —
   defined nowhere in the record; founder ruling, 2026-12-09
   20:19 CT.) A FAIL stands and counts in its period; the
   case-by-case review may grant one linked re-entry with its own
   full 24-hour time box (founder ruling, 2026-12-09 20:18 CT;
   full text in `key-metrics.md`).
3. Do not leave an episode in "in production" past its window to
   protect the rate. Queued episodes, episodes still inside the
   window, and episodes awaiting panels are not closures and do not
   enter the efficiency figure.
4. The efficiency figure for a period is PASS ÷ (PASS + FAIL) over
   episodes whose disposition date falls in the period. Full counting
   rules are in `key-metrics.md`.
5. Each routine quality-control run flags any episode past its window
   with no disposition date, and files that flag as a defect.
6. Every closure is recorded per the FAIL-closure record (founder
   ruling, 2026-12-09 20:02 CT; fields in `key-metrics.md`): a
   failed package's record breaks down per component — every
   episode and every scene inside it, each with its own outcome,
   judges, reason class, and links to the evidence, the decision
   traces, and the logs, auditable to the root cause. Failed
   packages are reviewed case by case, with an attempt to fix them
   (founder ruling, 2026-12-09 19:54 CT).

Check: every episode with an entered-processing date has a disposition
date inside its window or an open defect on the current
quality-control report.

Provenance: ruling date 2026-12-09 13:50 CT; decider the founder;
source the founder correction of that time. Last verified: not yet
independently verified (entry recorded 2026-12-09; the builder does
not certify this entry).

The time box ruling below supersedes, in this record: the batch
processing window, the ledger field pair (entered-processing date and
disposition date) as the complete field list, and a miss of the
window left only as a defect with no FAIL at the deadline. Those
lines stay here as the record of the 13:50 CT correction. The PASS
definition, the three reason classes in step 2, the ban on parking
an episode to protect the rate, and the exclusion of undecided
episodes from the efficiency figure stay operative, with the
additions below.

### Time box — founder ruling, 2026-12-09 13:55 CT

Governing source: founder ruling, 2026-12-09 13:55 CT. Decider: the
founder. This ruling amends the closure discipline recorded above.
Where the two disagree, this ruling governs. Full counting rules are
in `key-metrics.md`.

Every Data Floor episode input (a certified episode that enters this
floor) is time-boxed from the moment Floor 2 starts processing it.
It must close PASS within 24 hours of processing start, or it closes
FAIL. Processing start is the first production action on the
episode — the first scene build or the first replay run (founder
ruling, 2026-12-09 20:36 CT); queue time before that action is
governed by the admission rule, not by the time box.

- The clock is wall-clock. It does not pause for panel waits,
  capacity, batching, or repairs.
- A FAIL at the deadline carries reason class "time-box expiry",
  unless the episode already closed FAIL earlier under another
  recorded reason class.
- A PASS counts only when the closure timestamp is at or before the
  deadline. The deadline is the processing-start timestamp plus 24
  hours. The procedure has no pause and no extend.
- The packs ledger records, for every episode, the processing-start
  timestamp, the deadline (processing start + 24 hours), and the
  closure timestamp. At processing start the coordinator writes the
  processing-start timestamp and the deadline. At closure the
  coordinator writes the closure timestamp and the disposition,
  including the reason class when the disposition is FAIL.
- Admission control: the floor starts only as many episodes as it
  can finish inside the box. Unstarted inputs are backlog. They are
  counted in the coverage companion. They never enter the efficiency
  figure. The start limit is measured, not set (founder ruling,
  2026-12-09 18:09 CT): it derives from the floor's real closing
  rate — closures per period counted from the packs ledger's
  closure timestamps. Until the first closures produce a rate, the
  floor admits one episode at a time per production line; those
  first closures are the measurement. No capacity number is
  written anywhere before the measurement exists.
- At the deadline an episode that is not yet PASS closes FAIL,
  including one still awaiting panels. Before the deadline, queued
  episodes and episodes awaiting panels are not closures and stay
  out of the efficiency figure.

Check: every episode with a processing-start timestamp has a closure
timestamp at or before its deadline, or an open defect on the current
quality-control report for a missed close.

Owner: the Floor 2 lane coordinator. Counting source: the packs ledger
`~/workspace/research_notes/floor2-sustainability-20261209/PACKS_LEDGER.md`.
Period: the 24 hours of wall-clock time beginning at the
processing-start timestamp. Last verified: not yet independently
verified (entry recorded 2026-12-09; the builder does not certify this
entry).

## Assets maintained

- The annotated scene library, with bidirectional lineage between each
  certified source and its derived scenes.
- Scene contracts and structure-guard results, per scene.
- Solver-model provenance, recorded per package. Where a package's solver
  provenance is missing, it is marked as a gap — never reconstructed after
  the fact.
- Segmentation belt state counts (fed, dispositioned, undispositioned) and
  the packaged-but-unpaneled backlog list.

## Boundaries — what this floor does NOT do

- It does not score eval scenes. It produces matched eval scenes; Floor 4
  scores them.
- It does not own corpus snapshots. It produces certified training packages
  and corpus entries; Floor 3 owns the snapshots as it consumes them.
- It does not certify real-world episodes. Originals arrive already
  certified by Floor 1; this floor certifies sim material only.
- It does not treat the authoring/rendering tool as physics. Physics
  fitting, settling, and certification happen in the physics engine of
  record.
- It does not pour solver or panel work into a scene family that is
  producing nothing certifiable. The zero-yield circuit breaker (rule
  `THREE-LAYER-INTAKE`) stops that work until the cause is fixed at the
  scene or solver level.
