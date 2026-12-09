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
certified episode: 10 twins and 10 spec scenes, preassigned 8
training + 2 eval on each ten (rule `TRAIN-EVAL-SPLIT`). The base
twin is slot 1 of its 10. Each certified episode carries at least 2
camera views. "Record-only" names a simulation-corpus segment
population, not a Floor 1 episode class, so no certified episode owes
fewer than 20 packs on that name. The formula, the period, and the
counting source are in `key-metrics.md`. Decider: the founder. Last
verified: not yet independently verified (entry recorded 2026-12-09;
the builder does not certify this entry).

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
4. Run blind indistinguishability tests leave-one-out. Exclude the
   target episode's held-out specifics from the variation distribution
   used for its test.
5. Use sibling trajectories as plan seeds only. Solve and verify every
   pack inside sim physics. A copied sibling motion earns nothing.
6. Reuse earns no pack credit. A pack counts only on its own
   episode-specific certification.
7. Record on each pack row: batch id, shared artifacts reused, sibling
   episodes that informed the variation distribution, and held-out
   siblings.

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

An episode that has entered processing closes inside the processing
window recorded for its batch in the packs ledger. The ledger stores
the entered-processing date and the disposition date. Owner: the
Floor 2 lane coordinator. Routine quality control flags a miss.

1. PASS means the episode ended with all 20 certified segmented sim
   solution packs (10 twins and 10 spec scenes, including the 8+2
   slots). A pack counts only with both a certified end-to-end
   solution and a certified segmented solution (segments individually
   verified and the whole plan verified, independent expert panel).
2. FAIL means processing completed under the standard protocol and the
   episode did not end with the full 20. Record one reason class:
   quality rejection, infeasible to standard, or process failure after
   the full retry protocol.
3. Do not leave an episode in "in production" past its window to
   protect the rate. Queued episodes, episodes still inside the
   window, and episodes awaiting panels are not closures and do not
   enter the efficiency figure.
4. The efficiency figure for a period is PASS ÷ (PASS + FAIL) over
   episodes whose disposition date falls in the period. Full counting
   rules are in `key-metrics.md`.
5. Each routine quality-control run flags any episode past its window
   with no disposition date, and files that flag as a defect.

Check: every episode with an entered-processing date has a disposition
date inside its window or an open defect on the current
quality-control report.

Provenance: ruling date 2026-12-09 13:50 CT; decider the founder;
source the founder correction of that time. Last verified: not yet
independently verified (entry recorded 2026-12-09; the builder does
not certify this entry).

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
