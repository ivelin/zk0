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
6. **Segmentation belt and prompt curation.** Recorded sim material is
   segmented into panel-ready packages. The belt's state is counted as
   fed versus dispositioned versus undispositioned, and
   packaged-but-unpaneled clips are visible backlog, not invisible
   inventory. Every curated segment prompt must satisfy the
   self-containment and human-executability standard
   ([SELF-CONTAINED-SEGMENT-PROMPTS.md](../floor-4-evaluation/rules/SELF-CONTAINED-SEGMENT-PROMPTS.md))
   — identifying every referent visually, stating the end state and
   contact allowance, matching the certified dialect, and failing loudly
   rather than substituting placeholder labels (see the Garbage Register
   curation anti-example in that rule).
7. **Enrichments.** Per-episode appearance fits (for example Gaussian
   splats) run as standing idle-fill work on spare capacity. Enrichment
   assets are never training data directly.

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
- It does not emit simplified, placeholder-defaulted, or
  non-self-contained segment prompts. Any curation step that cannot
  identify a referent visually from prompt plus camera views alone fails
  loudly instead of silently degrading output
  ([SELF-CONTAINED-SEGMENT-PROMPTS.md](../floor-4-evaluation/rules/SELF-CONTAINED-SEGMENT-PROMPTS.md)).
