# Floor 2 — Real-to-Sim: Onboarding

A new worker's first shift on the real-to-sim floor.

## Read order

1. This floor's `blueprint.md` — the charter output per original, the
   lanes, and the boundaries.
2. Rule `rules/SCENE-CONTRACT.md` — every scene carries a record-derived
   contract, and the generator never authors its own success check.
3. Rule `rules/THREE-LAYER-INTAKE.md` — the intake battery, in order, and
   the zero-yield circuit breaker.
4. Rule `rules/BIDIRECTIONAL-LINEAGE.md` — every derived scene names its
   source; every source lists its derivatives; provenance gaps are marked,
   never backfilled.
5. Rule `rules/TWIN-STANDARD.md` — the 40 dB supporting signal is
   allowed only against held-out views, and certification needs physics
   validation plus a blind panel.
6. Rule `rules/TRAIN-EVAL-SPLIT.md` — the whole episode is assigned
   to training or to eval before generation, all 20 of its packs
   follow that assignment, and eval material sits in validator
   custody from generation, never in shared folders.
7. Rule `rules/BATCH-GROUPING.md` — batches come from a workbench
   fingerprint verified in the data, and reuse earns no pack credit.
8. `key-metrics.md` and `handover.md` — the efficiency headline is
   PASS ÷ (PASS + FAIL) at episode level; the packs figure is the
   coverage companion.

## First tasks

1. Pick one certified original and list its derived scenes from the
   library. Then pick one derived scene and name its source. If either
   direction of the lineage is missing, report the gap.
2. Read one scene's contract. State its success predicates in your own
   words and confirm they come from the certified record — not from the
   scene generator's own output.
3. Trace one package through the segmentation belt: fed, segmented,
   packaged, paneled or still in the packaged-but-unpaneled backlog. State
   which count it sits in, and why.
4. Check one package's solver-model provenance. If it is missing, confirm
   it is marked as a gap. Do not reconstruct it.

## The floor's known traps

- **The empty-backdrop camera.** A scene whose camera frames an empty
  backdrop will split any panel: judges cannot agree on a scene they
  cannot see the task in. The repair is fixed: repair the camera,
  re-render (a "camfix" version of the scene), and re-panel the whole
  package. Never judge around a known scene defect, and never panel only
  the repaired piece — the whole package is re-paneled.
- **A family at zero certifiable yield.** Fidelity is measured per scene
  family, and a family can sit at zero certifiable yield for a long time —
  the ring and cable families are the standing examples (expert panel,
  2026-12-09). That is a production problem to fix at the scene or solver
  level, not a judging problem. More panel rounds on an unchanged family
  produce more verdicts about the same defect, not progress. The zero-yield
  circuit breaker exists to stop exactly this.
- **Rendering is not physics.** The authoring tool can produce a scene
  that looks right and settles wrong, or does not settle at all. Physics
  claims come only from the physics engine of record.
- **The generator grading its own work.** A success check written by the
  scene generator will tend to pass the scenes that generator produces.
  Success predicates come from the certified record and are immutable once
  set (rule `SCENE-CONTRACT`).
- **Backfilled provenance.** A package whose solver provenance was not
  recorded at the time has a gap. Writing in a plausible solver later
  turns an honest gap into a false record. Mark the gap; leave it marked.
- **An episode parked in production.** An episode that has entered
  processing closes inside its batch window, as PASS or as FAIL with a
  recorded reason class (`key-metrics.md`, closure discipline). The
  batch window in this sentence is superseded by the time box ruling,
  2026-12-09 13:55 CT, in that section: the episode must close PASS
  within 24 hours of processing start, or it closes FAIL. The clock
  does not pause, and the procedure has no extend. Leaving it in
  production to protect the efficiency rate is a defect. Undecided
  episodes stay out of the efficiency figure. They are not a reason
  to delay the closure.
- **Enrichments are not training data.** An appearance fit can make a
  scene look like its original; it does not make the enrichment asset
  itself training material.
