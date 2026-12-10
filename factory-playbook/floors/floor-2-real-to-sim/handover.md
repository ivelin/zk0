# Floor 2 — Real-to-Sim: Handover

## What this floor receives

| What | From whom | Under which gate |
|---|---|---|
| Certified originals (real-world episodes) | Floor 1 (data sourcing), from its clean certified dataset | Factory certified-data gate (founder ruling, 2026-11-23): only individually certified episodes are accepted as originals. An uncertified episode is not an original and is returned, not worked on. |
| Externally produced or generated scenes | External producers and scene generators | Three-layer intake battery, in order (rule `THREE-LAYER-INTAKE`): (1) manifest/rig lint, (2) physics check in the physics engine of record, (3) operability probe. A scene that fails a layer does not proceed to the next. |

## What this floor delivers

| What | To whom | Under which gate |
|---|---|---|
| Matched eval scenes | Floor 4 (evaluation) | Scene contract in place (rule `SCENE-CONTRACT`): each scene carries its record-derived contract with immutable success predicates. This floor produces the scenes; Floor 4 scores them. Producing a scene is not a score. |
| Certified segments and corpus entries from training episodes | Floor 3 (training) | Segmentation belt disposition plus panel certification of the package. Only packs from train-assigned episodes cross. Packs from dev- or test-assigned episodes do not cross as training data. Floor 3 owns the corpus snapshots as it consumes these entries; this floor's delivery is the entries themselves, with solver-model provenance recorded per package (or the gap marked). |
| Dev- and test-episode packs | Validator custody, then Floor 4 when a matched eval scene is scored | Rule `TRAIN-EVAL-SPLIT`: the packs are generated directly into validator custody, the hash is recorded at generation, and the solutions are withheld from birth. A contributor does not receive their own dev or test packs as training material. This floor still does not score them. |
| Twin and spec scenes, with lineage | The annotated scene library (maintained by this floor) | Bidirectional lineage complete at entry (rule `BIDIRECTIONAL-LINEAGE`): the scene names its certified source, and the source's record lists the scene. |
| Enrichment assets | The annotated scene library | Enrichments are delivered as appearance assets only. They are never delivered as, or substituted for, training data. |

## Handover notes

- Every delivery carries its lineage and provenance records with it. A
  scene or package whose source cannot be named from its own record is not
  ready to hand over.
- A delivery to Floor 4 is an asset delivery, not a result. No score,
  pass, or fail is stated or implied by this floor for anything it hands
  to Floor 4. The PASS and FAIL dispositions in this floor's efficiency
  metric (`key-metrics.md`) are episode-closure dispositions for the
  20-pack obligation. They are not evaluation scores.
- Provenance for the train-episode and dev/test-episode rows: ruling
  date 2026-12-09; decider the founder; source the train/eval split
  ruling of that date, as superseded the same day (18:00 CT:
  whole-episode assignment, lineage outright; 18:12 CT: custody
  from birth). Last verified: not yet independently verified (entry
  recorded 2026-12-09; the builder does not certify this entry).
