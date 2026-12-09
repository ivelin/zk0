# Floor 2 — Real-to-Sim: Key Metrics

Metrics of record for the real-to-sim floor. Each metric states how it is
computed and from what source. Targets appear only where ruled.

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
