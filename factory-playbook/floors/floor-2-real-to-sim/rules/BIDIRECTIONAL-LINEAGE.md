---
id: BIDIRECTIONAL-LINEAGE
kind: contract
state: ruled
source: founder-ruling
source_ref: "Floor charter, founder ruling, 2026-12-07"
scope: [floor-2-real-to-sim]
owner: Floor 2 lead
implementation: none
operative: "Every derived scene names its certified source and every source lists its derived scenes; provenance gaps are marked as gaps, never backfilled from memory."
---

# Bidirectional lineage

The scene library keeps lineage in both directions (floor charter,
2026-12-07):

- Every twin scene, spec scene, variation, and enrichment names the
  certified source it was derived from.
- Every certified source lists the scenes derived from it.

Both directions are written when the derived scene enters the library.
A scene whose source cannot be named from its own record is not ready to
enter the library, and a source record that omits a derivative is
corrected from the derivative's record — the two directions check each
other.

Solver-model provenance is recorded per package at production time.
Where a package's solver provenance is missing, it is marked as a gap.
A gap is never reconstructed after the fact and never backfilled from
memory: a marked gap is an honest record, and a backfilled provenance is
a false one. Work that needs the missing provenance treats the package
as provenance-unknown, not as provenance-assumed.
