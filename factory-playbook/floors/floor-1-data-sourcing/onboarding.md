# Floor 1 — Data Sourcing: Onboarding

A new worker's first shift on the data sourcing floor.

## Read order

1. This floor's `blueprint.md` — the charter, the lanes, and the boundaries.
2. Rule `rules/DATA-SOURCING-NEVER-STOPS.md` — the floor never stops, on
   either side.
3. `key-metrics.md` — how ingested and certified hours are actually counted.
   Read this before reporting any number.
4. Rule `rules/TRANCHE-BOUNDARY-PUBLISH-AND-CLEAR.md` — how local data is
   merged, published, verified, and cleared.
5. Factory rule `factory/rules/PUBLICATION-STANDARD.md` — every upload, including a tranche publication, updates the human-facing overviews at every level it touches, in the same pass.
6. `handover.md` — what this floor receives, what it delivers, and under
   which gates.

## First tasks

1. Read the scout's intake register and state, in your own words, what the
   register does and does not record. (It records discovery and vetting only.)
2. Pick one fetched episode and trace it end to end: fetch record, frame
   count in the source dataset's own records, certification verdict, corpus
   entry. If any link in that chain is missing, report the gap — do not fill
   it in from memory.
3. Recompute one recent day's ingested hours and certified hours from the
   primary records (fetch records and corpus entry log) and compare them
   with the reported figures. Report any difference; do not quietly adjust
   either figure.
4. Walk one tranche boundary: confirm the order was merge, publish, verify
   at the source, then clear local bulk — and that the registers, manifests,
   and verdict records stayed behind as the local index.

## The floor's known traps (from its postmortems)

- **The tranche-boundary routine that never ran as a routine**
  (postmortem of record, 2026-12-09). Local disks are cache, but the
  merge → publish → verify → clear routine had never run as a routine, so a
  laptop's fleet store refilled to 49 GB against its 50 GB cap and stalled
  the preparation chain with 10 episodes unseated. Lesson: the routine is
  part of the work, not cleanup to do later. Run it at every tranche
  boundary.
- **A marker with no consumer.** The preparation chain uses markers such as
  "bench empty / more work needed". A marker that nobody consumes is a
  defect, not a status. Every marker you write names its consumer; every
  marker you see unconsumed, you raise the same shift.
- **Discovered is not ingested.** The scout's register can list many hours
  of candidate data. None of those hours are ingested until episodes are
  actually fetched into custody, and none are certified until each episode
  passes certification. Reporting discovered hours as ingested hours
  overstates the floor's position and has been corrected on the record
  before (measurement correction, 2026-12-09).
- **Format-compatible is not embodiment-compatible.** A dataset can load
  perfectly and still be unusable because it was recorded on a different
  robot — a different joint count or action dimension. Check the schema
  against the target arm before any other vetting work (panel verdict,
  2026-12-09).
- **Episodes and segments are different counts.** Always report them as
  separate lines. Never add them, never substitute one for the other.
- **An unmeasurable day is UNMEASURED, not estimated.** If the records
  cannot support a day's figure, write UNMEASURED with the reason. Zero is
  a valid measured value; an estimate presented as a measurement is not.
