# Floor 1 — Data Sourcing: Handover

## What this floor receives

| What | From whom | Under which gate |
|---|---|---|
| Candidate community datasets (discovery and vetting records) | The floor's own scout, from its standing weekly sweep | Scout register entry only. A register entry is not an admission: the scout does not download episode data wholesale and admits nothing into a training pool. The register records the named-list check for each dataset: a dataset on the named list is permanently excluded from every training pool and may be used only for clearing and for labelled evaluation or screening use (founder ruling, 2026-12-09). |
| Fetched episodes, into the floor's custody | Community source datasets, via the floor's intake lane | Per-episode fetch record written at fetch time; schema compatibility with the target arm checked before the data is treated as usable. The intake sanity battery also runs before judging: an episode that fails it is logged not-eligible and never enters the judging queue (founder rulings, 2026-12-09 20:38–20:39 CT; Floor 1 blueprint). Duplicate recognition runs at fetch (founder ruling, 2026-12-09 18:35 CT): a duplicate of an episode already held is linked to its original and excluded from counts; it is never certified a second time. |
| Certification verdicts, per episode | The floor's judging limbs; split verdicts go to the adjudication path | Factory certified-data gate (founder ruling, 2026-11-23): every episode is individually certified before it can be used. |

## What this floor delivers

| What | To whom | Under which gate |
|---|---|---|
| Certified episodes, published | The public LeRobot dataset collection | Certification complete for every episode in the tranche, and the tranche-boundary routine: merge → publish → verify at the source → clear local bulk (rule `TRANCHE-BOUNDARY-PUBLISH-AND-CLEAR`). Publication is verified at the source before any local bulk is cleared. |
| The clean certified dataset (source pool) | Floor 2 (real-to-sim), as originals for simulation twins and spec scenes | Certified-data gate: only individually certified episodes enter the pool. Nothing uncertified is handed over. |
| The clean certified dataset (source pool) | Floor 3 (training), as the pool from which it draws its partitions | Certified-data gate, as above. Holdout partitions drawn from this pool are governed by Floor 4, not by this floor. |
| Daily and weekly metrics of record (ingested hours, certified hours) | The factory's reporting surface | Measurement specification of record (2026-12-09): ingested counted from per-episode fetch records, certified counted from the corpus entry log by entry date; unsupported days reported UNMEASURED with the reason. See `key-metrics.md`. |

## Handover notes

- A handover from this floor is complete only when the receiving floor can
  trace every episode back to its fetch record and its certification entry.
  A count without that trace is not a delivery.
- Local bulk is cleared only after the published copy is verified at the
  source. A sole local copy is never evicted.
