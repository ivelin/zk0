---
id: LOCAL-DISKS-ARE-CACHE
kind: ruling
state: ruled
source: founder-ruling
source_ref: founder ruling, 2026-12-08 (local disks are cache; the remote store is canonical)
scope: [datasets, checkpoints, media files, tranche boundaries, disk management]
owner: data operations lead
implementation: none
operative: Heavy files live in the canonical remote store; local copies are working cache only, evicted after verified publication.
---

## What the rule requires

- Datasets, video, image sets, checkpoints, and other heavy files
  live in the canonical remote store — Hugging Face, the public
  dataset hub. Hugging Face is canonical for large blobs.
- Local copies on any fleet machine are working cache only: kept
  while a job actively uses them, and evicted after.
- At every tranche boundary, the routine runs in order:
  1. merge,
  2. publish to the canonical store (Hugging Face),
  3. verify at the source, and
  4. clear local bulk.
- **Split before publish (founder ruling, 2026-12-09 17:57 CT).**
  The bucket split and seal happen at the tranche boundary, before
  any upload (rule `DATA-BUCKET-SEALING`). The public hub gets the
  training bucket and the complete public record — manifests,
  hashes, cards. Dev and test content lives in private,
  validator-custodied repositories on the same hub (terminology:
  founder ruling, 2026-12-09 19:29 CT).
  Hugging Face stays the canonical home for every blob; custody
  decides which repositories are public.
- Registers, manifests, verdicts, and seal records stay local as the
  index.
- Never evict a sole copy. Verification precedes eviction, always.
- Local disks filling up must never stall work; a disk approaching
  full is a tranche-boundary task, not an emergency discovered by a
  stalled queue.

## Why

Ruled 2026-12-08 after a fleet machine's local store filled and
stalled the preparation chain behind it. Heavy files duplicated
across machines, with no canonical home, both exhaust local disks
and make it unclear which copy is authoritative. One canonical
remote home, with local copies as cache, removes both failures.

## What compliance looks like

- Tranche records show merge, publication, source verification, and
  local clearing as one completed routine.
- Local bulk on a machine can be accounted for by the jobs actively
  using it.
- The index — registers, manifests, verdicts, seals — survives every
  clearing, so cleared bulk remains findable at its canonical home.

## Provenance of the store name

The four-step order, the cache rule, and the sole-copy ban are the
founder ruling of 2026-12-08. This update names that canonical store
as Hugging Face so the publish step states the hub by name. Decider:
the founder. Ruling date for the naming: 2026-12-09, confirming the
2026-12-08 store. Last verified: not yet independently verified
(entry recorded 2026-12-09; the builder does not certify this entry).

## What this rule does not do

- It does not authorize deleting anything before source
  verification, for any reason, including disk pressure.
- It does not apply to the small local index records; they stay.
- It does not name retention periods for the canonical store; it
  governs the local side of the boundary.
