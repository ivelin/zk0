---
id: TRANCHE-BOUNDARY-PUBLISH-AND-CLEAR
kind: procedure
state: ruled
source: founder-ruling
source_ref: "Founder ruling, 2026-12-08 (local disks are cache); postmortem of record, 2026-12-09"
scope: [floor-1-data-sourcing]
owner: Floor 1 lead
implementation: none
operative: "At every tranche boundary, certified output is merged, published to the canonical remote store, verified at the source, and only then cleared locally — a sole copy is never evicted."
---

# Tranche boundary: publish and clear

Local disks are cache (founder ruling, 2026-12-08). Large data lives in
the canonical remote store; a local copy is a working copy, kept while a
job actively uses it and cleared afterwards. Local disks filling up must
never stall the floor's work.

At every tranche boundary, certified output goes through the routine in
this exact order:

1. **Merge** the tranche's certified output into the dataset to be
   published.
2. **Publish** the merged tranche to the canonical remote store (the
   public LeRobot dataset collection).
3. **Verify at the source** — re-read the published copy in the remote
   store and confirm it is complete and correct. Verification precedes
   eviction, always.
4. **Clear local bulk** — remove the local bulk data for that tranche.

Rules inside the routine:

- **Never evict a sole copy.** If the remote copy cannot be verified, the
  local copy stays, and the failure is treated as a bottleneck to clear,
  not a reason to delete and hope.
- **The index stays local.** Registers, manifests, verdict records, and
  seal records are the local index of what was published; they are not
  bulk and are not cleared with it.
- **The routine is a routine.** It runs at every tranche boundary as part
  of the work, not as occasional cleanup.

Why this rule exists (postmortem of record, 2026-12-09): the routine had
never run as a routine, so a laptop's fleet store refilled to 49 GB
against its 50 GB cap and stalled the preparation chain with 10 episodes
unseated. The failure was not a missing tool; it was a routine that nobody
ran on schedule.
