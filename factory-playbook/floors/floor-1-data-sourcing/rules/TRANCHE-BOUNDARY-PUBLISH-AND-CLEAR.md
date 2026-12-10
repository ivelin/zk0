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

**Split before publish (founder ruling, 2026-12-09 17:57 CT).** At
the tranche boundary the split comes first: the tranche's episodes
are in their assigned buckets and the buckets are sealed (rule
`DATA-BUCKET-SEALING`) before anything uploads. The public
publication in step 2 carries the training bucket and the public
record (manifests, hashes, cards). Eval and holdout content is
published in the same pass to private, validator-custodied
repositories on the same hub — canonical there, never public.
Custody that begins only after a public upload is not custody.

At every tranche boundary, certified output goes through the routine in
this exact order:

1. **Merge** the tranche's certified output into the dataset to be
   published.
2. **Publish** the merged tranche to the canonical remote store on
   Hugging Face: the training bucket and the manifests to the public
   LeRobot dataset collection, and the eval and holdout content to
   its private validator-custodied repositories in the same pass
   (split before publish, founder ruling, 2026-12-09 17:57 CT).
   Hugging Face is canonical for large blobs. Local disks are cache.
3. **Verify at the source** — re-read the published copy in the remote
   store and confirm it is complete and correct. Verification precedes
   eviction, always.
4. **Clear local bulk** — remove the local bulk data for that tranche.

## Two flows carry this order — do not confuse them

This rule is written about **certified output**: individually certified episodes, published to the public LeRobot dataset collection. The floor also runs a second flow in the same order: the preparation chain's completed prep bundles are published, verified at the source, and only then cleared locally. The two flows share the order and the prohibitions — verification precedes clearing, a sole copy is never evicted, the index stays local — and differ in everything else: the material (certified episodes vs preparation products), the destination (the public LeRobot dataset collection vs the preparation products' own published home), and the records. Preparation products are appearance-asset preparation; they are never training data and are never published as certified episodes. When a record says "tranche boundary", it names which flow it means; a worker who cannot tell which flow a record belongs to surfaces that before acting.

Rules inside the routine:

- **The publication standard applies to step 2.** Publishing a tranche is an upload to the public dataset hub, so the factory publication standard (rule `PUBLICATION-STANDARD`) binds this routine: the same pass that publishes updates the human-facing overviews — dataset card, collection card, organisation card, and the main README files — at every level the upload touches, or the publication is incomplete.
- **Never evict a sole copy.** If the remote copy cannot be verified, the
  local copy stays, and the failure is treated as a bottleneck to clear,
  not a reason to delete and hope.
- **The store that prompted this rule has a stated cap.** The laptop fleet store whose refill is this rule's founding failure is capped at 50 GB (see the factory safety procedure, "Thermal caution on the laptop"). A store approaching its cap is a signal to run this routine early, never a reason for the chain behind it to stall.
- **The index stays local.** Registers, manifests, verdict records, and
  seal records are the local index of what was published; they are not
  bulk and are not cleared with it.
- **The routine is a routine.** It runs at every tranche boundary as part
  of the work, not as occasional cleanup.

Provenance of the store name: the four-step order and the sole-copy
ban are the founder ruling of 2026-12-08. The 2026-12-09 playbook
update names that store as Hugging Face. Decider: the founder. Last
verified: not yet independently verified (entry recorded 2026-12-09;
the builder does not certify this entry).

Why this rule exists (postmortem of record, 2026-12-09): the routine had
never run as a routine, so a laptop's fleet store refilled to 49 GB
against its 50 GB cap and stalled the preparation chain with 10 episodes
unseated. The failure was not a missing tool; it was a routine that nobody
ran on schedule.
