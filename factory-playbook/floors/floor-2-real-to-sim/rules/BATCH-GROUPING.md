---
id: BATCH-GROUPING
kind: procedure
state: ruled
source: founder-ruling
source_ref: founder ruling, 2026-12-09 (batch grouping from verified workbench fingerprints)
scope: [floor-2-real-to-sim, batch grouping, pack provenance]
owner: Floor 2 lane coordinator
implementation: none
operative: Episodes are grouped by contributor, task, and a workbench fingerprint verified from the data, shared artifacts are built once per batch, and a pack earns credit only on its own episode-specific certification.
---

# Batch grouping

## The rule

Owner: the Floor 2 lane coordinator.

Named file: the packs ledger
`~/workspace/research_notes/floor2-sustainability-20261209/PACKS_LEDGER.md`.
Each batch has a batch record in that ledger. Each pack row points at
its batch.

1. Group episodes by contributor, task, and workbench fingerprint.
   Verify the fingerprint from the data: camera geometry, background,
   and table geometry. Contributor metadata alone does not establish
   a batch. Record the verification step and its evidence on the
   batch record before any shared artifact is reused.
2. Build shared artifacts once per batch: workbench and background
   reconstruction, camera geometry, lighting model, object asset
   library (dimensions, materials, physics parameters), and the
   canonical scene graph. Per-episode work is deltas only: object
   poses, arm start state, clutter, and small background changes.
3. Sample twin variations from the observed deltas across sibling
   episodes of the batch: real placements, arm positions, and
   background, clutter, and lighting changes. Do not invent
   variations that the sibling episodes did not show. Sampling is
   fenced by bucket (founder ruling, 2026-12-09 20:04 CT): a pack's
   variations, and the sibling trajectories used as its plan seeds
   (step 5), draw only from siblings in the pack's own bucket —
   train from train, dev from dev, test from test. The shared
   artifacts of step 2 are built once per batch across buckets;
   the fence sits at sampling time, not at construction.
4. Run blind indistinguishability tests leave-one-out. Exclude the
   target episode's held-out specifics from the variation
   distribution used for its test. Record which siblings were held
   out.
5. Use sibling trajectories as plan seeds only. Solve and verify
   every pack inside sim physics. Copying a sibling's motion earns
   no certification credit.
6. Give a pack credit only on its own episode-specific certification.
   Reuse of a shared artifact earns no pack credit.
7. On every pack row, record the provenance fields: batch id; shared
   artifacts reused; the exact sibling episodes sampled from (each
   with its bucket); held-out siblings.

Check: a batch with no verification evidence is not a batch, and a
pack whose provenance fields are blank does not count toward the
episode obligation. A leave-one-out test that included the target
episode's held-out specifics is void and is re-run.

## Why

Founder ruling, 2026-12-09. Episodes that share a real workbench can
share the reconstruction of that workbench. Grouping from contributor
metadata alone merges scenes that the pictures show are different, and
copying a sibling's motion produces a pack that was never solved in
this episode's physics. The batch record makes the grouping evidence,
the reused artifacts, and the held-out siblings auditable.

## What it governs, and what it does not

It governs how episodes are grouped for shared artifacts, where
variations come from, how indistinguishability tests hold an episode
out, and which provenance fields a pack must carry.

It does not relax per-pack certification (`TWIN-STANDARD`,
`TRAIN-EVAL-SPLIT`, the packs-ledger counting rules in
`../key-metrics.md`). A shared artifact is an input to a pack, not a
certified pack. It does not authorize a batch whose camera geometry,
background, or table geometry was not checked against the data.

## Evidence and records

The batch record in the packs ledger holds the verification evidence
(what was compared, and that camera geometry, background, and table
geometry matched). Each pack row holds the four provenance fields in
step 7. The Floor 2 lane coordinator writes them before the pack is
counted. Routine quality control flags a counted pack with a blank
provenance field as a defect.

## Provenance

- **Ruling date:** 2026-12-09
- **Decider:** the founder
- **Source:** founder ruling, 2026-12-09 (batch grouping in the
  factory sustainability rulings)
- **Amendment:** founder ruling, 2026-12-09 20:04 CT — sampling
  fenced by bucket (step 3); per-pack provenance names the exact
  siblings sampled from (step 7). The alternatives — a total fence
  (nothing shared) and no fence (sampling across buckets) — were
  put to the founder and not chosen.
- **Last verified:** not yet independently verified (entry recorded
  2026-12-09; the builder does not certify this entry)
