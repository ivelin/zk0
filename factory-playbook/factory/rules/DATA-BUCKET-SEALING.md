---
id: DATA-BUCKET-SEALING
kind: procedure
state: ruled
source: founder-ruling
source_ref: founder ruling, 2026-12-09
scope: [datasets, training data admission, held-out evaluation, holdout-sets, corpus-snapshots]
owner: data operations lead
implementation: none
operative: The train, dev, test, and certification-evidence buckets are immutable hashed snapshots, and a training job mounts only the train bucket and records the sealed hash it consumed.
---

# Data bucket sealing

## The rule

Owner: the data operations lead.

The four buckets are train, dev, test, and certification-evidence.
The names are the standard ones (founder ruling, 2026-12-09
19:29 CT): train is the training pool; dev is the held-out set
scored against routinely during development (named
evaluation-sealed before this ruling); test is the sealed set
opened only for registered final reads (named holdout-lockbox
before this ruling).

1. Each bucket is an immutable snapshot with a manifest. The manifest
   carries content hashes. A changed bucket is a new snapshot. It is
   never an edit in place.
2. Bucket assignment is preassigned before generation and fixed in
   the ledger. The assignment is per episode: each episode is
   assigned wholly to one bucket (rule `TRAIN-EVAL-SPLIT`; founder
   ruling, 2026-12-09 18:00 CT). No within-episode split. No
   retroactive reclassification. Split changes are prospective only.
   Assignment is by stratified lottery (founder ruling, 2026-12-09
   19:10 CT): a seeded, recorded random draw within each
   task-and-contributor stratum, so the held-out draw mirrors the
   factory's real task mix. The draw, its seed, and the assignment
   are written to the ledger before generation. No hand assignment.
3. Dev and test custody follows rule `TRAIN-EVAL-SPLIT`: dev and
   test material is in validator custody from generation — created
   directly inside custody, never through shared folders — with
   hashes recorded and solutions withheld (founder ruling,
   2026-12-09 18:12 CT). Certification records the seal on material
   custody already holds. A contributor never trains on dev or
   test packs they contributed.
4. Lineage rule: holdout lineage travels with every variation derived
   from a source. The same lineage never appears in two buckets.
   Splits are made at session or lineage level, never at frame level.
5. Preprocessing and normalization statistics are computed on the
   training bucket only. The statistics hash is part of the
   config-equivalence gate record (rule `CONFIG-EQUIVALENCE-GATE`).
6. A near-duplicate audit runs twice: early, at bucket assignment,
   when episodes are first sorted into buckets, and again across
   buckets before a snapshot is sealed. The check is built not to
   fail: it has a fallback route on a second machine when the first
   route errors. A day the audit still cannot run is recorded as a
   factory defect with an owner and a fix — never as a routine
   note. On such a day the snapshot seals provisionally (founder
   ruling, 2026-12-09 18:07 CT): work proceeds on it, it is cited
   as provisional, and the seal becomes final only when the audit
   runs clean. If the audit later finds cross-boundary
   near-duplicates, the affected items are re-bucketed and the
   seal is re-issued. The audit method and any threshold are not
   yet ruled.
7. Training jobs mount only the training bucket. Every training run
   records the sealed bucket hash it consumed.
8. Checkpoint selection against the holdout is adaptive overfitting.
   Model selection uses the dev bucket under its custody rules.
   Final reads happen on the test bucket only, as registered final
   reads: the claim is named in the record before the read, and
   every opening is logged (rule `HOLDOUT-INTEGRITY`). A test
   tranche that has been opened for a final read retires into dev;
   fresh inflow rebuilds the test bucket (founder ruling,
   2026-12-09 19:29 CT).
9. Each bucket snapshot gets a seal-registry entry under the
   claim-sealing conventions (rule `CLAIM-SEALING`). A snapshot is
   reused without re-verification only while its seal is intact.
10. The certification-evidence bucket holds the full-evidence records
    (telemetry, traces) behind certifications. A training job never
    mounts it.
11. Publication follows sealing (founder ruling, 2026-12-09
    17:57 CT). A tranche is split into its buckets and sealed before
    anything is published. The public hub receives the training
    bucket and the public record — manifests, hashes, and cards.
    Dev and test content is published only to private,
    validator-custodied repositories on the same hub.

## Why

Founder ruling, 2026-12-09 (evidence/inputs doctrine). A bucket that
can be edited in place, reclassified after the fact, or mounted by a
training job it was sealed away from, stops being a holdout or a
certification record.

## What it governs, and what it does not

It governs snapshot immutability, bucket custody, lineage across
buckets, which bucket a training job may mount, and the seal on a
bucket snapshot.

It does not assign episodes to buckets. Rule
`TRAIN-EVAL-SPLIT` does that. It does not define holdout draws or the
evaluation-only fence beyond the cross-reference above. Rule
`HOLDOUT-INTEGRITY` does that. It does not define the
config-equivalence comparison. Rule `CONFIG-EQUIVALENCE-GATE` does
that. It does not define who may rule that a seal broke. Rule
`CLAIM-SEALING` does that. It does not choose what a training record
contains. Rules `EVIDENCE-AND-INPUTS-SEPARATION` and
`OBSERVATION-CONTRACT` do that.

## Evidence and records

Each bucket snapshot has a manifest of content hashes and a
seal-registry entry. The ledger records the preassigned assignment
before generation. The near-duplicate audit record is filed before
the seal; until a method and a threshold are ruled, the record says
the method is not yet ruled and records that the audit ran or that
it could not run. A could-not-run record carries the factory
defect's owner and fix, and the snapshot's seal-registry entry is
marked provisional until the audit runs clean (founder ruling,
2026-12-09 18:07 CT). Every training run record includes the sealed training
bucket hash it mounted. A training run record that names any other
bucket as mounted fails this rule.

## Provenance

- **Ruling date:** 2026-12-09
- **Decider:** the founder
- **Source:** founder ruling, 2026-12-09 (evidence/inputs doctrine)
- **Amendments:** founder rulings, 2026-12-09 17:57 CT (publication
  follows sealing — item 11), 18:00 CT (whole-episode assignment —
  item 2), 18:07 CT (near-duplicate audit: prevention first,
  provisional seal — item 6), 18:12 CT (custody from birth — item 3), 19:10 CT (assignment by
  stratified lottery — item 2), 19:20 CT (about ten percent held
  out per dataset and its derived sim data — rule
  `TRAIN-EVAL-SPLIT`), 19:29 CT (train/dev/test terminology; test
  registered final reads and retirement into dev — items 3, 8, 11)
- **Last verified:** not yet independently verified — the builder does not certify this entry
