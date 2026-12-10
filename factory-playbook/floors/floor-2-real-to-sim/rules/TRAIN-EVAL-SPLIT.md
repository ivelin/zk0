---
id: TRAIN-EVAL-SPLIT
kind: procedure
state: ruled
source: founder-ruling
source_ref: founder rulings, 2026-12-09 18:00 CT (lineage wins outright — whole-episode assignment), 18:12 CT (custody from birth), 19:10 CT (assignment by stratified lottery), and 19:20/19:29 CT (holdout share, dev/test split, train/dev/test terminology); supersedes the per-episode 8+2 ruling of 2026-12-09 13:44 CT
scope: [floor-2-real-to-sim, train-eval split, episode bucket assignment]
owner: Floor 2 lane coordinator
implementation: none
operative: Each certified episode is assigned wholly to one bucket — train, dev, or test — by a seeded stratified lottery recorded before any of its packs are generated; all 20 of its packs carry that assignment, and dev and test material is in validator custody from generation.
---

# Train/eval split — whole-episode assignment

## The rule

Owner: the Floor 2 lane coordinator.

Named file: the packs ledger
`~/workspace/research_notes/floor2-sustainability-20261209/PACKS_LEDGER.md`.

Per certified episode the obligation is ten twin slots and ten spec
scene slots (see `../key-metrics.md`). The base twin is slot 1 of the
ten twins.

1. Before any pack for the episode is generated, write the episode's
   bucket assignment into the packs ledger: train, dev, or test. The
   assignment is per episode, never per pack or per slot. All 20
   packs carry the episode's assignment. Assignment is by stratified
   lottery (founder ruling, 2026-12-09 19:10 CT): a seeded, recorded
   random draw within each task-and-contributor stratum; no hand
   assignment. The held-out share is about ten percent of every new
   dataset and of its derived sim data; within the held-out draw,
   about two-thirds is dev and about one-third is test (founder
   rulings, 2026-12-09 19:20 CT and 19:29 CT). Dev is scored against
   routinely during development (checkpoint and recipe selection).
   Test opens only for a registered final read — the claim named in
   the record before the read, every opening logged; an opened test
   tranche retires into dev, and fresh inflow rebuilds test.
2. No within-episode split (founder ruling, 2026-12-09 18:00 CT).
   The same lineage never appears in two buckets (rule
   `DATA-BUCKET-SEALING`); an episode's packs are never divided
   between train and dev or test.
3. When a pack fails and is replaced, the replacement inherits the
   episode's assignment. A train episode's packs stay train. A dev
   or test episode's packs stay in their assigned bucket.
4. Custody from birth (founder ruling, 2026-12-09 18:12 CT): dev and
   test material is generated directly into validator custody and never
   passes through shared folders. The artifact hash is recorded at
   generation, and the solutions are withheld from birth.
   Certification records the seal on material custody already
   holds. A contributor may not train on dev or test packs they
   contributed.
5. Do not reclassify an episode after it was assigned. A split
   change applies to future episodes only. Episodes already
   assigned keep the assignment written in the ledger.
6. A contributor without a physical robot enters through spec-scene
   packs of train-assigned episodes and meets the same
   certification as every other pack.

Check: for every episode in the ledger, one bucket assignment is
recorded before the earliest generation timestamp on that episode,
every pack row carries the episode's assignment, no episode has
packs in two buckets, and each dev or test pack has a hash recorded at
generation and a validator-custody record that begins at
generation. A failed check blocks the pack from counting.

## Why

Founder rulings, 2026-12-09 18:00 CT and 18:12 CT. A holdout that is
chosen after the results are known is not a holdout, and a lineage
that appears on both sides of the split leaks: variations of one
episode in the train bucket make that episode's dev or test packs a
memorization test, not a measurement. Assigning the whole episode
before generation, and refusing retroactive reclassification, keeps
the training pool and the holdout distinct. Custody from birth
closes the second gap: dev or test material that sits in shared folders
between generation and certification can shape training material
built alongside it, without anyone intending it.

## What it governs, and what it does not

It governs episode assignment, replacement inheritance, and dev and
test custody, for this floor's 20-pack obligation.

It does not score dev or test packs. Floor 4 scores matched eval scenes.
Producing a dev or test pack is not a readout. It does not move a dev or
test pack onto the training belt. It does not change the Floor 4
scored-classes rule for record-only segments.

## Evidence and records

The packs ledger is the record: the episode's bucket assignment and
its timestamp, slot number, generation time, replacement-of pointer
when a pack was replaced, and for dev and test packs the hash and the
validator-custody pointer, with custody beginning at generation.
The Floor 2 lane coordinator writes the assignment before
generation and the seal at certification. Floor 3's training
delivery includes packs from train-assigned episodes only
(`../handover.md`).

## Provenance

- **Ruling date:** 2026-12-09
- **Decider:** the founder
- **Source:** founder rulings, 2026-12-09 (train/eval split in the
  factory sustainability rulings; panel held items, cards 3 and 7)
- **Amendments:** founder rulings, 2026-12-09 19:10 CT (assignment
  by stratified lottery), 19:20 CT (about ten percent held out per
  dataset and its derived sim data), 19:29 CT (train/dev/test
  terminology — the held-out buckets were named eval, eval-sealed,
  and lockbox in earlier wording; about two-thirds of the holdout
  is dev and about one-third is test; test registered final reads
  and retirement into dev).
- **Superseded:** the per-episode 8+2 slot pattern (founder ruling,
  2026-12-09 13:44 CT — eight training and two eval slots per ten,
  eval twins as in-distribution holdout, eval spec scenes as the
  generalization test) was superseded the same day by the lineage
  ruling (2026-12-09 18:00 CT). The 8+2 pattern is retained here
  only as this historical record; it is not current doctrine.
- **Last verified:** not yet independently verified (entry recorded
  2026-12-09; the builder does not certify this entry)
