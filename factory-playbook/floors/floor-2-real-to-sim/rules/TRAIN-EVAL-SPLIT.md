---
id: TRAIN-EVAL-SPLIT
kind: procedure
state: ruled
source: founder-ruling
source_ref: founder rulings, 2026-12-09 18:00 CT (lineage wins outright — whole-episode assignment) and 18:12 CT (custody from birth); supersedes the per-episode 8+2 ruling of 2026-12-09 13:44 CT
scope: [floor-2-real-to-sim, train-eval split, episode bucket assignment]
owner: Floor 2 lane coordinator
implementation: none
operative: Each certified episode is assigned wholly to one bucket — training or eval — before any of its packs are generated; all 20 of its packs carry that assignment, and eval material is in validator custody from generation.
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
   bucket assignment into the packs ledger: training or eval. The
   assignment is per episode, never per pack or per slot. All 20
   packs carry the episode's assignment.
2. No within-episode split (founder ruling, 2026-12-09 18:00 CT).
   The same lineage never appears in two buckets (rule
   `DATA-BUCKET-SEALING`); an episode's packs are never divided
   between training and eval.
3. When a pack fails and is replaced, the replacement inherits the
   episode's assignment. A training episode's packs stay training.
   An eval episode's packs stay eval.
4. Custody from birth (founder ruling, 2026-12-09 18:12 CT): eval
   material is generated directly into validator custody and never
   passes through shared folders. The artifact hash is recorded at
   generation, and the solutions are withheld from birth.
   Certification records the seal on material custody already
   holds. A contributor may not train on eval packs they
   contributed.
5. Do not reclassify an episode after it was assigned. A split
   change applies to future episodes only. Episodes already
   assigned keep the assignment written in the ledger.
6. A contributor without a physical robot enters through spec-scene
   packs of training-assigned episodes and meets the same
   certification as every other pack.

Check: for every episode in the ledger, one bucket assignment is
recorded before the earliest generation timestamp on that episode,
every pack row carries the episode's assignment, no episode has
packs in two buckets, and each eval pack has a hash recorded at
generation and a validator-custody record that begins at
generation. A failed check blocks the pack from counting.

## Why

Founder rulings, 2026-12-09 18:00 CT and 18:12 CT. Eval that is
chosen after the results are known is not a holdout, and a lineage
that appears on both sides of the split leaks: variations of one
episode in the training bucket make that episode's eval packs a
memorization test, not a measurement. Assigning the whole episode
before generation, and refusing retroactive reclassification, keeps
the training pool and the holdout distinct. Custody from birth
closes the second gap: eval material that sits in shared folders
between generation and certification can shape training material
built alongside it, without anyone intending it.

## What it governs, and what it does not

It governs episode assignment, replacement inheritance, and eval
custody, for this floor's 20-pack obligation.

It does not score eval packs. Floor 4 scores matched eval scenes.
Producing an eval pack is not a readout. It does not move an eval
pack onto the training belt. It does not change the Floor 4
scored-classes rule for record-only segments.

## Evidence and records

The packs ledger is the record: the episode's bucket assignment and
its timestamp, slot number, generation time, replacement-of pointer
when a pack was replaced, and for eval packs the hash and the
validator-custody pointer, with custody beginning at generation.
The Floor 2 lane coordinator writes the assignment before
generation and the seal at certification. Floor 3's training
delivery includes packs from training-assigned episodes only
(`../handover.md`).

## Provenance

- **Ruling date:** 2026-12-09
- **Decider:** the founder
- **Source:** founder rulings, 2026-12-09 (train/eval split in the
  factory sustainability rulings; panel held items, cards 3 and 7)
- **Superseded:** the per-episode 8+2 slot pattern (founder ruling,
  2026-12-09 13:44 CT — eight training and two eval slots per ten,
  eval twins as in-distribution holdout, eval spec scenes as the
  generalization test) was superseded the same day by the lineage
  ruling (2026-12-09 18:00 CT). The 8+2 pattern is retained here
  only as this historical record; it is not current doctrine.
- **Last verified:** not yet independently verified (entry recorded
  2026-12-09; the builder does not certify this entry)
