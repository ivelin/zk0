---
id: TRAIN-EVAL-SPLIT
kind: procedure
state: ruled
source: founder-ruling
source_ref: founder ruling, 2026-12-09 (per-episode 8+2 train/eval slots, sealed eval)
scope: [floor-2-real-to-sim, train-eval split, pack slots]
owner: Floor 2 lane coordinator
implementation: none
operative: Each episode's ten twin slots and ten spec-scene slots are preassigned as eight training and two eval, eval slots stay sealed, and a split change applies only to future episodes.
---

# Train/eval split

## The rule

Owner: the Floor 2 lane coordinator.

Named file: the packs ledger
`~/workspace/research_notes/floor2-sustainability-20261209/PACKS_LEDGER.md`.

Per certified episode the obligation is ten twin slots and ten spec
scene slots (see `../key-metrics.md`). The base twin is slot 1 of the
ten twins.

1. Before any pack for the episode is generated, write the slot
   assignments into the packs ledger. Slots 1–8 of the ten twins are
   training. Slots 9–10 of the ten twins are eval. Slots 1–8 of the
   ten spec scenes are training. Slots 9–10 of the ten spec scenes
   are eval.
2. When a pack fails and is replaced, the replacement inherits that
   slot's designation. A training slot stays training. An eval slot
   stays eval.
3. At certification of an eval pack, seal it: record the artifact
   hash, place the artifacts in validator custody, and withhold the
   solutions. A contributor may not train on eval packs they
   contributed.
4. Treat eval twins as the in-distribution holdout. Treat eval spec
   scenes as the generalization test.
5. Do not reclassify a slot after it was preassigned. A split change
   applies to future episodes only. Episodes already assigned keep
   the slots written in the ledger.
6. A contributor without a physical robot enters through spec-scene
   training slots (slots 1–8 of the ten spec scenes) and meets the
   same certification as every other pack.

Check: for every episode in the ledger, slots 9 and 10 of each ten
are marked eval before the earliest generation timestamp on that
episode, each eval pack that is certified has a hash and a validator-
custody record, and no training record cites an eval pack the same
contributor produced. A failed check blocks the pack from counting.

## Why

Founder ruling, 2026-12-09. Eval that is chosen after the results are
known is not a holdout. Preassigning slots 9–10, sealing them at
certification, and refusing retroactive reclassification keeps the
training pool and the holdout distinct. Spec-scene training slots are
the entry path for contributors who do not have a physical robot, under
the same certification as every other pack.

## What it governs, and what it does not

It governs slot designation, replacement, sealing, and who may train
on a pack, for this floor's 20-pack obligation.

It does not score eval packs. Floor 4 scores matched eval scenes.
Producing and sealing an eval pack is not a readout. It does not move
a sealed eval pack onto the training belt. It does not change the
Floor 4 scored-classes rule for record-only segments.

## Evidence and records

The packs ledger is the record: slot number, designation (training or
eval), generation time, replacement-of pointer when a pack was
replaced, and for eval packs the hash and the validator-custody
pointer. The Floor 2 lane coordinator writes the designation before
generation and the seal at certification. Floor 3's training delivery
includes training-slot packs only (`../handover.md`).

## Provenance

- **Ruling date:** 2026-12-09
- **Decider:** the founder
- **Source:** founder ruling, 2026-12-09 (train/eval split in the
  factory sustainability rulings)
- **Last verified:** not yet independently verified (entry recorded
  2026-12-09; the builder does not certify this entry)
