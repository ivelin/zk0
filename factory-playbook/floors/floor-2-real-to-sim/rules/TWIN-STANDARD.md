---
id: TWIN-STANDARD
kind: ruling
state: ruled
source: founder-ruling
source_ref: founder ruling, 2026-12-09 (twin photorealism signal and certification gate)
scope: [floor-2-real-to-sim, twin certification]
owner: Floor 2 lane coordinator
implementation: none
operative: A twin's photorealism claim of about 40 dB peak signal-to-noise ratio is allowed only against held-out views, and certification requires both physics validation and a blind expert panel that cannot reliably tell the twin from the original.
---

# Twin standard

## The rule

Owner: the Floor 2 lane coordinator.

Named records: the twin's certification record in the packs ledger
`~/workspace/research_notes/floor2-sustainability-20261209/PACKS_LEDGER.md`,
and the panel record for that pack.

1. Measure the photorealism supporting signal as peak signal-to-noise
   ratio (PSNR) against held-out views of the original. Held-out views
   are views excluded from scene construction. Designate which views
   are held out, and record the designation on the pack record, before
   scene construction begins — a view used in construction cannot be
   designated held out afterwards (panel reconciliation, 2026-12-09).
   The supporting-signal level ruled on 2026-12-09 is about 40 dB.
2. If the episode has no held-out views, do not make the 40 dB claim.
   Write "held-out views: none" on the pack record and leave the PSNR
   claim blank.
3. Treat the 40 dB figure as a supporting signal. It is not the
   certification gate by itself.
4. Certify the twin only when both of the following are true:
   - physics validation has passed in the physics engine of record, and
   - a blind expert panel, in a controlled test, cannot reliably
     distinguish the twin from the original.
5. File the panel record and the physics-validation record before the
   pack counts toward the episode's 20-pack obligation (see
   `../key-metrics.md`).

Check: a pack that claims about 40 dB names the held-out views used,
and a certified twin pack has both a physics-validation record and a
blind-panel record. A pack missing either record is not certified.

## Why

Founder ruling, 2026-12-09. A twin can look plausible in the views that
built it and still fail on views the build never saw. The supporting
signal is therefore measured on held-out views, and the gate that
certifies the twin is a blind panel plus physics validation. A number
without those two records is not a certification.

## What it governs, and what it does not

It governs physical-twin packs on this floor: what a photorealism
claim may say, and what must be true before a twin pack is certified.

It does not set a PSNR gate for task-only spec scenes. Spec scenes are
not copies of the original's appearance. It does not replace the scene
contract (`SCENE-CONTRACT`) or the three-layer intake battery
(`THREE-LAYER-INTAKE`). It does not authorize a 40 dB claim from views
that were used to construct the scene.

## Evidence and records

The packs ledger row for the twin records: held-out views used (or
"none"), the PSNR supporting signal when step 2 allows it, the
physics-validation record path, and the blind-panel record path. The
Floor 2 lane coordinator writes those fields at certification. Routine
quality control can re-count certified twin packs from those fields.

## Provenance

- **Ruling date:** 2026-12-09
- **Decider:** the founder
- **Source:** founder ruling, 2026-12-09 (twin standard in the factory
  sustainability rulings)
- **Amendment:** founder ruling, 2026-12-09 20:08 CT — the
  about-40 dB band's computation protocol is a tracked measurement
  item under rule `PROVENANCE-AND-DECISION-TRACE`; the band stands
  as ruled on 2026-12-09 until that measurement reports.
- **Last verified:** not yet independently verified (entry recorded
  2026-12-09; the builder does not certify this entry)
