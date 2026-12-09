# Floor 4 — Evaluation: First Shift

## Read order

1. `blueprint.md` — what this floor measures and what it never does.
2. `rules/HOLDOUT-INTEGRITY.md` — the holdout fence and its audit.
3. `rules/PREREGISTER-BEFORE-MEASURING.md` — no measuring before the
   design is registered.
4. `key-metrics.md` — the floor's metrics of record.
5. `handover.md` — what arrives, what leaves, and under which gates.

## First tasks

1. Take one published readout and trace it: find its preregistered
   design, its partition lineage, and the exact episodes scored. If any
   link is missing, that is a defect — report it.
2. Check the headline construction on that readout: confirm it covers
   camera-checkable episodes only, with record-only episodes scored by
   the same metric and reported separately, never blended.
3. Audit one training pool against the holdout list and confirm zero
   overlap.
4. Read one battery report and confirm it reports a distribution over
   attempts — and that a single attempt's failure was isolated rather
   than halting the battery.

## Known traps

- **The corrupted staged copy.** Scoring against a corrupted staged
  checkpoint copy produces a clean-looking wrong number. Hash-verify
  before scoring; if a copy is corrupt, restore it from the pinned
  canonical copy and re-score. Never publish the first number.
- **The blended headline.** A headline that silently blends record-only
  episodes into a camera-checkable headline misstates the result class.
  The two classes are scored with the same metric and reported as
  separate lines in the same readout — never averaged together.
- **The single run.** A single run is an anecdote, not a measurement.
  Closed-loop claims come from repetition batteries and their
  distributions.
- **The invented bar.** Never set a signal bar as a round count from
  intuition. The bar derives from measured variance and is ratified
  before the numbers it judges are seen.
- **The helpful component claim.** A component that is certified on its
  own has not been shown to compose. Only a chained whole-task run is
  evidence of composability.
- **Counts that merge episodes and segments.** Episode counts and
  segment counts are different units. Report them as separate lines,
  every time they appear.
