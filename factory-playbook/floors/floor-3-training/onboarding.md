# Floor 3 — Training: First Shift

## Read order

1. `blueprint.md` — what this floor owns and where its boundaries are.
2. `rules/CONFIG-EQUIVALENCE-GATE.md` — the pre-flight every comparative
   run must pass.
3. `rules/FULL-PATH-SMOKE.md` — the miniature end-to-end run required
   before any long run.
4. `rules/FROZEN-SNAPSHOT-CONSUMPTION.md` — how data may be consumed.
5. `key-metrics.md` — what the floor is measured on.
6. `handover.md` — what arrives, what leaves, and under which gates.

## First tasks

1. Read a recent run record end to end. Find the freeze record it cites,
   the budget accounting, and the checkpoint verification entries. If any
   of the three is missing, that is a defect — report it.
2. Re-run a checkpoint verification by hand: check the checkpoint holds
   full state (weights, optimizer, scheduler, random-number-generator
   state, step and data position), hash it, and reload it.
3. Walk one smoke manifest and confirm every production code path was
   enabled in the miniature run, including the kill-and-resume drill.
4. Compare two arms of a past comparative run against the
   config-equivalence checklist and note where the comparison was
   documented.

## Known traps

- **The unexercised save path.** A checkpoint save path that was never
  exercised end to end is the classic way to lose a finished run: a long
  run can train cleanly and then crash at the final save. This is why
  the smoke test runs the real save, reload, and hashing paths, not a
  disabled-saving variant.
- **The trusted staged copy.** A staged copy of a checkpoint or dataset
  is guilty until hash-verified. If a staged copy is corrupt, restore it
  from the canonical store's pinned copy before use and report the
  corruption — never work around it silently.
- **The silent budget difference.** Never compare arms whose budgets
  differ in total images seen (steps × batch size × views) without
  saying so plainly in the readout. An unstated budget difference reads
  as a result difference.
- **The helpful local edit.** Editing snapshot contents locally to "fix"
  a run invalidates the freeze record. Stop, get a new snapshot, cite
  the new freeze.
- **Federating first.** Launching the expensive federated arm before the
  cheaper centralized arm has shown signal wastes the run. Centralized
  first, always, under the centralized-first gate.
