# Floor 3 — Training

## Charter

Floor 3 turns certified data into trained models. It covers anything that
produces or consumes gradient updates:

- Training runs of every kind: centralized, federated, and bridge or
  comparison arms.
- The corpus snapshots exactly as consumed by a run.
- The continuous training loop machinery: train, evaluate, adjust, repeat.
- Run standards: pre-flight checks, checkpointing, resume, and run records.

The floor's job is learning, not judging. It produces models and run
records; other floors decide what the data was and what the results mean.

## Inputs

- A frozen, hash-pinned corpus snapshot from Floor 2 (packaging), built
  from data Floor 1 (data sourcing and certification) certified. See the
  frozen-snapshot consumption contract in `rules/`.
- A registered run design: arms, data lists, budgets, and the one variable
  under study for any comparative run.
- Evaluation instruments and readouts from Floor 4 (evaluation), which
  feed the adjust step of the continuous loop.
- Compute, allocated under the factory's shared-machine rules.

## Outputs

- Trained model checkpoints, saved as full state and verified after save.
- Run records: the snapshot freeze record cited, the configuration used,
  budget accounting, checkpoint hashes, and the run's outcome.
- Smoke-test manifests for any run expected to take more than about
  30 minutes (threshold source: founder rule, 2026-11-18; see
  `rules/FULL-PATH-SMOKE.md`).
- Requests upstream — to Floor 1 for more or better data, to Floor 2 for
  packaging fixes — when the loop's adjust step points there.

## Workstreams

1. **Run preparation.** Verify the snapshot, run the config-equivalence
   pre-flight for comparative runs, and complete the full-path smoke test
   where required.
2. **Training runs.** Execute runs under the checkpoint and resume
   standard, with per-run records kept as the run proceeds, not after.
3. **The continuous loop.** Train, hand checkpoints to Floor 4 for
   scoring, read the readout, and adjust. Adjustments point upstream
   first — data, fidelity, recipe — and federated variants come last.
4. **Run standards upkeep.** Keep the pre-flight, smoke, and checkpoint
   procedures current; a standard that failed in practice is revised,
   not worked around.

## Assets the floor owns

- Training code and run configuration builders.
- Run records and smoke manifests.
- Checkpoint stores for its own runs, until they are handed to the
  canonical store.
- The snapshot-as-consumed record for every run (the freeze record the
  run cites).

## Boundaries

- Floor 3 does not own the data itself. Floor 1 certifies data; Floor 2
  packages it. Floor 3 consumes a frozen snapshot and may not quietly
  alter its contents — a change means a new snapshot and a new freeze
  record.
- Floor 3 does not score its own work. Scoring, holdout governance, and
  readouts belong to Floor 4.
- Gates on this floor judge what may be *called* certified or comparable;
  they do not stop work. The floor runs as a closed loop: first
  approximation, test, feedback, improve.
- Under the centralized-first gate (a factory-level rule, ratified
  2026-12-07): no federated arm launches until the centralized arm on
  the same data has cleared a registered signal bar. The bar's
  sufficiency definition is derived from measured variance and ratified
  before the numbers it judges are seen. In practice on this floor:
  sequence centralized first, read Floor 4's interim readout, and only
  then launch the federated arm.
