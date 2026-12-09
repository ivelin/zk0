# Floor 3 — Training: Key Metrics

Metrics of record for the floor. Each metric states how it is computed
and where its source data lives. Targets are stated only where a rule
has set them; otherwise the target is marked not yet ruled.

## Training runs launched and completed, per period

- **Computation:** count of runs started and count of runs reaching a
  clean, recorded completion, grouped by reporting period (daily and
  weekly views).
- **Source:** run records.
- **Target:** not yet ruled.

## Checkpoint integrity

- **Computation:** share of checkpoints that verify as full state —
  weights, optimizer, scheduler, random-number-generator state, and
  step/data position — with a matching hash and a successful reload
  after save.
- **Source:** checkpoint verification entries in run records.
- **Target:** every checkpoint verified full-state. This is a ruled
  standard, not an aspiration: the checkpoint and resume standard
  (founder rule, 2026-11-18) requires full-state checkpoints, written
  atomically, verified after save by hash and reload, with at most
  about 30 minutes of compute between checkpoints by default (same
  source).

## Smoke-test coverage

- **Computation:** share of runs expected to take more than about
  30 minutes (threshold source: founder rule, 2026-11-18) that launched
  with a completed smoke manifest on file, including the kill-and-resume
  drill result.
- **Source:** smoke manifests filed in run directories.
- **Target:** full coverage — no run over the threshold launches without
  a completed smoke manifest (founder rule, 2026-11-18).

## Comparison validity

- **Computation:** share of comparative launches for which the
  config-equivalence gate passed, with no unexplained difference between
  arms, before launch.
- **Source:** pre-flight records attached to run records.
- **Target:** every comparative launch passes the gate before launching
  (founder rule, 2026-11-22; see `rules/CONFIG-EQUIVALENCE-GATE.md`).

## Skeleton items

The following are tracked as skeletons until a target is ruled:

- Run cost per completed run (compute time and budget consumed).
  Target: not yet ruled.
- Loop cadence: time from a readout landing to the adjusted next run
  launching. Target: not yet ruled.
- Resume success rate after unplanned stops. Target: not yet ruled.
