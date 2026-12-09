---
id: CHECKPOINT-AND-RESUME
kind: ruling
state: ruled
source: founder-ruling
source_ref: founder ruling, 2026-11-18 (after a completed long run lost its weights at final save)
scope: [training runs, evaluation batteries, any long run]
owner: training lane lead
implementation: none
operative: Long runs never depend on a final save — they checkpoint full state on a bounded cadence and prove resume before launch.
---

## What the rule requires

- Long runs never depend on a final save.
- Training runs save full-state checkpoints containing:
  weights, optimizer state, scheduler state, random-number-generator
  state, and step / data position. Weights-only is not a resume.
- Checkpoint cadence bounds lost work: by default, at most ~30
  minutes of compute between checkpoints (default of record,
  2026-11-18).
- Checkpoints are written atomically — temporary file, then rename —
  and verified after save by hash and reload.
- Evaluations persist per-unit results incrementally, with a
  manifest, and resume by skipping completed units.
- Resume capability is proven, not assumed: the pre-run smoke test
  includes a kill-and-resume drill — start a miniature run, kill it
  mid-run, resume from checkpoint, verify it completes with a
  continuous record.
- A run whose resume path is unproven does not launch at full length.

## Why

Ruled 2026-11-18 after a 10,000-step run trained cleanly and then
its final checkpoint save crashed on a bug, losing the weights —
about 7 machine-hours. The failure was not the crash; it was a
design in which one save at the end carried the whole run.

## What compliance looks like

- Checkpoint contents, cadence, hashes, and reload checks are in the
  run record.
- The smoke manifest records the kill-and-resume drill result.
- A crashed run resumes from its last verified checkpoint and loses
  minutes, not the run.

## What this rule does not do

- It does not set retention counts; retention balances disk against
  the run's needs, under the rule that local disks are cache.
- It does not replace the full-path smoke test; the drill is one
  required part of it.
