---
id: FULL-PATH-SMOKE
kind: procedure
state: ruled
source: founder-ruling
source_ref: "Founder rule, 2026-11-18: smoke-test the full path before any long run"
scope: [floor-3-training, floor-4-evaluation, long-runs, migrations, publish-pipelines]
owner: floor-3-training
implementation: none
operative: "Before any run expected to take more than about 30 minutes, a miniature end-to-end version runs with every production code path enabled, including a kill-and-resume drill, and its artifacts are verified to exist and load."
---

# Full-Path Smoke Test

Threshold: any run expected to take more than about 30 minutes
(threshold source: founder rule, 2026-11-18).

Before such a run launches:

1. Run a miniature end-to-end version with every production code path
   enabled — training, checkpoint save, reload, hashing, record
   signing, and upload, as applicable to the pipeline.
2. Verify the artifacts exist and load.
3. Include a kill-and-resume drill: start the miniature run, kill it
   mid-run, resume from checkpoint, and verify it completes with a
   continuous record.
4. File the smoke manifest in the run directory, including the drill
   result.

A pre-flight that disables the destructive path is not a pre-flight. In
particular, a test run with checkpoint saving turned off proves nothing
about the save path — and the save path is exactly where a finished run
can be lost, as the incident behind this rule showed: a run trained to
completion and then lost its weights when the final save failed on a
path the earlier checks had never exercised.

The same rule applies beyond training: evaluation batteries, migrations,
and publish pipelines all smoke the full path at miniature scale before
a long run.
