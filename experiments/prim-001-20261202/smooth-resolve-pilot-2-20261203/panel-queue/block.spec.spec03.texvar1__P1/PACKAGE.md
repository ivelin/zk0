# block.spec.spec03.texvar1__P1 — frontier-model smoother pilot 2 (2026-12-03)

**Task:** Stack cube_a onto cube_b (block_stack, spec03, texvar1). MIRROR-CERTIFIED SCENE (F7 label).

**Candidate stream:** candidate.npz · sha256 3443bb1f895d6af1e9ab92a1dcd826592842f90d363882281c91d8f225606b88

**Video:** multiview.mp4 — rendered from the candidate's OWN execution (exec_mirror render pass, same stack as the execution record).

**Execution record:** execution_record.json (per-frame body positions + final bodies/contacts from the candidate's execution).

**Metrics (candidate):** 413 f · still 0.0 s · rev 26 · eff 0.429 · stack xy offset ~15.2 mm

**Certified baseline:** certified baseline: 2024 f · still 82.35 s · rev 450 · eff 0.360 · stack offset (mirror read) — baseline's own strict record aborts f441 (fixed jaw x mat, -4.857 um)

**Mechanical pilot-1 comparison:** mechanical best (pilot-1 B2): 377 f · rev 11 · eff 0.458 · stack offset 0.88 mm

**F2 duration read:** duration-to-completion (cube_a settles within 1 mm of final): frame 397 of 413; tail 15 f. Baseline duration reads are the certified streams' own filed durations (pilot-1 record); baselines were never edited (F2).

**Notes:** F7 SPLIT SCOREBOARD — strict contact record: enforce ABORT f62, fixed_jaw x mat, -0.93 um (the um-graze class this scene's own certified baseline also shows). Final-state read (mirror, the read this scene's packages are judged on): cube_a [0.29015, -0.09459, 0.04498] stacked on cube_b [0.28134, -0.08219, 0.01499] WITH contact — task complete on the final state. Dominates the baseline on all metrics; vs B2 worse on reversals (26 vs 11), efficiency (0.429 vs 0.458) and stack offset (15.2 vs 0.88 mm). Design: Hermite re-path on B2's waypoints with its two degenerate 1-frame spans re-budgeted to 20/15 f, pass-through velocities.

**Criteria version:** living clean-solution criteria as ratified 2026-12-03 (F1–F10; flicker vs sustained ~1 s; fail-after-complete window 8.2 s; cable contact-free tail = new bar). No post-completion undo event is observable in these executions (final states stable through stream end + dwell where present).

**Panel status: QUEUED — not judged. The pilot certifies nothing; verdicts belong to the two-judge panel.**
