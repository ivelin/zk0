# block.spec.spec03.texvar1__P5 — frontier-model smoother pilot 2 (2026-12-03)

**Task:** Stack cube_a onto cube_b (block_stack, spec03, texvar1). MIRROR-CERTIFIED SCENE (F7 label).

**Candidate stream:** candidate.npz · sha256 2ec0d021fa14024fcab82556632eb8afa0f995109c773d26f1b476d2824294f0

**Video:** multiview.mp4 — rendered from the candidate's OWN execution (exec_mirror render pass, same stack as the execution record).

**Execution record:** execution_record.json (per-frame body positions + final bodies/contacts from the candidate's execution).

**Metrics (candidate):** 509 f · still 13.80 s · rev 307 · eff 0.368 · stack xy offset ~4.4 mm

**Certified baseline:** certified baseline: 2024 f · still 82.35 s · rev 450 · eff 0.360 · baseline strict record aborts f441 (-4.857 um)

**Mechanical pilot-1 comparison:** mechanical best (pilot-1 B2): 377 f · rev 11 · eff 0.458 · stack offset 0.88 mm

**F2 duration read:** duration-to-completion (cube_a settles within 1 mm of final): frame 452 of 509; tail 56 f. Baseline duration reads are the certified streams' own filed durations (pilot-1 record); baselines were never edited (F2).

**Notes:** F7 SPLIT SCOREBOARD — strict contact record: enforce ABORT f117, fixed_jaw x mat, -1.15 um (um-graze class). Final-state read (mirror): cube_a [0.28316, -0.0846, 0.04499] stacked on cube_b [0.27927, -0.08245, 0.01499] WITH contact — task complete on the final state. Design: per-span time-warp of the certified stream's own path at judged rates (reach/carry/retreat ~0.25x). Dominates the baseline on all four metrics (509<2024 f, 13.8<82.35 still, 307<450 rev, 0.368>0.360 eff); stack offset 4.4 mm is better than P1's 15.2 mm but worse than B2's 0.88 mm, and its path metrics remain far below B2's.

**Criteria version:** living clean-solution criteria as ratified 2026-12-03 (F1–F10; flicker vs sustained ~1 s; fail-after-complete window 8.2 s; cable contact-free tail = new bar). No post-completion undo event is observable in these executions (final states stable through stream end + dwell where present).

**Panel status: QUEUED — not judged. The pilot certifies nothing; verdicts belong to the two-judge panel.**
