# eye.spec.spec00.texvar1__Y1 — frontier-model smoother pilot 2 (2026-12-03)

**Task:** Place the carton into the basket (eye_drops_to_basket, spec00, texvar1).

**Candidate stream:** candidate.npz · sha256 47b62a1203d11f379bb3eb77fe62313500fcf9932ba1a73f28100fe779c2cb8e

**Video:** multiview.mp4 — rendered from the candidate's OWN execution (exec_mirror render pass, same stack as the execution record).

**Execution record:** execution_record.json (per-frame body positions + final bodies/contacts from the candidate's execution).

**Metrics (candidate):** 565 f · still 0.0 s · rev 22 · eff 0.295

**Certified baseline:** certified baseline: 695 f · still 6.45 s · rev 27 · eff 0.255 · carton in basket

**Mechanical pilot-1 comparison:** mechanical best (pilot-1 B, min-jerk re-plan): 565 f · still 0 · rev 10 · eff 0.348

**F2 duration read:** duration-to-completion (carton settles within 1 mm of final): frame 463 of 565; tail 101 f. Baseline duration reads are the certified streams' own filed durations (pilot-1 record); baselines were never edited (F2).

**Notes:** Design: cubic-Hermite re-path through phase boundaries + segment midpoints, pass-through (Catmull-Rom) waypoint velocities, span budgets = mechanical B's. Dominates the certified baseline on all three path/still metrics; LOSES to mechanical B on reversals (22 vs 10) and efficiency (0.295 vs 0.348) — the pass-through velocities overshoot where B's zero-velocity profile does not. Per F5, carton landing orientation is not scored (drop-into-basket).

**Criteria version:** living clean-solution criteria as ratified 2026-12-03 (F1–F10; flicker vs sustained ~1 s; fail-after-complete window 8.2 s; cable contact-free tail = new bar). No post-completion undo event is observable in these executions (final states stable through stream end + dwell where present).

**Panel status: QUEUED — not judged. The pilot certifies nothing; verdicts belong to the two-judge panel.**
