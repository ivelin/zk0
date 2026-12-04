# eye.spec.spec00.texvar1__Y5 — frontier-model smoother pilot 2 (2026-12-03)

**Task:** Place the carton into the basket (eye_drops_to_basket, spec00, texvar1).

**Candidate stream:** candidate.npz · sha256 0bbc4902b706dc16338ae8a3b2e85a6950a479d674cb15cb90be6d522791bc34

**Video:** multiview.mp4 — rendered from the candidate's OWN execution (exec_mirror render pass, same stack as the execution record).

**Execution record:** execution_record.json (per-frame body positions + final bodies/contacts from the candidate's execution).

**Metrics (candidate):** 565 f · still 3.85 s · rev 37 · eff 0.255

**Certified baseline:** certified baseline: 695 f · still 6.45 s · rev 27 · eff 0.255

**Mechanical pilot-1 comparison:** mechanical best (pilot-1 B): 565 f · still 0 · rev 10 · eff 0.348

**F2 duration read:** duration-to-completion: frame 474 of 565; tail 90 f. Baseline duration reads are the certified streams' own filed durations (pilot-1 record); baselines were never edited (F2).

**Notes:** Design: per-span time-warp — mechanical B's exact timing budgets imposed on the certified stream's own path (the controlled timing-vs-path attribution). Completes, shorter than baseline, still-time down (3.85 vs 6.45), efficiency tied — but reversals REGRESS (37 vs 27 baseline): the warp's resampling of the hint path adds direction changes. NOT a Pareto improvement over the baseline; packaged as the second distinct eye completer with that read stated plainly. The panel judges the video; the telemetry read is mixed.

**Criteria version:** living clean-solution criteria as ratified 2026-12-03 (F1–F10; flicker vs sustained ~1 s; fail-after-complete window 8.2 s; cable contact-free tail = new bar). No post-completion undo event is observable in these executions (final states stable through stream end + dwell where present).

**Panel status: QUEUED — not judged. The pilot certifies nothing; verdicts belong to the two-judge panel.**
