# eye.spec.spec00.texvar1__Y1D — frontier-model smoother pilot 2 (2026-12-03)

**Task:** Place the carton into the basket (eye_drops_to_basket, spec00, texvar1). DWELL VARIANT of Y1 (+12 f).

**Candidate stream:** candidate.npz · sha256 f820474d06c846156be534c294b8055b16797e477427cd1e43ee655b573b3f06

**Video:** multiview.mp4 — rendered from the candidate's OWN execution (exec_mirror render pass, same stack as the execution record).

**Execution record:** execution_record.json (per-frame body positions + final bodies/contacts from the candidate's execution).

**Metrics (candidate):** 577 f (565 + 12 dwell) · still 0.65 s · rev 22 · eff 0.295

**Certified baseline:** certified baseline: 695 f · still 6.45 s · rev 27 · eff 0.255

**Mechanical pilot-1 comparison:** mechanical best (pilot-1 B): 565 f · rev 10 · eff 0.348

**F2 duration read:** duration-to-completion: frame 463 (unchanged); tail 113 f incl. dwell. Baseline duration reads are the certified streams' own filed durations (pilot-1 record); baselines were never edited (F2).

**Notes:** F3 dwell read: final carton [0.18428, 0.14226, 0.0151] — identical to Y1; zero measured drift during the dwell.

**Criteria version:** living clean-solution criteria as ratified 2026-12-03 (F1–F10; flicker vs sustained ~1 s; fail-after-complete window 8.2 s; cable contact-free tail = new bar). No post-completion undo event is observable in these executions (final states stable through stream end + dwell where present).

**Panel status: QUEUED — not judged. The pilot certifies nothing; verdicts belong to the two-judge panel.**
