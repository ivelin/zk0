# eye.spec.spec00.texvar1__Y5D — frontier-model smoother pilot 2 (2026-12-03)

**Task:** Place the carton into the basket (eye_drops_to_basket, spec00, texvar1). DWELL VARIANT of Y5 (+12 f).

**Candidate stream:** candidate.npz · sha256 e86b0a65c408c34f5d645c8933560fa190823b1021f5ffbf9184a89285699913

**Video:** multiview.mp4 — rendered from the candidate's OWN execution (exec_mirror render pass, same stack as the execution record).

**Execution record:** execution_record.json (per-frame body positions + final bodies/contacts from the candidate's execution).

**Metrics (candidate):** 577 f (565 + 12 dwell) · still 4.45 s · rev 37 · eff 0.255

**Certified baseline:** certified baseline: 695 f · still 6.45 s · rev 27 · eff 0.255

**Mechanical pilot-1 comparison:** mechanical best (pilot-1 B): 565 f · rev 10 · eff 0.348

**F2 duration read:** duration-to-completion: frame 474 (unchanged); tail 102 f incl. dwell. Baseline duration reads are the certified streams' own filed durations (pilot-1 record); baselines were never edited (F2).

**Notes:** F3 dwell read: final carton [0.18021, 0.1415, 0.0151] — identical to Y5; zero measured drift during the dwell.

**Criteria version:** living clean-solution criteria as ratified 2026-12-03 (F1–F10; flicker vs sustained ~1 s; fail-after-complete window 8.2 s; cable contact-free tail = new bar). No post-completion undo event is observable in these executions (final states stable through stream end + dwell where present).

**Panel status: QUEUED — not judged. The pilot certifies nothing; verdicts belong to the two-judge panel.**
