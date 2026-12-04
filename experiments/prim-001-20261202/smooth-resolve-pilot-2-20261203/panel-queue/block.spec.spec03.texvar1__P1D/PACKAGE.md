# block.spec.spec03.texvar1__P1D — frontier-model smoother pilot 2 (2026-12-03)

**Task:** Stack cube_a onto cube_b (block_stack, spec03, texvar1). DWELL VARIANT of P1 (+12 f). MIRROR-CERTIFIED SCENE (F7 label).

**Candidate stream:** candidate.npz · sha256 c78e7a4fd68a31057e73c4f5e33d99fbf8fd713b25b6ddeee39adc7a10722a51

**Video:** multiview.mp4 — rendered from the candidate's OWN execution (exec_mirror render pass, same stack as the execution record).

**Execution record:** execution_record.json (per-frame body positions + final bodies/contacts from the candidate's execution).

**Metrics (candidate):** 425 f (413 + 12 dwell) · still 0.65 s · rev 26 · eff 0.429

**Certified baseline:** certified baseline: 2024 f · still 82.35 s · rev 450 · eff 0.360

**Mechanical pilot-1 comparison:** mechanical best (pilot-1 B2): 377 f · rev 11 · eff 0.458 · offset 0.88 mm

**F2 duration read:** duration-to-completion: frame 397 (unchanged); tail 27 f incl. dwell. Baseline duration reads are the certified streams' own filed durations (pilot-1 record); baselines were never edited (F2).

**Notes:** F7: strict record as P1 (the dwell appends after the stream; the f62 graze class applies to the shared prefix). F3 dwell read: final cube_a [0.29103, -0.09499, 0.04498] vs P1 [0.29015, -0.09459, 0.04498] — ~0.97 mm drift during the dwell, printed per F3; stack intact with contact; judged on this end state.

**Criteria version:** living clean-solution criteria as ratified 2026-12-03 (F1–F10; flicker vs sustained ~1 s; fail-after-complete window 8.2 s; cable contact-free tail = new bar). No post-completion undo event is observable in these executions (final states stable through stream end + dwell where present).

**Panel status: QUEUED — not judged. The pilot certifies nothing; verdicts belong to the two-judge panel.**
