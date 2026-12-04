# block.spec.spec03.texvar1__P5D — frontier-model smoother pilot 2 (2026-12-03)

**Task:** Stack cube_a onto cube_b (block_stack, spec03, texvar1). DWELL VARIANT of P5 (+12 f). MIRROR-CERTIFIED SCENE (F7 label).

**Candidate stream:** candidate.npz · sha256 f2170f0800f78791be89f596113a58aa5f381c36355dd5078fe720f30963cfc7

**Video:** multiview.mp4 — rendered from the candidate's OWN execution (exec_mirror render pass, same stack as the execution record).

**Execution record:** execution_record.json (per-frame body positions + final bodies/contacts from the candidate's execution).

**Metrics (candidate):** 521 f (509 + 12 dwell) · still 14.40 s · rev 307 · eff 0.368

**Certified baseline:** certified baseline: 2024 f · still 82.35 s · rev 450 · eff 0.360

**Mechanical pilot-1 comparison:** mechanical best (pilot-1 B2): 377 f · rev 11 · eff 0.458 · offset 0.88 mm

**F2 duration read:** duration-to-completion: frame 452 (unchanged); tail 68 f incl. dwell. Baseline duration reads are the certified streams' own filed durations (pilot-1 record); baselines were never edited (F2).

**Notes:** F7: strict record as P5 (shared prefix). F3 dwell read: final cube_a [0.28316, -0.0846, 0.04499] — identical to P5; zero measured drift during the dwell; stack intact with contact.

**Criteria version:** living clean-solution criteria as ratified 2026-12-03 (F1–F10; flicker vs sustained ~1 s; fail-after-complete window 8.2 s; cable contact-free tail = new bar). No post-completion undo event is observable in these executions (final states stable through stream end + dwell where present).

**Panel status: QUEUED — not judged. The pilot certifies nothing; verdicts belong to the two-judge panel.**
