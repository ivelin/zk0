# block.twin.ep411.texvar2__E5D — frontier-model smoother pilot 2 (2026-12-03)

**Task:** Stack cube_b onto cube_a (block_stack, episode 411 twin, texvar2). DWELL VARIANT of E5 (+12 f terminal dwell, actively simulated).

**Candidate stream:** candidate.npz · sha256 f4762772f04d2ab65f22eaf63ffc61b33dc0c038df73ab12ea6091e9e74d00a5

**Video:** multiview.mp4 — rendered from the candidate's OWN execution (exec_mirror render pass, same stack as the execution record).

**Execution record:** execution_record.json (per-frame body positions + final bodies/contacts from the candidate's execution).

**Metrics (candidate):** 503 f (491 + 12 dwell) · still 6.20 s · rev 24 · eff 0.262

**Certified baseline:** certified baseline: 501 f · still 5.70 s · rev 24 · eff 0.262

**Mechanical pilot-1 comparison:** no mechanical completer exists for this scene (see E5)

**F2 duration read:** duration-to-completion: frame 455 (unchanged); tail 47 f incl. the 12 f dwell. Baseline duration reads are the certified streams' own filed durations (pilot-1 record); baselines were never edited (F2).

**Notes:** F3 dwell read: final cube_b [0.23957, 0.03102, 0.04499] — identical to E5; zero measured drift during the dwell; grip state during dwell = E5's own final command (grip open, arm clear). Dwell length derivation: pilot-1 Amendment 2 (median still-run of the certified hint streams, 12 f = 0.60 s).

**Criteria version:** living clean-solution criteria as ratified 2026-12-03 (F1–F10; flicker vs sustained ~1 s; fail-after-complete window 8.2 s; cable contact-free tail = new bar). No post-completion undo event is observable in these executions (final states stable through stream end + dwell where present).

**Panel status: QUEUED — not judged. The pilot certifies nothing; verdicts belong to the two-judge panel.**
