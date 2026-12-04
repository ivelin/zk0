# block.twin.ep411.texvar2__E5 — frontier-model smoother pilot 2 (2026-12-03)

**Task:** Stack cube_b onto cube_a (block_stack, episode 411 twin, texvar2).

**Candidate stream:** candidate.npz · sha256 b48678aef6bf0215a240ef1c46331db78120bf36e8e234e3a947c67f52de4f9a

**Video:** multiview.mp4 — rendered from the candidate's OWN execution (exec_mirror render pass, same stack as the execution record).

**Execution record:** execution_record.json (per-frame body positions + final bodies/contacts from the candidate's execution).

**Metrics (candidate):** 491 f · still 5.55 s · rev 24 · eff 0.262

**Certified baseline:** certified baseline: 501 f · still 5.70 s · rev 24 · eff 0.262 · final cube_b [0.23957, 0.03102, 0.04499]

**Mechanical pilot-1 comparison:** mechanical pilot-1 attempts A/B/B2 ALL FAILED this scene (A dropped the cube mid-carry; B/B2 grazed cube_b and aborted) — no mechanical completer exists

**F2 duration read:** duration-to-completion (cube_b settles within 1 mm of final): frame 455 of 491; post-completion tail 35 f (retreat settle, part of the stream). Baseline duration reads are the certified streams' own filed durations (pilot-1 record); baselines were never edited (F2).

**Notes:** FALSIFIER PACKAGE (pre-registration §7): a frontier-model attempt completes the scene all three mechanical attempts failed. E5's design: the certified stream's timing preserved 1:1 through release; only the retreat compressed 40→30 f. The pilot's E4/E5 single-variable pair isolates the mechanism: the certified stream's initial 36-frame hold is LOAD-BEARING settle — every attempt that shortened it (pilot-1 A; pilot-2 E1–E4) lost the cube in carry at the same landing spot. Metric read per F4: E5 dominates the baseline on still-time and duration only (rev/eff tied) — a smoother SOLUTION, NOT skill evidence.

**Criteria version:** living clean-solution criteria as ratified 2026-12-03 (F1–F10; flicker vs sustained ~1 s; fail-after-complete window 8.2 s; cable contact-free tail = new bar). No post-completion undo event is observable in these executions (final states stable through stream end + dwell where present).

**Panel status: QUEUED — not judged. The pilot certifies nothing; verdicts belong to the two-judge panel.**
