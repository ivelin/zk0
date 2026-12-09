# Re-panel Leg B (re-seat) verdict — block.twin.ep411.texvar2__W3

**Task:** Stack cube_b onto cube_a (block_stack; episode 411 twin, texvar2)
**Verdict: PASS**

**Composition:** Re-panel Leg B (re-seat) — Muse (Muse Wonder), sandboxed blind subagent, isolated context, 2026-12-09 re-panel wave under founder orders 2026-12-09 06:53 + 07:00 CT; panel composition: two independent sandboxed Muse frontier-model seats (founder doctrine restated 2026-12-09 07:00 CT).

**Candidate hash verified:** candidate.npz sha256 = `4df9631ff0a24ce1262d16be61ee894947eb1bef43cced194d1c910f07a672f3` — computed by `sha256sum` in this seat and matching PACKAGE.md character-for-character. candidate.npz contains `gt` of shape (498, 6). multiview.mp4 sha256 `553fbc5840db8f34ea847d07ffc6e3047370b249c5cb00ec3f9798d18c87567b` (this seat's own measurement; no value was asserted for it in PACKAGE.md).

**Method:** This seat decoded the full multiview.mp4 itself with ffmpeg (498 frames, 1152×288, 20 fps, 24.9 s — three 384-px camera panels: top / front / wrist) and read the full physics telemetry in execution_record.json (mirror, 498 frames) and execution_record_enforce.json (enforce_replay certification mode). Judged under the living clean-solution criteria (F1–F10, ratified 2026-12-03) as referenced in the package records, with the founder's EOS-instant and base-relative retention reads (2026-12-05). No threshold or criterion was invented.

## Per-gate results

- **S-0 (three live panels, frame parity): PASS.** All three panels are live and scene-bearing in every sampled stage (start, grasp, lift, transport, placement, release, retreat, final). Frame parity: video 498 frames = candidate gt 498 rows = both records' `n_frames: 498`. (Bookkeeping note, not a parity failure: the enforce record's `frames` list carries 499 entries because frame 0 appears twice — a pre-step and a stepped entry — while its labels still run 0–497 and its `n_frames` field is 498.)
- **S-1 (hashes and record integrity): PASS.** Candidate hash matches PACKAGE.md (above). Enforce record: `aborted: False`, `enforcement_fault: None`, `weld_ever_active: False`, `grip_channel_ok: True` in both records, alarm never fired, `sim_success_criteria_read: TRUE`.
- **S-2 (video–record agreement): PASS.** What the video shows matches the records at every anchor: grasp event at frame 283 (enforce, `grasp_contact_true`, closedness 0.7547, jaw contact on cube_b); cube_b first rises above z = 0.03 at frame 310 and never falls back (minimum z after lift 0.03145, during the controlled descent to placement); release event at frame 461 (closedness 0.2228); final bodies identical in both records — cube_a [0.23931, 0.02968, 0.01499], cube_b [0.23957, 0.03103, 0.04499] — with cube_a–cube_b contact at the final state. Enforce final-eval checks: `within_inset_footprint: True`, `contact_with_lower: True`, `no_other_support_contact: True`, `face_gap_m: -0.0`, upper contacts = [cube_a] only.

## Frame-anchored evidence seen in the decoded video

- **Frame 0 (all panels):** purple cube_b on the table at the left, green cube_a separate at centre-right; gripper open and empty — matches record frame 0 (cube_b [0.08606, −0.04306, 0.015], cube_a [0.23911, 0.02957, 0.015]).
- **Frame ~309 (lift):** wrist panel shows purple cube_b gripped between the jaws and raised; front panel shows the arm lifting it clear of the table with green cube_a untouched below.
- **Frame ~399 (transport):** front panel shows cube_b held in the gripper directly above cube_a; top and wrist panels agree. Record: cube_b [0.24007, 0.0288, 0.07743] at frame 400.
- **Frame 461 (release):** front panel shows purple cube_b seated squarely on green cube_a with the jaws just opened around it; wrist panel shows the completed stack from above.
- **Frames 462–497 (tail):** the arm retreats upward and away (enforce gripper site_z rises 0.055 → 0.117 and beyond), the stack stands alone and untouched in all three panels.
- **Frame 497 (EOS instant):** purple cube_b stacked on green cube_a, standing free; the gripper is visibly open — jaws separated and empty — in the front and top panels, well clear of the stack.

## Clean-solution criteria (F1–F10 as referenced in the records)

- **Task visibly completed at the EOS instant:** YES — at frame 497 cube_b rests on cube_a at z = 0.04499 (cube_a top at 0.015 + one cube height), footprint within the lower cube per the enforce final-eval, supported only by cube_a.
- **Gripper visibly open at the end:** YES — mirror-record grip channel rises monotonically after release (0.51 rad at frame 455 → 0.99 at 462 → 1.448 rad at 497, the widest value in the episode), and the final frames show the open, empty jaws.
- **Contact-free tail after release:** YES — frames 462–497 (36 frames, 1.8 s) with `attached: False` throughout, the gripper retreating, and cube_b holding exactly one unique position across the whole tail (zero drift).
- **No fail-after-complete:** YES — cube_b never drops, tips, or shifts after placement; cube_a moves at most 0.00028 m across the entire episode.
- **Base-relative retention read (2026-12-05):** completion is read at the EOS instant against the certified baseline; PACKAGE.md records the candidate as dominating the baseline on still-time (5.50 s vs 5.70 s) and duration (498 f vs 501 f) at equal efficiency (0.262) and reversals (24) — no retention deficit, and the EOS state itself satisfies the stack criteria outright.

**Verdict: PASS.**
