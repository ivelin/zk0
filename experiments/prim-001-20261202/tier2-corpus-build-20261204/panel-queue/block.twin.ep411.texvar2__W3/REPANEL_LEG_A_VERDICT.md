# Re-panel Leg A verdict — block.twin.ep411.texvar2__W3

**Verdict: PASS**

**Composition:** Re-panel Leg A — Muse (Muse Wonder), sandboxed blind subagent, isolated context, 2026-12-09 re-panel wave under founder orders 2026-12-09 06:53 + 07:00 CT; panel composition: two independent sandboxed Muse frontier-model seats (founder doctrine restated 2026-12-09 07:00 CT).

**Task:** Stack cube_b onto cube_a (block_stack; episode 411 twin, texvar2).

**How judged:** Blind — no prior verdict file in the package was opened. I decoded
`multiview.mp4` myself with ffmpeg (498 PNG frames, 1152×288, three 384-px panels:
top | front | wrist, 20 fps, 24.9 s), computed per-panel frame-to-frame change over
the whole stream, viewed frame-anchored stills across the episode, and read the full
physics telemetry in `execution_record.json` (mirror) and
`execution_record_enforce.json` (enforce/certification).

## Candidate hash (S-1 anchor)

- `candidate.npz` sha256 computed: `4df9631ff0a24ce1262d16be61ee894947eb1bef43cced194d1c910f07a672f3`
- PACKAGE.md states the same value — **match**.

## Gates

- **S-0 — input parity / completeness: PASS.** Video = 498 frames (ffprobe
  `nb_frames=498`, duration 24.9 s at 20 fps) = `candidate.npz` gt rows (498×6) =
  `n_frames` 498 in both records. All three camera panels live across the whole
  stream by decoded-frame differencing: top panel changes on 471 frames, front on
  477, wrist on 462 (first changes at frames 1 / 1 / 36 respectively; every panel
  still changing at frame 497 during the retreat).
- **S-1 — source screening / record integrity: PASS.** Hash matches (above). Both
  records name the same scene
  (`block_stack__ep411_v4__texvar2__v4cam.xml`) and the same trajectory
  (`block.twin.ep411.texvar2__W3.npz`). Enforce record: `weld_reachable` false,
  `weld_ever_active` false, `enforcement_fault` null, `aborted` false,
  `alarm_fired` false, `grip_channel_ok` true in both records.
- **S-2 — video–record agreement: PASS.** Final cube_b position is identical in the
  mirror record, the enforce record, and the enforce final evaluation:
  [0.23957, 0.03103, 0.04499], with cube_a at [0.23931, 0.02968, 0.01499]. The
  enforce final checks read: `within_inset_footprint` true, `contact_with_lower`
  true, `no_other_support_contact` true, upper contacts = [cube_a] only,
  `sim_success_criteria_read` TRUE (supporting evidence only). The video's final
  frames show exactly this state: cube_b resting squarely on cube_a.

## Frame-anchored video evidence (decoded stream, frame = video frame index)

- **Frame 0:** cube_b (purple) on the table at the left, cube_a (green) separate at
  centre, gripper open and away — task not yet started.
- **Frame ~283:** grasp — enforce record logs `grasp_contact_true` at frame 283;
  mirror telemetry shows the gripper closing on cube_b and cube_b beginning to move.
- **Frame 350:** cube_b held in the closed gripper, airborne in transport toward
  cube_a (front panel: purple cube in the jaws above the table; wrist panel: cube_b
  gripped, cube_a visible ahead).
- **Frame 440:** cube_b lowered onto cube_a — front panel shows the purple cube
  seated on the green cube with the jaws still around it; telemetry cube_b
  z ≈ 0.0507 descending to its seat.
- **Completion frame (my read): ~457–460.** Mirror telemetry: cube_b's last motion
  is at frame 456; from frame 460 onward cube_b is stationary at its final position
  [0.23957, 0.03103, 0.04499] for the remaining 38 frames.
- **Release anchor: frame 461.** Enforce record logs the `release` grasp event at
  frame 461 (closedness 0.2228) and `attached` flips to false at frame 461 and stays
  false. Mirror grip channel opens from ~0.50 rad (holding) at frame 460 to
  1.4476 rad at frame 497, essentially the stream maximum (1.4498).
- **Frame 461 (viewed):** front panel shows the gripper jaws open and clear above
  the completed stack (purple on green); wrist panel shows the open jaw beside the
  stack, no longer touching cube_b.
- **Frame 497 / EOS instant (viewed):** arm fully retreated up and away; gripper
  **visibly open**; the stack stands untouched — cube_b on cube_a — in all three
  panels. This is the state at the end-of-stream instant (founder EOS-instant read,
  2026-12-05).

## Criteria (F1–F10, ratified 2026-12-03; founder reads 2026-12-05)

- **Task complete:** Yes — cube_b ends stacked on cube_a, in the video and in both
  records.
- **Clean disengagement / contact-free tail:** Yes. Tail = release frame 461 →
  stream end 497 = **36 frames ≈ 1.8 s** of contact-free tail, during which the
  gripper opens fully and the arm retreats (enforce `site_z` rises 0.055 → 0.117)
  while cube_b does not move at all.
- **No fail-after-complete:** None in the observable post-completion span. The
  observable tail (1.8 s) is shorter than the 8.2 s reference window; judged on
  what is observable, per the brief — cube_b is perfectly stationary and the stack
  undisturbed from completion to EOS.
- **Retention, base-relative (2026-12-05):** The candidate's final cube_b position
  is **identical** to the certified baseline's final cube_b position
  [0.23957, 0.03103, 0.04499] — retention is exact against the baseline, not merely
  within any absolute volume.
- **F1 / smoothness:** Candidate 498 frames vs baseline 501 frames (shorter);
  PACKAGE.md metrics (still 5.50 s vs 5.70 s, rev 24 both, eff 0.262 both) and the
  smooth single transport arc visible in the video support a clean, non-jerky run.
- **Gripper visibly open at the end:** Yes — required limb established in the front
  and wrist panels at frames 461 and 497, corroborated by the grip telemetry.

**Qualification:** Only the observable 1.8 s post-release tail exists in this
stream (the stream ends at frame 497); the no-fail-after-complete judgment covers
that full observable span, in which nothing disturbs the stack.
