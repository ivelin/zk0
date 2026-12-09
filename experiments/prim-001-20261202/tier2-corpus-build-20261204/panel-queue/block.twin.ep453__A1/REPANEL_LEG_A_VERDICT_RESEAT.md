# Re-panel Leg A (re-seat) verdict — block.twin.ep453__A1

**Verdict: PASS**

Composition: Re-panel Leg A (re-seat) — Muse (Muse Wonder), sandboxed blind subagent, isolated context, 2026-12-09 re-panel wave under founder orders 2026-12-09 06:53 + 07:00 CT; panel composition: two independent sandboxed Muse frontier-model seats (founder doctrine restated 2026-12-09 07:00 CT).

Engine: Muse Wonder (as reported by this runtime). Blind: no verdict-named file in the package folder was opened; judgment is from PACKAGE.md, BRIEF_LEG_A.md, both execution records, candidate.npz, and the video decoded by this seat.

Task: stack cube_b onto cube_a (block_stack, episode 453 twin).

## How the video was accessed

This seat decoded `multiview.mp4` itself with ffmpeg (all 357 frames extracted as images and inspected; per-frame panel-motion computed over the full decoded stream), and viewed frame-anchored images across the whole episode (frames 0, 177, 300, 328, 335, 356, plus the full-stream motion census). The folder's frames-main/ and frames-tail/ sets were not used as a substitute for the decoded stream.

## Candidate hash (S-1 verification)

- `sha256sum candidate.npz` = `ea8d4d0d829c08078ba20babb9c4ee33fad1b7d7720a0f3f12c305eb2c311787`
- PACKAGE.md states the same value, character for character. **Match.**

## Gates

- **S-0 — input parity / completeness: PASS.** Video: ffprobe reads 357 frames, 1152×288, 20 fps, 17.85 s. candidate.npz `gt` = (357, 6). Both records state `n_frames` = 357; the mirror record's per-frame list is 357 entries (frames 0–356). All three camera panels are live across the full stream by this seat's decoded-frame census: mean absolute per-frame greyscale change top / front / wrist = 0.381 / 1.366 / 1.770, with change > 0.1 in 81.5% / 91.6% / 91.9% of consecutive steps respectively — no dead panel. Qualification noted, not a failure: the enforce record's per-frame list contains 358 entries because frame 0 appears twice (a preamble entry with empty contacts followed by the regular frame-0 entry); its unique frame ids are 0–356 = 357, matching its own `n_frames`.
- **S-1 — source screening: PASS.** Hash matches PACKAGE.md (above). Both records name the same scene (`block_stack__ep453_v2__v4cam.xml`) and the same trajectory (`block.twin.ep453__A1.npz`). Enforce record: `weld_reachable` = false, `weld_ever_active` = false, `enforcement_fault` = null, `aborted` = false, `alarm.alarm_fired` = false, `grip_channel_ok` = true.
- **S-2 — manifest parity: PASS.** Final cube_b position agrees everywhere: mirror record `final_bodies.cube_b` = [0.2554, 0.04711, 0.04499]; enforce record `final_obj_pos` = [0.2554, 0.04711, 0.04499] (full-precision `objects_final.cube_b` = [0.255404, 0.047113, 0.044988]); PACKAGE.md candidate final = [0.2554, 0.04711, 0.04499]. The final video frame shows the same state (below). Base-relative (founder ruling 2026-12-05): the candidate final differs from the certified baseline final [0.25524, 0.04709, 0.04499] by ≈0.16 mm in x and ≈0.02 mm in y, z identical — the candidate leaves cube_b where the certified baseline leaves it.

## Criteria evidence (F1–F10, EOS-instant and base-relative reads, 2026-12-05)

- **Task complete (EOS instant, frame 356 / 17.80 s):** In the front panel the green cube_b sits squarely on top of the purple cube_a, forming a two-high stack standing on the mat; the top panel shows the two cubes coincident at the stack location; the wrist panel shows green cube_b resting on purple cube_a with the arm withdrawn. Telemetry agrees: cube_b final z = 0.04499 (one cube height above cube_a's z = 0.01499), mirror `final_contacts_among_named` lists cube_a–cube_b contact, and the enforce `final_eval_instrumentation` reads `within_inset_footprint` = true, `contact_with_lower` = true, `upper_contacts` = [cube_a], `no_other_support_contact` = true, `sim_success_criteria_read` = TRUE (supporting evidence only; the video read above is decisive).
- **Completion / approach sequence seen in video:** frame 0 — both cubes separate on the mat, gripper open. Frame 177 (grasp) — gripper closed on green cube_b beside purple cube_a (enforce grasp event at frame 177, `grasp_contact_true`). Frame 300 — cube_b carried in the closed gripper directly above cube_a. Frame 328 — cube_b lowered onto cube_a, gripper still at the stack.
- **Clean disengagement / gripper visibly open at the end:** Enforce record release event at **frame 329** (`attached` true through frame 328, false from frame 329 on). Mirror grip channel opens monotonically thereafter: grip_qpos_rad 0.5899 (frame 325) → 0.8965 (329) → 1.4435 (356). Video: frame 335 shows the gripper open and clear of the stack in the front and wrist panels; frame 356 shows the gripper fully open, empty, and retreated well above/away from the stack in all three panels. **A PASS's required visible-open end state is established.**
- **Contact-free tail:** Anchor = release frame 329. Tail = frames 329–356 = 27 frames = **1.35 s** of observable post-release stream. During the tail the gripper retreats continuously (enforce `site_z` rises 0.04527 → 0.11994) with no gripper–cube contact in the video, and cube_b's recorded position is byte-identical [0.2554, 0.04711, 0.04499] on every frame 326–356.
- **No fail-after-complete:** None in the observable post-completion span. Cube_b does not move, tip, or fall on any frame from seating (≈frame 326, position already final) through EOS frame 356. Qualification stated per the brief: the observable tail (1.35 s) is shorter than the 8.2 s reference window; the verdict is judged on the observable span, as the brief directs, and within that span the stack is completely still.
- **F7 split scoreboard:** Completion judged on the final state (above). The only sub-millimetre contact readings in the records are the mirror's final cube_a–cube_b contact distances of −1 to −2 µm — that is the seated stack's own contact, not a gripper graze, and per F7 it does not fail the package. No contact or disengagement defect was seen by this seat in the video.
- **F1 / smoothness:** Candidate duration 357 frames vs certified baseline 374 frames — shorter than baseline, not longer. The decoded stream shows one continuous approach–grasp–carry–place–release–retreat motion with no visible judder, drop, or re-grasp.

## Verdict

**PASS** — cube_b ends stacked on cube_a at the EOS instant at the certified baseline's final position (base-relative read), the gripper is visibly open and retreated at the end, the 27-frame / 1.35 s post-release tail (anchor: release frame 329) is contact-free with cube_b completely stationary, and no fail-after-complete occurs in the observable span. All three gates (S-0, S-1, S-2) pass, with the enforce record's duplicate frame-0 preamble entry and the shorter-than-reference observable tail noted as qualifications, neither of which is a failure under the brief.
