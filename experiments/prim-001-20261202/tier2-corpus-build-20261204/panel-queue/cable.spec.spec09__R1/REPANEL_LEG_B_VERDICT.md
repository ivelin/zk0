# Re-panel Leg B verdict — cable.spec.spec09__R1 (cable_clip, epi 9, cable_seg_25)

Engine: Muse (Muse Wonder), as reported by this runtime.
Composition: Re-panel Leg B — Muse (Muse Wonder), sandboxed blind subagent, isolated context, 2026-12-09 re-panel wave under founder orders 2026-12-09 06:53 + 07:00 CT; panel composition: two independent sandboxed Muse frontier-model seats (founder doctrine restated 2026-12-09 07:00 CT).

Blindness: I did not open PANEL_VERDICT.md, LEG_A_VERDICT.md, LEG_B_VERDICT.md, or any other package's files. Judged only from PACKAGE.md, BRIEF.md, the two execution records, candidate.npz, and the decoded video in this folder.

Video access: decoded `multiview.mp4` myself with ffmpeg (ffprobe: h264, 1152x288, 20 fps, 511 frames, 25.55 s) to individual frames and inspected the full three-camera stream (top | front | wrist) across the whole episode, with enlarged panel crops at frames 300, 400, 441, 449, 460, 480, 500 and 510/511. The folder's frames-main/ and frames-tail/ stills were not used as a substitute.

## Verdict:
FAIL

The cable is seated at EOS, and the gripper does open fully — but the jaws never disengage and there is no contact-free tail. The ending primitive (release + retreat) is only half executed: the grip opens in place, the arm does not retreat, and the gripper remains in contact at the clip block through the last frame. This is a plain FAIL on the clean-disengagement limb, not FAIL-AFTER-COMPLETE: the seating itself is never undone (seg_25 is still seated at EOS and post-settle).

## Gates

- **S-0 — input parity / completeness: PASS.** Decoded video = 511 frames = candidate.npz `gt` rows (511, 6) = `n_frames` 511 in both execution records (frame indices 0–510). All three panels live, measured from the decoded frames: mean per-frame absolute change top 1.332 / front 0.359 / wrist 2.724, with change (>0.05) on 510 / 506 / 502 of 510 frame transitions respectively.
- **S-1 — source screening: PASS.** sha256 of candidate.npz verified by me: `7419e4ab292832c6f0d47210210748ddfa69774ea33c8991b5887efd198a1bc6`, exactly matching PACKAGE.md / BRIEF.md. Both records name this scene (`cable.spec.spec09`, `cable_raised_clip__spec09_v1__v4cam.xml`) and this trajectory (`cable.spec.spec09__R1.npz`); executors are the disclosed wave-14 route (`exec_cable_wave14.py` family semantics; `enforce_replay.py` with `CABLE_WAVE14_DRIVE=1`). Minor note, not a gate failure: the enforce record's `frames` list contains 512 entries because frame 0 appears twice; its `n_frames` field is 511 and indices run 0–510.
- **S-2 — manifest parity: PASS (on the seated final state the gate defines).** execution_record.json EOS criterion: seated [25], seg_25 local [3.9, −2.7, 68.6] mm, in_volume true, contact clip_jaw_b; enforce `completion_read_v2`: EOS seated [cable_seg_25, cable_seg_26], success_new_eos_seated true, post-settle seated likewise; the video's final frames show the black cable lying in the clip channel on the white raised block, consistent with both. Base-relative (EOS-instant read, founder 2026-12-05): the baseline (T=572) seated cable_seg_25 at EOS; this candidate seats at least that same segment at EOS, so the completion limb itself is met.

## Evidence

- **Completion:** grasp f58 (enforce `grasp_events_chain`, grasp_contact_true_chain; grip in the wave-14 record closes from ~1.20 rad to ≈0 by f70 and the cable is lifted/carried). Seated from f174 (enforce `first_seated_frame` 174) continuously to f510 (`last_seated_frame` 510, 315 frames with a seated segment). Video: by f175 the arm is over the white clip block with the cable at the channel; from ~f300 onward (crops at 300/400) the cable lies in the channel on the block in top and front views and stays there through EOS.
- **Gripper open at EOS — met:** wave-14 record grip_qpos rises from 0.0005 rad (holding) through the release ramp (≈0.26 rad at f430, 0.7443 at f448) to 1.1997 rad at EOS, against the certified open pose of 1.2 rad in BRIEF.md. Wrist panel at f449 shows the moving jaw swung visibly clear to the right of the cable — the gripper does open and release (enforce release event f448).
- **Disengagement / contact-free tail — FAILED, decisive:**
  - No retreat: from release f448 to EOS f510 the arm barely moves — arm_qpos changes <0.5° in every joint (e.g. joint 2: 18.55° → 18.15°), and enforce `site_z` goes 0.0606 → 0.0612 m (≈0.6 mm). The tail is the gripper opening in place, not a retreat.
  - Contact never breaks in the enforce telemetry: `jaw_chain_contact` is true at every tail frame I sampled (440, 447, 448, 455, 470, 490, 510), and `grip_static_pairs_m` for `block_geom` is negative at every one of those frames (−0.00019 m through the release, −0.00011 m at f510) — the gripper is still in contact with the clip block at EOS.
  - Video agrees: enlarged crops at f449, f480 and f511 are near-identical in arm placement — in the front panel the gripper tip remains down at the top of the white clip block through the last frame, and in the wrist panel the black cable still arcs across the yellow jaw structure at f480/f511, with no separation gap developing after f449. No frame in the tail shows the jaws clear of the cable/block.
- **Tail measurement:** anchor = release f448 (enforce chain release event; grip opening ramp crosses it). Tail = f448 → f510 = 62 frames (3.1 s at 20 fps) — the full observable post-release span, and contact persists for all of it.
- **No fail-after-complete (seating limb):** within the observable post-seating span f174–f510 the cable never leaves the channel; seg_25 remains in-volume at EOS and in all post-settle samples (+2000…+8000) in execution_record.json. The failure is the disengagement limb of the ending, not a later undoing of the seat.

## Qualification

The enforce record's servo-mode `final_eval_instrumentation` (`cable_seated_in_clip_closed: False`, based on its own final object set) conflicts with its own wave-14 `completion_read_v2` and with the wave-14 executor record; per BRIEF.md the completion read of record is the wave-14 / completion_read_v2 read and the decoded video is decisive — both support the seat, so I did not treat that instrumentation flag as deciding completion. It does not affect the verdict, which rests on the disengagement failure visible in the video and corroborated by the enforce tail telemetry.
