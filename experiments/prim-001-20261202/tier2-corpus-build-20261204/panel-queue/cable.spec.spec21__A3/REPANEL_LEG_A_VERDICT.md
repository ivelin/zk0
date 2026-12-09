# Re-panel Leg A verdict — cable.spec.spec21__A3 (cable_clip, cable family)

Re-panel Leg A — Muse (Muse Wonder), sandboxed blind subagent, isolated context, 2026-12-09 re-panel wave under founder orders 2026-12-09 06:53 + 07:00 CT; panel composition: two independent sandboxed Muse frontier-model seats (founder doctrine restated 2026-12-09 07:00 CT).

Engine: Muse Wonder. Video access: decoded `multiview.mp4` myself with ffmpeg (ffprobe + full-stream decode to raw gray for per-panel liveness, plus frame extracts at f0, f60/61, f150, f200, f300, f400, f486, f487, f500, f520, f560, f600, f607, f623 viewed in all three panels). No verdict files were opened.

## Verdict: PASS

## Gates

- **S-0 — input parity / completeness: PASS.** Decoded video = 624 frames (1152×288, 20 fps, 31.2 s, h264) = `candidate.npz` `gt` shape (624, 6) = `n_frames` 624 in both execution records. (The enforce record's `frames` list has 625 entries because frame 0 appears twice; its `n_frames` field is 624.) All three panels live across the whole stream, measured from the decoded stream (downscaled gray, per-transition mean |diff|): top 0.915 (change on 623/623 transitions), front 0.203 (623/623), wrist 2.192 (622/623).
- **S-1 — source screening: PASS.** sha256 of `candidate.npz` verified by me: `0b5ee2d4769ad0493ea1716001098ece1cb5a8955a2891e43595537b18ae8bfb` — matches PACKAGE.md exactly. Both records name scene `cable.spec.spec21` (`cable_raised_clip__spec21_v1__v4cam.xml`) and trajectory `cable.spec.spec21__A3.npz`; executors are the disclosed wave-14 route (`exec_cable_wave14.py` family wave-14 semantics; `enforce_replay.py` certification mode, CABLE_WAVE14_DRIVE=1 per its harness_variant).
- **S-2 — manifest parity: PASS.** At the EOS instant the final state agrees on the governing family read (≥1 segment seated): wave-14 record `end_of_stream_criterion` seats cable_seg_25 in-volume (centre local [4.7, −0.5, 58.9] mm, contacts block_geom + clip_jaw_b; seg25 also in-volume at all post-settle samples +2000…+8000); enforce `completion_read_v2` seats cable_seg_25 + cable_seg_26 at EOS (`success_new_eos_seated: true`, first seated f200, last seated f623); the video at f623 shows the black cable segment seated on the white clip block in top and front panels, matching the certified baseline (T=638, EOS seated 25+26, grasp f61, release f486) base-relatively — this candidate: grasp f61, release f487, EOS seated per above. Note: the two executors differ on seg26's in-volume flag (wave-14: false; enforce v3: seated) — immaterial, since the family criterion requires at least one seated segment and both agree on seg25.

## Evidence

- **Task complete (EOS-instant, base-relative):** f0 shows the cable loose on the mat and the empty clip block. By f200 the arm is at the clip block with the cable being seated (enforce first seated frame 200). At f623 (EOS, 31.15 s) top panel: black cable segment lying in/on the white clip block at right, clear of the gripper; front panel: black cable on top of the white block; wrist panel: black cable arched over the white block. Wave-14 EOS grip_qpos 1.1998 rad vs certified open pose 1.2 rad; candidate `gt` grip channel at EOS = 68.75° (its maximum/open end).
- **Clean disengagement / contact-free tail:** anchor = release event f487 (enforce `grasp_events_chain`; the only release, after the only grasp at f61). Wave-14 grip_qpos rises 0.664 rad (f486) → 0.707 (f487) → 1.155 (f500) → 1.1997 (f550) → 1.1998 (EOS). Visually, f486 shows the gripper still down at the block holding the cable; f500 the gripper opening/lifting; f560, f600 and f623 show the arm retreated up and away, gripper visibly open and separated from the block, cable remaining seated. Wave-14 `final_contacts_among_named` lists only cable_seg_25/26 ↔ clip_block contacts — no gripper–cable contact at EOS. Tail = f487 → f623 = **136 frames (6.8 s at 20 fps)**.
- **No fail-after-complete:** observable post-completion span f487–f623 (136 frames): the cable stays seated through f560, f600 and f623 in all panels; enforce last seated frame = 623; wave-14 seg25 remains in-volume at EOS and at every post-settle sample. No unseating, drop, or re-grasp seen.
- **Smoothness:** motion in the decoded stream is continuous with no visible jump or teleport of arm or cable between the anchored frames; no metric was used to pass or fail.

## Qualification

The enforce record's per-frame `jaw_chain_contact` flag is true on some late frames (f607–f623) in that servo-drive replay; the video execution (wave-14) is decisive per the brief, and in the video the gripper at EOS is visibly separated from the seated cable, with the wave-14 record listing no gripper–cable final contact. This does not change the verdict under the governing family read.
