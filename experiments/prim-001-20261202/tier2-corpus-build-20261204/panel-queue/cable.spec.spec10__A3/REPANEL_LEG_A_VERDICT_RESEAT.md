# Re-panel Leg A (re-seat) verdict — cable.spec.spec10__A3

Composition: Re-panel Leg A (re-seat) — Muse (Muse Wonder), sandboxed blind subagent, isolated context, 2026-12-09 re-panel wave under founder orders 2026-12-09 06:53 + 07:00 CT; panel composition: two independent sandboxed Muse frontier-model seats (founder doctrine restated 2026-12-09 07:00 CT).

Engine: Muse Wonder (as reported by this runtime). Judged blind — no prior verdict file in this package was opened.

Video access: decoded `multiview.mp4` myself with ffmpeg 8.1.2 (full stream extracted to JPEG frames, 574 frames, 1152x288, 20 fps) and inspected frames across the whole episode in all three panels (top | front | wrist), plus full physics telemetry in both execution records.

Candidate hash verified: `sha256sum candidate.npz` = 9567b02a78c27b8f456826e69373ccc964c3e50894f7c6947d5c78e1e7cc7395 — matches PACKAGE.md exactly.

## Gates

- **S-0 — input parity / completeness: PASS.** Decoded video = 574 frames = candidate.npz `gt` rows (574,6) = `n_frames` 574 in both execution records. All three panels live across the whole stream, measured from the decoded frames: mean per-frame absolute change top 1.312 / front 0.356 / wrist 2.975; frames with change 573/573 (top), 573/573 (front), 570/573 (wrist). (Note: the enforce record's `frames` array carries one duplicated frame-0 entry, 575 entries spanning fields 0–573; its `n_frames` field is 574 and matches. Noted, not a parity failure under the gate as defined.)
- **S-1 — source screening: PASS.** Hash matches PACKAGE.md (above). Both records name this scene (cable.spec.spec10, `cable_raised_clip__spec10_v1__v4cam.xml`) and this package's trajectory (`cable.spec.spec10__A3.npz`); executors are the disclosed wave-14 route (`exec_cable_wave14.py`, enforce_replay probe + wave-14 drive semantics per PACKAGE.md/BRIEF.md).
- **S-2 — manifest parity: PASS with a noted executor difference.** Enforce `completion_read_v2`: attach TRUE, EOS seated `cable_seg_25`, `cable_seg_26`, first seated f189, last seated f573, one grasp f57, one release f437. The wave-14 executor's own EOS criterion lists seated_segments [25] with seg25 in_volume True (local [5.5, -0.1, 60.4] mm, contacts clip_jaw_a + clip_jaw_b); seg26 is read in_volume False by that executor but seated by the enforce read, with final body positions for seg25/seg26 immediately adjacent at the clip block ([0.2968, -0.0495, 0.0630] / [0.2981, -0.0629, 0.0579] vs block [0.2993, -0.0614, 0]). The family criterion requires at least one seated segment at EOS — seg25 satisfies it under both executors' reads — and the video (decisive) shows the cable seated in the clip channel on the raised block at EOS, matching the certified baseline (T=588, seated cable_seg_25 + cable_seg_26).

## Evidence (frame-anchored, decoded video + telemetry)

- Grasp f57 (record grasp_contact_true_chain, closedness 0.8372); cable carried to the raised clip block; first seated frame f189 (enforce record), frame 189 in all three panels shows the gripper at the block placing the cable.
- Release f437 (enforce grasp_events_chain, closedness 0.2786). Grip telemetry (execution_record.json): grip_qpos 0.4119 rad at f430 → 0.7067 at f437 → 1.1553 at f450 → 1.1997 at f500 → **1.1998 rad at EOS f573**, the certified open pose (1.2 rad).
- Disengagement / tail: enforce `jaw_chain_contact` is False for f461–f513, and in the decoded video from ~f462 onward the gripper is visibly open and retreated away from the block in the front and top panels (frames 461, 514, 549, 573 inspected), while the black cable stays seated on the white clip block. Tail measured from disengagement anchor f461 to EOS f573 = **112 frames (~5.6 s at 20 fps)**; from release f437 to EOS = 136 frames. (The enforce bool flips True again f514–f573 while `grip_min_m` there is positive and rising, 0.0038→0.0075 m, and the video shows the jaws clear of the cable — per BRIEF rule 5 the decoded video is decisive for release and the tail, and it shows no jaw–cable contact in that span.)
- Gripper visibly open at the end: final frame (f573) — top panel shows the open, pointed gripper held away from the block; front panel shows the arm retreated with the cable remaining in the clip on the block; wrist panel shows the seated cable loop on the block with the gripper clear. Final contacts in execution_record.json are only cable↔clip_block (segs 25/26); `attached` False at EOS in the enforce record.
- No fail-after-complete: in the observable post-completion span f437–f573, the enforce record shows at least one seated segment on every frame (no empty-seated frames), seated set at EOS is cable_seg_25 + cable_seg_26, and seg25 drifts only ~6.3 mm between f437 and f573 while remaining seated. A pre-release seated-read gap (f325–f371, during manipulation, before completion) is not post-completion and does not bear on this limb.

## Verdict: PASS

Task complete per the cable family read at the EOS instant, base-relative against the certified baseline (seg25 seated under both executors, seg26 seated under the enforce route-of-record read — matching the baseline's seated pair); gripper visibly open at EOS (1.1998 rad, certified open pose); jaws disengaged with a contact-free tail of 112 frames from disengagement (136 from release); no fail-after-complete in the f437–f573 post-completion span.
