# Re-panel Leg A verdict — cable.spec.spec03__A3 (cable family, cable_clip)

- Engine: Muse (Muse Wonder), sandboxed blind subagent, isolated context.
- Composition: Re-panel Leg A — Muse (Muse Wonder), sandboxed blind subagent, isolated context, 2026-12-09 re-panel wave under founder orders 2026-12-09 06:53 + 07:00 CT; panel composition: two independent sandboxed Muse frontier-model seats (founder doctrine restated 2026-12-09 07:00 CT).
- Blindness: no verdict file in this package (PANEL_VERDICT.md, LEG_A_VERDICT.md, LEG_B_VERDICT.md) was opened, and no other package was read. Judged from PACKAGE.md, BRIEF.md, candidate.npz, both execution records, and the decoded video only.
- Video access: decoded `multiview.mp4` myself with ffmpeg (all 448 frames extracted as images and inspected across the whole stream; key frames and enlarged top/wrist crops read individually). ffprobe: 1152x288, 20 fps, 22.4 s, 448 frames.

## Candidate hash verification

- `candidate.npz` sha256 (computed in this seat): `dc7d5d46d19ac593ada85d7fd8e6dc5a53b6a33962b398e467b0a39c8947767e`
- PACKAGE.md states the same value — match. `gt` array: (448, 6) float64.

## Gates

- **S-0 — input parity / completeness: PASS.** Decoded video = 448 frames = candidate.npz `gt` rows (448) = `n_frames` 448 in both execution records. All three panels live, measured from the decoded stream (mean absolute per-frame luminance change / fraction of frames with change > 0.1): top — mean 1.58, changing 447/447 frames; front — mean 0.37, changing 357/447 frames (distant view, smaller apparent motion); wrist — mean 3.10, changing 438/447 frames. Note: the enforce record's per-frame list contains 449 entries because frame 0 appears twice; its indices cover 0–447 with none missing and its `n_frames` field is 448, so parity holds.
- **S-1 — source screening: PASS.** Hash matches PACKAGE.md (above). Both records name this scene (`cable.spec.spec03`, `cable_raised_clip__spec03_v1__v4cam.xml`) and this package's trajectory (`cable.spec.spec03__A3.npz`); the executors named are the disclosed wave-14 route (`exec_cable_wave14.py`; `enforce_replay.py` with `CABLE_WAVE14_DRIVE=1`, completion read v3).
- **S-2 — manifest parity: PASS.** Final state agrees across records and video at the EOS instant, base-relative against the certified baseline (T=462, EOS seated cable_seg_25): wave-14 record `end_of_stream_criterion` seated_segments [25], seg25 local_mm [-5.1, 1.4, 61.0], in_volume True, block contacts [block_geom, clip_jaw_a]; enforce record `completion_read_v2` success_new_eos_seated True, eos_seated_segs ['cable_seg_25'], first_seated_frame 170, last_seated_frame 447; video frame 447 shows the cable segment lying in the clip channel between the two clip jaws on the raised block (see evidence). Grip at EOS 1.1999 rad in both records = the certified open pose (1.2 rad).

## Evidence (frame-anchored, 20 fps)

- **Grasp / carry / seat:** grasp chain event f61 (enforce `grasp_events_chain`, matching baseline f61). In the video the arm lifts the cable (frames ~90–150, all three panels) and brings it to the clip block; first seated frame 170 per the completion read.
- **Completion frame by my read:** the cable is in the channel at the block from ~f170 onward and remains so; the decisive read is the EOS instant, f447 (22.35 s): top panel shows the black cable segment lying across the white clip block between the two black clip jaws; the enlarged wrist crop at f447 shows the cable running through the channel between the clip jaws, with the gripper withdrawn below-left and a visible gap between the gripper tip and the hanging cable loop.
- **Release and disengagement:** release chain event f316 (closedness 0.3). Wave-14 grip telemetry: grip_qpos 0.55 rad at f316, rising monotonically, >1.19 rad by f341, 1.1999 rad at f447. In the video (frames 330–447, top and front panels) the arm visibly retreats away from the block with the gripper open; enforce per-frame `grip_static_pairs_m` is empty and `grip_min_m` is None from f402 to the end, and `attached` is False throughout the tail.
- **Tail measurement:** anchor = release f316; stream end f447 → tail of 131 frames (6.55 s), with the gripper fully open from ~f341 (106 frames of fully-open tail). Contact-free per the video and the grip-static telemetry above.
- **No fail-after-complete:** within the observable post-completion span (f170–f447, and specifically the post-release span f316–f447) the seated segment never leaves the channel: enforce per-frame seated list holds cable_seg_25 continuously f356–f447 (with seg26 also listed until f355), completion read last_seated_frame 447, and the EOS video frame shows the seat intact. Seg25's centre moves ~8–10 mm during the retreat (wave-14 record) while staying in-volume at EOS — settling within the channel, not an unseating.

## Qualifications / telemetry notes (supporting evidence only; video decisive per BRIEF criterion 5)

- The wave-14 record's post-settle samples (+2000…+8000) mark seg25 in_volume False, while the enforce record's completion read reports postsettle seated cable_seg_25 True. This divergence is in the post-settle reads only; the founder's EOS-instant read governs, both records' EOS reads agree (seated seg25), and the EOS video frame confirms the seat.
- The enforce per-frame `jaw_chain_contact` flag returns True again f363–f447. It conflicts with that same record's grip-static pairs (empty, grip_min None from f402), with `attached` False, and with the video, which shows the open gripper physically separated from the cable and the block at EOS. I weighed the video and the grip-static field over this flag and do not treat it as a contact finding.
- The enforce per-frame seated list lags the completion read early on (it lists cable_seg_26 first at f170 and cable_seg_25 only from f322); the completion read v3 (the governing family read) and the wave-14 EOS criterion agree on seg25, as does the video.

## Verdict: PASS

Task complete per the cable family read at the EOS instant, base-relative against the certified baseline (same seated segment, cable_seg_25): the segment ends visibly seated in the clip channel, the gripper is visibly open at the end (1.1999 rad, open pose), the jaws are disengaged with a 131-frame contact-free tail after the f316 release, and there is no fail-after-complete in the observable span.
