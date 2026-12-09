# Re-panel Leg A verdict — cable.spec.spec20__A2 (cable family, cable_clip)

- Package: `cable.spec.spec20__A2`, scene cable.spec.spec20, task cable_clip, object cable_seg_15
- Judge engine: Muse (Muse Wonder), sandboxed blind subagent, isolated context
- Video access: direct decoded `multiview.mp4` — decoded myself with ffmpeg to 1,123 sequential frames and judged from the decoded full stream (all three panels: top | front | wrist, 1152x288, 20 fps), supplemented by frame-anchored enlargements of the decoded frames; telemetry read in full from both execution records.
- Composition: Re-panel Leg A — Muse (Muse Wonder), sandboxed blind subagent, isolated context, 2026-12-09 re-panel wave under founder orders 2026-12-09 06:53 + 07:00 CT; panel composition: two independent sandboxed Muse frontier-model seats (founder doctrine restated 2026-12-09 07:00 CT).

## Candidate hash verification

- `candidate.npz` sha256 (computed by me): `5e043f8c5abddfc21012961523e7cc7e8eb4726e1916c528779b20a5e91c1b6e`
- PACKAGE.md states the identical hash. **Match.**

## Gate results

### S-0 — input parity / completeness: PASS
- Decoded video frame count: **1,123** (ffprobe `nb_frames`=1123; my ffmpeg decode produced exactly 1,123 frames).
- `candidate.npz` `gt`: **(1123, 6)** rows.
- `execution_record.json` `n_frames` = **1123**; `execution_record_enforce.json` `n_frames` = **1123**. Parity holds.
  - Note (not a gate failure): the enforce record's `frames` list has 1,124 entries because frame 0 appears twice; its frame ids cover 0–1122 exactly, with no missing id. The wave-14 record's frame ids are exactly 0–1122.
- Panel liveness measured from my decoded frames (per-frame mean absolute change, full stream, 1,122 transitions): top panel changed on 1,106/1,122 transitions (mean |Δ| 1.119), front on 1,119/1,122 (mean |Δ| 0.373), wrist on 1,122/1,122 (mean |Δ| 2.024). All three panels live across the whole episode.

### S-1 — source screening: PASS
- Hash matches PACKAGE.md (above).
- Both records name this scene (`cable_raised_clip__spec20_v3__v4cam.xml`, cable.spec.spec20) and this package's trajectory (`cable.spec.spec20__A2.npz`).
- Executors are the disclosed wave-14 route: `exec_cable_wave14.py` (family wave-14 semantics) for the video/`execution_record.json`, and `enforce_replay.py` certification mode with `CABLE_WAVE14_DRIVE=1` wave-14 drive semantics for `execution_record_enforce.json` — exactly the route disclosed in BRIEF.md.

### S-2 — manifest parity: PASS
- `execution_record.json` end-of-stream criterion: seated segments **[15, 16]**, both `in_volume: True` at EOS (seg15 local [-1.5, 20.6, 67.4] mm; seg16 [0.7, 7.8, 61.6] mm), and still seated at all post-settle samples (+2000…+8000).
- `execution_record_enforce.json` `completion_read_v2`: `attach_new_any_chain_segment: True`, `success_new_eos_seated: True`, `eos_seated_segs: [cable_seg_15, cable_seg_16]`, first seated frame 177, last seated frame 1122; `wave14_eos_grip_qpos_rad` = 1.1998.
- Video agrees: final frames (f1040–f1122) show the black cable lying in the clip channel on the raised white clip block in the top and wrist panels, with the gripper retreated and open.
- Base-relative: the EOS seated set {cable_seg_15, cable_seg_16} is **identical to this scene's certified baseline** (T=1193, seated cable_seg_15, cable_seg_16). Grip at EOS 1.1998 rad vs the certified open pose 1.2 rad.

## Evidence (frame-anchored, from the decoded video + telemetry)

- f0 (t=0.0 s): gripper open (grip 1.2001 rad), cable lying on the mat; all three panels live.
- f58: the chain record's single grasp (`grasp_contact_true_chain`, closedness 0.8955); video shows the gripper closing on the cable.
- f120–f177: cable carried to the raised clip block; f177 is the record's first seated frame, and from ~f177 the arm is working at the clip channel in all panels.
- f250–f700: gripper at the clip block pressing/feeding the cable into the channel (wrist panel shows the black cable loop against the white block); at least one segment seated continuously apart from the brief early gap f201–f252 recorded in the enforce stream.
- f721–f722: the chain record's single release (f722, closedness 0.225). Video f740–f770: jaws visibly open, grip back to 1.2 rad by ~f770, cable remaining in the channel.
- Tail structure (disclosed, not hidden): the candidate is the baseline stream 1:1 through f721 with the tail re-timed only (PACKAGE.md). In that inherited tail the gripper returns to the clip at ~f860–f940 and closes once more on the cable at the channel (grip 0.002 rad at f920; seg15/seg16 centres shift ~10 mm; the enforce seated read is intermittently empty f891–f970 during this manipulation), then reopens (grip 1.185 rad by f960, 1.2 by f980) and retreats. Last `jaw_chain_contact` in the enforce record: **f1008**.
- Final contact-free tail — anchor **f1009** (first frame after the last jaw–chain contact) → f1122 (EOS): **114 frames ≈ 5.7 s**. Throughout f971–f1122 the enforce record shows at least one segment seated with no gap, and both segments seated at EOS. Video f1000–f1122: arm raised and retreated away from the block, jaws visibly open in the top and front panels, cable undisturbed in the channel.
- EOS instant (f1122, t=56.1 s): gripper visibly open in all three panels (grip_qpos 1.1998 rad), jaws disengaged, cable_seg_15 and cable_seg_16 seated in the clip channel per the family volume read — exactly the certified baseline's EOS seated set.

## Criteria

1. **Task complete:** Yes — at the EOS instant, per the family criterion and base-relative against the certified baseline, two cable segments (15, 16) are seated in the clip channel, visibly confirmed in the top and wrist panels.
2. **Clean disengagement:** Yes — final release/reopening completes by ~f970, last jaw–chain contact f1008, followed by a 114-frame contact-free tail (anchor f1009) with the gripper open at EOS.
3. **No fail-after-complete:** None in the observable post-completion span. The one qualification is the inherited-tail re-engagement at ~f860–f970 (a second close/push on the already-seated cable, during which the seated read flickers); after it, the cable is re-seated and is never disturbed again through EOS, and the governing EOS-instant + base-relative reads judge the state the solution leaves — both baseline segments seated, gripper open, disengaged. This is part of the certified baseline's own tail motion (candidate = baseline through f721, tail re-timed only), not a post-completion failure of the final state.
4. **Gripper visibly open at end:** Yes — visibly open in all three panels at f1122; telemetry 1.1998 rad ≈ certified open pose 1.2 rad.

## Verdict: PASS
