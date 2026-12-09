# Re-panel Leg A (re-seat 2) verdict — cable.spec.spec03__A2 (cable_clip, cable family)

- Engine: Muse (Muse Wonder), sandboxed blind subagent, isolated context.
- Composition: Re-panel Leg A (re-seat 2) — Muse (Muse Wonder), sandboxed blind subagent, isolated context, 2026-12-09 re-panel wave under founder orders 2026-12-09 06:53 + 07:00 CT; panel composition: two independent sandboxed Muse frontier-model seats (founder doctrine restated 2026-12-09 07:00 CT).
- Blindness: judged only from PACKAGE.md, BRIEF.md, candidate.npz, execution_record.json, execution_record_enforce.json and multiview.mp4 in this package folder. No verdict file in this or any other package was opened.
- Video access: decoded multiview.mp4 myself with ffmpeg (ffprobe: 1152x288, 20 fps, 441 frames, 22.05 s) to 441 PNG frames and inspected the full three-camera stream (top | front | wrist) across the whole episode, with enlarged top- and wrist-panel crops at the seating, release and tail frames. Panel-liveness and parity numbers below are computed from those decoded frames, not from stills.

## Candidate hash (verified before judging)

- `sha256sum candidate.npz` = `57429637ab9afc468c3baa732a9d09a104e9860efe7f013216d6df91461615f9` — matches PACKAGE.md / BRIEF.md exactly.

## Gates

- **S-0 — input parity / completeness: PASS.** Decoded video = 441 frames; candidate.npz `gt` = (441, 6); `n_frames` = 441 in both execution records (the enforce record's per-frame list carries 442 entries because frame 0 appears twice; unique frame indices = 441). All three panels live across the stream: mean fraction of pixels changing (>5 grey levels, frame-to-frame, averaged over all 440 transitions) — top 0.0313, front 0.0069, wrist 0.0486, all clearly nonzero.
- **S-1 — source screening: PASS.** Hash matches (above). Both records name this scene (`cable.spec.spec03`, `cable_raised_clip__spec03_v1__v4cam.xml`) and this package's trajectory (`cable.spec.spec03__A2.npz`). Executors are the disclosed route of record: `exec_cable_wave14.py` (family wave-14 semantics) for the video / execution_record.json, and `enforce_replay.py` certification mode with `CABLE_WAVE14_DRIVE=1` for execution_record_enforce.json.
- **S-2 — manifest parity: PASS.** Final state agrees across all three sources at the EOS instant, base-relative against the certified baseline (T=462, one grasp f61, one release f315, EOS seated cable_seg_25):
  - execution_record.json: `end_of_stream_criterion.seated_segments = [25]`, seg25 local [-4.8, 1.4, 61.0] mm, in_volume True, block contacts [block_geom, clip_jaw_a]; `final_bodies` cable_seg_25 [0.21949, 0.0982, 0.06308] vs clip_block [0.21657, 0.09718, 0.0]; `final_contacts_among_named` = only [cable_seg_25, clip_block] — no jaw contact at EOS in the video's own execution.
  - execution_record_enforce.json: `completion_read_v2` — attach_new_any_chain_segment True, success_new_eos_seated True, eos_seated_segs ['cable_seg_25'], first_seated_frame 170, last_seated_frame 440, one grasp f61 (grasp_contact_true_chain), one release f316.
  - Video frame 440 (EOS): cable visibly seated diagonally in the clip channel between the two black clip jaws on the white raised block, in all three panels (clearest in the wrist panel).

## Evidence from the decoded video and telemetry

- **Approach / grasp / carry:** f0 — cable lying on the mat, gripper open, clip block empty (top panel shows the two clip jaws with no cable). f100 — arm has lifted the cable clear of the mat (front and wrist panels show the cable held aloft). Telemetry agrees: grasp chain contact at f61; wave-14 grip closes to ~0.00 rad through the carry (f100–f315).
- **Seating:** first seated frame 170 per the enforce completion read; at f170 the gripper is at the clip block with the cable entering the channel (all panels). The cable remains in the channel through f250 and f315.
- **Release (anchor frame f316):** enforce chain records the single release at f316 (closedness 0.3); wave-14 grip_qpos rises 0.4708 rad (f315) → 0.5506 rad (f316) → 1.1966 rad (f350) → 1.1999 rad at EOS, i.e. the certified open pose (1.2 rad). Visually, from f316 onward the jaws open and the arm retreats from the block.
- **Tail (contact-free):** tail = f316 → f440 = **124 frames (6.2 s at 20 fps)**. At f330, f360, f400 and f440 the top panel shows the yellow gripper withdrawn to the left of the block, finger extended and empty, with a visible gap to the seated cable; the enlarged wrist-panel crop at f440 shows the seated cable looping out of the channel with the yellow jaw tip below-left and a visible gap between jaw and cable. The loose cable on the mat curves away from the gripper. The wave-14 record's only EOS contact is cable_seg_25–clip_block.
- **Gripper open at the end:** YES — visibly open/empty in the top and front panels at f440, and grip_qpos_rad_end_of_stream = 1.1999 rad (open pose 1.2 rad).
- **No fail-after-complete:** observable post-completion span f170 (first seated) → f440 (EOS), and specifically the post-release span f316 → f440: the seated segment never leaves the channel — enforce read holds seated cable_seg_25 at f350, f400 and f440 (last_seated_frame 440), and the video frames at f330/f360/f400/f440 all show the cable still seated in the channel, undisturbed by the retreating gripper.

## Qualifications (recorded, not decisive under the governing reads)

- The enforce (servo-harness) execution — a separate execution from the wave-14 video execution — flags `jaw_chain_contact` True again from f364 to f440, even though its own grip-to-block distance grows monotonically over that span (grip_min -0.0006 m at f340 → +0.0090 m at f400 → no static pair at f410+; site_z rising 0.055 → 0.080). Per BRIEF criterion 5 the decoded video is decisive for release and the tail, and in the video's own (wave-14) execution the EOS contact list contains no jaw contact; the video shows visible disengagement with a gap. I therefore do not let this cross-execution telemetry flag override the video, but I record it here for the panel record.
- Wave-14 `designated_segs` post-settle samples show seg25 in-volume at +2000 but not at +4000/+6000/+8000. Under the founder's EOS-instant read the seat is judged at the end-of-stream instant, not after settle; at EOS seg25 is in-volume and seated in both records and in the video. (The enforce record's own postsettle read also reports cable_seg_25 seated.)
- No exemption for any fault is declared in the package, and none was applied; probe-mode completion is the route of record per PACKAGE.md/BRIEF.md, and the disclosed wave-14 route itself was not penalised.

## Verdict: PASS

Task complete per the cable family read at the EOS instant, base-relative against this scene's certified baseline (same seated segment cable_seg_25, same single grasp f61, release f316 vs baseline f315): a cable segment ends visibly seated in the clip channel, the gripper visibly opens and releases it, the jaws disengage with a 124-frame contact-free tail, the gripper is visibly open at the end (1.1999 rad), and there is no fail-after-complete in the observable post-completion span.
