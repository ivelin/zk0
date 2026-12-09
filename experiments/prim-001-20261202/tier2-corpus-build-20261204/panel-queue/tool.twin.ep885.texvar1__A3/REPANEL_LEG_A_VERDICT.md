# Re-panel Leg A verdict — tool.twin.ep885.texvar1__A3 (tool_insert, ep885 twin, texvar1)

Completion Leg A (re-seat) — Muse (Muse Wonder), sandboxed blind subagent, isolated context, processing-permitted route per the ep622 A2 re-seat precedent, 2026-12-09 re-panel wave under founder orders 2026-12-09 06:53 + 07:00 CT.

Engine: Muse (Muse Wonder), sandboxed blind subagent, isolated context. Judged blind: no verdict file in this package (PANEL_VERDICT.md / LEG_A_VERDICT.md / LEG_B_VERDICT.md) was opened, and no other package's files were read.

Video access: direct mp4 decode — I decoded `multiview.mp4` myself with ffmpeg (full stream: every 5th frame across all 1365 frames for panel-liveness statistics, plus individually decoded frames 0, 240, 260, 500, 1000, 1100, 1200, 1266, 1295, 1310, 1330, 1360, 1364 viewed as images), supplemented by the full mirror + enforce physics telemetry. The folder's frames-main/ and frames-tail/ were not needed as a substitute.

## Candidate hash (S-1 anchor)

`sha256sum candidate.npz` = `92b17bc0bca62284994723fb0b05d4209f5651cccb46acc2d2db6f86c74e04b4` — matches PACKAGE.md exactly.

## Gates

- **S-0 — input parity / completeness: PASS (with qualification).** Video = 1365 frames @ 20 fps (ffprobe nb_frames=1365, duration 68.25 s) = candidate.npz `gt` rows (1365×6) = `n_frames` 1365 in both records. Top panel live (mean abs diff f0→f1364 = 5.17/255, 7,739 px changed >10) and wrist panel live (mean abs diff 46.3/255, 106,245 px changed >10); both change across the whole stream in the every-5th-frame sampling. Qualification: the front (middle) panel renders a static, dark checker-floor view with no task content for the entire stream — pixel change between f0/f500/f1000/f1364 is compression-level only (mean abs diff 0.077/255, max 4, zero pixels changed >10). It is not bit-frozen (change is nonzero, as the gate is worded), and it is a fixed scene-camera rendering of the scene of record, not a candidate-stream defect; all decisive action is fully visible in the top and wrist panels. I record it here rather than silently passing it.
- **S-1 — source screening: PASS.** Hash matches PACKAGE.md (above). Both records name the same scene (`tool_insert__ep885_v3__texvar1__v4.xml`, the texvar1 scene of record) and the same trajectory (`tool.twin.ep885.texvar1__A3.npz`). Enforce record: `weld_reachable=false`, `weld_ever_active=false`. The strict record's only enforcement fault is the dispositioned f179 graze class: frame 179, phase 'free', `fixed_jaw_mesh_b559` x `tray_rim_w`, gripper x tray, dist −1.79 µm, `aborted: true` arising from that graze alone — the certified pattern for this scene per the family read; no other fault present.
- **S-2 — manifest parity: PASS.** Mirror final tool state [0.23413, 0.05759, 0.046] agrees with the video end state (tool standing seated in the red slot, gripper retreated) and sits base-relative against the certified baseline mirror final [0.23419, 0.05601, 0.046]: Δx 0.00006, Δy 0.00158, Δz 0.000. Against the family read: final z 0.046 within ±0.0015 of seat 0.045997; final x 0.23413 within ±0.003 of slot centre 0.234139; final y 0.05759 inside [−0.10, 0.10]. The enforce record carries no final state because it aborts at the f179 graze — expected under this family's read, with grasp/hold/seat evidence carried by the mirror record and the video, which agree. Mirror `final_contacts_among_named` is empty.

## Evidence (frame-anchored, 20 fps)

- Approach/grasp: wrist panel at f240 shows the cyan tool upright directly in front of the open gripper; mirror telemetry shows grasp close over frames 225–254 (grip_qpos 1.4478 → 0.468 rad) and lift from f255, matching the certified baseline's grasp/lift frames.
- Carry/insertion: tool held through the carry (grip_qpos ≈ 0.17–0.34 rad); wrist panel at f1200 shows the tool inserted vertically into the red slot with the gripper fingers still around it. Mirror tool z descends to the seat: z = 0.046 by f1270 (minimum 0.04593 after f1000), x/y settled at the slot.
- Completion frame (my read): the tool is seated at the slot by ~f1266–f1270 (baseline release crossing f1266 preserved 1:1 by the warp; tool at z 0.046, x 0.23421 from f1270 onward).
- Release: mirror grip_qpos opens from f1301 (0.3613 rad) through f1320 (1.4167 rad) to 1.4496 rad at stream end — the same open value as the pre-grasp open state at f179 (1.4498 rad). Wrist panel at f1295 shows fingers still flanking the seated tool (pre-release); at f1330 and f1360 the gripper has retreated clear and the tool stands alone in the slot. The gripper is visibly open/released at the end.
- Contact-free tail: anchor = disengagement complete at ~f1320; tail f1320 → f1364 (stream end) = 44 frames ≈ 2.2 s with the gripper clear of the tool, tool position essentially constant ([0.23415–0.23419, 0.055–0.057, 0.046]) and mirror final contacts empty.
- No fail-after-complete: across the full observable post-completion span f1270–f1364 the tool never moves from the seat, is not re-contacted, and does not fall; nothing in the video or telemetry shows a post-completion defect.
- F1/smoothness: candidate 1365 frames vs baseline 1375 — not longer; the hint is preserved 1:1 through release f1266 with only the post-release tail re-timed, and the decoded stream shows continuous, jump-free motion in the top and wrist panels.
- EOS-instant / retention reads (2026-12-05): judged at the end-of-stream instant and base-relative against the certified baseline final, per S-2 above — both satisfied.

## Verdict: PASS

The tool ends seated in the slot per the TOOL family completion read, the gripper visibly opens and disengages after seating, a contact-free tail of ~44 frames follows release, and there is no fail-after-complete in the observable span. The strict record's f179 graze is the dispositioned certified pattern for this scene and, per the F7 split scoreboard, does not fail the package; I saw no contact or disengagement defect in the video myself. Sole qualification: the front camera panel renders a static dark floor view with no task content (recorded under S-0); completion, release, and tail are fully established from the live top and wrist panels plus telemetry, so no limb of the criteria is left unestablished.
