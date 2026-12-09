# Re-panel Leg A verdict — ring.spec.rv06__A3 (ring family: seat the ring on the peg)

Completion Leg A (re-seat) — Muse (Muse Wonder), sandboxed blind subagent, isolated context, processing-permitted route per the ep622 A2 re-seat precedent, 2026-12-09 re-panel wave under founder orders 2026-12-09 06:53 + 07:00 CT.

Engine: Muse Wonder (as reported by this runtime).
Video access: direct decoded `multiview.mp4` via ffmpeg (ffprobe + single-pass frame extraction to JPEG for visual inspection, plus per-panel framemd5 streams over the full decoded stream for liveness). I did not open PANEL_VERDICT.md, LEG_A_VERDICT.md, LEG_B_VERDICT.md, or any other package's files.

## Candidate hash verification

- `candidate.npz` sha256 (sha256sum, run by me): `6c1f8523633e78510dcf74099f561f1ae1aa092f1345050a817358df31876dd0` — matches PACKAGE.md exactly.
- `multiview.mp4` sha256: `fc8aa431a4d77d2986ab7c03480632fc525a4e88ff185a2938d3ccba5ab8cdeb` — matches PACKAGE.md.

## Gates

- **S-0 — input parity / completeness: PASS.** ffprobe: 1152x288, 20 fps, 1323 frames, 66.15 s. Decoded video frame count 1323 = candidate.npz rows (qpos (1323,20), ctrl (1323,6), t (1323,)) = execution_record.json `n_frames` 1323 = census.json `frames` 1323. Liveness measured from the decoded stream itself (per-panel framemd5 over all frames): top, front and wrist panels each had 1323 unique frame hashes and 1322/1322 changed transitions — all three panels live across the whole stream.
- **S-1 — source screening: PASS.** Hash matches PACKAGE.md (above). execution_record.json names scene `.../scenes/ring.spec.rv06/rv06.xml` and trajectory `.../traj/ring.spec.rv06__A3.npz`, executor "native_exec record-faithful (proofs_wave/census_wave construction)" — the disclosed record-faithful native executor, the ring family's route of record. Census: pre-release ring-peg pair substeps = 0, release onset frame 1073, jaw/ring contact ending at tick 1073, contact-free tail 4,970 substeps, total substeps 40,058 agreeing with the execution record.
- **S-2 — manifest parity: PASS.** execution_record.json `final_bodies.ring` = `ring_read.ring` = [0.27689, 0.02545, 0.02299], live-axis offset 0.1957 mm, tilt 0.0005 deg, grip_q 1.4489 — identical to the PACKAGE.md attempt read, within the family seated bound (offset <= 1.15 mm) and in the certified baseline's z/tilt class (baseline final ring [0.27694, 0.02568, 0.02299], offset 0.1543 mm, tilt 0.0005 deg). The final video frame agrees: ring seated at the base of the peg in all three panels (see evidence).

## Evidence (frame-anchored, from the decoded video)

- Frame 0 (0.0 s): ring resting on the board beside the peg base (top/front panels); gripper away at the left.
- Frame 1000 (~50.0 s): gripper holds the white ring directly above the peg tip, descending (front panel); wrist panel shows the ring encircling the peg axis.
- Frame 1072 (~53.6 s): ring still held just above the peg tip, aligned — immediately before the recorded release onset at tick 1073.
- Frame 1100 (~55.0 s): ring seated at the base of the peg (front panel: white ring around the peg foot on the base disc; top panel: ring centred on the peg); gripper open and already retreating upward/away; wrist panel shows the peg protruding through the seated ring with the jaws clear.
- Frame 1150 (~57.5 s): ring remains seated at the peg base, gripper disengaged beside it.
- Frames 1200–1322, incl. final frame 1322 (~66.1 s, end of stream): ring still seated on the peg in top and front panels; gripper visibly open, retreated to the left and clear of the ring; no disturbance of the ring through the end of stream.

Completion frame by my read: by frame 1100 the ring is seated and released (release onset recorded at tick 1073; seating visibly complete and jaws opening by 1100). Tail measurement: release onset frame 1073 -> stream end frame 1322 = 249 frames (~12.45 s) of post-release stream, with census contact-free tail of 4,970 substeps; the gripper is visibly open and disengaged from frame 1100 through 1322, and the ring never moves after seating — no fail-after-complete in the observable post-completion span (frames 1073–1322).

Disclosed item weighed: final grip_q 1.4489 vs baseline 1.4499 (0.0010 rad). On the video evidence the jaws are visibly open and clear of the ring at the end, and the tail is contact-free per census; this difference does not bear on clean disengagement.

Criteria read (F1–F10 living clean-solution criteria, founder EOS-instant and base-relative retention reads 2026-12-05): task visibly completed at the end-of-stream instant, offset 0.1957 mm well inside the 1.15 mm family bound and essentially at the baseline's seated state; gripper visibly open at the end; contact-free tail after release present; no fail-after-complete.

## Verdict: PASS
