# LEG A VERDICTS — zk0 PRIM-001 Frontier-Model Smoother Pilot 2 — Two-Judge Sandboxed Certification Panel

- **Leg:** A (blind). This leg did NOT read the other leg's output, the pilot's RESULTS.md, ATTEMPTS.md, PREREGISTRATION.md, any pilot-1 files, PROGRESS_LOG.md, or any founder-review material. Evidence was limited to the 10 panel-queue packages (PACKAGE.md, multiview.mp4, execution_record.json, strict_record.json / execution_record_enforce.json where present) plus the criteria in the panel brief. PACKAGE.md prose claims were treated as unverified; all verdicts below are this leg's own video reads, with telemetry as supporting evidence only.
- **Date/time of judging:** Fri Dec 4, 2026, 13:50 UTC (panel session start; `date` on the judging VM).
- **Scope:** 10 packages — E5/E5D (block.twin.ep411), Y1/Y1D/Y5/Y5D (eye.spec.spec00), P1/P1D/P5/P5D (block.spec.spec03).
- **Method:** Gate S-0 input-integrity check per package (ffprobe: fps, dimensions, frame count vs brief; per-panel liveness by start/middle/end panel-crop differencing). Full decode of every multiview.mp4 to individual frames; 1 fps coverage of each whole stream (contact sheets); frame-by-frame stack of the final 60 frames of each package; frame-by-frame stack of the final 12 dwell frames for each D variant; enlarged/full-resolution single frames at grasp, carry, placement, release, and stream end. Telemetry read in full per package (execution_record.json frames array; strict_record.json for P1/P5; execution_record_enforce.json summaries for E5/Y1/Y5 families).
- **PASS standard (living clean-solution criteria as ratified 2026-12-03, applied exactly):** PASS requires ALL of (a) task visibly completed end-to-end on video; (b) gripper visibly OPEN/RELEASED at the end; (c) jaw clearly disengaged from the manipulated object; (d) a contact-free tail exists (measured length reported). FAIL = task not completed, visibly wrong end state, or jaw still engaged at stream end. FAIL-AFTER-COMPLETE = an event inside the ratified 8.2 s (164-frame) post-completion window (or the actually-observable span when the stream ends sooner) that undoes the task. INDETERMINATE = a required fact cannot be established from the delivered inputs. F2 duration-to-completion and post-completion tail reported separately. F3 dwell drift/grip movement reported for D variants; judged on post-dwell end state. F5: eye carton orientation not scored. F7 (spec03): split scoreboard — strict contact record AND final-state completion read, mirror-certified label; a µm-graze strict record does not by itself fail a package. Flicker vs sustained contact boundary ≈ 1 s (20 frames) where contact reads are made.

## Summary table

| Package | Task | Verdict |
|---|---|---|
| block.twin.ep411.texvar2__E5 | Stack cube_b onto cube_a | **PASS** |
| block.twin.ep411.texvar2__E5D | Stack cube_b onto cube_a (+12 f dwell) | **PASS** |
| eye.spec.spec00.texvar1__Y1 | Place the carton into the basket | **PASS** |
| eye.spec.spec00.texvar1__Y1D | Place the carton into the basket (+12 f dwell) | **PASS** |
| eye.spec.spec00.texvar1__Y5 | Place the carton into the basket | **PASS** |
| eye.spec.spec00.texvar1__Y5D | Place the carton into the basket (+12 f dwell) | **PASS** |
| block.spec.spec03.texvar1__P1 | Stack cube_a onto cube_b | **PASS** (mirror-certified read, F7) |
| block.spec.spec03.texvar1__P1D | Stack cube_a onto cube_b (+12 f dwell) | **PASS** (mirror-certified read, F7) |
| block.spec.spec03.texvar1__P5 | Stack cube_a onto cube_b | **PASS** (mirror-certified read, F7) |
| block.spec.spec03.texvar1__P5D | Stack cube_a onto cube_b (+12 f dwell) | **PASS** (mirror-certified read, F7) |

No input-integrity refusals: all 10 packages passed Gate S-0 (see manifest). No FAIL, FAIL-AFTER-COMPLETE, or INDETERMINATE verdicts on this leg.

## Per-package reads

### 1. block.twin.ep411.texvar2__E5 (491 f) — PASS
Video: arm grasps the purple cube_b, carries it across the mat (f399 frame: cube_b held in the jaws above the green cube_a, mid-carry, no drop), lowers it onto cube_a, and retreats. Final-60 stack (f431–490): jaws remain around the seated cube until ≈f465, then open and lift clear; wrist panel shows the purple cube left standing on the green cube with the jaws withdrawn. End frame f490: front panel — purple cube_b stacked on green cube_a; gripper fully open, well clear above. (a) completed ✓ (b) open ✓ (c) disengaged ✓.
- F2: duration-to-completion f455 (video read agrees with the telemetry settle read in PACKAGE.md: cube_b at final position from f455). Post-completion tail reported separately below.
- Contact-free tail: jaw visibly clear from ≈f465 on video; grip telemetry reaches sustained full-open (≥1.40 rad) at f471. Conservative measured tail = 491 − 471 = **20 f (1.00 s)**; video read ≈26 f (1.30 s).
- FAIL-AFTER-COMPLETE scan: post-completion observable span = 36 f (1.80 s) of the 164 f window (stream ends first). Cube_b position deviation from final over that span ≤0.03 mm (telemetry); no re-contact, knock, or re-grasp on video. No undo event.
- Supporting telemetry: execution_record.json 491 rows read; final bodies cube_b [0.23957, 0.03102, 0.04499] on cube_a z=0.01499 with cube_a–cube_b contact — a seated stack. Enforce record: not aborted, no enforcement fault.

### 2. block.twin.ep411.texvar2__E5D (503 f) — PASS
Video: identical execution prefix to E5 through placement and release; end frame f502 shows the same seated stack, gripper open and clear.
- F2: duration-to-completion f455 (unchanged); tail incl. dwell 48 f.
- Contact-free tail: **32 f (1.60 s)** (503 − 471, same disengagement frame as E5).
- F3 dwell (final 12 f, frames 491–502, frame-by-frame stack + execution record): cube_a and cube_b position range 0.00 mm across the dwell; grip creeps 1.4458 → 1.4487 rad (opening direction only, +0.0029 rad); arm joint range ≤1.51°. No drift, no grip closure, no re-contact. Judged on the post-dwell end state: stack intact, gripper open and disengaged. PASS.
- FAIL-AFTER-COMPLETE scan: observable span 48 f (2.40 s); object deviation ≤0.03 mm; no undo event.

### 3. eye.spec.spec00.texvar1__Y1 (565 f) — PASS
Video: arm grasps the blue carton, carries it to the grey basket, and releases it inside. Final-60 stack (f505–564): carton already resting in the basket at f505 in all three panels; the arm withdraws progressively and is fully clear at stream end. End frame f564: top and front panels — blue carton inside the basket; gripper open, retreated to the left, nowhere near the carton. Per F5, landing orientation is not scored; completion = carton in the basket. (a) ✓ (b) ✓ (c) ✓.
- F2: duration-to-completion f463 (video read agrees with PACKAGE.md telemetry read). Post-completion tail separate below.
- Contact-free tail: carton release completes ≈f478 on grip telemetry (last frame with grip <1.0 rad is f477); grip reaches sustained full-open at f519. Conservative measured tail = 565 − 519 = **46 f (2.30 s)**; from release ≈87 f (4.35 s) with the jaw visibly clear of the carton on video throughout the retreat.
- FAIL-AFTER-COMPLETE scan: observable span 102 f (5.10 s) of the 164 f window; carton deviation from final ≤0.16 mm; the arm never re-approaches the basket. No undo event.
- Supporting telemetry: 565 rows read; final carton [0.18428, 0.14226, 0.0151]; enforce record not aborted.

### 4. eye.spec.spec00.texvar1__Y1D (577 f) — PASS
Video: same execution as Y1; end frame f576 — carton in the basket, gripper open and clear.
- F2: duration-to-completion f463; tail incl. dwell 114 f.
- Contact-free tail: **58 f (2.90 s)** (577 − 519).
- F3 dwell (frames 565–576): carton position range 0.00 mm; grip 1.4497 → 1.4498 rad (no closure); arm continues its retreat (joint ranges up to ≈2.4°, moving away from the basket — retreat motion, not drift toward the object). Post-dwell end state identical to Y1. PASS.
- FAIL-AFTER-COMPLETE scan: observable span 114 f (5.70 s); carton deviation ≤0.16 mm; no undo event.

### 5. eye.spec.spec00.texvar1__Y5 (565 f) — PASS
Video: arm grasps the blue carton (f299 frame: carton held in the jaws directly over the basket), releases it into the basket, and retreats. End frame f564: carton inside the basket in top and front panels; gripper open and clear to the left. Per F5 orientation not scored. (a) ✓ (b) ✓ (c) ✓.
- F2: duration-to-completion f474 (video read agrees with PACKAGE.md). 
- Contact-free tail: grip reaches sustained full-open at f488; measured tail = 565 − 488 = **77 f (3.85 s)**.
- FAIL-AFTER-COMPLETE scan: observable span 91 f (4.55 s); carton deviation ≤0.10 mm; no re-approach. No undo event.
- Supporting telemetry: 565 rows read; final carton [0.18021, 0.1415, 0.0151]; enforce record not aborted. (This leg judges completion/cleanliness only; the PACKAGE.md note about Y5's reversal metrics vs baseline is a smoother-quality read, not a panel criterion, and does not affect the verdict.)

### 6. eye.spec.spec00.texvar1__Y5D (577 f) — PASS
Video: same execution as Y5; end frame f576 — carton in the basket, gripper open and clear.
- F2: duration-to-completion f474; tail incl. dwell 103 f.
- Contact-free tail: **89 f (4.45 s)** (577 − 488).
- F3 dwell (frames 565–576): carton range 0.00 mm; grip constant at 1.4499 rad; arm joint ranges ≤0.46°. No drift or grip movement of any consequence. Post-dwell end state identical to Y5. PASS.
- FAIL-AFTER-COMPLETE scan: observable span 103 f (5.15 s); carton deviation ≤0.10 mm; no undo event.

### 7. block.spec.spec03.texvar1__P1 (413 f) — PASS (mirror-certified read, F7 split scoreboard)
Video: arm carries the purple cube_a to the green cube_b and seats it on top (f250 frame: cube_a resting on cube_b with the jaws still around it, mid-release). The release is slow: the grip opens gradually over ≈f250–400 while the arm stays close, then lifts away. End frame f412: front panel — purple cube_a stacked on green cube_b (visible lateral offset, cube_a overhanging one side); gripper fully open, raised and clear; wrist panel shows the stack alone. (a) ✓ (b) ✓ (c) ✓.
- F7 SPLIT SCOREBOARD: (a) Strict contact record (strict_record.json, read in full header + fault record; 63 enforce frames to abort): enforce-route **ABORT at f62, fixed_jaw × mat, −0.93 µm** — the µm-graze class. Per the founder ruling carried in the brief, this deterministic record prioritizes/routes to intelligent-eye review and does not by itself fail the package. (b) Final-state completion read (this leg's video read, mirror-certified scene — labelled as such): cube_a stacked on cube_b at stream end, in contact, stable. **Completion is judged on the final state: PASS.**
- F2: disagreement noted — PACKAGE.md telemetry settle read is f397; this leg's video read is that the stack end state is already visibly achieved by ≈f300 (cube_a at stack height and position, release in progress). The difference is a ≈0.35 mm cube shift at ≈f397 during the final jaw opening — sub-visual, not a task-state change. Duration-to-completion reported as f397 (telemetry settle) with video-visible completion ≈f300.
- Contact-free tail: grip reaches sustained full-open at f396 and the jaw is visibly clear from ≈f400 in the final-60 stack; measured tail = 413 − 396 = **17 f (0.85 s)**. Short, but present; no criterion sets a minimum tail length for this scene.
- FAIL-AFTER-COMPLETE scan: observable span from telemetry settle = 16 f (0.80 s) of the 164 f window (from video-visible completion ≈113 f, 5.65 s — still inside the window either way). Cube_a deviation from final ≤0.02 mm after f397 and the cube does not move on video during the slow jaw opening; no knock-off, displacement, or re-grasp. No undo event. The slow in-contact opening is a contact episode of >1 s (sustained, not flicker) but it is the release itself, ending in full disengagement — it is not an undo event.

### 8. block.spec.spec03.texvar1__P1D (425 f) — PASS (mirror-certified read, F7 split scoreboard)
Video: same execution as P1; end frame f424 — stack intact (same visible offset), gripper open and clear.
- F7: (a) Strict record: as P1 — the parent's strict record (abort f62, −0.93 µm, fixed_jaw × mat) covers the shared execution prefix; no separate strict_record.json is delivered for P1D, as the brief states. (b) Final-state read (mirror-certified): cube_a on cube_b, stable. **PASS on the final state.**
- F2: duration-to-completion f397 (telemetry settle; video-visible ≈f300 as in P1); tail incl. dwell 28 f.
- Contact-free tail: **29 f (1.45 s)** (425 − 396).
- F3 dwell (frames 413–424): within P1D's own dwell window the cube_a position range is 0.00 mm; grip creeps 1.4446 → 1.4484 rad (opening direction); arm joint ranges ≤0.33°. Note on the PACKAGE.md dwell read: the ≈0.97 mm cube_a difference it reports is P1D's final position vs the *parent P1 package's* final position (a separate execution), not motion inside the dwell window — this leg's read of P1D's own last-12 telemetry shows zero object motion during the dwell. Judged on the post-dwell end state: stack intact, gripper open and disengaged. PASS.
- FAIL-AFTER-COMPLETE scan: observable span 28 f (1.40 s); cube deviation ≤0.05 mm; no undo event.

### 9. block.spec.spec03.texvar1__P5 (509 f) — PASS (mirror-certified read, F7 split scoreboard)
Video: long approach (cube_a stationary on the mat for the first ≈250 f while the arm positions), then grasp, carry, and placement. End frame f508: purple cube_a stacked on green cube_b with a small offset; gripper fully open, raised and clear; wrist panel shows the stack alone. (a) ✓ (b) ✓ (c) ✓.
- F7 SPLIT SCOREBOARD: (a) Strict contact record (strict_record.json; 118 enforce frames to abort): enforce-route **ABORT at f117, fixed_jaw × mat, −1.15 µm** — µm-graze class; routes to eye review, does not by itself fail. (b) Final-state completion read (mirror-certified, labelled): cube_a on cube_b with contact at stream end, stable. **PASS on the final state.**
- F2: duration-to-completion f452 (PACKAGE.md telemetry settle read; this leg's telemetry settle check finds cube_a within tolerance from f438 with grip release completing at f442–452 — agreement within ≈14 f; video shows the cube seated and the jaw opening across that same span). Post-completion tail 57 f.
- Contact-free tail: grip reaches sustained full-open at f452; measured tail = 509 − 452 = **57 f (2.85 s)**.
- FAIL-AFTER-COMPLETE scan: observable span 57 f (2.85 s); cube_a deviation from final ≤0.71 mm (settle jitter in the first post-completion frames, decaying to zero; the stack does not shift on video); no re-contact or re-grasp. No undo event.
- Supporting telemetry: 509 rows read; final cube_a [0.28316, −0.0846, 0.04499] on cube_b [0.27927, −0.08245, 0.01499] with cube_a–cube_b contact.

### 10. block.spec.spec03.texvar1__P5D (521 f) — PASS (mirror-certified read, F7 split scoreboard)
Video: same execution as P5; end frame f520 — stack intact, gripper open and clear.
- F7: (a) Strict record: as P5 — the parent's strict record (abort f117, −1.15 µm) covers the shared execution prefix; no separate strict record delivered for P5D. (b) Final-state read (mirror-certified): cube_a on cube_b, stable. **PASS on the final state.**
- F2: duration-to-completion f452; tail incl. dwell 69 f.
- Contact-free tail: **69 f (3.45 s)** (521 − 452).
- F3 dwell (frames 509–520): cube_a range 0.00 mm; grip constant at 1.4498 rad across all 12 dwell frames; arm joint ranges ≤0.03°. Zero measured drift. Post-dwell end state identical to P5. PASS.
- FAIL-AFTER-COMPLETE scan: observable span 69 f (3.45 s); cube deviation ≤0.71 mm (same settle jitter as P5, pre-dwell); no undo event.

## Gate S-2 parity manifest

Per package: multiview fps and total frame count are ffprobe values on the delivered multiview.mp4. "Decoded frames inspected" = frames produced by this leg's full decode of the mp4 (identical count for each of the three panels, since the panels are side-by-side in one stream: top | front | wrist, each 384×288); every decoded frame was available to the read, with 1 fps coverage viewed for the whole stream, the final 60 frames viewed frame-by-frame, the final 12 dwell frames viewed frame-by-frame for D variants, and full-resolution single frames viewed at grasp/carry/placement/release/end. Telemetry rows = rows of the execution_record.json `frames` array read in full; strict/enforce records read as noted. Liveness = mean absolute pixel difference between start/middle/end frames per panel crop (all panels showed real motion; values are start→mid / mid→end).

| Package | fps (ffprobe) | Total frames (ffprobe) | Expected (brief) | Decoded frames inspected (per panel = total) | Telemetry rows read | Panel liveness (top / front / wrist) |
|---|---|---|---|---|---|---|
| block.twin.ep411.texvar2__E5 | 20 | 491 | 491 ✓ | 491 | 491 execution rows; enforce record header/fault read (not aborted) | LIVE 4.33/6.77 · 10.81/18.61 · 45.40/10.39 |
| block.twin.ep411.texvar2__E5D | 20 | 503 | 503 ✓ | 503 | 503 execution rows; enforce header read (not aborted) | LIVE 4.46/6.82 · 9.74/18.38 · 44.36/12.55 |
| eye.spec.spec00.texvar1__Y1 | 20 | 565 | 565 ✓ | 565 | 565 execution rows; enforce header read (not aborted) | LIVE 5.88/6.30 · 24.01/22.04 · 130.04/82.62 |
| eye.spec.spec00.texvar1__Y1D | 20 | 577 | 577 ✓ | 577 | 577 execution rows; enforce header read (not aborted) | LIVE 6.00/6.09 · 22.97/20.96 · 130.47/83.11 |
| eye.spec.spec00.texvar1__Y5 | 20 | 565 | 565 ✓ | 565 | 565 execution rows; enforce header read (not aborted) | LIVE 5.94/6.22 · 22.96/21.06 · 125.71/79.05 |
| eye.spec.spec00.texvar1__Y5D | 20 | 577 | 577 ✓ | 577 | 577 execution rows; enforce header read (not aborted) | LIVE 6.12/6.14 · 22.02/20.04 · 126.72/79.80 |
| block.spec.spec03.texvar1__P1 | 20 | 413 | 413 ✓ | 413 | 413 execution rows; strict_record.json header + fault + 63 enforce frames | LIVE 6.56/2.82 · 30.20/21.75 · 33.25/25.24 |
| block.spec.spec03.texvar1__P1D | 20 | 425 | 425 ✓ | 425 | 425 execution rows (parent strict record applies to shared prefix) | LIVE 6.57/2.72 · 30.31/21.63 · 32.82/24.93 |
| block.spec.spec03.texvar1__P5 | 20 | 509 | 509 ✓ | 509 | 509 execution rows; strict_record.json header + fault + 118 enforce frames | LIVE 6.13/8.45 · 14.06/27.23 · 20.23/23.00 |
| block.spec.spec03.texvar1__P5D | 20 | 521 | 521 ✓ | 521 | 521 execution rows (parent strict record applies to shared prefix) | LIVE 6.14/8.42 · 14.09/27.25 · 19.94/22.70 |

All 10 videos: 1152×288 (three 384×288 panels), 20 fps, frame count equal to the brief's stream length. No package was refused under Gate S-0.

— Leg A, panel for zk0 PRIM-001 smoother pilot 2. These are one leg's reads only; certification belongs to the two-judge panel as a whole.
