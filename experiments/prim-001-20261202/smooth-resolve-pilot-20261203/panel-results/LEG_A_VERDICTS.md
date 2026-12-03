# LEG A VERDICTS — PRIM-001 smooth re-solve pilot, two-judge sandboxed certification panel

- **Leg:** A (sandboxed Muse session, blind to Leg B′; no other leg's output was read — none was present when this file was written)
- **Date/time:** 2026-12-03 12:11 CST (18:11 UTC)
- **Scope:** the 10 packages in `../panel-queue/` — 5 mechanical-transform re-solve candidates (de-pause "A", waypoint re-plan "B"/"B2") of certified sim solutions, plus their 5 terminal-dwell variants ("D": candidate + 12 frames / 0.60 s of its own final command, actively simulated; the dwell is the final 0.60 s of each D video).
- **Method (binding panel rules):** every verdict below is read from the package's FULL synchronized three-camera video (`multiview.mp4`, top / front / wrist side by side, 20 fps) — reviewed end-to-end via 1 fps frame coverage of the whole stream, a frame-by-frame stack of the final 60 frames, and for the D variants a frame-by-frame stack of the final 12 dwell frames; enlarged crops were used for the cable seating check. Telemetry/replay records in the packages were treated as supporting evidence only and were never the verdict source. No thresholds or scores were invented.
- **PASS standard applied (all required):** task visibly completed end-to-end; at the end the gripper is visibly OPEN/RELEASED, the jaw clearly disengaged from the manipulated object, with a contact-free tail. Anything not establishable from the video would be INDETERMINATE; a visibly wrong end state would be FAIL.

## Summary

| package | task | verdict |
|---|---|---|
| eye.spec.spec00.texvar1__A | eye-drop carton → basket | **PASS** |
| eye.spec.spec00.texvar1__B | eye-drop carton → basket | **PASS** |
| eye.spec.spec00.texvar1__AD | eye-drop carton → basket (+ dwell) | **PASS** |
| eye.spec.spec00.texvar1__BD | eye-drop carton → basket (+ dwell) | **PASS** |
| block.spec.spec03.texvar1__A | stack cube_a on cube_b | **PASS** |
| block.spec.spec03.texvar1__B2 | stack cube_a on cube_b | **PASS** |
| block.spec.spec03.texvar1__AD | stack cube_a on cube_b (+ dwell) | **PASS** |
| block.spec.spec03.texvar1__B2D | stack cube_a on cube_b (+ dwell) | **PASS** |
| cable.spec.spec19__A | route cable, seat in clip | **PASS** |
| cable.spec.spec19__AD | route cable, seat in clip (+ dwell) | **PASS** |

## Per-package reads

### eye.spec.spec00.texvar1__A — PASS
Task: place the eye-drop carton in the basket. Video (642 frames): the arm crosses to the blue carton standing on the white platform, closes the jaw on it (front and wrist views show the carton gripped and lifted clear), carries it across to the grey basket, lowers it in, and releases — the carton settles lying inside the basket. Through the entire final 3 s the carton stays in the basket while the arm retracts to the left and parks, gripper empty and away from the carton. No defect seen. Completion, release, disengagement and contact-free tail all visible.

### eye.spec.spec00.texvar1__B — PASS
Same task (565 frames, waypoint re-plan). The motion is visibly more direct than A: grasp on the platform, lift, carry, lower into the basket, release. Final frames and the whole tail window show the carton resting in the basket, the jaw open (clearly visible in the top view) and the arm withdrawn. No defect seen.

### eye.spec.spec00.texvar1__AD — PASS (dwell holds)
Parent A's execution followed by the 0.60 s terminal dwell. The placement and release read as in A. The final 12 dwell frames are static in all three cameras: carton in the basket, arm parked away from it, nothing drifts or re-contacts. The end state genuinely holds through the dwell. No defect seen.

### eye.spec.spec00.texvar1__BD — PASS (dwell holds)
Parent B's execution followed by the dwell. Carton placed in the basket and released as in B; the final 12 dwell frames are static — carton in basket, gripper open and clear. The end state genuinely holds through the dwell. No defect seen.

### block.spec.spec03.texvar1__A — PASS
Task: stack cube_a on cube_b (461 frames; the small purple cube is cube_a, the green cube is cube_b). Judged on what the video shows, per the package's route note (the enforce-route abort history is context, not the verdict). The arm picks the purple cube from the rear ledge, carries it over the green cube, and — after a long held carry — lowers it onto the green cube in the final seconds. The tail stack shows the decisive sequence plainly in the front view: purple cube set on green, jaw opens with fingers visibly spreading, and the hand lifts away; the two-cube stack stands undisturbed through the final frame, gripper fully disengaged above it. No defect seen. (Observation, not a defect: the placement lands only near the very end of the stream; the tail after release is short but complete — release, disengagement and a standing stack are all visible.)

### block.spec.spec03.texvar1__B2 — PASS
Same task (377 frames, re-plan with hint mid-waypoints). A single continuous arc: grasp of the purple cube, carry, placement on the green cube. In the tail the jaw stays around the placed cube for roughly the first two seconds of the final window, then opens and lifts clear; the final frames show the open jaw angled away above a standing stack. No defect seen. (The late release within the tail is noted; the release and disengagement are nonetheless fully visible before the stream ends.)

### block.spec.spec03.texvar1__AD — PASS (dwell holds)
Parent A's execution followed by the dwell. Placement and release read as in A. The final 12 dwell frames are static in all three cameras: purple-on-green stack standing, jaw open and raised away from the stack, zero visible drift. The end state genuinely holds through the dwell. No defect seen.

### block.spec.spec03.texvar1__B2D — PASS (dwell holds)
Parent B2's execution followed by the dwell. The release (jaw opening and lifting off the stack) is visible inside the tail window, before the dwell begins; the final 12 dwell frames are static — stack standing, open jaw held clear above it. The end state genuinely holds through the dwell. No defect seen.

### cable.spec.spec19__A — PASS
Task: route the cable through the channel and seat it in the clip (277 frames). The arm takes the black cable to the white fixture and works it into the black clip on the fixture's top; enlarged front/wrist crops of the seating span show the cable threaded into the clip structure, the gripper pressing it home, then lifting off — the cable stays in the clip rather than following the jaw. The final frame shows the arm raised high with the jaw visibly open, completely away from the fixture, and the cable still seated in the clip. No defect seen. Honest limit of the medium: the video shows the cable captured and retained by the clip after release; it cannot count individual cable segments, so the per-segment identity (24/25) rests on the package's replay record, not on this leg's video read — the visible task outcome (cable routed, seated, released, retained) is complete.

### cable.spec.spec19__AD — PASS (dwell holds)
Parent A's execution followed by the dwell. Seating and release read as in A (tail shows the gripper coming off the fixture and rising, jaw open). The final 12 dwell frames are static in all three cameras: cable seated in the clip on the fixture, arm held up and away, nothing moves or re-contacts. The end state genuinely holds through the dwell. No defect seen; the same per-segment video limit as the parent applies.

## Notes for the panel record

- All 10 videos were present and watchable; no package required an INDETERMINATE for missing/unreadable video.
- The spec03 top camera is dark and contributes little; front and wrist views carry the decisive evidence there and were sufficient.
- No candidate showed a drop, a displaced second object, a re-grasp, or a disturbed end state in its tail.
