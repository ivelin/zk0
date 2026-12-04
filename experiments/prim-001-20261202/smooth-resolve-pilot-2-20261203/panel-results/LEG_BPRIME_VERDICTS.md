# LEG B′ VERDICTS — zk0 PRIM-001 smoother pilot 2 (two-judge sandboxed certification panel)

- **Leg identity:** Leg B′ — Muse Wonder second-judge leg, primitive-decomposition perspective (binding panel protocol). Judged BLIND: no other leg's output, RESULTS.md, ATTEMPTS.md, PREREGISTRATION.md, pilot-1 files, PROGRESS_LOG.md, or founder-review material was read. Evidence = the 10 packages' PACKAGE.md (claims treated as unverified), multiview.mp4, execution_record.json, strict_record.json where present.
- **Date/time:** Fri Dec 4 13:50 UTC 2026 (VM clock, `date` at session start; judging performed this session).
- **Scope:** 10 packages in panel-queue/ (E5, E5D, Y1, Y1D, Y5, Y5D, P1, P1D, P5, P5D).
- **Method:** Gate S-0 input-integrity check per package (ffprobe + per-panel liveness). Each multiview.mp4 viewed via frames extracted at 0.5 s steps across the full duration in all three cameras, plus frame-by-frame front+wrist inspection of every grasp, release and retreat segment and of the full 12-frame dwell of every D variant, with enlarged crops where a read needed detail. Frames extracted to a temporary working folder. Telemetry (execution_record.json, all rows; strict_record.json where present) used as SUPPORTING evidence only — every verdict below is a video read.
- **Derived-verdict rule:** this leg issues NO holistic verdict. Each package is decomposed into reach → approach → grasp → lift → carry → place/release → retreat → settle; the derived verdict is PASS only if every primitive passes; any primitive FAIL names the package FAIL (FAIL-AFTER-COMPLETE where the settle primitive fails on a post-completion undo event); an unestablishable required fact yields INDETERMINATE.
- **Criteria applied:** living clean-solution criteria as ratified 2026-12-03, exactly as pasted in the brief (visible open/released gripper, clear jaw disengagement, measured contact-free tail; 8.2 s / 164 f fail-after-complete window with observable span reported when the stream ends sooner; F2 duration/tail split; F3 dwell reads judged on the post-dwell end state; F5 eye orientation not scored; F7 spec03 split scoreboard, mirror-certified, um grazes never finally condemning; flicker vs sustained contact boundary ~1 s / 20 f). No thresholds or scores were invented.

## Summary — derived verdicts

| Package | Derived verdict | Decisive primitive (if non-PASS) |
|---|---|---|
| block.twin.ep411.texvar2__E5 | **PASS** | — |
| block.twin.ep411.texvar2__E5D | **PASS** | — |
| eye.spec.spec00.texvar1__Y1 | **PASS** | — |
| eye.spec.spec00.texvar1__Y1D | **PASS** | — |
| eye.spec.spec00.texvar1__Y5 | **PASS** | — |
| eye.spec.spec00.texvar1__Y5D | **PASS** | — |
| block.spec.spec03.texvar1__P1 | **PASS** | — |
| block.spec.spec03.texvar1__P1D | **PASS** | — |
| block.spec.spec03.texvar1__P5 | **PASS** | — |
| block.spec.spec03.texvar1__P5D | **PASS** | — |

No package was refused under Gate S-0; no primitive in any package failed on the video read; no fail-after-complete event was observed in any package's observable post-completion span.

## Gate S-2 parity manifest

All multiview.mp4 verified by ffprobe: **20 fps, 1152x288** (three 384x288 panels: top | front | wrist), frame count equal to the brief's stated stream length in every package. Per-camera decoded frame counts: the full stream was decoded by ffmpeg for every package (0.5 s step extraction + key-segment extraction run over the whole file), so each panel's decoded count equals the total frame count. Liveness = mean absolute luminance difference between frames at start/middle/end per panel (all well above zero = real motion in every panel). Telemetry rows read = every row of execution_record.json (frame count = rows) and of strict_record.json where present.

| Package | ffprobe frames (fps, size) | Step frames viewed (0.5 s, all panels) | Per-camera decoded (top/front/wrist) | Panel liveness (top/front/wrist) | Telemetry rows read (exec / strict) |
|---|---|---|---|---|---|
| block.twin.ep411.texvar2__E5 | 491 (20 fps, 1152x288) | 50 | 491/491/491 | LIVE/LIVE/LIVE (mean|d| start-mid 4.65/10.94/45.41; mid-end 6.78/18.60/10.39) | 491 / — |
| block.twin.ep411.texvar2__E5D | 503 (20 fps, 1152x288) | 51 | 503/503/503 | LIVE/LIVE/LIVE (4.63/9.82/44.36; 6.97/18.42/12.56) | 503 / — |
| eye.spec.spec00.texvar1__Y1 | 565 (20 fps, 1152x288) | 57 | 565/565/565 | LIVE/LIVE/LIVE (6.12/24.35/130.06; 6.50/22.38/82.64) | 565 / — |
| eye.spec.spec00.texvar1__Y1D | 577 (20 fps, 1152x288) | 58 | 577/577/577 | LIVE/LIVE/LIVE (6.24/23.32/130.48; 6.30/21.31/83.13) | 577 / — |
| eye.spec.spec00.texvar1__Y5 | 565 (20 fps, 1152x288) | 57 | 565/565/565 | LIVE/LIVE/LIVE (6.17/23.32/125.72; 6.42/21.38/79.07) | 565 / — |
| eye.spec.spec00.texvar1__Y5D | 577 (20 fps, 1152x288) | 58 | 577/577/577 | LIVE/LIVE/LIVE (6.34/22.38/126.74; 6.33/20.36/79.82) | 577 / — |
| block.spec.spec03.texvar1__P1 | 413 (20 fps, 1152x288) | 42 | 413/413/413 | LIVE/LIVE/LIVE (6.83/30.29/33.26; 2.99/21.81/25.25) | 413 / 63 |
| block.spec.spec03.texvar1__P1D | 425 (20 fps, 1152x288) | 43 | 425/425/425 | LIVE/LIVE/LIVE (6.84/30.40/32.83; 2.88/21.67/24.95) | 425 / parent P1: 63 (shared-prefix graze class) |
| block.spec.spec03.texvar1__P5 | 509 (20 fps, 1152x288) | 51 | 509/509/509 | LIVE/LIVE/LIVE (6.27/14.12/20.24; 8.58/27.26/23.02) | 509 / 118 |
| block.spec.spec03.texvar1__P5D | 521 (20 fps, 1152x288) | 53 | 521/521/521 | LIVE/LIVE/LIVE (6.29/14.15/19.95; 8.57/27.29/22.71) | 521 / parent P5: 118 (shared prefix) |

Additional frame-by-frame inspections (front+wrist, every frame): E5 grasp f270-330, release f440-490; E5D dwell f491-502; Y1 grasp f110-180, release f440-490; Y1D dwell f565-576; Y5 grasp f150-200, release f440-490; Y5D dwell f565-576; P1 grasp f40-130, release f300-360 (+ step frames to f412); P1D release f380-424, dwell f413-424; P5 grasp f260-360, release f420-470; P5D dwell f509-520. D-variant non-dwell segments: E5D/Y1D/Y5D/P5D execution-record prefixes verified identical to their parents (frame-for-frame, all rows) and their step sheets and end segments read directly; P1D's prefix is NOT identical (dwell re-simulated), so P1D's own release and dwell segments were read frame-by-frame as listed.

## Per-package primitive ledgers

### block.twin.ep411.texvar2__E5 — task: stack cube_b onto cube_a

**F2:** completion ~f455 (video) = PACKAGE telemetry f455 — agreement; tail 35 f to stream end (25 f contact-free from disengagement)

| Primitive | Frame span | Verdict | Evidence (video read) |
|---|---|---|---|
| reach | 0-60 | PASS | Arm holds then leaves home pose toward cube_b (purple) from ~f60; top/front panels track the move; no contact en route. |
| approach | 60-180 | PASS | Front/wrist: gripper descends and aligns over the purple cube_b at the left of the mat, jaws open. |
| grasp | 180-300 | PASS | Frame-by-frame f270-330 (front+wrist): purple cube seated between the jaws, jaws closed on it; wrist panel shows the cube centred and held at f300-330. |
| lift | 300-340 | PASS | Cube_b rises clear of the mat with the gripper (front f310-340; supporting telemetry: cube_b z first exceeds 25 mm at f307). |
| carry | 340-390 | PASS | Cube_b carried across the mat toward cube_a (green) without slip or drop; cube stays in the jaws in all three panels. |
| place/release | 390-466 | PASS | Cube_b lowered onto cube_a; stack formed by ~f450; frame-by-frame f440-490: jaws visibly open at ~f462-466 and the cube stays seated on cube_a. |
| retreat | 462-490 | PASS | Gripper, open, rises and clears away from the stack f466-490 (front+wrist); no re-contact with either cube. |
| settle | 455-490 | PASS | Completion (video) ~f455, agreeing with the PACKAGE.md telemetry read f455. Contact-free tail from final disengagement ~f466 to stream end f490 = 25 f (1.25 s) of the 164 f (8.2 s) window observable; stack stands unchanged; no fail-after-complete event. |

**Derived verdict: PASS** — every primitive passes.

### block.twin.ep411.texvar2__E5D — task: stack cube_b onto cube_a (+12 f dwell)

**F2:** completion ~f455 (unchanged); tail 47 f incl. dwell

| Primitive | Frame span | Verdict | Evidence (video read) |
|---|---|---|---|
| reach | 0-60 | PASS | Shared prefix with E5 (execution-record prefix verified identical); same reach read as E5. |
| approach | 60-180 | PASS | As E5: gripper aligns over purple cube_b, jaws open. |
| grasp | 180-300 | PASS | As E5: cube_b held between closed jaws (wrist f300). |
| lift | 300-340 | PASS | As E5: cube_b lifted clear of the mat. |
| carry | 340-390 | PASS | As E5: cube_b carried to cube_a without slip. |
| place/release | 390-466 | PASS | As E5: cube_b placed on cube_a; jaws open ~f462-466; cube stays seated. |
| retreat | 462-490 | PASS | As E5: open gripper clears the stack. |
| settle | 455-502 | PASS | Dwell segment f491-502 inspected frame-by-frame: stack stands unchanged in front panel; cube drift 0.00 mm (telemetry, supporting); grip channel constant 1.446-1.449 rad (no jaw motion); the arm itself continues a small residual retreat motion during the dwell (max joint delta 1.51 deg, telemetry) with no contact. Contact-free tail ~f466 to f502 = 37 f (1.85 s) observable. Post-dwell end state: stack intact, gripper open and clear. No fail-after-complete event. |

**Derived verdict: PASS** — every primitive passes.

### eye.spec.spec00.texvar1__Y1 — task: place the carton into the basket

**F2:** completion ~f463 (video) = PACKAGE telemetry f463 — agreement; tail 101 f (86 f contact-free)

| Primitive | Frame span | Verdict | Evidence (video read) |
|---|---|---|---|
| reach | 0-40 | PASS | Arm moves from home toward the blue carton. |
| approach | 40-127 | PASS | Gripper descends onto the carton (front f110-127, frame-by-frame grasp segment). |
| grasp | 127-180 | PASS | Frame-by-frame f110-180: jaws engage the carton's top; carton held (wrist panel shows the blue carton filling the view, held through the segment). |
| lift | 180-240 | PASS | Carton lifted clear and raised with the gripper. |
| carry | 240-440 | PASS | Carton carried over the white basket (front/top f240-440, 0.5 s steps); no slip or drop. |
| place/release | 440-478 | PASS | Frame-by-frame f440-490: gripper lowers the carton into the basket; wrist carton view recedes at ~f464-470 as the carton is released into the basket; gripper empty by f480. F5: landing orientation not scored. |
| retreat | 478-564 | PASS | Open gripper rises and moves away (front/top f480-560); no re-contact with the carton. |
| settle | 463-564 | PASS | Completion (video) ~f463-470, agreeing with PACKAGE.md telemetry f463. Contact-free tail from disengagement ~f478 to stream end f564 = ~86 f (4.3 s) observable of the 164 f window; carton remains in the basket in every step frame to f560; no fail-after-complete event. |

**Derived verdict: PASS** — every primitive passes.

### eye.spec.spec00.texvar1__Y1D — task: place the carton into the basket (+12 f dwell)

**F2:** completion ~f463 (unchanged); tail 113 f incl. dwell

| Primitive | Frame span | Verdict | Evidence (video read) |
|---|---|---|---|
| reach | 0-40 | PASS | Shared prefix with Y1 (execution-record prefix verified identical); same reads as Y1. |
| approach | 40-127 | PASS | As Y1. |
| grasp | 127-180 | PASS | As Y1: carton engaged and held. |
| lift | 180-240 | PASS | As Y1. |
| carry | 240-440 | PASS | As Y1: carton carried over the basket. |
| place/release | 440-478 | PASS | As Y1: carton released into the basket ~f464-478. |
| retreat | 478-564 | PASS | As Y1: open gripper clears. |
| settle | 463-576 | PASS | Dwell f565-576 inspected frame-by-frame: carton static in the basket (front panel), grip channel constant 1.450 rad, no jaw motion; small arm pose drift during dwell (max joint delta 2.40 deg, telemetry) with no contact and 0.00 mm carton drift. Contact-free tail ~f478 to f576 = ~98 f (4.9 s) observable. Post-dwell end state: carton in basket, gripper open and clear. No fail-after-complete event. |

**Derived verdict: PASS** — every primitive passes.

### eye.spec.spec00.texvar1__Y5 — task: place the carton into the basket

**F2:** completion ~f474 (video) = PACKAGE telemetry f474 — agreement; tail 90 f (85 f contact-free)

| Primitive | Frame span | Verdict | Evidence (video read) |
|---|---|---|---|
| reach | 0-28 | PASS | Arm moves from home toward the carton. |
| approach | 28-164 | PASS | Gripper descends onto the carton. |
| grasp | 164-200 | PASS | Frame-by-frame f150-200: jaws engage the carton top (~f164-171 grip transition, supporting telemetry); carton held in wrist view through f200. |
| lift | 200-260 | PASS | Carton lifted clear with the gripper. |
| carry | 260-440 | PASS | Carton carried over the basket (0.5 s steps f240-470); no slip or drop. |
| place/release | 440-479 | PASS | Frame-by-frame f440-490: carton lowered into the basket; release at ~f472-479 (wrist carton view changes, gripper rises empty). F5: orientation not scored. |
| retreat | 479-564 | PASS | Open gripper clears away from the basket; no re-contact. |
| settle | 474-564 | PASS | Completion (video) ~f474, agreeing with PACKAGE.md telemetry f474. Contact-free tail ~f479 to f564 = ~85 f (4.25 s) observable; carton remains in the basket through f560 step frames; no fail-after-complete event. |

**Derived verdict: PASS** — every primitive passes.

### eye.spec.spec00.texvar1__Y5D — task: place the carton into the basket (+12 f dwell)

**F2:** completion ~f474 (unchanged); tail 102 f incl. dwell

| Primitive | Frame span | Verdict | Evidence (video read) |
|---|---|---|---|
| reach | 0-28 | PASS | Shared prefix with Y5 (execution-record prefix verified identical); same reads as Y5. |
| approach | 28-164 | PASS | As Y5. |
| grasp | 164-200 | PASS | As Y5: carton engaged and held. |
| lift | 200-260 | PASS | As Y5. |
| carry | 260-440 | PASS | As Y5: carton carried over the basket. |
| place/release | 440-479 | PASS | As Y5: carton released into the basket ~f472-479. |
| retreat | 479-564 | PASS | As Y5: open gripper clears. |
| settle | 474-576 | PASS | Dwell f565-576 inspected frame-by-frame: carton static in the basket, grip constant 1.450 rad, no jaw motion, 0.00 mm carton drift, negligible arm drift (0.46 deg). Contact-free tail ~f479 to f576 = ~97 f (4.85 s) observable. Post-dwell end state: carton in basket, gripper open and clear. No fail-after-complete event. |

**Derived verdict: PASS** — every primitive passes.

### block.spec.spec03.texvar1__P1 — task: stack cube_a on cube_b — MIRROR-CERTIFIED (F7)

**F2:** completion ~f397 (video) = PACKAGE telemetry f397 — agreement; tail 15 f (13 f contact-free)

**F7 split scoreboard:** (a) Strict contact record: enforce-route ABORT at f62, fixed_jaw x mat, -0.93 um graze (strict_record.json, 63 frames filed). (b) Final-state completion read (mirror-certified): cube_a stacked on cube_b with contact at stream end — video confirms the standing stack. Per F7/founder ruling the um graze does not fail any primitive; the video read decides.

| Primitive | Frame span | Verdict | Evidence (video read) |
|---|---|---|---|
| reach | 0-50 | PASS | Arm leaves home toward cube_a (purple, top/front f0-50). |
| approach | 50-85 | PASS | Gripper descends and aligns over purple cube_a, jaws open (front f50-80). |
| grasp | 85-120 | PASS | Frame-by-frame f40-130: jaws close on cube_a (~f85-113); cube_a held. |
| lift | 120-150 | PASS | Cube_a rises clear of the mat with the gripper (front f120-140; supporting telemetry: cube_a z exceeds 30 mm from f89 during the grasp-lift). |
| carry | 150-300 | PASS | Cube_a carried toward green cube_b and held over it in a long slow descent (front f150-300); no slip. |
| place/release | 300-400 | PASS | Frame-by-frame f300-360 plus step frames f360-410: cube_a seated on cube_b; jaws open fully at ~f390-400 and the stack stands. |
| retreat | 390-412 | PASS | Open gripper rises clear of the stack f400-412 (front/wrist); no re-contact. |
| settle | 397-412 | PASS | Completion (video) ~f397, agreeing with PACKAGE.md telemetry f397. Contact-free tail from final disengagement ~f400 to stream end f412 = ~13 f (0.65 s) observable of the 164 f window (stream ends sooner; observable span reported as required). Stack stands; no fail-after-complete event in the observable span. |

**Derived verdict: PASS** — every primitive passes.

### block.spec.spec03.texvar1__P1D — task: stack cube_a on cube_b (+12 f dwell) — MIRROR-CERTIFIED (F7)

**F2:** completion ~f397 (unchanged); tail 27 f incl. dwell

**F7 split scoreboard:** (a) Strict record: as P1 (f62, -0.93 um) — the parent's strict record covers the shared prefix; P1D has no strict_record.json of its own. (b) Final-state read (mirror-certified): stack intact post-dwell — video confirms.

| Primitive | Frame span | Verdict | Evidence (video read) |
|---|---|---|---|
| reach | 0-50 | PASS | Same trajectory family as P1 (own execution; dwell re-simulated, prefix not telemetry-identical to P1): reach read from P1D step frames, arm toward cube_a. |
| approach | 50-85 | PASS | Gripper aligns over cube_a, jaws open. |
| grasp | 85-120 | PASS | Jaws close on cube_a; cube held (as P1 read; supporting telemetry grip minimum 0.51 rad at f113). |
| lift | 120-150 | PASS | Cube_a lifted clear (supporting telemetry: z exceeds 30 mm from f89). |
| carry | 150-300 | PASS | Cube_a carried over cube_b without slip. |
| place/release | 300-400 | PASS | Own-execution frame-by-frame f380-424: cube_a seated on cube_b, jaws open and gripper rising by ~f396-400. |
| retreat | 396-412 | PASS | Open gripper clears the stack. |
| settle | 397-424 | PASS | Dwell f413-424 inspected frame-by-frame: stack stands unchanged (front panel); F3 drift: cube_a final position differs from P1 by ~0.97 mm (PACKAGE/telemetry read, printed per F3) — sub-visible in video, stack intact with contact; grip constant ~1.445-1.448 rad, no jaw motion; arm near-static (0.33 deg). Contact-free tail ~f400 to f424 = ~25 f (1.25 s) observable incl. dwell. Post-dwell end state judged: stack intact, gripper open and clear. No fail-after-complete event. |

**Derived verdict: PASS** — every primitive passes.

### block.spec.spec03.texvar1__P5 — task: stack cube_a on cube_b — MIRROR-CERTIFIED (F7)

**F2:** completion ~f452 (video) = PACKAGE telemetry f452 — agreement; tail 56 f

**F7 split scoreboard:** (a) Strict contact record: enforce-route ABORT at f117, fixed_jaw x mat, -1.15 um graze (strict_record.json, 118 frames filed). (b) Final-state completion read (mirror-certified): cube_a stacked on cube_b with contact — video confirms the standing stack. The um graze does not fail any primitive; the video read decides.

| Primitive | Frame span | Verdict | Evidence (video read) |
|---|---|---|---|
| reach | 0-260 | PASS | Long slow reach across the mat toward cube_a (0.5 s steps, all panels). |
| approach | 260-289 | PASS | Gripper descends onto purple cube_a. |
| grasp | 289-320 | PASS | Frame-by-frame f260-360: jaws close on cube_a (~f280-302 grip transition, supporting telemetry) and the cube is held. |
| lift | 320-350 | PASS | Cube_a lifted clear (front f310-350; supporting telemetry z exceeds 30 mm from f289, peak z 92 mm at f346). |
| carry | 350-428 | PASS | Cube_a carried toward green cube_b (front f350-420); no slip or drop. |
| place/release | 428-452 | PASS | Frame-by-frame f420-470: cube_a lowered onto cube_b f428-442; jaws open ~f442-452; cube stays seated. |
| retreat | 450-508 | PASS | Open gripper rises and clears f450-470; arm away for the remainder; no re-contact. |
| settle | 452-508 | PASS | Completion (video) ~f452, agreeing with PACKAGE.md telemetry f452. Contact-free tail ~f453 to f508 = ~56 f (2.8 s) observable; stack stands in step frames to f500; no fail-after-complete event. |

**Derived verdict: PASS** — every primitive passes.

### block.spec.spec03.texvar1__P5D — task: stack cube_a on cube_b (+12 f dwell) — MIRROR-CERTIFIED (F7)

**F2:** completion ~f452 (unchanged); tail 68 f incl. dwell

**F7 split scoreboard:** (a) Strict record: as P5 (f117, -1.15 um) — parent's strict record covers the shared prefix; P5D has no strict_record.json of its own. (b) Final-state read (mirror-certified): stack intact post-dwell — video confirms.

| Primitive | Frame span | Verdict | Evidence (video read) |
|---|---|---|---|
| reach | 0-260 | PASS | Shared prefix with P5 (execution-record prefix verified identical); same reads as P5. |
| approach | 260-289 | PASS | As P5. |
| grasp | 289-320 | PASS | As P5: cube_a grasped and held. |
| lift | 320-350 | PASS | As P5. |
| carry | 350-428 | PASS | As P5: cube_a carried to cube_b. |
| place/release | 428-452 | PASS | As P5: cube_a placed on cube_b; jaws open ~f442-452. |
| retreat | 450-508 | PASS | As P5: open gripper clears. |
| settle | 452-520 | PASS | Dwell f509-520 inspected frame-by-frame: stack stands unchanged; F3: zero measured drift (final cube_a identical to P5, telemetry), grip constant 1.450 rad, no jaw motion, arm drift 0.03 deg. Contact-free tail ~f453 to f520 = ~68 f (3.4 s) observable incl. dwell. Post-dwell end state: stack intact, gripper open and clear. No fail-after-complete event. |

**Derived verdict: PASS** — every primitive passes.
