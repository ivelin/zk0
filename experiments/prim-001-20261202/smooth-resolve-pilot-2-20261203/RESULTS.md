# Frontier-Model Smoother Pilot 2 — RESULTS (2026-12-03)

Pre-registration: `PREREGISTRATION.md` (written before any run). Attempt designs + outcomes: `ATTEMPTS.md` (every design logged before execution). Packages: `panel-queue/` (10). Run records: `runs/` (execution JSONs, author logs, panel renders, cable replay records + censuses). All executions on popos! under the job guard (16 GB floor, whole-box ≤70%); DGX / SC-LORA64 / FL untouched.

## Headline

**Ten panel-ready packages delivered — 5 smoother solutions + their 5 dwell variants — but the composition differs from the pre-registered structure in one respect: the cable slot is a shortfall (0 completers in 5 attempts), and its place in the count is taken by the ep411 falsifier package (E5 + dwell), which the pre-registration §7 designated as additional.** Per scene: eye 2 completers of 5 attempts · block spec03 2 completers of 5 attempts · block ep411 1 completer of 5 attempts · cable 0 completers of 5 attempts. Panel status for all 10 packages: **QUEUED, not judged** — this pilot certifies nothing.

The honest method read, on distributions (F8) and the F4 skill-credit split:

- **The frontier method's wins in this pilot are diagnostic, not yet metric-superior.** On eye and spec03, the frontier completers dominate their certified baselines but LOSE to the mechanical pilot-1 bests (B / B2) on reversals and path efficiency. The mechanical re-plans remain the metric leaders on those two scenes.
- **The falsifier fell.** ep411 — where all three mechanical attempts failed — was completed by a frontier-model attempt (E5), and the E4↔E5 single-variable pair isolates WHY the mechanical attempts failed: the certified stream's initial 36-frame hold is load-bearing settle; every attempt that shortened it lost the cube at the same landing spot. Per F4, E5's own metric win is still-time-only (a smoother *solution*, not skill evidence) — but the scene completion + mechanism isolation is the pilot's strongest result.
- **Cable produced the pilot's deepest negative result.** Five attempts, each isolating one variable, converge on a mechanism (below). No completer; the slot is reported as a shortfall, never filled.

## K1 baseline reproduction (kill-condition check, before candidates counted)

All four certified baselines re-executed on the pilot-2 stack reproduced their certified reads exactly (ep411 final cube_b byte-identical; eye exact; spec03 mirror exact; cable seated [24, 25]). K1 did not fire. K2/K3/K4 did not fire (no candidate judged from telemetry anywhere in this record; every completion claim cites an execution record).

## Per-scene results

Metrics: frames · still s · reversals · path efficiency (slicing-pilot kin_measures, identical instrument as pilot 1). Durations-to-completion (F2) are in each PACKAGE.md.

### block.twin.ep411 (falsifier scene; baseline 501 f · 5.70 · 24 · 0.262)

| attempt | design | frames | still | rev | eff | outcome |
|---|---|---|---|---|---|---|
| E1 | warp, grasp window protected | 415 | 3.80 | 24 | 0.262 | FAIL — cube on mat, pilot-1 A signature |
| E2 | warp, ≥f270 at 1:1 | 439 | 4.00 | 24 | 0.262 | FAIL — final identical to E1 to 5 dp |
| E3 | warp, early approach only | 439 | 4.00 | 24 | 0.262 | FAIL — same landing spot |
| E4 | warp, hold 36→8 + retreat only | 463 | 4.15 | 24 | 0.262 | FAIL — pilot-1 A's landing spot to ~1e-4 |
| E5 | warp, full hold + all 1:1, retreat 40→30 | 491 | 5.55 | 24 | 0.262 | **COMPLETE** — final byte-identical to certified |

F8 distribution: 5 attempts, 1 completer; durations median 439, spread 415–491. Mechanism isolated: E4 vs E5 differ ONLY in the initial hold (8 vs 36 f) before release — the hold is load-bearing settle.

### eye.spec.spec00 (baseline 695 f · 6.45 · 27 · 0.255; mechanical best B: 565 · 0 · 10 · 0.348)

| attempt | design | frames | still | rev | eff | outcome |
|---|---|---|---|---|---|---|
| Y1 | Hermite, boundaries+midpoints, vel 1.0 | 565 | 0.0 | 22 | 0.295 | **COMPLETE** — dominates baseline; loses to B on rev/eff |
| Y2 | Hermite, vel 0.5 | 565 | 0.0 | 20 | 0.301 | FAIL — carton outside basket |
| Y3 | Hermite, boundaries only, vel 1.0 | 565 | 0.0 | 10 | 0.337 | FAIL — abort f285, jaw×platform −14.1 µm at grasp entry |
| Y4 | Hermite, boundaries only, vel 0.5 | 565 | 0.0 | 10 | 0.344 | FAIL — abort f281, same pair −17.8 µm |
| Y5 | warp, B's timing on hint path | 565 | 3.85 | 37 | 0.255 | **COMPLETE** — mixed metrics (rev regresses vs baseline) |

F8 distribution: 5 attempts, 2 completers; all attempts 565 f by design (spread 0). Hermite dose read: pass-through velocities at full scale complete but overshoot (rev 22); halving them breaks the drop; boundary-only waypoints graze at grasp entry at both scales.

### block.spec.spec03 (baseline 2024 f · 82.35 · 450 · 0.360; mechanical best B2: 377 · 0 · 11 · 0.458, offset 0.88 mm)

Completion read = mirror final state (F7; strict records filed in each package).

| attempt | design | frames | still | rev | eff | outcome |
|---|---|---|---|---|---|---|
| P1 | Hermite, B2 waypoints, degenerate spans re-budgeted, vel 1.0 | 413 | 0.0 | 26 | 0.429 | **COMPLETE** (mirror) — offset ~15.2 mm; strict abort f62 −0.93 µm graze class |
| P2 | Hermite, vel 0.5 | 413 | 0.0 | 20 | 0.446 | FAIL — cube_a grounded apart |
| P3 | min-jerk, B2 waypoints, re-budgeted spans | 413 | 0.80 | 11 | 0.458 | FAIL — cube_a grounded apart (B2's metric twin, physics fail) |
| P4 | Hermite, vel 0.75 | 413 | 0.0 | 24 | 0.438 | FAIL — cube_a grounded apart |
| P5 | warp, hint path at ~0.25× per segment | 509 | 13.80 | 307 | 0.368 | **COMPLETE** (mirror) — offset ~4.4 mm; strict abort f117 −1.15 µm graze class |

F8 distribution: 5 attempts, 2 completers; durations median 413, spread 413–509. Named interaction: B2's degenerate 1-frame spans were load-bearing in ITS success — P3 reproduced B2's path metrics exactly (rev 11, eff 0.458) with the spans re-budgeted and failed; P1 completed with the same re-budgeting under a different profile. The variable is profile×timing, recorded as an interaction, not resolved further.

### cable.spec.spec19 (baseline 1002 f · 40.90 · 51 · 0.333, seated [24, 25], contact-free tail 0.26 s; pilot-1 A: 277 f, seated [24, 25], tail 0 — founder-DISPUTED)

| attempt | design | outcome |
|---|---|---|
| C1 | warp front + authored lift-clear retreat | FAIL — seated [23]; **retreat SUCCESS: contact-free tail ≈3.0 s (6009/9600 substeps)** |
| C2 | C1 with gentler steer (one variable) | FAIL — seated [23]; tail intact (6023/9600). Steer timing is not the seating variable |
| C3 | pilot-1 A's front verbatim to release end + authored retreat | FAIL — seated [23]; tail 5765/7500. **A's seating completes during its in-contact retreat** |
| C4 | A verbatim (277 f) + fast appended lift (25 f) | FAIL — seated [] — the lift extracted the cable from the clip |
| C5 | A verbatim + slow appended lift (80 f) | FAIL — seated [] — rise speed is not the variable either |

**Cable mechanism (the pilot's deepest result):** at the end of A's stream the jaw is LOAD-BEARING under the cable — the founder's dispute observation ("the jaws appear to still support the cable"), now measured three independent ways. Seating completes only with the in-contact retreat intact (C3); any post-hoc rise extracts the cable at any speed (C4/C5); a front-authored retreat disengages cleanly (C1/C2 tails ≈6000 substeps) but the warp fronts break the seating rhythm (C1/C2). The precisely-stated open problem for the next iteration: front and retreat must be designed together, with separation initiated from the retreat's own contact configuration (the certified hint's form) while the front's seating rhythm is preserved — neither half survives being designed separately. The founder's D-B ruling (the certified cable baseline's contact-through-retreat is a defect, to be re-solved) stands as the frame for that work; this pilot did not solve it.

## F4 skill-credit read (per scene, completers only)

- ep411 E5: still-time + duration only → smoother SOLUTION, not skill evidence.
- eye Y1: path improvement over baseline (rev 27→22, eff 0.255→0.295) → meets the F4 bar vs the baseline; still below the mechanical best's path metrics.
- eye Y5: no path improvement (rev regresses) → not skill evidence; a completer with mixed metrics.
- spec03 P1: path improvement over baseline (rev 450→26, eff 0.360→0.429) → meets the F4 bar vs the baseline; below B2.
- spec03 P5: path improvement over baseline on all four (rev 450→307, eff 0.360→0.368, still 82.35→13.8) → meets the F4 bar vs the baseline; far below B2 on path metrics.
- Overall: against CERTIFIED baselines the frontier method improves path metrics on 3 of 5 completers; against the MECHANICAL bests it improves none. Skill claims rest on these distributions (F8), not on any single run.

## F1 (smoother-means-shorter) read

Every completer is shorter than its certified baseline (491<501, 565<695 ×2, 413<2024, 509<2024). No F1 exception needed invoking.

## Cold-transfer read (F10) — NOT RUN, with reason

The roster's cold-transfer leg (Gemini via agy, one eye attempt) was not executed: agy is installed on the DGX (verified 2026-12-03 ~21:33 CT) but a Gemini driver session belonging to another lane was live on the DGX at check time (pid 244258, an ep453 solving session), and the agy pools are quota-shared per the standing record. Launching a concurrent agy session risked starving a live lane (play-nice rule). The read remains owed; unblock = a quiet agy window. This is reported as a gap, not silently dropped.

## Gaps and blockers

1. **Cable slot shortfall** — 0/5 completers; mechanism fully recorded above; next-iteration problem statement is precise. No package was fabricated for the slot.
2. **Cold-transfer read owed** (above).
3. **Panel certification is a separate step** — all 10 packages are QUEUED. Nothing in this pilot is certified.
4. Package videos are single rendered multiview files from each candidate's own execution (the pilot-1 package format); the panel step may re-render/widen as it requires.

## What the founder asked vs what the record shows

Asked: ten new solutions on the mechanical pilot's scenes, frontier-model method, iterating on all accumulated material. Delivered: ten panel-ready packages (5 solutions + 5 dwell variants) across ep411 (falsifier, additional per pre-registration), eye ×2, spec03 ×2 — with the cable solution slot an honestly-reported shortfall whose failure produced the pilot's most valuable finding. The frontier method did NOT beat the mechanical baselines' path metrics on eye/spec03; it beat the certified baselines, completed the scene the mechanical method could not complete at all, and isolated two load-bearing mechanisms (ep411's hold; cable's retreat-contact seating) that no metric in pilot 1 could see.

---

## Postscript — panel outcome (2026-12-04)

The two-judge panel this file left queued has now run. On 2026-12-04 the ten packages went to the two-judge sandboxed certification panel — Leg A (holistic video read) and Leg B-prime (Muse Wonder, primitive-decomposition read) — each leg judging the full three-camera video of every package against the living clean-solution criteria as ratified on 2026-12-03. **All ten packages passed: 10 of 10, both legs, no splits.** The five frontier-model solutions (E5, Y1, Y5, P1, P5) and their five terminal-dwell variants stand as panel-certified smooth solutions.

The verdicts are published beside this file, in the panel-results folder: start with [panel-results/PANEL_SUMMARY.md](panel-results/PANEL_SUMMARY.md), which links both legs verdict files (LEG_A_VERDICTS.md, LEG_BPRIME_VERDICTS.md) and the Leg B-prime primitive ledger (LEG_BPRIME_PRIMITIVE_LEDGER.json). Nothing above this postscript has been changed — the QUEUED, not judged lines were true when written, and this outcome postdates them.

Two scope notes, carried from the panel summary: the cable slot remains a shortfall (no cable completer existed, so no cable package was before the panel and nothing here certifies a cable solution), and certification is not skill credit — the F4 read in the headline above, of which solutions count as smoothing-skill evidence, is unchanged.
