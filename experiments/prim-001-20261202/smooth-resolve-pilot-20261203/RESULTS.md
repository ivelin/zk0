# RESULTS — Hint-guided smooth re-solve pilot (2026-12-03)

Design: `PILOT_DESIGN.md` (pre-registered; execution amendments appended).
Run record: `runs/RUN_MANIFEST.md`; raw execution records in `runs/`;
harness in `harness/`; candidate streams in `candidates/`.

**Headline:** of 11 candidate attempts across 4 scenes, **5 completed their
task and Pareto-dominate their scene's certified baseline** on the measured
metrics (reversals, still-time, path efficiency) — on 3 of 4 scenes. All 5
are **QUEUED for the two-judge panel; none is panel-certified** (panel
status below). One scene (block.twin.ep411) produced no completing
candidate. Dominance here is a mechanical replay-verification read, never
a panel outcome.

## Baselines re-verified on the pilot seat stack first (kill condition K1)

| scene | certified read | seat reproduction |
|---|---|---|
| block.twin.ep411.texvar2 | final cube_b [0.23957, 0.03102, 0.04499]; grasp f283; release f460; success | **exact** (same values, same frames, success TRUE) |
| eye.spec.spec00.texvar1 | carton [0.1809, 0.14168, 0.0151]; success | **exact** (success TRUE) |
| block.spec.spec03.texvar1 | cube_a [0.28054, −0.08562, 0.04499] on cube_b [0.28179, −0.07759, 0.01499]; xy offset 8.13 mm | **exact via the mirror (distill-route) read**; the canonical enforce_replay D2 rule aborts the baseline itself at frame 441 (fixed jaw × mat, −4.857 µm) — route note below |
| cable.spec.spec19 | seated segments [24, 25]; grip_q 1.2 | **exact** (replay19 route) |

## Per-scene results (metrics: still-time s ↓ · reversals ↓ · path efficiency ↑, slicing-pilot `kin_measures` on the command stream)

### block.twin.ep411.texvar2 — baseline 5.70 s · 24 · 0.262 (501 frames)
| attempt | frames | still | rev | eff | physics outcome |
|---|---|---|---|---|---|
| A de-paused re-time | 456 | 3.40 | 24 | 0.262 | **FAIL** — grasped, dropped the cube mid-carry (jaw contact lost), re-grasped, cube_b ended on the mat unstacked; enforce success FALSE |
| B waypoint re-plan | 385 | 0.00 | 7 | 0.470 | **ABORT** frame 94 — shoulder × cube_b contact (−1.21 µm), enforcement |
| B2 (+ mid waypoints) | 387 | 0.00 | 11 | 0.351 | **ABORT** frame 143 — shoulder × cube_b again (−0.54 µm) |

No completing candidate. The B-family re-planned transit grazes cube_b at
the shoulder where the hint's own path cleared it; A's pause removal broke
the carry. Both failure signatures are the physics engine's settled state,
reported as measured.

### eye.spec.spec00.texvar1 — baseline 6.45 s · 27 · 0.255 (695 frames)
| attempt | frames | still | rev | eff | physics outcome |
|---|---|---|---|---|---|
| A de-paused re-time | 642 | 3.75 | 27 | 0.255 | **COMPLETE** — enforce success TRUE; carton [0.1807, 0.14178, 0.0151], in basket → **dominates** (still ↓, rev =, eff =) |
| B waypoint re-plan | 565 | 0.00 | 10 | 0.348 | **COMPLETE** — enforce success TRUE; carton [0.18228, 0.14047, 0.0151] → **dominates on all three** |

### block.spec.spec03.texvar1 — baseline 82.35 s · 450 · 0.360 (2024 frames)
Completion read = mirror final-state read (route note below).
| attempt | frames | still | rev | eff | physics outcome |
|---|---|---|---|---|---|
| A de-paused re-time | 461 | 3.50 | 450 | 0.360 | **COMPLETE** — cube_a stacked on cube_b with contact, xy offset 5.19 mm (baseline 8.13 mm) → **dominates** (still ↓↓, rev =, eff =) |
| B waypoint re-plan | 375 | 0.00 | 3 | 0.606 | **FAIL** — both cubes ended grounded apart, no stack, no contact |
| B2 (+ mid waypoints) | 377 | 0.00 | 11 | 0.458 | **COMPLETE** — cube_a stacked on cube_b with contact, xy offset 0.88 mm → **dominates** |

### cable.spec.spec19 — baseline 40.90 s · 51 · 0.333 (1002 frames)
| attempt | frames | still | rev | eff | physics outcome |
|---|---|---|---|---|---|
| A de-paused re-time | 277 | 1.45 | 51 | 0.333 | **COMPLETE** — seated [24, 25] (the certified criterion), grip_q 1.2 → **dominates** (still ↓↓, rev =, eff =) |
| B waypoint re-plan | 183 | 0.00 | 18 | 0.395 | **FAIL** — seated [] (cable never seated) |
| B2 (+ mid waypoints) | 191 | 0.45 | 25 | 0.378 | **FAIL** — seated [] (grip closed on the cable, 17 jaw-cable pairs at end, not seated) |

## Route note (spec03) — read before quoting spec03 rows

The canonical `enforce_replay` D2 rule (any non-weld contact involving
gripper links aborts) fires at micrometre-scale jaw grazes for **every**
spec03 stream including the certified baseline (baseline: frame 441,
−4.857 µm; A: frame 56, −10.5 µm; B: frame 84, −0.58 µm; B2: frame 348,
−0.49 µm). The scene's certification of record was the lane's
census-form/mirror route, which reproduces the certified final state
exactly; spec03 completion is therefore read on that route, with the
enforce aborts reported alongside. This is the same route-form situation
the record already documents for tool.twin.ep885 (−0.078 µm). The pilot
invented no threshold: the mirror read asks only whether the certified
final state (stacked, in contact) was reached.

## What the mechanisms actually did (honest reading)

- **A (de-paused re-time)** cannot change reversals or path efficiency by
  construction — its dominance is carried by still-time alone. Its real
  finding is empirical: the certified streams' held frames were
  **load-bearing in 1 of 4 scenes** (ep411's carry) and removable in 3.
  On the 3, the task still completes end-to-end in physics with the pauses
  gone — a genuine smoother whole-scene solution, not an edited recording.
- **B (waypoint re-plan)** is the only mechanism that improves all three
  metrics, and it completed only 1 of 4 scenes (eye). Its failures are
  geometric: joint-space minimum-jerk transits graze or displace objects
  the hint's original path avoided, and cable seating does not survive
  re-timing. **B2** (hint mid-segment waypoints) rescued spec03 (offset
  0.88 mm, the tightest stack in the pilot) but not ep411 or cable.
- No attempt was patched, stitched, or frame-cut after a failure; failed
  attempts stand as recorded.

## Panel certification status

The 5 completing, dominating candidates are packaged in `panel-queue/`
(candidate stream + 3-camera multiview video rendered from the
candidate's own execution + mechanical replay records + task text):

- `eye.spec.spec00.texvar1__A` — QUEUED
- `eye.spec.spec00.texvar1__B` — QUEUED
- `block.spec.spec03.texvar1__A` — QUEUED (carries the route note)
- `block.spec.spec03.texvar1__B2` — QUEUED (carries the route note)
- `cable.spec.spec19__A` — QUEUED

**No panel has run yet; no outcome is claimed.** Render re-executions
reproduced each candidate's official final-state read exactly, so each
video matches its filed telemetry.

## Kill-condition check

K1 baselines reproduced (spec03 via its route of record) · K2 failures
ended attempts, nothing patched · K3 not triggered (dominance-with-
completion exists on 3 scenes) · K4: every constant in the pilot traces
to a measurement or the design's cited derivations; the one soft spot is
named in the design (B's segment frame budgets derive from the slicing
pilot's own still-frame counts — a method choice, recorded as such).

## Blockers / gaps encountered (all harness-side, none physics)

1. Seat-stack staging gaps fixed en route: calibration JSONs read at
   import by `build_scenes.py`; cable lane's `ik3.py` module; a masked
   exit code in the first `run_replay.sh`; missing `imageio` in the seat
   venv (installed `--no-deps` into a pilot-local `pylibs/`, shared venv
   untouched); headless GL needed `MUJOCO_GL=egl`. Each is logged in
   `PILOT_DESIGN.md` amendments + `runs/RUN_MANIFEST.md`.
2. The trajectory-hint solver of the solution-finding harness does not
   exist as a callable (the skill is a doctrine document; its historical
   generators are per-lane and hint-blind). The pilot ran the smallest
   runnable version per the design: hint-as-waypoints + hint-as-seed
   (A/B/B2), stated in `PILOT_DESIGN.md` §2.
3. Ring scenes remain excluded until the contact-episode convention is
   decided (design §1) — the pilot does not invent one.

---

## Terminal-dwell treatment (founder ruling 2026-12-03 ~08:54 CT — executed same morning, batch 5)

The ruling (full text in `PILOT_DESIGN.md` Amendment 2) superseded the
pilot brief's "dwell out of scope" line: terminal holds are ADOPTED with
conditions — actively simulated settles only; natural settle points /
Navigator-gated seams only (here: the terminal seam); grip state = the
solution's own (never forced); length derived from measurement, with
**real Navigator wait time flagged as an unmeasured GAP**.

**Dwell length derivation:** pooled still-run distribution of the four
certified hint streams (n=92 maximal exact-zero arm-step runs, measured
by `harness/still_runs.py`): median **12 frames = 0.60 s** (p25 7 f,
p75 20 f). The hints' own terminal still runs were rejected as the
source (0 s / 0.50 s / 2.35 s / 11.45 s — spec03's is the finder-thinking
bloat this pilot removes). Each D-variant = its parent candidate + 12
frames of the parent's own final command, stepped through physics by
the executors (actively simulated; no frames pasted into a recording).

**Results — all five D-variants held:**

| variant | completion through the dwell | object drift during dwell | final-frame tail | grip at end |
|---|---|---|---|---|
| eye A+D | enforce success TRUE; carton final identical to parent | 0.0 mm | no contacts among carton/jaw/gripper — contact-free | qpos 1.4499 (open end), = parent |
| eye B+D | enforce success TRUE; final identical to parent | 0.0 mm | no contacts — contact-free | 1.4499, = parent |
| spec03 A+D | stack maintained (mirror read); cube_a×cube_b contact at end | 0.0 mm (both cubes) | contacts ONLY cube_a×cube_b — jaw disengaged | 1.4443 (parent 1.4275; command unchanged by construction) |
| spec03 B2+D | stack maintained; contact at end | 0.0 mm | contacts ONLY cube_a×cube_b — jaw disengaged | 1.4417 (parent 1.4147) |
| cable A+D | seated [24, 25] maintained | n/a — replay19's record carries no per-frame positions (named gap) | jaw-cable pairs 0; non-jaw arm-cable 0 | grip_q 1.2, = parent and certified record |

Spec03's enforce-D2 aborts are unchanged by the dwell (A+D frame 56,
B2+D frame 348 — the same µm grazes as the parents and the baseline's
frame 441); the route note above applies verbatim.

**Panel status:** the five D-variants are packaged in `panel-queue/`
alongside their parents (10 packages total), all **QUEUED, none judged**.
The dwell is the final 0.60 s of each D-variant's video.

## Founder review (2026-12-03 13:06–13:16 CT) — full verdicts in `FOUNDER_REVIEW.md`

The founder viewed all 10 packages (full multiview). Verdicts: eye A / B / AD / BD — PASS; block A / B2 / AD — PASS (A: long pause before the final stack; B2 smoother than A; AD: small pause remains); cable A — DISPUTED (jaws appear to still support the cable at the end instead of disengaging completely); cable AD — DISPUTED (smooth, but after seating and disengaging the jaws lift and catch the cable — possible fail-after-complete). Block B2D was not founder-reviewed in this session. Founder decision D-A (2026-12-03 ~13:22 CT): cable A and AD are re-issued as DISPUTED — the panel's 10/10 PASS stands as the panel's record, with 2 packages founder-disputed under the jaw-disengagement standard. Headline: 10/10 panel PASS, 2 founder-disputed.
