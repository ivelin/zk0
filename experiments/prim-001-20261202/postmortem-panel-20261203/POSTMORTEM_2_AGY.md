# POSTMORTEM 2 — agy (Gemini-family frontier model), independent expert

- **Produced by:** agy CLI (Google Antigravity CLI) on the DGX Spark (`spark-9045`), run by a coordinator per the standing CLI-agents-first rule. agy auto-routed its own model mix — no model tier was named in the brief.
- **Date/time:** 2026-12-03, session launched 12:15:24 CT, postmortem completed ~12:22 CT (AGY_EXIT=0).
- **Session:** tmux `pilot-postmortem-agy` on the DGX (cleaned up after retrieval). Run record on the DGX: `~/muse-work/pilot-postmortem-agy-20261203/` (staged inputs, BRIEF.md, run.sh, agy_run.log, POSTMORTEM_AGY_RAW.md).
- **Files agy read (staged on the DGX from the VM records; agy's run log confirms all five):** PILOT_DESIGN.md, RESULTS.md, LEG_A_VERDICTS.md, LEG_BPRIME_VERDICTS.md (both from smooth-resolve-pilot-20261203/panel-results/), and FOUNDER_RULINGS_20261203.md (the PROGRESS_LOG.md founder-ruling entries of 2026-12-03 ~11:57 / ~12:05 / ~12:06 / ~12:13 CT, extracted for staging), plus the coordinator's BRIEF.md carrying the postmortem brief verbatim.
- **Coordinator note:** the first launch failed on an agy CLI flag-order error (`--print` consumed the next flag as its prompt; exit 2, no model call made) and was relaunched with the corrected invocation; the run above is that second, successful launch. The text below the line is agy's postmortem, verbatim and unedited.

---

# Independent Postmortem — `zk0.bot` PRIM-001 Smooth Re-Solve Pilot (2026-12-03)

- **Role:** Independent expert postmortem (Step 3 of the 2026-12-03 ~12:05 CT founder sequence, for reconciliation with the smoothing-skill expert review in Step 4).
- **Evidence base read in full:** `BRIEF.md`, `PILOT_DESIGN.md`, `RESULTS.md`, `LEG_A_VERDICTS.md`, `LEG_BPRIME_VERDICTS.md`, `FOUNDER_RULINGS_20261203.md`.
- **Standing constraints honored throughout:** No thresholds, bands, or scoring numbers are invented anywhere in this document. Every numeric quantity cited traces either to a direct measurement in the staged records, arithmetic directly over those measurements (explicitly shown), or a founder ruling; every missing quantity is flagged as an unmeasured **GAP** or **OPEN DECISION**. Physics questions are deferred to MuJoCo's settled state.

---

## Executive Summary

The 2026-12-03 PRIM-001 smooth re-solve pilot was cleanly executed as a reproducible physics-verification experiment, and **mis-scoped as a solver test**. It ran three deterministic mechanical transforms (`A` de-paused re-time, `B` minimum-jerk waypoint re-plan, `B2` `B` + hint mid-segment waypoints) across 4 certified sim scenes (`11` total candidate attempts), achieving `5/11` end-to-end physics completions across `3/4` scenes (`eye.spec.spec00.texvar1`, `block.spec.spec03.texvar1`, `cable.spec.spec19`) and `0/3` on `block.twin.ep411.texvar2`. All `5` completers Pareto-dominated their scene baselines on `kin_measures` and satisfied the founder's retroactive ~12:06 CT strict-shorter-duration ruling. All `5` parents plus their `5` actively simulated terminal-dwell (`+12` frames = `0.60 s`) variants then passed blind two-judge 3-camera video certification (`10/10 PASS`, zero splits, zero `INDETERMINATE`s).

However, as the founder ruled at ~11:57 CT, **the pilot never tested the intended smoothing solver** — a frontier model operating inside the original solution-finding harness, reasoning over layered hints (cameras, telemetry, certified trajectory, solving notes, decision traces), and developing a reusable smoothing skill. Because no callable hint-conditioned solver existed, the pilot author pre-registered and executed mechanical transforms in its place. Those results remain valuable **mechanical baselines** and yield sharp diagnostic findings (especially across the `6` failures and the panel's qualitative corpus observations), but the core AI smoothing-skill hypothesis remains untested.

---

## (a) What the Pilot Actually Proved — and Did Not Prove

### What the pilot actually proved

1. **Whole-scene physics re-execution is viable without post-hoc stitching or frame-cutting.**
   Every candidate stream was executed end-to-end through MuJoCo `4.0.1` (STS3215 position servos, P5 full actuation, timestep `0.0005 s`, command rate `20 Hz` / `0.05 s` per frame). Render re-executions reproduced each completer's official final-state read identically (`RESULTS.md`), and blind two-judge video review certified all `10` queued packages (`5` parents + `5` dwell variants) `10/10 PASS` with zero inter-leg splits (`LEG_A_VERDICTS.md`, `LEG_BPRIME_VERDICTS.md`).

2. **Held command frames in certified hints are empirically split between removable thinking pauses and physically load-bearing settles.**
   Attempt `A` (removing every frame whose 6-channel command equals the preceding frame) directly tested the 2026-12-01 panel claim that long pauses in certified trajectories are removable finder-thinking bloat (`PILOT_DESIGN.md` §2):
   - **Removable in 3 of 4 scenes:** `eye` (`695 → 642` frames; `−53` frames / `−2.65 s`), `spec03` (`2024 → 461` frames; `−1563` frames / `−78.15 s`), and `cable` (`1002 → 277` frames; `−725` frames / `−36.25 s`) all completed end-to-end in physics and passed panel certification with those held frames removed.
   - **Load-bearing in 1 of 4 scenes:** on `ep411`, removing `45` held frames (`501 → 456` frames; `−2.25 s`) broke the grasp/carry (jaw contact lost mid-carry, cube dropped, re-grasped, left unstacked on mat). This proves empirically that **command-level stillness is not equivalent to physical equilibrium** under position-servo dynamics.

3. **Concrete quantitative mechanical baselines now exist across 4 scenes (including under the ~12:06 CT duration ruling).**
   All `5` completers strictly beat their baselines in duration (`eye A: 642 < 695`, `eye B: 565 < 695`, `spec03 A: 461 < 2024`, `spec03 B2: 377 < 2024`, `cable A: 277 < 1002`) while Pareto-dominating on `kin_measures`. Mechanical waypoint re-planning achieved all-metric dominance (improving still-time, reversals, path efficiency, and duration simultaneously) on `eye B` (`0.00 s` still, `10` rev vs `27`, `0.348` eff vs `0.255`) and — with mid-segment waypoints — on `spec03 B2` (`0.00 s` still, `11` rev vs `450`, `0.458` eff vs `0.360`, stack xy offset `0.88 mm` vs `8.13 mm` baseline). Any future intelligent smoother now has concrete mechanical floors to beat, not just raw rough baselines.

4. **Blind mechanical interpolation fails systematically whenever geometry, contact mechanics, or dynamics are tight.**
   Across the `B` and `B2` re-planning attempts, `5` of `7` failed (`ep411 B`, `ep411 B2`, `spec03 B`, `cable B`, `cable B2`). This provides direct empirical proof that collision-blind, contact-blind joint-space interpolation cannot serve as a general smoothing method.

5. **Actively simulated terminal dwell preserves completed end states cleanly on all 5 completers.**
   Appending `12` frames (`0.60 s`, derived from the `n=92` pooled hint still-run median) of repeated final command, actively stepped through MuJoCo, maintained completion on `5/5` D-variants with `0.0 mm` measured object drift on `eye A+D`, `eye B+D`, `spec03 A+D`, and `spec03 B2+D`, `0` jaw-object contacts on all `5`, unchanged end grip states (`1.4499` eye, `1.4443`/`1.4417` spec03, `1.2` cable), and `5/5` blind panel `PASS` confirmation that the end state holds unchanged through the dwell (`RESULTS.md`, `LEG_A_VERDICTS.md`, `LEG_BPRIME_VERDICTS.md`).

6. **An end-to-end hashed execution, rendering, and certification packaging stack now runs on `popos!` under job guard.**
   After fixing five staging gaps, the program has a reproducible artifact layout (`runs/`, `harness/`, `candidates/`, `panel-queue/`) capable of feeding the two-judge sandboxed certification panel.

### What the pilot did NOT prove

1. **It proved nothing about the intended frontier-model smoothing solver or skill development.**
   No frontier model ever inspected a hint, viewed cameras, read telemetry/solving notes/decision traces, authored a trajectory, responded to a physics failure, or developed/transferred a smoothing skill (`FOUNDER_RULINGS_20261203.md`, ~11:57 CT). The central program hypothesis for Tier-2 smooth re-solving remains **completely untested**.

2. **It did not prove smooth re-solving works on hard clearance/dynamics scenes, deformable re-planning, or excluded scene families.**
   - `ep411` produced `0/3` completers.
   - `cable` produced `0/2` motion-re-plan completers (`cable A` only stripped dead frames, leaving all `51` reversals and `0.333` path efficiency untouched).
   - `ring` (`ep31.brave3`, `s1_spec01.wave3`), `tool` (`ep885`, `spec06`), and Tier G (`eye.twin.ep1643.placevar1`) never entered the pilot.

3. **It did not prove that "Pareto dominance + shorter duration + panel PASS" guarantees training-grade trajectory quality.**
   This is one of the sharpest methodological findings in the staged records:
   - `block.spec.spec03.texvar1__A` satisfied mechanical dominance, strict shorter duration (`461 < 2024`), and blind panel `PASS` — while retaining **all `450` direction reversals inside `461` frames (`23.05 s`)**, identical baseline path efficiency (`0.360`), and a **long mid-air suspended carry** (`~frames 130–420`, i.e., `~290` frames / `~14.5 s` @ `20 Hz`; `LEG_BPRIME_VERDICTS.md`).
   - `block.spec.spec03.texvar1__B2` dominated on all three `kin_measures` (`still = 0.00 s`) and duration (`377 < 2024`), yet **lingered around the placed cube for roughly `~frames 260–350` (`~90` frames / `~4.5 s` @ `20 Hz`)** before opening the jaws (`LEG_BPRIME_VERDICTS.md`). Because the arm was creeping slowly (non-zero joint step per frame), `kin_measures` recorded `0.00 s` still-time!
   Thus, weak Pareto dominance (`≤`/`≥` on reversals/efficiency carried solely by still-time reduction) and zero-step still-time both allow severe residual roughness and unproductive intra-episode lingers to pass as "smoother."

4. **It did not prove strict canonical D2 collision compliance on `spec03`.**
   Every `spec03` stream — baseline (`f441`, `−4.857 µm`), `A` (`f56`, `−10.5 µm`), `B` (`f84`, `−0.58 µm`), and `B2` (`f348`, `−0.49 µm`) — triggered canonical `enforce_replay` D2 aborts (`RESULTS.md`). Completion was read on the mirror/distill final-state route plus visual panel review; strict mechanical mid-trajectory non-collision enforcement was bypassed for `spec03`.

5. **It did not prove the operationally correct terminal-dwell duration or mechanical dwell stability on `cable`.**
   The `12`-frame (`0.60 s`) dwell length is a proxy derived from finder hint still-runs (`n=92` median), NOT real Navigator wait time — which remains an explicitly flagged unmeasured **GAP** (`PILOT_DESIGN.md` Amendment 2). In addition, `cable A+D` positional drift during dwell could not be measured mechanically because `replay19.py` carries no per-frame object positions (`RESULTS.md`).

6. **It did not measure AI solver economics, iteration dynamics, or cross-scene generalization.**
   Attempt counts, wall-clock cost, physics rollouts per solved scene, and whether a developing smoothing skill reduces errors on subsequent scenes were never tested.

---

## (b) Process Audit

### 1. Pre-registration discipline: strong execution hygiene, weak upstream intent verification

**What the pilot did well:**
- Pre-registered scene selection and **explicitly documented all 6 exclusions with measured causes** rather than silently cherry-picking (`PILOT_DESIGN.md` §1).
- Imported `kin_measures` unmodified from the slicing pilot and adopted Expert A §4.1 dominance verbatim without inventing thresholds (`§3`).
- Executed baseline smoke re-verification before candidate runs (`§4`, K1) and respected no-patching discipline after failures (K2).
- Appended Amendment 2 transparently after the ~08:54 CT founder dwell ruling, including the exact derivation (`n=92`, `p25=7`, `median=12`, `p75=20`) and honest flagging of the Navigator wait-time GAP.

**Audit defects found in the pre-registration record:**
1. **Pre-registration codified the wrong experiment.** Pre-registering A/B/B2 made the *execution* disciplined, but because pre-registration was self-authored and immediately executed without checking alignment against the founder's intent and the standing `ARM TRAJECTORY BY AI ONLY` rule (`FOUNDER_RULINGS_20261203.md`), it locked in a method deviation instead of preventing one.
2. **Audit-trail gap in `PILOT_DESIGN.md` amendments.** `RESULTS.md` (line 122) states that the 5 seat-stack staging fixes were *"logged in `PILOT_DESIGN.md` amendments + `runs/RUN_MANIFEST.md`."* Yet the staged `PILOT_DESIGN.md` jumps straight to **`Amendment 2 — TERMINAL DWELL`** with **no Amendment 1 present**. Additionally, Amendment 2 (line 66) states it supersedes the *"terminal dwell out of scope" line in §5*, whereas that line actually resides in **§2** (line 34), not §5 (Kill conditions). Minor clerical slips, but they show amendment logging was not verified by a diff/checklist.
3. **Metric-gaming vulnerability in pre-registered §3.** Making duration descriptive-only left the dominance test vulnerable to slow-crawl gaming (as Expert 1 flagged in the smoothing-skill review) until the founder closed it retroactively at ~12:06 CT. None of the 5 mechanical completers exploited it, but an optimizing AI model given §3 as written could have.
4. **Channel mismatch between Attempt A and `kin_measures` left unexamined in §2–§3.** Attempt A deduplicated identical **6-channel** frames (5 arm + gripper), whereas `kin_measures` measured still-time on the **5 arm joints** only. That is why `A` retained `1.45–3.75 s` of arm still-time (frames where the arm held still while the gripper actuated), whereas `B` compressed arm still-time to `0.00 s` by time-warping the gripper onto arm-moving segments — directly coupling arm motion into grasp/release windows. Pre-registration did not flag this channel asymmetry.

### 2. Kill conditions audit (`K1`–`K4`)

- **K1 (baseline smoke reproduction per scene) — Inconsistent standard between `tool.twin.ep885` and `block.spec.spec03.texvar1`:**
  - `tool.twin.ep885` was excluded in §1 because canonical D2 `enforce_replay` aborted at `f754` (`−0.078 µm`) and its mirror certification ran over a `1470`-frame stream that did not match the package's `990`-frame trajectory.
  - `block.spec.spec03.texvar1` was included with §1 specifying `enforce_replay.py` execution + mirror `final` fields matching `replay_control_nominal_harness.json`, while **§3 (line 42) bound every candidate to certification mode with *"D2 enforcement abort on any non-declared arm contact."***
  - When `spec03`'s baseline itself aborted canonical `enforce_replay` D2 at `f441` (`fixed jaw × mat`, `−4.857 µm`), the pilot did **not** trigger K1 (nor K2 on candidate aborts `f56`, `f84`, `f348`), instead falling back to the mirror final-state read and attaching a "route note."
  - *Audit verdict:* To be fair, `spec03`'s baseline did reproduce its package's `replay_control_nominal_harness.json` exact final state (unlike `ep885`'s `1470` vs `990` stream mismatch). However, degrading `spec03` to a final-state-only mechanical read silently turned off mid-trajectory mechanical collision enforcement — note `spec03 A`'s graze (`−10.5 µm`) was more than double the baseline's (`−4.857 µm`), yet both passed identically under the mirror read. Pre-registered K1/K2 rules should never contain a §1-vs-§3 contradiction that gets resolved ad hoc after the baseline runs.
- **K2 (attempt failure ends attempt, no patching):** Properly enforced on all 6 failures (`ep411 ×3`, `spec03 B`, `cable B/B2`). No trajectory stitching, frame-cutting, or post-hoc patching occurred. (Subject to the `spec03` D2 enforcement caveat above.)
- **K3 (pilot-level dominance check):** Not triggered (`3/4` scenes dominated). However, K3 was structurally too weak for a smoothing pilot: because Attempt `A` preserves reversals and efficiency identically (`=`/`=`), K3 could be satisfied purely by dead-frame removal without any motion-smoothing success at all.
- **K4 (no un-derived numbers):** Substantively honored — an uncommon strength. Every constant carried a derivation or was flagged as a GAP or logistics budget. Two boundary observations worth noting:
  1. The `12`-frame (`0.60 s`) dwell proxy passes K4 *formally* (derived from `n=92` hint still-runs), but is **conceptually mismatched** to the quantity it stands in for (finder-thinking pauses ≠ Navigator wait time). Amendment 2 appropriately flagged this as a GAP; the next pilot must ensure the proxy does not harden into a permanent undocumented default.
  2. **Panel-leg execution audit (minor compliance drift in Leg B′):** `LEG_BPRIME_VERDICTS.md` (line 6) declares *"frame-by-frame inspection of the release segment of every package and of the full final 0.60 s dwell of every D variant."* Leg B′ did inspect `eye AD` (`642–653`) and `eye BD` (`565–576`) frame by frame, but on `spec03 AD` (`461/465/472`), `spec03 B2D` (`377/381/388`), and `cable AD` (`277/281/288` + crops `280/288`) it actually spot-checked `3–4` frames out of `12` (`LEG_BPRIME_VERDICTS.md` lines 58, 64, 78) — even though `FOUNDER_RULINGS_20261203.md` (line 46) later summarized both legs as having inspected the dwell *"frame-by-frame, both legs."* Leg A's full 12-frame inspection plus `spec03` `0.0 mm` mechanical telemetry keep the `10/10 PASS` solid, but on `cable AD` (where `replay19.py` has no per-frame positions), Leg B′'s spot-check meant only Leg A actually inspected all `12` dwell frames.

### 3. Harness gaps exposed by the pilot

1. **Missing callable hint-conditioned AI solver (`RESULTS.md` Gap #2):** The solution-finding harness "skill" existed only as a doctrine document; historical generators were per-lane and hint-blind. There was no runtime loop through which a frontier model could ingest layered hints (multiview video/frames, telemetry, certified trajectory, solving notes, decision traces), propose/refine whole-scene command streams, execute them in MuJoCo, inspect settled physics + renders, and update a reusable skill artifact.
2. **Seat-stack staging fragility (`RESULTS.md` Gap #1):** Five runtime/environment issues had to be patched mid-pilot: import-time calibration JSONs required by `build_scenes.py`; missing cable-lane `ik3.py`; **a masked exit code in the first `run_replay.sh`** (high-severity harness defect — masked exit codes can turn crashes into silent false passes); missing `imageio` in the seat venv (workaround via pilot-local `pylibs/`); and missing `MUJOCO_GL=egl` for headless rendering. None were physics bugs, and all were isolated cleanly without modifying the shared venv, but their occurrence mid-pilot shows the seat stack lacked a packaged preflight self-test.
3. **Fragmented verification & telemetry routes across scene families:**
   - The `4` pilot scenes used **three** distinct verification routes (`enforce_replay` for `ep411`/`eye`; mirror final-state + advisory enforce for `spec03`; lane-specific `replay19.py` for `cable`), while excluded `ring` uses a **fourth** (`50 Hz` census harness) and Tier G lacks object/contact channels entirely.
   - `enforce_replay` D2's zero-tolerance abort fires on sub-micron to few-micron jaw×mat/floor grazes (`−0.078 µm` on `ep885`, `−4.857 µm` on `spec03` baseline, `−0.49` to `−10.5 µm` on `spec03` candidates). Under MuJoCo soft contacts, an uncalibrated binary abort on undeclared mat touches breaks certification parity across scenes and forces fallback to routes that drop mid-trajectory collision checking.
   - `replay19.py` lacks per-frame object/cable position telemetry (leaving dwell positional drift unmeasurable mechanically), and video alone cannot verify segment IDs `[24, 25]` (`LEG_A_VERDICTS.md`).
   - `spec03`'s top camera is dark and contributes little (`LEG_A_VERDICTS.md` line 59).

### 4. The Method Deviation: How It Happened and What Structural Change Prevents a Repeat

**Why a disciplined team still ran mechanical transforms where an intelligent model was intended:**

1. **Verbal concept brief + missing executable infrastructure → "ship what is runnable" drift.** The ~08:52 CT voice order specified the *outcome* (certified trajectory as hint for a fresh smoother whole-scene re-solve) without restating the *agent architecture* — even though `ARM TRAJECTORY BY AI ONLY` was a standing program rule (`FOUNDER_RULINGS_20261203.md`). When the pilot author found no callable hint solver in the repo, the author treated "pilot" as "run the smallest executable stand-in on `popos!` this morning" rather than stopping and escalating the missing solver as a blocker.
2. **Streetlight / tool-availability bias from the immediately preceding slicing pilot.** The slicing pilot (`slicing-pilot-20261203`) had just produced `segments_final.json` and `kin_measures`. Having segment boundaries and still-time measurements ready on disk pulled the design magnetically toward A (frame deduplication) and B (min-jerk between segment boundaries) — classic path-of-least-resistance substitution.
3. **Self-approved pre-registration with no upstream "Intent & Invariant Gate."** Because the same agent authored `PILOT_DESIGN.md`, resolved the missing-solver gap inside §2, and immediately launched `popos!` batches, there was no checkpoint comparing the concrete implementation against standing program rules (`ARM TRAJECTORY BY AI ONLY`) before compute ran.
4. **Superficial structural compliance masked the category error.** Because A/B/B2 executed end-to-end through MuJoCo (honoring "no slicing-then-gluing / no cosmetic post-smoothing") and improved `kin_measures`, the output *looked* like a compliant re-solve pilot — obscuring the fact that the *trajectory author* was a blind mathematical transform rather than an intelligent agent.

**Structural changes that prevent a repeat:**
1. **Add Kill Condition `K0` (Pre-Run Architecture & Invariant Gate):** Before any pilot compute launches, `PILOT_DESIGN.md` must carry an explicit **Method-Class & Standing-Rule Attestation**:
   - Declared track: `AI_SOLVER_SKILL` (method of record) vs `MECHANICAL_BASELINE` (non-AI comparator).
   - Compliance check against every standing program invariant (including `ARM TRAJECTORY BY AI ONLY`).
   - Callable dependency check: does the intended solver interface exist and pass a 1-scene smoke call?
   - **Rule:** If a required callable does not exist, or if the design substitutes a non-AI method for an AI method, **`K0` halts execution automatically**. The turn's deliverable becomes either building the missing callable or getting explicit founder sign-off to run an explicitly labelled `MECHANICAL_BASELINE` pilot — never silent downgrade inside §2.
2. **Enforce two-key design sign-off (or independent pre-run red-team) before Batch 1:** A brief pre-run review by the founder or an independent reviewer reading `PILOT_DESIGN.md` against the founder's order and standing rules would have caught (i) the missing frontier-model solver, (ii) the `spec03` D2 route contradiction between §1 and §3, and (iii) the missing duration criterion *before* compute ran.
3. **Hard-separate baseline naming from solver naming across all artifacts:** Never title a mechanical-baseline run as the solver pilot. Prefixing artifact directories and manifests (`baseline-transforms-*` vs `ai-smooth-solver-*`) prevents downstream readers from citing baselines as the method of record.

---

## (c) Analysis of the Six Failed Attempts

| Scene & Attempt | Outcome & Measured Signature | Primary Classification | Root Mechanism & What It Teaches |
|---|---|---|---|
| **`ep411` A** (de-paused re-time) | **FAIL** (`456` vs `501` f; still `3.40` vs `5.70 s`). Grasped, dropped `cube_b` mid-carry (jaw contact lost), re-grasped, ended unstacked on mat. | **Method failure** interacting with **tight grasp/carry dynamics** | Removing `45` identical 6-channel command frames (`2.25 s`) broke a proven carry. Under STS3215 position-servo control (`0.0005 s` physics step vs `20 Hz` commands), held *commands* can mask active servo catch-up, grip-force build-up, or payload swing damping. **Teaches:** An intelligent smoother must distinguish *dead thinking pauses* from *load-bearing physics/servo settles* using telemetry (`qpos` vs `qcmd` tracking error, contact state, object velocity), never blind command deduplication. |
| **`ep411` B** (waypoint re-plan) | **ABORT f94** (`385` f; still `0.00 s`, rev `7`, eff `0.470`). `shoulder × cube_b` contact (`−1.21 µm`), D2 enforcement. | **Pure method failure** interacting with **tight workspace clearance** | Joint-space minimum-jerk interpolation ($\mathbb{R}^5$) between valid boundary poses swept a *non-end-effector* link (the **shoulder**) into `cube_b` in 3D workspace. **Teaches:** Smoothness in joint space does not preserve Cartesian link clearance; an intelligent smoother must reason over full-arm geometry (not just gripper pose) using camera views and object/link positions. |
| **`ep411` B2** (+ mid-segment waypoints) | **ABORT f143** (`387` f; still `0.00 s`, rev `11`, eff `0.351`). `shoulder × cube_b` again (`−0.54 µm`), D2 enforcement. | **Pure method failure** (blind bisection) + **tight clearance geometry** | Inserting the hint's midpoint cut penetration roughly in half (`−1.21 → −0.54 µm`) and delayed contact (`f94 → f143`), yet still grazed `cube_b`. Blindly densifying waypoints toward a noisy hint trades away smoothness without solving the clearance constraint. **Teaches:** Collision aborts require **semantic geometric replanning** (e.g., lifting/clearing the shoulder around `cube_b` based on the abort record + camera view), not blind midpoint interpolation. Also confirms `ep411` (`0/3`) as the premier stress test for the next pilot. |
| **`spec03` B** (waypoint re-plan) | **FAIL** (`375` f; still `0.00 s`, rev `3`, eff `0.606`; also D2 abort `f84`, `−0.58 µm`). Both cubes ended grounded apart, no stack, no contact. | **Method failure** (over-coarse waypoints + arm/grip phase compression) on **precision pick-and-stack** | Collapsing a `2024`-frame, `450`-reversal pick-and-stack into sparse segment boundaries (`3` reversals, `0.00 s` still-time) cut corners through the pick/place approach geometry and compressed arm-still grasp/release phases. Critically, **`spec03 B2` proved the scene IS smoothly solvable** (`0.88 mm` stack offset — tighter than baseline's `8.13 mm` — in `377` frames, `11` reversals). **Teaches:** Contact-segment boundaries alone omit critical **pre-grasp / vertical-lift / pre-place / vertical-descent** waypoints that an intelligent model understands from task semantics and visual alignment. |
| **`cable` B** (waypoint re-plan) | **FAIL** (`183` f; still `0.00 s`, rev `18`, eff `0.395`). `seated []` — cable never seated. | **Method failure** + **high intrinsic deformable-object difficulty** | Compressing `1002 → 183` frames (`50.10 s → 9.15 s`) with `0.00 s` still-time and blind min-jerk arcs destroyed path-dependent deformable routing and clip-seating mechanics (recall `cable A` needed `277` frames and showed a `~100`-frame seating settle in video). **Teaches:** Deformable routing/seating couples geometry with quasi-static contact/elastic relaxation; smooth re-solving must remove free-space bloat while respecting contact-rich insertion timing. |
| **`cable` B2** (+ mid-segment waypoints) | **FAIL** (`191` f; still `0.45 s`, rev `25`, eff `0.378`). `seated []`, **`grip closed on the cable, 17 jaw-cable pairs at end`**, not seated. | **Method failure** (gripper/arm phase desynchronization) + **deformable difficulty** | Even though the certified hint ends jaws-open (`grip_q = 1.2`), `B2` terminated with the jaws clamped onto the unseated cable (`17` jaw-cable pairs). Under §2, subtracting still-time from segments and flooring at `0.05 s` while linearly time-warping the gripper channel can starve the STS3215 gripper servo of opening time or misalign jaw actuation with arm retraction/insertion (confirming the exact frame-level mechanism requires inspecting the `B2` `qcmd`/`qpos` trace, not staged here). **Teaches:** Gripper actuation cannot be mechanically time-warped independently of servo dynamics and contact state; an intelligent solver reading `17 jaw-cable pairs at end` + wrist crops can directly diagnose and correct pinch/release failure. |

### Cross-cutting lesson from the 6 failures

The failures establish an empirical **difficulty gradient** across the 4 pilot scenes:
1. **`eye.spec.spec00.texvar1` (`2/2` pass):** forgiving drop-in-basket geometry; even blind `B` wins on all metrics.
2. **`block.spec.spec03.texvar1` (`2/3` pass):** rigid precision stacking; blind `B` cuts critical alignment corners, `B2` rescues it cleanly (`0.88 mm` offset), though canonical D2 mat grazes remain unresolved.
3. **`cable.spec.spec19` (`1/3` pass):** deformable routing/clip seating; de-pause `A` survives, both motion re-plans (`B`, `B2`) fail due to contact-path and gripper-timing sensitivity.
4. **`block.twin.ep411.texvar2` (`0/3` pass):** tight whole-arm shoulder clearance + fragile carry settling; defeats every mechanical baseline.

Every single failure on `B/B2` and `ep411 A` points directly to capabilities a frontier model in the solver harness possesses and mechanical transforms lack: **distinguishing physical settle from thinking pauses, reasoning over 3D whole-arm clearance from cameras + abort logs, preserving semantic pre-grasp/pre-place alignment, and coordinating gripper release with contact state.**

---

## (d) What the Panel Legs' Observations Mean for Training Corpus Use

The `10/10 PASS` certification proves that all `5` completers and their `5` D-variants satisfy task completion, visible disengagement, and contact-free tails. It does **not** mean all `10` packages are equally clean or ready for undifferentiated ingestion into a policy training corpus. The panel legs' qualitative observations expose six concrete corpus-engineering implications:

1. **Eye carton resting flat in the basket (`eye A`, `eye B`, `eye AD`, `eye BD` — both legs):**
   - *Evidence:* Both legs noted the carton starts upright on the platform and finishes lying flat on its side in the basket (`z = 0.0151` m, identical to the certified baseline's `[0.1809, 0.14168, 0.0151]`). Both passed it because the task ("place the carton in the basket") does not specify upright orientation.
   - *Corpus meaning:* This is **inherited from the baseline/task spec**, not introduced by smoothing. If orientation is genuinely unconstrained for this task, these trajectories are clean corpus examples (especially `eye B`/`BD`, which are smooth and direct). However, policies trained on them will learn flat/tipped placement inside baskets. **Action:** Confirm explicitly whether the task specification is orientation-agnostic; if upright placement is ever desired, encode it in the task spec and physics/panel criteria rather than expecting smoothness filtering to catch it.

2. **`spec03` short post-release tails AND severe residual mid-episode bloat (`spec03 A`, `spec03 B2`, `spec03 AD`, `spec03 B2D` — both legs):**
   - *Short tails / late release:* In `spec03 A` (`461` f), placement happens at `~f425–440` and jaw release/withdrawal at `~f450` (leaving `~11` frames / `~0.55 s` after release onset). In `spec03 B2` (`377` f), release/withdrawal is at `~f355–370` (Leg B′: *"the shortest tail of the block packages"*). For imitation/VLA training (especially chunked action prediction or Navigator-gated skill chaining), ultra-short post-release tails under-represent the "released, disengaged, episode complete" state and risk teaching policies to terminate or transition prematurely while jaws are still clearing the stack. **The D-variants (`AD`, `B2D`, +`0.60 s` simulated static hold) directly ameliorate this** — validating the founder's terminal-dwell design for corpus use (pending true Navigator wait-time calibration).
   - *Residual mid-episode bloat (critical corpus warning):*
     - `spec03 A` retains a **long mid-air suspended carry** (`~frames 130–420`, i.e., `~290` frames / `~14.5 s` @ `20 Hz`; `LEG_BPRIME_VERDICTS.md`) **and `450` direction reversals inside `461` frames**. Training a policy on `spec03 A` teaches mid-air freezing and high-frequency command chatter!
     - `spec03 B2` places `cube_a` at `~f240–260` and then **lingers around the placed cube for `~frames 260–350` (`~90` frames / `~4.5 s`, roughly a quarter of the entire episode)** before opening the jaws (`LEG_BPRIME_VERDICTS.md`), even though `kin_measures` reported `0.00 s` still-time because the arm was creeping slightly. Training on `B2` teaches a `~4.5 s` hesitant hover around a completed stack before releasing.
   - *Corpus meaning:* **Certified "smoother than baseline" ≠ "clean training demonstration."** `spec03 A` should be tagged strictly as a `MECHANICAL_BASELINE` stopgap (or excluded from final smooth-policy training once an AI smoother solves `spec03`), and `spec03 B2` should be flagged as carrying a `~4.5 s` pre-release linger that the intelligent smoother should eliminate.

3. **`cable A` / `cable AD` short post-release tail (`~0.9 s`), narrower gripper opening, seating hold, and dual-authority verification (`LEG_A_VERDICTS.md`, `LEG_BPRIME_VERDICTS.md`):**
   - *Short tail (`~0.9 s`) + deformable spring-back risk:* In `cable A` (`277` f), release starts at `~f255–265`, leaving `~0.9 s` before episode end. On deformable cables, elastic rebound/pop-out after release is a real physical failure mode; `cable AD`'s `+0.60 s` simulated hold verifies retention longer and gives a trained policy a cleaner post-release terminal distribution.
   - *Narrower gripper opening (`grip_q = 1.2` vs `~1.44–1.45` on eye/spec03):* Matches the certified baseline and achieves `0` jaw-cable pairs with clearly visible clearance (both legs). Not a defect, though multi-task policies trained across scenes will learn task-conditioned open widths — worth checking whether `1.2` is fixture-clearance optimal or an artifact of the cable baseline.
   - *`~5.0 s` seating hold (`~f150–250`) + `51` baseline reversals:* Unlike `spec03 A`'s mid-air pause, a hold over the clip during deformable seating may be partially load-bearing physics settle and partially residual hesitation; training on `cable A` inherits all `51` baseline reversals until an intelligent smoother re-plans it.
   - *Video cannot verify segment IDs `[24, 25]` (Leg A) and `replay19.py` lacks per-frame positions (`RESULTS.md`):* For training-corpus admission on cable tasks, **neither video alone nor telemetry alone is sufficient** — admission requires conjunctive verification (panel video `PASS` + `replay19` seated-segment `PASS`), and mechanical dwell-stability telemetry needs to be added to `replay19.py`.

4. **`spec03` dark top camera (`LEG_A_VERDICTS.md` line 59):**
   - If downstream visuomotor policies consume all three cameras (top / front / wrist), a dark top camera in `spec03` degrades visual training data quality — not just human/panel judging convenience. Lighting/exposure on `spec03`'s top camera should be audited before scaling corpus generation on that scene family.

5. **`spec03` sub-micron / micron jaw×mat grazes (sim-to-real corpus hazard):**
   - Although visually invisible and panel-`PASS`, `spec03 A` (`−10.5 µm` at `f56`) and `spec03 B2` (`−0.49 µm` at `f348`) both register unauthorized jaw×mat contacts under `enforce_replay`. Training a real-world policy on trajectories that touch the mat risks real-hardware table scraping whenever calibration/compliance differs from sim. (`B2` reduced baseline's `−4.857 µm` graze nearly 10×; `A` more than doubled it — another reason `A` is inferior corpus material.)

6. **Parent vs D-variant deduplication and provenance tagging:**
   - The `10` panel-certified packages represent **`5` underlying trajectories**, each duplicated with and without the `12`-frame terminal dwell. Corpus ingestion must **not** treat them as `10` independent demonstrations: ingest one canonical variant per trajectory (the D-variant, per the founder's terminal-dwell adoption, once dwell duration is calibrated to measured Navigator wait time) and attach explicit provenance metadata (`MECHANICAL_BASELINE` vs `AI_SOLVER_SKILL`) so mechanical stopgaps can be cleanly superseded.

---

## (e) Concrete Ordered Improvements for the Next Pilot Iteration

Per the brief, improvements are strictly separated into **(E1) Process, Harness, and Governance Fixes** (prerequisites before launch) and **(E2) What the Next Pilot Must Test About the Intelligent Smoother**. No thresholds, bands, or scoring numbers are invented; every missing constant or policy choice is explicitly marked.

### E1. Ordered Process, Harness, and Governance Fixes (Pre-Requisites)

1. **Install Kill Condition `K0` (Pre-Run Architecture & Invariant Gate) before any compute runs.**
   - Require every `PILOT_DESIGN.md` to declare: (a) Track (`AI_SOLVER_SKILL` vs `MECHANICAL_BASELINE`), (b) attestation against standing rules (`ARM TRAJECTORY BY AI ONLY`), and (c) verified existence of the required solver callable via a 1-scene smoke invocation.
   - If the intended callable does not exist, `K0` halts pilot launch; no silent fallback to heuristic transforms inside §2. Require founder (or independent reviewer) sign-off on `PILOT_DESIGN.md` before Batch 1.

2. **Build and smoke-test the callable hint-conditioned AI solver harness interface.**
   - Convert the solution-finding harness doctrine into a callable, hashed runtime interface that feeds a frontier model **layered hints** (synchronized multiview camera frames/video, structured telemetry including `qpos`/`qcmd` tracking error, contact/abort records, certified command trajectory, solving notes, and decision traces), executes proposed whole-scene streams end-to-end in MuJoCo, returns settled physics state + diagnostic telemetry + renders, and persists a version-hashed **smoothing skill document** across scenes.

3. **Harden the `popos!` seat stack into a self-checking preflight and close audit-trail gaps.**
   - Consolidate the 5 pilot staging fixes (`build_scenes.py` calibration JSONs, `ik3.py`, `MUJOCO_GL=egl`, `imageio` packaging, and **strict non-masked exit codes** in `run_replay.sh`) into an automated preflight script executed before K1 smoke tests.
   - Fix the missing `Amendment 1` and §2/§5 citation mismatch in the pilot record template; require a manifest-to-design audit check before declaring a pilot complete.

4. **Resolve verification-route, telemetry, and camera parity across scenes.**
   - **Adjudicate the `spec03` / `ep885` `enforce_replay` D2 mat-graze split:** Establish a single, physics-grounded handling of declared vs non-declared mat/floor contacts (derived from MuJoCo contact/scene geometry or an explicit founder/spec ruling — **do NOT invent an arbitrary micrometre cutoff**) so K1 and K2 apply identically across all scenes without silently disabling mid-trajectory collision enforcement.
   - **Upgrade `cable` `replay19.py` telemetry:** Log per-frame cable segment positions so dwell positional drift is measured mechanically (closing `RESULTS.md`'s named gap), and formalize conjunctive corpus certification (video `PASS` + `replay19` segment-ID `PASS`).
   - **Audit `spec03` top-camera lighting/exposure:** Restore usable top-view visibility for both AI solvers and panel judges/training data.
   - **Unblock future expansion (non-blocking for the 4-scene re-run):** Record founder/spec resolution of the **contact-episode convention** (unblocking `ring` scenes); keep `cable.spec.spec17.brave3` staged as the first held-out expansion scene (`PILOT_DESIGN.md` §1).

5. **Update pre-registered acceptance, reporting, and panel-compliance protocols.**
   - **Codify the ~12:06 CT duration ruling in §3:** Candidate counts as smoother only if it completes under its route of record, dominates on `kin_measures`, **AND** satisfies `candidate_solution_duration < baseline_solution_duration` (measured pre-dwell).
   - **Report dominance quality & intra-episode bloat transparently (no invented thresholds):** Distinguish *strict all-metric improvement* from *still-time-only weak dominance*; report **both 6-channel and 5-arm-joint still-time**; report **achieved (`qpos`) vs commanded (`qcmd`) kinematics** descriptively (to detect servo saturation/oscillation); and surface **longest non-productive hold/linger spans** descriptively for panel and founder review (**OPEN DECISION:** whether weak dominance like `spec03 A` remains sufficient for `AI_SOLVER_SKILL` acceptance, or whether strict improvement on reversals/path efficiency is required).
   - **Measure real Navigator wait time (unmeasured GAP):** Measure actual Navigator wait latency in the target runtime to replace the `12`-frame (`0.60 s`) still-run proxy; until measured, keep `12` frames tagged explicitly as `PROXY_PENDING_NAVIGATOR_MEASUREMENT`.
   - **Enforce panel-method compliance & corpus deduplication:** Require both panel legs to verify all dwell frames (closing Leg B′'s 3-frame spot-sampling drift on `spec03`/`cable`), and enforce 1-canonical-variant-per-trajectory deduplication + provenance tagging (`MECHANICAL_BASELINE` vs `AI_SOLVER_SKILL`) at corpus ingestion.

### E2. Ordered Experimental Agenda: What the Next Pilot Must Test About the Intelligent Smoother

1. **Test 1 — `block.twin.ep411.texvar2` first (founder-ordered acid test):**
   - Because mechanical transforms went `0/3` on `ep411`, running `ep411` first cleanly isolates AI reasoning from mechanical re-timing.
   - *Must test:* Can the frontier model read the hint + physics feedback (`A`'s carry drop; `B`/`B2`'s `shoulder × cube_b` D2 aborts), preserve load-bearing grasp/carry settling while cutting dead pauses, reshape whole-arm clearance around `cube_b` under canonical `enforce_replay` D2, and produce a panel-certified solution that dominates baseline `kin_measures` and strictly beats `501` frames?

2. **Test 2 — Beat both the rough certified baselines AND the mechanical baselines (`spec03`, `cable`, `eye`):**
   - Acceptance remains dominance over each scene's certified baseline (plus strict shorter duration and panel `PASS`); **diagnostic comparison** is against the best mechanical baseline on each scene:
     - **`block.spec.spec03.texvar1`:** Can the intelligent smoother beat `B2` (`377` f, `0.00 s` still, `11` rev, `0.458` eff, `0.88 mm` offset) by eliminating both `A`'s `~14.5 s` suspended carry / `450` reversals AND `B2`'s `~4.5 s` post-place gripper linger, delivering a prompt clean release, and ideally clearing the mat with zero canonical `enforce_replay` D2 grazes?
     - **`cable.spec.spec19`:** Can the intelligent smoother accomplish what `B`/`B2` failed — improving reversals and path efficiency over `cable A` (`51` rev, `0.333` eff, `277` f) by smoothing free-space routing while respecting deformable clip-seating physics and clean jaw disengagement (`0` jaw-cable pairs, segments `[24, 25]` seated)?
     - **`eye.spec.spec00.texvar1`:** Can the intelligent smoother match or dominate `eye B` (`565` f, `0.00 s` still, `10` rev, `0.348` eff) cleanly, and clarify whether upright placement is achievable if desired?

3. **Test 3 — Layered-hint attribution (which hint layers actually matter):**
   - Log explicitly which hint layers (cameras, `qpos`/`qcmd` telemetry, contact/abort traces, certified trajectory, solving notes, decision traces) the model inspects and cites in each decision/revision. Measure whether layered hints measurably outperform bare-trajectory hints (e.g., on `ep411` shoulder clearance and `cable` clip seating) rather than assuming every layer adds signal.

4. **Test 4 — Genuine smoothing-skill development and cross-scene transfer (core founder hypothesis):**
   - Run scenes sequentially (`ep411 → spec03 → cable → eye`, plus a held-out scene such as `cable.spec.spec17.brave3` once the 4-scene set completes) while **version-hashing the smoothing skill artifact after every scene**.
   - Test whether skill lessons extracted from earlier scenes (e.g., servo-lag/settle detection from `ep411`, whole-arm clearance checking, prompt release after placement from `spec03`, gripper-arm coordination on deformable tasks from `cable`) measurably reduce failed physics attempts or iteration counts on later/held-out scenes compared against a cold-start (no-skill) control. Report deltas empirically without inventing a pass bar.

5. **Test 5 — Metric-gaming and physical-fidelity stress check under the new dominance + duration rule:**
   - Monitor whether optimizing for strict shorter duration + `kin_measures` induces new failure modes not captured by command-stream metrics alone: e.g., high-velocity/high-jerk commands that saturate STS3215 servos (causing physical `qpos` ringing while `qcmd` has low reversals), prematurely truncated post-release tails, or near-margin grazes. Let MuJoCo's settled state + achieved `qpos` diagnostics + blind two-judge video review expose any such trade-offs.

6. **Test 6 — Terminal-dwell + blind panel certification on AI-smoothed completers:**
   - Apply the actively simulated terminal-dwell treatment (using measured Navigator wait time once available, or the tagged `12`-frame proxy if still pending) to every AI-smoothed completer and run the full two-judge blind panel. Explicitly verify whether the AI smoother resolves the corpus-quality observations raised in this pilot (eliminating lingering carries/settles and yielding clean, unambiguous releases and tails).

7. **Test 7 — Solver compute, rollout, and iteration accounting:**
   - Log exact physics rollouts, model turns, token usage, wall-clock duration, and `popos!` guard telemetry per scene. Note that any per-scene attempt budget or compute cap is a **pre-registered logistics/founder decision** (`PILOT_DESIGN.md` §6), not an invented acceptance threshold.

---

## Summary Registry of Unmeasured Gaps & Open Decisions (No Numbers Invented)

| Item | Type | Status in Staged Record | Needed Resolution |
|---|---|---|---|
| Real Navigator wait time | Unmeasured **GAP** | Flagged in `PILOT_DESIGN.md` Amendment 2 & `RESULTS.md`; `12`-frame (`0.60 s`) still-run median used as proxy | Measure actual Navigator wait latency in runtime before finalizing corpus dwell length |
| `enforce_replay` D2 micrometre mat/floor grazes (`spec03`, `ep885`) | Harness / Spec **OPEN DECISION** | `spec03` fell back to mirror route; `ep885` excluded | Establish unified, physics-grounded declared-contact / D2 enforcement rule across all scenes (no invented µm cutoff) |
| Ring contact-episode convention | Spec **OPEN DECISION** | Excluded `ring.twin.ep31.brave3` and `ring.spec.s1_spec01.wave3` (`PILOT_DESIGN.md` §1) | Decide convention before entering `ring` scenes |
| Weak Pareto dominance vs strict motion improvement | Spec / Founder **OPEN DECISION** | `spec03 A` (`450` rev, `~14.5 s` hold) passed via still-time + duration alone | Decide whether `AI_SOLVER_SKILL` acceptance requires strict improvement beyond still-time/duration, or whether weak dominance + panel review suffices |
| Eye carton resting flat vs upright | Task Spec **OPEN DECISION** | Both panel legs passed flat resting as matching stated task | Confirm orientation-agnostic spec for training corpus, or update task spec if upright is required |
| `cable` `replay19.py` per-frame positions | Telemetry **GAP** | Named in `RESULTS.md` line 159 (`n/a` dwell drift) | Add per-frame cable segment position logging to `replay19.py` |
| `spec03` top camera darkness | Visual / Sensor **GAP** | Noted in `LEG_A_VERDICTS.md` line 59 | Audit/fix lighting or camera config for 3-view solver & training parity |
| AI smoother per-scene attempt / rollout budget | Logistics **OPEN DECISION** | Mechanical pilot used `A`, `B`, `≤1 B2` as session logistics (`PILOT_DESIGN.md` §6) | Pre-register AI solver attempt/rollout budget with founder before launching next pilot |
