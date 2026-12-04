# PRE-REGISTRATION — Frontier-model smooth re-solve pilot, iteration 2 (2026-12-03)

**Registered 2026-12-03 ~20:55 CT, before any pilot-2 run.** Founder order, 2026-12-03 ~20:47 CT (voice): run the new frontier-model smoother pilot NOW; produce TEN new solutions on the SAME scenes as the mechanical pilot, iterating from the previous solutions' information, to test whether the latest method finds even smoother solutions.

**Standing directive (founder, verbatim):** do not make up rules, thresholds, bands, or scoring numbers; let the physics engine resolve physics questions and read its settled state. Any numeric constant below carries its derivation beside it.

## 1. What this pilot is — and is not

The smoother is a FRONTIER MODEL (founder correction, 2026-12-03 ~11:57 CT): the model works in the original solver harness, takes the certified trajectory as hint, and optimizes whole-scene with judgment. Pilot 1's A (de-pause) and B/B2 (min-jerk re-plan) were mechanical transforms with no model judgment; they stand as MECHANICAL BASELINES only and are never quoted as the smoothing solver. In this pilot every attempt's design — which spans to compress, which windows to re-path, which waypoints to pass through, how to retreat — is a decision of the model, made from the filed evidence (§3) and logged in `ATTEMPTS.md` BEFORE the attempt executes. The authoring tool (`harness/author2.py`) only renders the model's decisions into a command stream; it contains no smoothing policy of its own. No frame-cutting of a recording as a cosmetic edit: every candidate is a NEW command stream executed end-to-end by the physics engine (MuJoCo, STS3215 position servos, harness P5 full actuation), exactly as in pilot 1.

## 2. Scenes and baselines (same set as pilot 1)

| # | package | certified baseline | frames @20 Hz | baseline metrics (still s · rev · eff) | route of record |
|---|---|---|---|---|---|
| 1 | block.twin.ep411.texvar2 | trajectory_cleaned.npz `c9961d6c…` | 501 | 5.70 · 24 · 0.262 | enforce_replay certification mode |
| 2 | eye.spec.spec00.texvar1 | trajectory_candidate.npz `9d583d75…` | 695 | 6.45 · 27 · 0.255 | enforce_replay certification mode |
| 3 | block.spec.spec03.texvar1 | trajectory_cleaned.npz `4f3fb6e5…` | 2024 | 82.35 · 450 · 0.360 | mirror final-state read (pilot-1 route note; F7 split scoreboard applies) |
| 4 | cable.spec.spec19 | distilled_traj.npz `e0f84da7…` | 1002 | 40.90 · 51 · 0.333 | replay19 (seated segments criterion) |

Mechanical baselines to beat (pilot 1, `../smooth-resolve-pilot-20261203/RESULTS.md`): eye B 565 f · still 0 · rev 10 · eff 0.348; spec03 B2 377 f · rev 11 · eff 0.458 · stack offset 0.88 mm; cable A 277 f (completes but contact-free tail = 0, founder-DISPUTED — not a valid smoother); ep411: no mechanical completer (A dropped the cube mid-carry; B aborted f94, B2 aborted f143, shoulder × cube_b).

**Order: ep411 FIRST** (founder sequencing; postmortem reconciliation: ep411 alone as the falsifier of the callable frontier-model smoother).

## 3. Hint stack (what the smoother reads before authoring)

Per the living-criteria / hint-stack rulings (2026-12-03 ~13:24–13:28 CT): cameras (pilot-1 multiview renders), trajectories (certified hints + pilot-1 candidate streams), telemetry (pilot-1 enforce/mirror/replay19 records, incl. cable per-substep census), previous task-completion notes (pilot-1 RESULTS.md), panel notes and judge observations (pilot-1 panel results + postmortem panel), founder dispute comments (`../smooth-resolve-pilot-20261203/FOUNDER_REVIEW.md` — cable A/AD disputes; spec03 A "long pause before the final stacking motion"), the founder-eye postmortem reconciliation (`../founder-eye-postmortem-20261203/RECONCILIATION.md`), and the current living criteria (§5). Key measured facts the authoring starts from:

- ep411: grasp event f283, release f460 (pilot-1 baseline record). Hint still-runs ≥5 f at 0–35, 290–295 (inside lift, immediately after grasp — the grasp-settle window), 465–470. Pilot-1 A removed every held frame and dropped the cube mid-carry; B/B2 left the hint path and grazed cube_b at the shoulder. Judgment: stay on the hint's cleared path; protect the grasp-settle/lift window's timing; compress where the record shows thinking, not physics.
- eye: hint still-runs ≥5 f at 0–33, 269–274 (pre-lift settle), 589–594, 684–694. Mechanical B proved a waypoint re-plan completes and dominates here.
- spec03: hint segments 0–1117 / 1117–1751 / 1751–2023 with still 53.5 / 15.8 / 13.15 s. B2's waypoint set (boundaries + mid-segment poses) completed with the tightest stack; B2's zero-velocity stops at every waypoint are its remaining roughness. Founder note targets the pre-stack pause character.
- cable: hint phases with still concentrated in steer (24.6 s across dozens of short runs, frames 246–831) — pilot-1 A proved full de-pause still seats [24, 25]. The defect is the retreat: hint/A retreat carries jaw–cable contact on 100% of retreat substeps (fixed jaw, per-substep census), contact-free tail = 0; founder-eye D-B ruled contact-through-retreat a defect of the certified baseline itself. Judgment: keep the seating-proven front of the stream; author a NEW retreat that separates from the cable before translating.

## 4. Roster (F10, ruled 2026-12-03 ~18:00 CT) — FROZEN by this registration

- **Primary smoother: Muse** (this session) — authors all attempts in §6.
- **Cold-transfer read: Gemini via agy** — at the end, on ONE scene (eye.spec.spec00), given the same hint stack and authoring tool; its attempt is executed and read on the same routes, reported separately as the transfer read. It does not count toward the 10 packages.
- No mid-pilot swaps. If agy is unreachable without disturbing the DGX FL work, the transfer read is reported as blocked with evidence, not silently dropped.

## 5. Criteria version in force

Living clean-solution criteria as ratified 2026-12-03 (each run records this version):
- Acceptance per scene: candidate completes under the route of record AND Pareto-dominates the scene's own certified baseline (reversals ≤, still-time ≤, path efficiency ≥ — slicing-pilot `kin_measures`, whole stream, as pilot 1) — measured on the candidate's own execution.
- **F1** (2026-12-03 ~17:48 CT): smoother normally shorter than baseline, never much longer; a completing, dominating candidate somewhat longer is logged as a per-case exception with its reason. No numeric bound, by design.
- **Ratified numbers** (2026-12-03 ~17:49 CT, from the criteria measurement pass over the certified corpus): flicker vs sustained contact boundary ≈1 s; fail-after-complete window 8.2 s after release; contact-free tail — any positive requirement is a NEW bar for cable (5 of 17 measurable certified trajectories, all cable, have none; floors among disengagers 0.26 s cable / 3.66 s ring). Scope: ring + cable (block/eye/tool carry no jaw-contact series).
- **F2**: duration measured to the task-completion frame on BOTH streams; terminal tails reported separately; the baseline is never edited.
- **F3**: dwell drift/grip movement printed in the package verdict; package judged on its post-dwell end state. (Pilot-2 packaging keeps pilot 1's 5+5 structure per the founder's order; inside each dwell package the dwell is reported as a segment with its drift/grip reads, per F3's substance.)
- **F4**: still-time-only improvement = a smoother SOLUTION, not skill evidence; skill credit requires strict improvement on reversals or path efficiency (vs the certified baseline, and reported additionally vs the mechanical pilot's best).
- **F5 / F5-generalized**: orientation and other unstated end-state properties never penalize; eye completion = carton in basket, however it lands.
- **F6**: cable completion = the telemetry criterion (seated segments), packages carry full sensor/telemetry; inference judgments record an observability note.
- **F7** (spec03-class): split scoreboard — strict D2 contact record AND final-state completion read both reported; completion judged on the final state; mirror-certified scenes labelled.
- **Fail-after-complete**: post-completion contact scan on every package over the 8.2 s window (cable: from the replay19 per-substep census; block/eye: from the mirror per-frame record + enforce events).
- Deterministic-check failures route to intelligent-eye review; they never finally condemn (founder ruling 2026-12-03 ~12:28 CT).

## 6. Attempts (F8) and budgets (F9)

- **F8**: at least 3 attempts per scene per skill version (this pilot = one skill version). Results reported as median + spread per scene across attempts (completion, duration-to-completion, reversals, still-time, path efficiency). Skill claims rest only on those distributions.
- Each attempt's design (parameters + the measured evidence it answers) is written to `ATTEMPTS.md` before it executes. A failed attempt ends there (pilot-1 K2): no patching, no local repair; the next attempt is a new whole attempt whose design change is stated in advance.
- **F9**: attempt budgets inherit PRIM-001 D5/D6 verbatim (per-chunk budget = certified duration ×1.2 + allowance, hard ceiling 1 min/primitive; a scene is never declared unsolvable — only "the pipeline did not find a solution," on explore-budget exhaustion). "Iterates until it succeeds" is not an accepted design.
- **Dwell**: each packaged solution gets a dwell variant = solution stream + 12 frames of its own final command, actively simulated. Derivation (pilot-1 PILOT_DESIGN Amendment 2, founder ruling 2026-12-03 ~08:54 CT): median of the pooled certified-hint still-run distribution (n=92, median 12 f = 0.60 s); real Navigator wait time remains an unmeasured GAP, named not filled.

## 7. Packaging — the 10 packages (panel-ready, NOT self-certified)

Selection rule (registered in advance): per scene, packaged solutions are completing attempts that dominate the certified baseline — eye: the two strongest distinct completers; spec03: the two strongest distinct completers; cable: the strongest completer, which must additionally show a measured positive contact-free tail (the new bar, §5) to be packaged as the pilot's cable solution; if the cable tail bar is missed by all attempts, the best completer is packaged labelled TAIL BAR MISSED with its measured tail printed. ep411: attempted first as the falsifier — if an ep411 attempt completes and dominates, it is packaged ADDITIONALLY (with its dwell variant) and reported as the falsifier result, above the 10. If fewer completers than slots exist on any scene, the shortfall is reported plainly; slots are never filled with non-completers.

Each package (dispute-proofing per the founder-eye reconciliation): `candidate.npz` + `multiview.mp4` (3-camera, rendered from the candidate's own execution) + execution record + `PACKAGE.md` carrying: task text; stream hash; metrics vs baseline AND vs mechanical best; F2 duration-to-completion + tail reads; per-clause reads (completion / dominance / F1 duration / disengagement). Cable packages additionally: per-substep jaw×cable contact series (replay19 census), gripper aperture trace, retreat contact-free tail printed in the header, episode list with release marker, post-completion contact section (8.2 s scan), the hint's contact signature filed beside the candidate's. Panel certification is a SEPARATE step by the standing two-judge sandboxed panel; this pilot does not judge and quotes no outcome from telemetry alone — all reads here are labelled mechanical replay-verification reads, the same class the certified baselines carry.

## 8. Smoke (full-path, miniature, before any long run)

On the pilot-2 seat stack: (1) ep411 certified baseline re-executed through enforce_replay certification mode — must reproduce the package record (sim_success true; final cube_b [0.23957, 0.03102, 0.04499]); (2) one miniature authored candidate carried through the FULL path — author → save → reload → hash-verify → execute → measure → package dry-run. If the smoke fails, no attempt runs until the discrepancy is found; the failure is reported, not worked around.

## 9. Kill conditions (carried from pilot 1)

- **K1 (per scene)**: baseline smoke does not reproduce the certified read → scene exits; reported as a baseline-reproducibility finding.
- **K2 (per attempt)**: enforcement abort / failed grasp / failed end-state read ends the attempt; nothing is patched.
- **K3 (pilot-level)**: if no attempt on any scene achieves dominance-with-completion, the pilot reports that plainly as a negative result.
- **K4**: any number in pilot records without a derivation beside it is a defect — flagged and removed, never copied forward.

## 10. Execution discipline

Compute on popos! only (fleetbots account, `~/workspace/tools/desktop_bots.sh`), under the job guard (active mode, 16 GB MemAvailable floor), whole-box ≤70%. The DGX, SC-LORA64 and all FL work are NOT touched; the fleet lock is not touched. Seat stack identical to pilot 1 (MuJoCo 4.0.1, `~/muse-work/zk0-sim-seat-20261127/venv`; pilot-2 run dir `~/muse-work/smooth-resolve-pilot2-20261203/`, staged from pilot 1's verified stack, hash-recorded). Every run logs scene XML sha256, hint npz sha256, candidate npz sha256, authoring design reference, harness hashes, seat, guard telemetry, execution record path, measured metrics. All activity is appended to the PRIM-001 PROGRESS_LOG and this folder's records.
