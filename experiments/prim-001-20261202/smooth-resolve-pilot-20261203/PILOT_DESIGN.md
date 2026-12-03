# PILOT DESIGN — hint-guided smooth re-solve (PRIM-001 / Tier-2)

**Pre-registered 2026-12-03, before any pilot run.** Founder order, 2026-12-03 ~08:52 CT (voice): pilot the idea that a certified-but-rough solution's trajectory serves as a HINT for a fresh whole-scene re-solve that is smoother; log and measure everything; the pilot becomes part of the reproducible harness.

**Standing directive (founder, verbatim):** do not make up rules, thresholds, bands, or scoring numbers; let the physics engine resolve physics questions and read its settled state. Any numeric constant below carries its derivation beside it.

**What this pilot is NOT:** the rejected composition-smoothing stage. No slicing-then-gluing, no seam patching, no frame-cutting of a recording, no cosmetic post-smoothing. Every candidate is a NEW command stream executed end-to-end by the physics engine (MuJoCo, the arm's own STS3215 position servos, harness P5 full actuation); the trajectory of record for a candidate is what the engine was commanded and the end state is what the engine settled into.

## 1. Scene set (4) — and exclusions, with reasons

Drawn from the slicing pilot's 10 picks (`../slicing-pilot-20261203/SELECTION.md`). Inclusion required: (a) a trajectory in the package, (b) a baseline replay-verification record in the package whose read can be reproduced on the seat stack, so the candidate is judged against a re-verified baseline, not a stale claim.

| # | package | family | baseline trajectory (sha256) | frames @20 Hz | verification route of record |
|---|---|---|---|---|---|
| 1 | block.twin.ep411.texvar2 | block | trajectory_cleaned.npz `c9961d6c…` | 501 | enforce_replay.py certification mode; package record `replay_control_nominal_enforce.json` (sim_success true, final cube_b [0.23957, 0.03102, 0.04499]) |
| 2 | eye.spec.spec00.texvar1 | eye | trajectory_candidate.npz `9d583d75…` | 695 | enforce_replay.py certification mode; package record (task eye_drops_to_basket epi 0, sim_success true, carton in basket) |
| 3 | block.spec.spec03.texvar1 | block | trajectory_cleaned.npz `4f3fb6e5…` | 2024 | enforce_replay.py execution (grasp/release events, abort, alarm) + final-state read replicating the package's distill record `replay_control_nominal_harness.json` `final` fields (cube_a stacked on cube_b, contact at end) |
| 4 | cable.spec.spec19 | cable | distilled_traj.npz `e0f84da7…` | 1002 | the cable lane's own replay route (`cable-fill-20261130/solves/spec19/replay19.py`, copied into the pilot stack); success read = its `final_criterion` (seated_segments [24, 25] in the certified record) |

**Excluded, with the measured reason (not silently dropped):**
- **ring.twin.ep31.brave3 + ring.spec.s1_spec01.wave3** — the contact-episode convention precondition binds here and is undecided: ep31's two dominant spans (501 and 687 measured reversals) are single unbroken contact spans whose contents the record cannot separate (slicing pilot finding 4; segments 4 and 10 in `segments_final.json`), so segment-boundary hint waypoints do not exist at the granularity the mechanism needs; additionally its replay route is a 50 Hz census harness, not the 20 Hz stack the other scenes share. Ring enters only after the contact-episode convention is decided.
- **tool.twin.ep885** — its baseline is not reproducible under the canonical harness: the package's own canonical D2 enforce_replay run ABORTED at frame 754 (fixed_jaw × slot_floor, −0.078 µm; `my_replay_mirror_harness.json` header), and its certification rests on a mirror harness with census-form D2 over a 1470-frame stream that is not the package's 990-frame trajectory. No clean baseline read exists to dominate against.
- **eye.twin.ep1643.placevar1 + tool.spec.spec06** — Tier G: no object/contact channel and no enforce-route certification replay record in the package (slicing pilot: every contact segment UNVERIFIABLE from the record). A re-solve pilot cannot verify what the baseline record cannot state.
- **cable.spec.spec17.brave3** — second cable pick; spec19 carries the richer record (per-phase contact census + full criterion read). One cable scene suffices at pilot scale; spec17 is first in line if the pilot expands.

## 2. Hint mechanisms (two authored attempt families per scene)

The hint is the certified trajectory itself (the 20 Hz command stream, 6 channels: 5 arm joints in degrees + gripper in degrees — the P5 convention: recordings are servo commands). The driver (this pilot's author) authors each candidate stream from the hint by one of two stated mechanisms. Nothing else is varied: same scene XML (hash-recorded), same arm model, same harness, same drive constants (twin_params: TIMESTEP 0.0005, FPS 20, grip conversion per grip_drive / enforce_replay's `_closedness_trace`).

- **Attempt A — de-paused re-time.** The candidate stream is the hint stream with every frame whose full 6-channel command is identical to the preceding frame removed (each run of held commands collapses to its first frame). No path change, no interpolation, no parameter. Derivation of the idea: the trajectory-recording record (solution-finding harness, 2026-12-01 panel) — the long pauses in pilot solutions are the finder thinking while transmitting held commands; physics holds are physics only when state/contacts evolve, and a held *command* run is the removable kind. Attempt A tests exactly that claim on these scenes: if the removed time was thinking, the task still completes; if it was load-bearing settle, physics says so and the attempt fails on record.
- **Attempt B — waypoint re-plan.** Waypoints = the hint's command poses at the slicing pilot's segment boundaries for that package (`../slicing-pilot-20261203/work/segments_final.json`: frame_start/frame_end per segment). Per-segment duration = the segment's recorded duration minus its recorded still-time (both measured by the slicing pilot's own `kin_measures`), floored at one frame period (0.05 s — a representability floor: a segment must occupy at least one frame of a 20 Hz stream to exist in it; not a performance threshold). Arm channels: minimum-jerk interpolation between consecutive waypoint poses (zero velocity at waypoints — a property of the min-jerk profile, stated as method, not a dwell convention: no hold frames are inserted anywhere). Gripper channel: the hint's grip values within the segment, linearly time-warped onto the new segment duration, so each segment keeps its own recorded close/open profile.
- **Attempt B2 (at most one per scene, only if B fails):** B plus the hint's mid-segment pose added as a waypoint in each segment whose B execution faulted or failed, with the segment duration split at the midpoint in proportion to the hint's own sub-span durations minus their still-times (same derivation as B). The driver decision and the measured failure it addresses are logged before B2 is authored.

Terminal dwell / hold frames are **out of scope** for this pilot per the pilot brief (the dwell question was put to the founder separately); no dwell convention is baked into any attempt. (Noted for the parent: MEMORY.md records a terminal-dwell ruling landed 2026-12-03 ~08:55 CT with its length deriving from measured Navigator wait time — an unmeasured GAP; nothing in this pilot's attempts inserts holds, so the pilot neither implements nor contradicts it.)

## 3. Metrics and acceptance

**Metrics** — computed by the slicing pilot's own `kin_measures` function, imported unmodified, on the whole 20 Hz command stream's 5 arm joints (period 0.05 s): **direction reversals** (count), **still-time** (seconds of exact-zero joint-step runs), **path efficiency** (‖net joint displacement‖ / total joint path length). Baseline metrics are computed on the certified hint stream; candidate metrics on the candidate command stream — the same object class the program records as a trajectory (P5). Duration (frames × 0.05 s) is reported descriptively; it is not an acceptance metric.

**Acceptance (per scene, per attempt) — Expert A §4.1 of the composition-smoothing review, adopted verbatim as this pilot's criterion:** the candidate **dominates the scene's own certified baseline** — task completed under the route of record (§1) AND reversals ≤ baseline AND still-time ≤ baseline AND path efficiency ≥ baseline. No absolute thresholds anywhere. A candidate that completes the task but is worse on any one metric is a **trade-off**, recorded as such — not dominance, not adjudicated here (panel/spec decision per Expert A). A candidate that does not complete the task is a **failure**, recorded with the engine's settled read (abort fault, grasp events, final positions).

**Replay-verification:** every candidate executes through its scene's route of record in certification mode (no weld; grasp is friction-true or nothing; D2 enforcement abort on any non-declared arm contact). The execution record (JSON) is filed per run.

**Panel certification:** candidates that complete their task are packaged for the standing two-judge sandboxed panel (full synchronized camera video + telemetry) and queued. This pilot does not judge; panel status is reported as QUEUED/PENDING. No outcome is quoted from telemetry alone — the reads reported here are the program's mechanical replay-verification reads (the same class of read the certified baselines carry in their packages), labelled as such.

## 4. Smoke (full-path, miniature, before any candidate run)

Baseline re-verification on the seat stack, one scene first (block ep411): execute the certified hint through enforce_replay certification mode; the run must reproduce the package record's read (sim_success true; final cube_b position matching `replay_control_nominal_enforce.json`'s final_obj_pos to its recorded rounding). If the smoke fails, no candidate runs anywhere until the stack discrepancy is found — the failure is reported, not worked around silently. The same baseline re-verification then runs for the other three scenes before their candidates (kill condition K1 below applies per scene).

## 5. Kill conditions (pre-registered)

- **K1 (per scene):** the baseline smoke does not reproduce the package's certified read on the seat stack → the scene exits the pilot; no candidates for it; reported as a baseline-reproducibility finding.
- **K2 (per attempt):** an enforcement abort, a failed grasp, or a failed end-state read ends the attempt. No patching, no local repair, no re-cutting: a further attempt is a new whole attempt under §2 with its driver change stated in advance.
- **K3 (pilot-level):** if no attempt on any scene achieves dominance-with-completion, the pilot reports that the hint mechanisms as authored do not beat the baselines at pilot scale — a plain negative result, filed the same way.
- **K4:** any number appearing in pilot records without a derivation beside it is a defect — flagged and removed, never copied forward.

## 6. Execution discipline

- Compute on popos! only (fleetbots account, `~/workspace/tools/desktop_bots.sh`), under the job guard, whole-box ≤70%, MemAvailable floor 16 GB (founder rulings). The DGX and EXT-MATCHED are not touched. VM is coordination/authoring only.
- Seat stack: MuJoCo 4.0.1 in the popos! sim-seat venv (`~/muse-work/zk0-sim-seat-20261127/venv`), harness modules staged from the VM's coverage-topup vmstack (hash-recorded in the run manifest).
- Every run logs: scene XML sha256, hint npz sha256, candidate npz sha256, authoring mechanism + parameters, harness file hashes, seat, guard telemetry, execution record path, measured metrics. The pilot is reproducible from `runs/` + `harness/` alone.
- Attempt budget (logistics, stated in advance; not a scoring rule): A and B per scene, plus at most one B2 per scene — sized to fit one pilot session while covering both mechanisms on every scene.

---

## Amendment 2 — TERMINAL DWELL (founder ruling 2026-12-03 ~08:54 CT, supersedes the "terminal dwell out of scope" line in §5)

**Ruling (founder, voice, ~08:54 CT): terminal holds are ADOPTED for the pilot**, with conditions:
1. Holds are **actively simulated settles** — the arm genuinely holding its end state under physics — never frozen/pasted frames. (In this harness every stream frame is stepped through MuJoCo by the executors, so a held final command during the dwell is simulated physics, not a pasted recording frame.)
2. Holds occur **only at natural settle points / Navigator-gated seams** — in this whole-scene pilot, the terminal seam: the end of the completing candidate's stream. Interior seam holds belong to the Tier-2 sample-level design, not this pilot.
3. **Dwell length is not an invented constant.** The quantity it should ultimately match — real Navigator wait time — is an **unmeasured GAP in the record** (flagged here, not filled). Pilot proxy, derived from measurement: the pooled still-run distribution of the four certified hint streams (every maximal exact-zero arm-step run, n=92 runs, measured by `harness/still_runs.py`) has **median 12 frames = 0.60 s** (p25 7 f, p75 20 f) — the typical seam pause the certified pipeline itself exhibits. The D-variants therefore append **12 frames** of dwell. The hints' own *terminal* still runs were rejected as the derivation: they are 0 s (ep411), 0.50 s (eye), 2.35 s (cable), 11.45 s (spec03) — the last being the finder-thinking bloat this pilot exists to remove.
4. **Grip state at the hold = the candidate's own final command, unchanged.** Nothing is forced: the dwell repeats the candidate stream's final 6-channel command verbatim. (Record check: all four certified hints end with the grip command at its maximum — jaws-open; the candidates inherit their scenes' end states from the hints by construction.)
5. The founder confirmed "pilot it, run it" — this amendment was executed the same morning (batch 5).

**D-variant definition:** for each completing candidate (eye A, eye B, spec03 A, spec03 B2, cable A): D stream = candidate stream + 12 frames repeating its final command (cable: `frame_phase` extended with the final phase label, the authoring convention already used for cable B). Authored by `harness/author_dwell.py` with the derivation logged per file.

**Acceptance reads for a D-variant** (in addition to, not instead of, the route-of-record completion read):
- completion read unchanged (enforce success / mirror final-state / replay19 criterion, same as the parent candidate);
- **end-state stability during the dwell**: manipulated-object position at the candidate's final frame vs at the D stream's final frame (mirror per-frame record), reported descriptively in mm — no pass band is invented;
- **contact-free tail**: final-frame contact census involving the manipulated object — jaw×object contact present or absent (mirror named-body census including the jaw bodies; replay19's jaw-pair count for cable);
- **grip state at end**: achieved grip qpos at the final frame, D vs parent candidate, plus the stream's final grip command (unchanged by construction).
- Dominance metrics continue to be read on the pre-dwell stream (the dwell is a treatment appended after the solution, reported with its own duration); a D-variant that loses completion or shows the object displaced during the hold is a failed dwell, reported plainly.
