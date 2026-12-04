---
title: "Frontier Models Became Robot Teachers"
description: "I tested whether AI models can judge robot task videos, solve physics sims, and teleoperate an arm. Local models failed as judges. Two frontier models learned to judge; one learned to solve, and to teach the others."
permalink: /frontier-models-became-robot-teachers/
og_image: /docs/images/hero-one-shared-brain-og.png
---



# Frontier Models Became Robot Teachers

## What I learned judging, solving, and teaching a robot arm with AI models

![Illustration: three robot arms on benches labeled Startup Desk, Research Bench and Home Workshop, each linked by a dashed line to one shared brain above them, with a zk0.bot QR code in the corner. A rendered illustration, not a photograph.](/docs/images/hero-one-shared-brain.png)

A year ago, frontier models were useless to me for physical robotics.

They could talk about robots. They could not look at a robot.

That changed in stages. I measured each stage myself, on my own project, with my own data. Some models failed in ways that cost me weeks. A few crossed lines I did not expect them to cross this year.

This is the record, stage by stage: judging, solving, and teaching.

The first version of this article ended on November 27, and it deliberately left one stage out: training. Federated learning is the claim my whole project stands on, and I do not print claims I cannot show. On November 27 the first training experiment built entirely on certified data finished training, and by the next morning its evaluation had run — the numbers are in, including the ones I would rather not print. So this version adds the fourth stage, extends the chronology, corrects one thing the first version got wrong, and replaces one claim it deliberately left open. Everything new is dated. Everything corrected is flagged where it stands. The December 3 update adds what stage four set in motion: the fifteen-cell federated grid and the configuration it selected, a closed-loop completion test that refused to agree with the trajectory metric, a wording ladder that found the real defect in my training labels, and the program those three results now dictate.

My project is zk0. Many robot arms, one shared brain. People train a shared model on their own machines, on their own recordings, and only the learning moves — the data stays home. I run most of the experimentation pipeline with an AI agent, Muse, under my guidance. That fact matters for this story, because the agent is also one of the models I ended up testing hardest.

## Stage one: judging — can a model watch a video and tell me if the task got done?

Everything in robotics data starts with one boring question.

Did the task actually get done?

I have hundreds of recorded episodes of a small robot arm doing five tasks: moving a block, putting drops in a basket, placing a ring on a peg, inserting a tool, clipping a cable. Before any of that data can teach a model anything, someone has to watch each episode and say pass or fail. Honestly. Every time.

I tried to give that job to local models first. Models I could run on my own machine, for free, forever.

They failed.

I ran a proper program to test them. The bar I set was simple: agree with a human-verified set almost every time, or you do not get the job. Not one local model cleared it. The keeper set was none.

One specialist model, built exactly for this — a robot rollout judge — got six out of ten right on my verified set, and on one episode it invented a completion that never happened. It described a finished task that the video does not show. That is the worst kind of wrong. A judge that makes things up is worse than no judge.

Others landed near a coin flip. One well-known open model scored 48 percent on the full verified set. Another scored 50 on a screening subset. One scored 25.

So I deleted the local judge weights — 427.93 GiB of them, across eight models (deletion record, 2026-11-26). The decision traces and the test records stay. The models go.

Here is the bake-off, exactly as measured — with each score's basis printed, because the arms were not all measured on the same denominator and pretending otherwise would be its own small fraud. The full test set was 25 episodes I had verified with my own eyes; some arms died earlier, on a screening subset or a 10-packet gate, and never earned the full set. The keeper bar was over 99 percent blind agreement. Nobody got close.

| Local model | Score | Measured on | What killed it |
|---|---|---|---|
| Qwen3.8-27B (FP8) | 0.75 gate score (7.5/10) | Tier-1a gate, 10 packets | Failed the gate; two invented explanations on record |
| RoboJudge-9B | 0.60 (6.0/10) | Tier-1a gate, 10 packets | Two hallucinations: on episode 2020 it reported a cable seated in its holder with the gripper released — the sheet shows the cable loose on the mat and the holder empty; on episode 1643 it reported an eye-drops box still on its stand — the box was in the basket |
| Gemma-4-12B-it | 50.0% (4/8) | Screening subset, 8 episodes | Failed the keeper bar; read both trap episodes (ep489, ep499) as PASS, FAIL class 0% — FAILED, settled |
| Qwen3.5-9B | 48.0% (12/25) | Full verified set, 25 episodes | Read both gripper-release traps correctly; failed the >99% bar at 48.0%, with 38.9% PASS-class accuracy, four verdicts never emitted, ep1643 wrong, and ep2101 half-credit |
| Molmo2-8B | 25.0% (2/8) | Screening subset, 8 episodes | Failed the gripper-release traps |
| Qwen3.6-27B | Disqualified | Full verified set | Derived the correct gripper-release read, then reasoned itself out of it |

Two more candidates in the surviving queue were never measured — one blocked by a serving-path defect, one by a memory wall on load — and I closed the queue by decision rather than pretend they passed. Keeper set: none.

*Source: zk0 local video-judge evaluation, final program tally, 2026-11-24/25 (`local-video-judge-eval-20261124.md` §18; double-blind judge protocol §11). Chart: `/docs/images/chart-local-judges.png` in this package.*

![Local judge bake-off results](/docs/images/chart-local-judges.png)

Then I tested the frontier models — the big hosted ones — and learned they are not all equal either.

A note on the names, because they are not shop labels. Muse Wonder is Meta's frontier model — the same model family as the Muse agent that runs my pipeline. Gemini Neon and Gemini Flash are Google's Gemini models at different thinking settings, which I run through Google's Antigravity tool: Neon is the high-thinking end, Flash the fast, cheap end. Opus 5.5 is Anthropic's frontier model, reached through the same tool. All of them are hosted models, accessed through their makers' tools and APIs — none of them runs on my machine.

Grok failed me in a way I could not forgive. On five cable episodes that I later checked with my own eyes, it described a loose cable, lying on the mat, as seated in its clip. Five times. I removed Grok as a certifying judge on my project that day, and it stays removed until a major upgrade earns a re-test.

Gemini's cheaper Flash tiers misread final frames too. The low and medium Flash settings are out of my certification work. The high Flash setting is provisional — useful for a first pass, not for a final word.

Two models held up.

Muse Wonder and Gemini Neon can watch a full task video and judge whether the task completed. I measured their agreement instead of assuming it. On my 100-episode held-out set, Gemini's full-video reads agreed with Muse's verdicts on 95 of 98 completed reads. On the 250 episodes I certified for training, the Muse and Gemini legs agreed on all 250 — 249 passes and one fail. When two judges from different places agree, I trust the verdict. When they disagree, the episode comes to my eyes. A single model's verdict is never final on my project. That rule has no exceptions.

The frontier-judge picture, as it stands in my records:

| Frontier judge | Status on my project | Why |
|---|---|---|
| Muse Wonder | Certifying judge | Holds up on full-video judging under two-judge unanimity |
| Gemini Neon (high tiers) | Certifying judge | Holds up; also my top driving tier (below) |
| Opus 5.5 | Certifying judge | Second leg on the first certified sim solution |
| Gemini Flash 3.8, high setting | Provisional — first pass only | Passed its re-test provisionally — first pass only, never the final word on data certification. Separately, a Flash thinking mode sits on the sim-solution judge roster; that is a different job with a different bar |
| Gemini Flash, low/medium settings | Out of certification | Failed their tests |
| Grok | Suspended as a certifying judge (2026-11-23) | Described a loose cable as seated on five episodes I adjudicated myself (2020, 2042, 2046, 2092, 2101); re-check scheduled 2026-12-23, only after a major upgrade |

*Source: MEMORY.md — Grok trust suspension (2026-11-23); agy escalation ladder records (2026-11-24/25). Agreement counts: tier-10h certification register and program report, 2026-11-23/24 (held-out verdicts master; training-250 register).*

This sounds like a small thing. It is not.

Reliable judging is the gate for everything else. It lets me screen datasets that other people contribute in public, without watching every second myself. It lets me benchmark honestly. It lets me test in simulation and believe the score. A bad judge poisons all three quietly. A good judge makes all three cheap.

## Stage two: solving — can a model find the solution inside a physics simulation?

Judging a finished attempt is one skill. Producing the attempt is a harder one.

My validator scenes are digital twins and task-spec scenes in a physics simulator. Before a scene can judge any robot model, the scene itself needs a proven solution: one clean trajectory that completes the task under full physics enforcement. No shortcuts. No impossible states. If nobody can solve the scene, the scene proves nothing.

I gave the solving job to Muse Wonder first.

It worked hard. It did a lot of trial and error. And it kept failing as a solution proposer — session after session, on our task-certification problems.

I need to be honest about one part of that record, because I demand honesty about mine. Many of those failures happened on an early version of our own rig where the gripper was driven in a way that made a proper lift impossible by construction. The rig was lying to the driver. So the failure count against Muse is confounded, and I say so wherever I cite it.

What is not confounded is the decision I made on November 27. I took Muse off the driver seat. My words at the time: "We gave Muse Wonder enough time. It's good as a judge but keeps failing as a sim solution proposer."

Then I turned on Gemini Neon at its highest thinking tier.

It debugged the problem. It found a solution.

The attempts record, from the seat's own session log:

| Driver | Session | Result |
|---|---|---|
| Muse Wonder (proposer, pre-rotation) | Multiple sessions on the pre-P5 rig | No certified solve; record confounded — the rig's defects (below) made a proper lift impossible by construction |
| Gemini Neon XHigh | Session 1 (2026-11-27) | No solve — stopped and diagnosed three coupled harness defects, with measurements (telemetry exhibit below) |
| Gemini Neon XHigh | Session 2 (2026-11-27) | **Solved block ep453** — attempt 3 of 10 cumulative; cleaned trajectory passed enforced replay; certified by Muse Wonder + Opus 5.5 |
| Gemini Neon High (tier 2) | Session 3 (2026-11-27) | **Solved block ep411 on its first full try**, driving from XHigh's playbook |

*Source: sim seat `driver_notes.md`, Sessions 1–3, 2026-11-27. Chart: `/docs/images/chart-driver-attempts.png`.*

![Driver attempts timeline](/docs/images/chart-driver-attempts.png)

### Telemetry exhibit: what Neon found inside our rig

Session 1's real output was not a solution. It was a diagnosis, measured from the physics engine's own state:

1. **An unexcluded internal collision.** The arm's base and shoulder meshes interpenetrate by construction, and the scene file never excluded that pair from the physics solver. The solver was resolving roughly **966 kN** of internal contact force at one witness pose, injecting phantom gripper accelerations across the pick-to-place corridor from **9.7 g to 408 g** (median 162 g); at jaw contact, the measured wipes ran **63–194 g**. Every time a jaw touched a cube, the cube got wiped sideways. This — not driver skill — was flinging cubes.
2. **Actuators nobody was commanding.** The pilot code never wrote the arm's control inputs, so all five arm actuators pulled toward zero on every substep — about **6 g** of phantom acceleration, enough to walk a cube 49 mm out of position.
3. **A mathematical zero-lift block.** The certification path zeroed the arm's joint velocities every substep. With the jaws' velocity forced to zero, friction could never pull the cube upward: a measured **+50 mm lift command produced −0.1 mm of actual lift**, even at full clamp force.

With all three removed in a counterfactual test, the same poses formed compliant two-sided pinches — grip yield **+11.5°**, against **10.26°** measured on the real recording of the same episode — and lifted cleanly. That is how we knew the diagnosis was right: the fixed rig reproduced the real arm's measured behaviour.

*Source: `driver_notes.md`, "AGY Solve Session 1 — Outcome & Engine Diagnosis," 2026-11-27 (full text in this package's `evidence/` folder via the playbook excerpt).*

The scene was a twin of a real block episode. Neon piloted the arm the way our protocol now requires: watch the cameras, move a little, watch again, correct. Closed loop. Like a human teleoperator learning the feel of a scene. Its cleaned trajectory then passed the full enforced replay — physics on, alarms silent, criteria met — and two judges from outside its own family certified it: Muse Wonder and Opus 5.5, both pass.

That was the first certified sim solution on my project under the current protocol. The chronology below walks the count from there — I print the denominator on purpose. This is early.

Then the part I find most interesting happened.

Neon did not just solve. It wrote down how. Planning notes. A playbook. Measured failure maps — where the gripper misses, what the scene does to you, the recipe that worked. I now require that as a deliverable from the top tier: solve, and leave notes a cheaper model can drive from.

Because the economics matter. The highest tier is slow and expensive. The lower tiers are faster and far more token-efficient, but they get lost on a cold scene. With the top tier's notes in hand, the next tier down solved the next block scene. My ladder now runs that way on purpose: the strongest model cracks the family and writes the brief; faster models work from the brief; Muse itself re-enters at the lowest tier, driving only from audited teacher notes on families already solved above it.

A teacher is not the one who solves it once. A teacher is the one whose notes let the next student solve it faster.

### Exhibit: the teacher's artifact — Neon XHigh's ep453 Scene Brief + Block-Task Playbook

This is the actual deliverable Gemini Neon XHigh wrote at the end of its solving session, so a driver who had never seen the scene could solve it. It has four parts: a plan, a measured failure map, a working recipe with the telemetry signature expected at each step, and the scene/arm/object facts. Quoted from the record:

**The plan (guide points, in execution order):**

> Choose the top-down vertical pinch (`real453+yaw-96`)… pinching squarely along world Y with the fixed jaw on the +Y side of cube_b and the bulky moving jaw swinging wide on the −Y side — away from cube_a… (a) symmetric flat-face two-jaw clamping with zero corner-camming, (b) ~10 mm clearance to cube_a at pick and ≥ 7.75 mm clearance throughout place/release… and (c) straight vertical lift, pure planar carry, and straight vertical retreat without wrist reorientation.

**The working recipe (abridged — full 16-step table in the source):**

| Step | Command | Expected telemetry signature |
|---|---|---|
| Compliant grasp | `grip 0.29 35` | `grasp_contact_true` (~frame 178 live; frame 176 in the cleaned trajectory), grip yield ≈ +11.5°, cube held |
| Vertical lift | `goto … z = 0.095` | Cube rises +65.6 mm, zero slip |
| Place descent | `goto … z = 0.052` | ~2 mm above the base cube — release height matters |
| Crisp release | `grip 1.45 15` | One smooth 15-frame ramp; no contact-loss fault |
| Settle | `hold 20` | Final offset Δxy = [−0.3, −2.1] mm against the registered criterion |

**Guide points a student driver would never guess alone** (from the playbook's facts section): release about 2 mm above flush because the arm sags 1.5–2.4 mm as the load comes off; read the carried cube's offset from the gripper site *after* the lift, before positioning over the target; keep the grip channel anchored with enough fully-closed and fully-open frames or the replay rescales your pinch force.

And the proof the teaching worked: in Session 3, Neon High — one tier down, faster and cheaper — read this playbook, adapted its method to a different scene (ep411, different geometry), and solved on its first full try — its session log records the playbook's steps by name and the result: "worked on the first full try (sim_success: true)." Then it appended its own addendum for the next driver.

*Full artifact: `ep453 SCENE BRIEF + BLOCK-TASK PLAYBOOK` in the session driver notes (`driver_notes.md`, sim seat records); verbatim excerpt in this package's `evidence/ep453-playbook-excerpt-driver_notes.md`.*

### Watch it: the failure arc and the certified run

- **The certified solution (video):** the judges watched the full certification replay of Neon's ep453 run — grasp at ~9 s, lift, carry, release at ~16 s, gripper open and clear to the final frame at 19.6 s. Watch it in the public record: [`agy2_total_solution_replay.mp4`](https://huggingface.co/datasets/zk0bot/sim-scene-solutions/resolve/main/certified/ep453/agy2_total_solution_replay.mp4). Judge B's frame-by-frame verdict is in this package's evidence folder and in the public [certification record](https://huggingface.co/datasets/zk0bot/sim-scene-solutions/resolve/main/certified/ep453/certification_record.md).
- **The solution as data (video):** the same run recorded as a LeRobot episode with three camera files — `observation.images.top`, `observation.images.front`, `observation.images.wrist` — public in the same record: [episode camera files](https://huggingface.co/datasets/zk0bot/sim-scene-solutions/tree/main/certified/ep453/episode/videos).
- **The tier-down solve (video):** Session 3's ep411 run, solved by Neon High from the playbook above — the [certification replay the judges watched](https://huggingface.co/datasets/zk0bot/sim-scene-solutions/resolve/main/certified/ep411/agy3_total_solution_replay.mp4) and a [multiview render of the same solution](https://huggingface.co/datasets/zk0bot/sim-scene-solutions/resolve/main/certified/ep411/block_stack__ep411__solution_multiview.mp4), both in the public record. That certification was later superseded on the fidelity axis — the chronology below carries the before-and-after.
- **Stills from the certified run** (this package, `/docs/images/`): grasp (frame 176, front camera), release/settle (frame 328), final stack (frame 393, front and top cameras). Source: `session2-capture/frames/`.
- **Failure footage — an honest gap:** the defective pre-P5 attempts were driven live through the seat and logged in telemetry and session notes; no standalone failure video file was preserved in the seat records I searched. The failure evidence that exists is the measured diagnosis above and the failure map inside the playbook. I list the missing failure video in this package's media manifest rather than substitute anything.

![Grasp, frame 176, front camera](/docs/images/ep453-f0176_frontcam.png)
![Release and settle, frame 328, front camera](/docs/images/ep453-f0328_frontcam.png)
![Final stack, frame 393, front camera](/docs/images/ep453-f0393_frontcam.png)

## The chronology: how each answer was earned

The stages above read clean. The discovery did not happen clean. Here is the actual sequence — what I tried, what the evidence showed, and the decision each step forced. Every video below is the full three-camera replay the judges watched, not a preview cut.

**November 23 — I fire a judge.** Checking Grok's verdicts against my own eyes, I find it has described a loose cable as seated in its clip on five episodes (2020, 2042, 2046, 2092, 2101). I suspend Grok as a certifying judge the same day. It stays suspended until a major upgrade earns a re-test, scheduled for December 23. *Decision: a judge that invents completions certifies nothing, whatever else it is good at.*

**November 24–25 — the local bake-off.** I test local models as video judges against a set I verified with my own eyes, with the keeper bar set above 99 percent blind agreement. Nobody clears it — the best full-set score is 48 percent, a specialist judge model invents a completion on a gate packet, and two candidates in the surviving queue are never measured at all. Keeper set: none. On November 26 I delete the local judge weights: 427.93 GiB across eight models. *Decision: video judging belongs to frontier models, under a two-judge rule — two judges, unanimous, or the episode comes to my eyes.*

**November 25–26 — the 93 "solutions" do not survive audit.** My published sim record held 93 executed solutions. Audited against the enforced protocol, zero of the 93 are certified: all 18 measured top-up trajectories are path-defective, and 75 have no re-executable trajectory at all — they were final-state checks produced under a harness with arm collisions disabled and a weld-style attach, by controllers I later deleted. I retire the claim rather than defend it. *Decision: rebuild under an enforced harness — protocol v2 (P1+P3+D2+P4+P5): collisions on, contact-true grasps only, full replay, silent alarm, two judges.*

**November 27, morning — I change drivers.** Muse Wonder has failed as a cold solution proposer across session after session, and I remove it from the driver seat — it stays on as judge, verifier, and orchestrator. The honest caveat, recorded the same day: many of those failures happened on a rig whose grip drive made a proper lift impossible by construction, so the count against Muse is confounded. *Decision: the seat goes to Gemini Neon, tiered — the strongest tier solves first and writes the playbook; cheaper tiers drive the sibling scenes from the notes.*

**November 27, session 1 — the new driver indicts my harness.** Neon XHigh does not solve. It stops and measures three coupled defects in my own rig: an unexcluded base–shoulder collision resolving roughly 966 kN of internal force, actuators nobody was commanding pulling toward zero, and a certification path that zeroed joint velocities so friction could never lift (+50 mm commanded, −0.1 mm actual). *Decision: fix the rig before judging any driver — P5 full actuation and the collision exclusion land the same morning.*

**November 27, session 2 — first certified solve.** On the fixed rig, Neon XHigh solves block ep453 on attempt 3 of 10 cumulative, in a 14-minute session: grasp at frame 178 with grip yield +11.53°, a +65.6 mm lift with zero slip, release at frame 330. The cleaned trajectory passes enforced replay, and Muse Wonder + Opus 5.5 certify it. **Watch the full replay the judges watched:** [ep453 certified replay](https://huggingface.co/datasets/zk0bot/sim-scene-solutions/resolve/main/certified/ep453/agy2_total_solution_replay.mp4). *Count: 1 of 93.*

**November 27, session 3 — the ladder's second rung.** Neon High, one tier down, drives from XHigh's written playbook only and solves block ep411 on its first attempt (~30 minutes). **Watch:** [ep411 session-3 replay](https://huggingface.co/datasets/zk0bot/sim-scene-solutions/resolve/main/certified/ep411/agy3_total_solution_replay.mp4) — keep this link; it matters below that this is the *superseded* run. *Count: 2 of 93.*

**November 27, session 5 — the third rung, and the cost ledger.** Neon Medium, two tiers down, solves block ep489 on attempt 1 in about 8 minutes including its familiarization pass — attach frame 177, +56.7 mm lift, release frame 355 — certified by Muse Wonder + Gemini Neon XHigh. **Watch:** [ep489 certified replay](https://huggingface.co/datasets/zk0bot/sim-scene-solutions/resolve/main/certified/ep489/agy5_total_solution_replay.mp4). *Count: 3 of 93.* The ladder's ledger, complete:

| Driver tier | Scene | Attempts | Wall time | Outcome |
|---|---|---|---|---|
| Gemini Neon XHigh | block ep453 | 3 of 10 cumulative | 14 min (solving session) | Solved, certified |
| Gemini Neon High | block ep411 (original scene) | 1 | ~30 min | Solved, certified — later superseded on the fidelity axis |
| Gemini Neon Medium | block ep489 | 1 | ~8 min incl. familiarization | Solved, certified |
| Gemini Neon High | block ep411 (repaired scene) | 1 (2 of 10 cumulative) | 30 min | Re-solved, re-certified |

**November 27, afternoon — I challenge my own certified video.** Watching the ep411 replay, I see the purple cube tip slowly onto its edge and sit there. The real recordings show a hard surface — cubes do not tip like that on it. I put all four scenes in play in front of fidelity panels: two judges per scene, comparing the twin against the complete original recording. **All four fail, unanimously — eight legs, eight FAILs.** The root cause is embarrassing and precise: no geometry in any scene sets the contact parameters, so all contact softness was the physics engine's factory default; friction was builder-chosen, masses simply assumed, and a builder-set joint damping of 0.01 was the term actually slowing the tip. The contact layer had never been measured. *Decision: the three solutions stand on the trajectory axis and go provisional on the fidelity axis; no scene gets a driver again until two judges certify the scene itself.*

**November 27, the ep411 repair — probes, not arguments.** We repair the ep411 twin with an explicit hard-contact set and the unmeasured cube damping removed, choosing the softest candidate that passes both behavioural probes, and we attribute each fix with a 2×2 ablation. The free edge-tip goes from 4.445 s to 0.1362 s — the rigid-body expectation is 0.1360 s. Press penetration goes from 1.47 mm to 0.20 mm, and the through-the-mat floor contact disappears. The ablation says which change did what: the tip fix came from removing the damping; the press fix from hardening the contact. A fresh two-judge panel then certifies the repaired scene. *Decision: this order is now permanent — certify the scene, then solve, then certify the solution.*

**November 27, the judging-parity failure — mine, not the judges'.** Auditing the six completed certification legs against the input standard, I find three were judged from sampled frames, two of them without the telemetry record at all. A judge working from less information than the student is a defect in my setup. All three legs are re-run on the full package — every frame of all three cameras plus the full telemetry — and all three return PASS, confirming the original verdicts. *Decision: judge-input parity is a gate, not a courtesy — a sampled-frame leg is void and re-run, and the same standard is then audited on the driver side: every seat-era session conforms; the one violation is a pre-seat scripted lane from November 26 that drove from full simulator state and produced nothing certifiable. To make conformance machinery instead of testimony, we built a Driver Input Manifest — written automatically by the seat, uneditable by the driver — and drilled it: with one camera feed disabled, the session still seals, and the gate voids it anyway.*

**November 27, session 6 — the payoff.** Neon High re-solves ep411 on the repaired scene, attempt 1, 30 minutes. Its session-3 strategy — a scoop that relied on the soft surface's slide and tip — is void on the hard surface, so it uses rigid repositioning and the alongside-fingertips grasp the real recording itself uses. Enforced replay is clean, seat-to-official deviation 0.0 mm, and both judges, on the full parity package, pass it. I watch the video myself and accept it. **Watch the before and after:** the [superseded session-3 replay](https://huggingface.co/datasets/zk0bot/sim-scene-solutions/resolve/main/certified/ep411/agy3_total_solution_replay.mp4) against the [current certified session-6 replay](https://huggingface.co/datasets/zk0bot/sim-scene-solutions/resolve/main/certified/ep411/agy6_total_solution_replay.mp4).

**Where the count stands.** Three of 93 scenes hold certified solutions. ep411 is clean on both axes — trajectory and scene fidelity. ep453 and ep489 stand on the trajectory axis and remain provisional on fidelity: their repaired scenes have since passed the first judge leg each (ep489's on November 27, ep453's repaired v2 the same night), and the second leg is still owed on both. One correction to the first version of this article: it said ep489's scene spawns its cubes 18–23 cm off the recorded poses. The fidelity panel refuted that — the supposed pose error was an artifact of two coordinate-frame conventions in my own tooling, and the judge reproduced the true residuals at 0.026 and 0.016 mm. The error was mine, it is corrected here, and the correction is on the panel record. I would rather publish that sentence than a bigger number.

**Why the replay gate is not just my obsession.** In November the Embodied First Exam team published the field's version of the same lesson. In their Embodied Olympics suites, agents could update their own programs mid-match and claim the update helped. The team checked the claims the only honest way — by replaying them. The replays confirmed the improvement in only 35 of 305 cases. Claimed success and replayed success are different quantities, in my lab and in everyone's. That gap is the entire reason my certification pipeline replays everything and believes nothing else.

*Source: Wang et al., "Embodied First Exam," arXiv:2611.12177 (submitted 2026-11-09); Embodied Olympics analysis, embodied-first-exam.ai (2026).*

**November 27, evening into night — the fidelity harvest.** The repair panels work through the evening and into the night, and the pattern is worse than one bad scene. Every scene's contact layer was assumed, not measured — but the failures are specific, and each one teaches something. The tool tray in one twin was rebuilt with its axes transposed. A ring board's pocket lattice turned out to be per-episode: a builder carried one episode's board geometry into another episode's twin, and the ring ejected under a fifth of a newton. A gripper measurement the whole stack relied on — the pinch-stall corroboration — turned out to be an artifact of where the probe touched; at the real grasp point the compiled stall is 15.0–18.6 percent against 6.276 percent recorded, which makes every stall corroboration built on it suspect, stack-wide. *Decision: metrology is derived per episode, from that episode's own recording, with the derivation filed — never carried across episodes, never assumed. Corroborations built on the bad gripper measurement are withdrawn until the channel is recalibrated.*

**November 27, 19:44 — I park the pretty pictures.** A research leg reports on Gaussian splats — photorealistic scene rendering — as a way to make sims look real. The rendering is not the problem; the capture is. Community datasets are fixed-camera episodes with no 360-degree views to build splats from, and the published ablation is damning in a subtler way: policies trained on splat-rendered scenes reached the real robot at 21 percent without classic image augmentation and 86.25 percent with it — the rendering was never the deciding variable, and neither number is the realism I need. I need closer to 99 percent, not a fifth. *Decision: splats are parked. The pipeline stays physics-true reconstruction in MuJoCo, with variation added only inside the envelope the real recordings actually show — and the splat question gets re-checked once a month, on evidence, not enthusiasm.*

**November 27, 19:54 — I make the builders compete.** Twin repair by one builder is slow, and I am done waiting on a single pair of hands. From this ruling, frontier models build the same twin from the same evidence package in parallel — Muse Wonder, Gemini Neon, and Grok's build tool when the others are walled — and the first candidate to pass the full two-leg panel wins the twin, with public attribution in this article and the white paper. The ledger is the record: builder, twin, attempts, wall time, outcome. Grok's second chance is scoped the same night: it may build twins and, from 20:26, find solutions — but its judging suspension stands. It certifies nothing. *Decision: competition for building and solving; never for verdicts.*

**November 27, 20:17 — the scoreboard gets a fixed size.** I adopt a normalized certification matrix: per task, five twins drawn from held-out episodes only, plus five spec scenes built inside the certified-variation envelope — ten scored scenes per task, fifty total, reported on two axes per task: scene fidelity out of ten, solutions out of ten. Surplus scenes stay in the store as extras, unscored. Twins first, breadth across tasks before depth. *Decision: fixed denominators, printed in advance — the same discipline as the eval sets.*

**November 27, 20:28 — telemetry goes into the loop.** Drivers now receive the full telemetry stream live, every step of the piloting cycle, alongside the synchronized cameras — joint state, contacts, object poses. It makes them faster, and I log it honestly: every such solution is labelled telemetry-assisted in the manifest and the ledger, so the speedup is measurable instead of folklore. Certification does not move: the distilled trajectory still has to pass the enforced replay from its recorded actions alone. *Decision: more information is not cheating; physics manipulation is. The label travels with the result.*

**November 27, 22:10 — the training chain finishes.** All three arms of the training experiment complete: the federated arm's 30 rounds, the centralized model's 15,000 steps, and the last of five specialists at step 3,000. The evaluation fires on 90 held-out episodes. Stage four below carries the numbers. *Decision: the federated question gets answered on certified data, with the denominators printed, whatever the answer is.*

**November 28, ~02:50 — the first non-block scene, and the first eye solve.** The eye twin ep1643 — the scene whose basket, platform, and carton defeated three repair rounds — is certified for sim-authored driving, after a surgical seven-line patch closes the last two defects and both delta panels pass. The builder competition's first finished race goes to Muse Wonder (its v3 plus the patch, about 37 minutes of building across two attempts); Grok's candidate passed its first leg scoped and stood down. Neon XHigh then solves the scene live in about 12 minutes, telemetry-assisted, manifest carried: grasp at frame 154, release at frame 325, the carton in the basket, and the enforced replay comes back clean, bit-identical between the seat and the official replay. My judge leg passes it. The second leg's verdict, as I write this on the morning of November 28, has not landed — six Gemini judge sessions hung or died mid-stream overnight, and a seventh is running under the panel standard I settled this morning: two-judge unanimity certifies, whatever approved tier sits the leg. Until that verdict exists, the honest count of certified solutions stays three, and eye's first solution is a candidate, not a count. *Decision: a stalled judge is a queue problem, never a reason to lower the bar or to round a candidate up.*

**November 28, 03:54 — I kill a working judge.** Watching a tool-scene panel stall — flat CPU, no artifacts for 80 minutes — the lane kills the judge session to free the slot. The session log afterwards shows 44 API calls: the judge was working the whole time. Fidelity judges are API-bound and silent until the verdict lands; my health signal was measuring the wrong thing, and 80 minutes of judging died of it. *Decision, now a lane rule: judge health is the API-call count in the session log — never CPU, never artifacts. And judge sessions now work in persisted stages, so a killed or hung session resumes from its own notes instead of from zero.*

**November 28, morning — four rulings before the numbers go out.** (1) Scoped certification becomes the standing pattern for physics a recording cannot settle: the ring twins certify carrying the named limitation "board-slide fidelity: unmeasured, behaviour unclaimed" — the board is a third-party dataset prop; its mass and friction against the mat cannot be measured from the recordings, so the certificate says so instead of guessing. It is the same form as the cable twin's standing limitation from the night before: "bending stiffness: unmeasured, behaviour unclaimed." (2) Two-judge unanimity under the panel rule *is* the certification standard — no extra confirmation leg for a higher model tier on top of a unanimous panel. (3) Two ring twins, ep48 and ep31, spawn at the task-segment start — ring off the peg, resting in its recess. Their recordings literally open with the task already done: the ring is on the peg in the opening frames — frame 0 on two cameras, and still on it at frames 5 and 20 on the top camera. That is a recording-segment artifact, documented as one, and panels judge those scenes against the task segment. (4) The training eval's denominator stays 90 as run, with the two marginal episodes excluded from future sets — stage four carries the detail. *Decisions: a certificate names what it does not claim; unanimity is unanimity; a recording artifact is labelled, not repaired away; denominators are settled before results, not after.*

## Stage three: teaching — the solution becomes the lesson

Here is where the stages connect.

A certified sim solution is not a trophy. It is a LeRobot episode — a recording in the exact format robot models learn from. The same steering wheel, the same cameras, the same actions a real demonstration would have. No teleporting. No cheating. The artifact a teacher produces is the artifact a student trains on.

So the pipeline I run today looks like this.

A frontier model watches real recordings and judges them, with a second frontier model checking its work and me breaking ties. The recordings that pass become training data.

A frontier model pilots a simulated arm, finds a smooth solution, and distills its messy, corrected attempt into one clean trajectory. Two other judges certify it. The scene can now test robot models honestly.

The strong model's notes become the brief for cheaper models, which solve the next scenes faster.

And the human involvement keeps shrinking to the parts that are actually human: my judgment at the gates, my eyes on disputes, and the physical wiring of physical arms.

Almost nothing else still needs my hands. I want to be precise about that "almost." The loop is not closed. I still decide what counts as evidence. I still adjudicate. I still walk over and restart machines. Anyone who tells you the human is fully out of a robotics loop today is selling you something.

But the direction is measured now, not imagined. A year ago these models could not watch a robot video and tell me the truth about it. Today two of them judge for me daily. One of them drives an arm in simulation and writes teaching notes for the others.

## Stage four: training — three arms on certified data

The first version of this article ended where the teaching started. Since then the experiment it was all preparation for has run: three training arms, one shared starting checkpoint, one certified dataset, one held-out eval. This is the Q-A experiment, and its numbers are the reason this update exists.

**The setup.** All three arms start from the same pinned base, `lerobot/smolvla_base`, hash-verified before use. The training data is the certified set from stage one's pipeline: 239 episodes across the five tasks — block 49, eye 50, ring 50, tool 50, cable 40 — every one individually certified. The eval is 90 held-out episodes with zero overlap with training. The arms:

- **Five specialists**, one per task, full fine-tune, 3,000 steps each.
- **One centralized model**, trained on all 239 episodes pooled, expert-only fine-tune, 15,000 steps.
- **One federated model**, five clients — one task per client, maximally non-IID by construction — expert-only, 30 rounds. The aggregation is FedAvg; each client's local objective carries a fixed FedProx proximal term (μ = 0.1) against the round's starting weights; the clients' AdamW optimizer state is carried across rounds instead of reset each round; and one global learning-rate curve governs the whole run — a 100-step warmup, then cosine decay to 2.5e-6 across a 3,000-step horizon.

Two metrics, and I keep them separate because they measure different things. **Judged completion**: a frontier model watches each policy's replay and rules pass or fail, task by task — a proxy for real task success, and so far a single judge leg (mine); the second leg is pending, so these numbers are labelled, not certified. **Trajectory matching**: the per-step distance between the policy's predicted actions and the recorded human actions, in degrees across the six joint targets — deterministic, reproducible by anyone from the published records, no judge involved. Lower is better on the second; higher is better on the first.

**Judged completion — 90 held-out episodes, single Muse leg, Gemini leg pending:**

| Checkpoint | Block /20 | Eye /20 | Ring /20 | Tool /20 | Cable /10 | Total /90 |
|---|---|---|---|---|---|---|
| Centralized | 16 | 15 | 19 | 12 | 9 | **71** |
| Specialists (own task only) | 13 | 18 | 18 | 18 | 4 | **71** |
| Federated, round 30 | 3 | 7 | 10 | 7 | 0 | **27** |

The specialists are scored on their own task's episodes — the diagonal. The federated model's collapse on cable is total: zero of ten. On a fixed 40-episode canary slice, the federated arm's judged completions ran 6 at round 10, 15 at round 20, 12 at round 30 — a dip inside a small slice, which the trajectory numbers below put in context.

**Trajectory matching — mean per-step action error in degrees, lower is better:**

| Checkpoint | Mean error | Median (p50) | p90 | Mean L1 |
|---|---|---|---|---|
| Base model (untrained) | 101.89 | 92.39 | 148.74 | 31.35 |
| Centralized | **19.99** | 15.61 | 40.63 | 6.32 |
| Federated, round 10 | 43.90 | 38.13 | 83.83 | 14.23 |
| Federated, round 20 | 38.99 | 32.45 | 77.36 | 12.56 |
| Federated, round 30 | 36.26 | 29.72 | 72.01 | 11.69 |

Per task, mean error:

| Task | Base | Centralized | Federated r30 | Specialist (own task) |
|---|---|---|---|---|
| Block | 91.23 | 19.15 | 34.05 | 17.88 |
| Eye | 99.81 | 21.63 | 55.50 | 19.84 |
| Ring | 98.12 | 16.52 | 26.75 | 17.02 |
| Tool | 110.81 | 17.42 | 26.53 | 18.19 |
| Cable | 117.06 | 30.41 | 40.71 | 35.15 |

The specialists earn their keep only on their own task. Off-task, they fall apart — the full cross matrix runs from 17.02 (ring specialist on ring) to 90.46 (block specialist on cable), most of it far worse than the pooled model on the same episodes. Pooling is what buys generality; that is the centralized model's whole argument, and the table makes it without my help. One cell deserves a flag: on cable, the specialist (35.15) is *worse* than the pooled centralized model (30.41) — the only task where pooling beats the specialist at its own game, and the same task where the federated arm scores zero judged completions. Cable is the hardest task in this set by every metric I have, and it is where every approach is weakest.

**The federated gap, twice.** Study 001, on the earlier data pipeline, scored federated 26 of 100 against centralized 70 of 100 on judged completion. Q-A, on certified data with optimizer carry added, scores 27 of 90 against 71 of 90. The gap survived a better dataset and a better optimizer protocol. That is the honest headline of stage four: **federation, as I ran it, is not close yet** — and the trajectory curve says why it is not hopeless either. The federated arm's mean error across the 90 fell at every checkpoint — 43.90, 38.99, 36.26 — still learning at round 30, still 1.8× the centralized model's error. My working hypothesis is client drift: five clients that each see exactly one task pull the shared model in five directions every round, and cable — the smallest client set — gets overwritten worst. Before I blamed the design, I audited the plumbing. Four pipeline defects could have manufactured a gap like this, and I checked all four against the run's own records: a learning-rate warmup restarting every round (it did not — one global curve ran all 30 rounds, continuous across the resume); optimizer state going stale or resetting hiddenly across the averaging boundary (the carry is mechanically clean — local state files, loaded every round, no hidden reset; the staleness inherent in carrying moments across an average is the registered design, not a bug); per-client normalization statistics (every client trained through the one pooled preprocessor — cable's collapse is not a statistics artifact); and local work counted in epochs, which would quietly have given cable a fifth fewer steps (work was fixed at 100 steps × batch 32 per client per round — cable did exactly as many steps as everyone else, and cycled its own data the most). All four cleared. The gap stands as a genuine federation effect under this design, not a plumbing artifact — which is the harder answer, and the honest one.

The follow-up study is designed, and its shape is a ruling, not a menu. The obvious diagnostic — shuffle the episodes into mixed-task clients and watch whether the gap vanishes — is ruled out: each client in my network is a real node operator contributing data for their own local task, so a mixed-task client answers a question about a network I am not building. The study grids the levers that respect that constraint. The reference arm is my own dynamic FedProx recipe — dynamic μ, dynamic scheduling, loss-based aggregation weighting, the configuration my earlier published runs converged under — run head-to-head against the fixed-μ configuration Q-A actually ran. Around it: re-slicing the budget (25, 50, or 100 local steps per round at the same total), extending the rounds with the learning-rate horizon re-registered to match (extra rounds on an exhausted schedule would train at the floor and prove nothing), planned schedule shape, SCAFFOLD's control-variate drift correction, and TIES sign-conflict-aware aggregation. One screen, three cells, tests trainable scope: expert-only full-rank, full fine-tune, and LoRA adapters across the full unfrozen model in the frozen-A/train-B form that keeps federated averaging of the factors well-defined. Simulated scenes serve as validators only — they judge checkpoints; they do not train. The pre-registration is drafted and unsigned; consultations with two frontier models and with the Grok fleet are still pending, and nothing runs until the plan is reconciled and I sign it. Until it runs, "federation fails" and "this configuration fails" are both unproven — and I will not print either as a finding.

**The disclosures, because they are part of the result.** The optimizer carry is a registered deviation (my DECISIONS #11): when the federated run resumed after an infrastructure failure, the clients' optimizer states were kept as archived, with a one-round moment lead on the resume re-fit — disclosed here and in the reproduction package, not smoothed over. Q-A changed two things against Study 001 — the dataset (250 episodes down to the certified 239) and the carry — so Q-A versus Study 001 cannot isolate what carry alone did; anyone who tells you otherwise is selling something. The base model's row ran with the eval's study gate deliberately overridden — its generation log carries the warning in the harness's own words: "study gate OVERRIDDEN DELIBERATELY — study launch proceeding WITHOUT a gate PASS." I am printing that sentence rather than paraphrasing it, because an override disclosed softly is an override hidden. The base is a reference row, not one of the three arms, and the metric itself ran through the identical code path as every other row — but the gate did not pass it, and the record says so. Two eval episodes — block ep489 and ep499 — I adjudicated myself this morning as technical passes but marginal ones: too many attempts, jaws closed or nearly closed at the end. This eval's denominator stays 90 as run; both episodes are excluded from future eval sets, which will be built from the remaining 88. Marginal passes do not get to keep grading future models. One hygiene item belongs on the record too: the pooled normalization statistics all three arms shared were computed over Study 001's 250-episode union, which includes action and state statistics from 10 held-out cable episodes — means and standard deviations only, identical across all arms, so it cannot explain a federated-only gap; future studies rebuild the statistics from the training split only.

*Sources for stage four: the Q-A results summary and run log (zk0 records, 2026-11-28); the per-episode eval records on the run machine, aggregated for this article; REPRODUCE-qa.md and VERIFICATION.md on branch `experiment/qa-adamw-carry-20261125`; checkpoints at `zk0bot/smolvla-qa-20261127`.*

## Stage five: the grid — one configuration left standing

*Added December 3, 2026. Everything in this section and the three that follow it is new since the November 28 version.*

Stage four ended with a designed follow-up, and the follow-up ran. The FL grid search — pre-registered before the first cell launched — screened the levers that respect the one constraint I will not relax: every client is one node operator contributing data for its own task, so the five clients stay partitioned by task (block 49, eye 50, ring 50, tool 50, cable 40 episodes). The screen varied the round structure — K, the number of local training steps per round, at 25, 50, and 100 — crossed with two recipes: the Q-A configuration from stage four (FedAvg, fixed FedProx μ = 0.1, AdamW optimizer state carried across rounds, cosine schedule) and my incumbent recipe (μ halved on a schedule, loss-based aggregation weighting). A scope screen ran alongside. Fifteen configurations were registered; seven cells were scored — the step-schedule cells were trimmed at the stage close-out, one cell finished incomplete, one was voided after repeated environment kills, and one never launched past an environment block. I report the scored seven and name the rest rather than pretend the grid ran whole. The eval pool is the 88 held-out episodes that remain after the two marginal episodes I excluded (above); every number below is trajectory matching on that pool, mean per-step action error in degrees, lower is better. The full table was independently recomputed from the raw per-episode records by a verifier who did not run the cells — every value reproduced exactly.

**Stage 1 grid — trajectory matching, 88-episode pool:**

| Cell | Configuration | Mean error |
|---|---|---|
| Base model (untrained) | — | 102.35 |
| Centralized (reference) | pooled, from stage four | **19.85** |
| S1-K25-QA | K=25, Q-A recipe, 120 rounds | **28.86** |
| S1-K25-INC | K=25, incumbent recipe, 120 rounds | 30.24 |
| S1-K50-QA | K=50, Q-A recipe, 60 rounds | 30.91 |
| S1-K50-INC | K=50, incumbent recipe, 60 rounds | 31.63 |
| S1-K100-INC | K=100, incumbent recipe, 30 rounds | 35.51 |
| S1-K100-QA | K=100, Q-A recipe, 30 rounds | 36.40 |
| SC-EXPERT | expert-only scope control, 1,000 steps/node | 42.54 |

Three findings, stated as findings because the design was registered before the runs and the numbers were recomputed independently:

**Re-slicing is the dominant lever.** Fewer local steps per round, more rounds, same total budget: the error falls monotonically as K shrinks, under both recipes (Q-A: 36.40 → 30.91 → 28.86; incumbent: 35.51 → 31.63 → 30.24). The recipe factor is small and flips sign across K; the round-structure factor does not.

**The best federated configuration is S1-K25-QA — and parity is not met.** FedAvg with a fixed FedProx μ = 0.1, AdamW carry, K = 25 local steps, cosine schedule: 28.86 against the centralized model's 19.85. That is a ratio of 1.45×. My pre-registered parity target (T1) was not met, and I am printing that in the same typeface as the wins. Federation under the realistic partition remains behind pooled training on trajectory matching. That is a measured fact about this configuration family on this data — no more, and no less.

**Per-task fine-tuning overfits.** Stage four showed the shape of it: a specialist wins its own task and falls apart off-task (the cross matrix ran to 90.46, and on cable the pooled model beat the specialist at its own game). The grid added a second, independent warning against narrowing the training: the scope screen's expert-only control — the federated run restricted to the 155 expert tensors, 1,000 steps per node — scored 42.54, the worst of any trained cell in the grid, worse than every full federated cell. Specialisation, whether by task or by tensor scope, buys the slice it saw and pays for it everywhere else. I am done spending compute re-proving it.

**The parity question is still running, under a registered cut rule.** The one follow-up the grid earned is EXT-MATCHED: the winning configuration, unchanged except its registered extension, training toward 600 rounds to test whether five times the rounds closes 28.86 toward 19.85. Its intermediate checkpoints are scored on the same 88-episode pool, on a second machine, under a measurement procedure whose noise floor was measured first — two independent reads of the round-50 checkpoint came back bit-identical, a noise floor of 0.00. The curve so far: round 50 → 34.43, round 100 → 32.61, round 150 → 32.63. The 100→150 step is flat. Before round 200 I registered the stop rule: EXT-MATCHED continues past 200 only if all three hold — the round-200 score is below 25, it beats 28.86 by more than the noise floor, and the 150→200 step is still improving — otherwise it is cut at 200 and the machine moves to the queued remainder — the LoRA scope cell and the step-schedule finish. As of this writing the curve points at the cut. The determination gets computed and filed when round 200 banks, not before, and not by vibes.

*Sources for stage five: the FL grid pre-registration and progress log (zk0 records, 2026-11-28 → 2026-12-02), including the independent recomputation entry of 2026-12-02; EXT-MATCHED intermediate scores and the round-200 stop rule in the EXT eval log (zk0 records, 2026-12-02 → 2026-12-03).*

## The completion test: a better trajectory score is not a finished task

Trajectory matching measures how closely a policy's actions track a human recording. It does not measure whether the task gets done. So I ran the test that does: the three strongest checkpoints — the centralized model and the two K=25 federated cells — each drove the arm in simulation across the 100 certified scenes, 300 runs in total, every run judged from full video by two independent judge legs who agreed on every verdict class. The budget was the one I locked before the runs: 60 seconds of simulated time per episode (70 for cable).

**Closed-loop completions, 100 scenes per checkpoint:**

| Checkpoint | Completions |
|---|---|
| Centralized | 2/100 |
| S1-K25-INC (federated) | 1/100 |
| S1-K25-QA (federated) | 1/100 |

Four passes in 300 runs. Every pass is in the eye family; 96 of the 100 scenes were failed by all three checkpoints. And here is the finding I did not expect to be printing: **the centralized model's large trajectory-matching advantage — 19.85 against 28.86 — did not translate into a large completion advantage.** Two completions against one and one. Even that thin lead is a property of the time budget: re-tallied at 30-second and 45-second caps from the judges' first-completion frames, the three checkpoints tie at one completion each; only at the full 60 seconds does the centralized model's second, late completion count. A metric can rank three policies cleanly and still say almost nothing about which of them finishes tasks. I keep both metrics in this article precisely because they disagree about what matters.

One qualification belongs on the record, because it bounds what any single run can claim. The serving path is nondeterministic: I measured it directly, on three separately pinned configurations across two machines, CPU and GPU — two runs with identical inputs diverge, from the very first frame on one pin and by the fiftieth frame on the others (the cause is parallel floating-point reduction order, amplified across 1,200 frames). Every completion above is therefore a recorded outcome of one run, not a stable property of the checkpoint; re-running a scene can flip its class. The standard I applied to the ladder in the next section — and to the primitive probes now running — is repetition quoting: no rate from fewer than six runs per cell.

*Sources for the completion test: the closed-loop checkpoint eval results record (zk0 records, 2026-12-02), including the per-family splits, the limit-dependence re-tally, and the judging standard; the determinism pin records (zk0 records, 2026-12-02).*

## The wording ladder: the labels were the lesson

If the policies match trajectories passably and complete almost nothing, where exactly do they break? I preregistered a wording ladder to find out: the same scenes, the same checkpoints, and instruction strings that vary only in wording — the dataset's own full-task label, fragments of it, and generic rewordings of the same intent. 132 runs, six per cell under the repetition standard, every run judged by the two-judge panel, blind to which checkpoint it was watching.

The centralized checkpoint's result is the cleanest failure I have measured all year. Give it a fragment of the dataset's own label — "Reach to the eye drops," "Grasp and lift the eye drops" — and it scores 6/6 and 6/6. But read what the panel actually saw: not the named phase, executed and stopped. The driver runs the *whole routine* — the full task arc the fragment came from — and the named phase merely happens inside it. Now change only the words, keeping the intent identical: "Grasp and lift the blue box." Zero of six. Not a weaker grasp — no grasp at all; on this scene, in 24 of 24 generic-worded runs, the jaws never close on the object — the arm pushes and nudges instead. (One partial exception, on the block scene: a generic grasp-and-lift string produced real grasp-lifts in 2 of 6 runs there. The binding is strongest where I measured it first; it is not absolute everywhere, and the exception is on the record.) A control string naming an absent object ("the red cup") does not trigger the routine either, which pins the trigger down: it is the dataset's specific lexical material, not instruction-following.

The federated checkpoint is worse, and differently worse. Across all 66 of its ladder runs — dataset wording, fragments, generic wording, two scenes — it completed the named action twice: two clean reaches under "Reach to the eye drops." It never grasped or lifted the named object at all, under any wording. No phrasing I found gets it to manipulate anything.

Two bindings, stacked, explain both results:

- **Scope binding.** A fragment of a full-task label selects the entire episode routine, because the full episode is the only thing that string ever labelled during training. The model never learned phases; it learned which routine a sentence indexes.
- **Lexical binding.** Words outside the training labels' vocabulary select nothing — cleanly true on the eye scene, with the one partial block-scene exception noted above. The behaviour is attached to the dataset's exact words, not to the intent they express.

That is what overlong, full-task labels teach: routine-indexing and vocabulary-matching, not composable skill. A driver trained this way cannot be handed the second half of a task, because it never learned tasks have halves.

One configuration fact sharpens it further. Both checkpoints execute their entire 50-step action chunk open-loop before the next inference — at 20 frames per second, 2.5 seconds of committed motion. The shortest contact atoms I have measured in the certified corpus — a grasp closing — run about 1.4 seconds. Even a perfectly understood instruction cannot take effect inside a chunk the driver has already committed to. The granularity of control and the granularity of language are both wrong, in the same direction: too coarse.

*Sources for the ladder: the ladder pre-registration and results record (zk0 records, 2026-12-02), 132/132 runs judged with zero panel splits on the named action; the chunk configuration read in the PRIM-001 Step 0 scoping record (zk0 records, 2026-12-03); contact-atom durations from the primitive-length evidence corpus (zk0 records, 2026-12-02).*

## The next program: the smallest set of primitives that compose

Everything above converges on one program, and it is the program I am now running.

**The question changes.** Not "how do I train a better full-task policy," but: what is the smallest set of task-agnostic primitives — each one a single contact event, ending in a stable state a judge can verify — from which a driver can compose every task I certify? Primitives cut at contact transitions: reach, grasp, lift, carry, place, release, and whatever else the evidence forces into the set — and nothing the evidence doesn't.

**The corpus changes.** The primitives will be taught from smooth, certified simulation solutions — not from sliced human recordings. I set this direction on December 3; it is recorded as a formal proposal in the project record, and the training-data specification that implements it is being written now — no training cell gets designed until that specification resolves it. Cutting a recorded human episode into fragments and deleting the fumbled parts manufactures trajectories that teleport: the arm jumps between states no real motion connects, and the fumbles themselves — the missed contacts, the hesitant re-grips — are exactly what a primitive must not learn. In simulation I can do it honestly instead: re-solve the certified scenes for new solutions that are smooth end to end, certify those, and only then segment them at the contact events, each segment keeping its true initial state. About ten percent of the scenes, chosen at random, stratified by task family and grouped by lineage so a variant never leaks across the split, are held out from all training and used only for pass/fail testing.

**The language changes.** One canonical primitive language, shared by all three roles in the architecture: verb, generic referent, observable end-state. The Planner authors subgoals in it. The Driver's training labels are written in it. The Navigator verifies each subgoal against its stated end-state before the next one is released. That last part is not optional decoration: no current driver model emits a stop signal — I verified this at the source for the models I use — so termination is external, permanently. The Navigator owns "done."

**The training rule is settled.** From now on, training runs on the best federated configuration only — the S1-K25-QA recipe the grid selected. No new centralized training, no new per-task specialists: those baselines are settled science, printed above with their numbers, and re-proving them is compute spent going backwards. The federated construction stays what it has been throughout: five clients, one per task family, simulated scenes and recordings partitioned by task, per-client statistics built in from the start.

The grid told me federation, as I ran it, is not close yet. The completion test told me the thing it is not close *at* was partly the wrong target. The ladder told me why: I was training routines indexed by sentences, and calling the index a skill. The primitives program is what I do with those three facts. Its results — good or bad — will be printed the same way these were.

*Sources for the program: the PRIM-001 design and decisions record and the sim primitive corpus proposal (zk0 records, 2026-12-02 → 2026-12-03); the best-configuration training ruling of 2026-12-03 in the FL grid progress log; the termination finding and the SmolVLA source check (zk0 records, 2026-12-02: `termination-is-external` finding; `smolvla-done-token` verdict).*


## The failure log, continued

A white paper that hides its failures is marketing. These are the ones since the first version, each with the structural fix it produced — the fix, not the apology, is the deliverable.

**A judge killed by its own health check.** Covered in the chronology: an 80-minute panel session, API-active throughout, killed on a CPU signal that meant nothing. Fix: health is the API-call count in the session log; judge work is staged and resumable from persisted notes.

**Judge streams that hang.** Six Gemini sessions stalled or died overnight on long, never-completing streams — examination finished, verdict undelivered. Fix: verdicts are produced in bounded stages with interim notes persisted after each stage, so any fresh session can land the verdict from the record instead of re-watching four hundred frames.

**A measurement the whole stack trusted, withdrawn.** The gripper pinch-stall corroboration was an artifact of probe placement; at the real grasp point the numbers contradict it. Fix: the corroboration is withdrawn everywhere it was load-bearing, the channel recalibration is an open item on the record, and corroborations now name their probe geometry in the record or they do not count.

**Contamination across episodes.** Twice in one week a builder carried one episode's measured geometry — a board lattice, a slot centre — into another episode's twin, and both times a judge caught it. Fix: metrology is derived per episode from its own recording, derivation filed; a carried number is a defect by definition.

**The federated gap itself.** Two studies, two data pipelines, one optimizer change — the gap persists. I do not have a fix to print here. The follow-up study is designed and pre-registered in draft — grid, screening metric, and selection rule fixed before the first run, the mixed-task diagnostic ruled out on realism grounds, the pipeline itself audited clean first — and it runs only when the draft is reconciled and signed, or it does not run at all.

## The reproducibility rule I run by

One more thing, because it disciplines everything above.

Muse is the main driver of zk0 — it runs the pipeline end to end — under my direction and my gates. But nothing counts on our say-so. I assigned the Grok fleet a standing job: reproduce everything we ship, end to end, from the public artifacts only — the way any visitor to the project would. That is a different job from judging, with a different check: Grok's suspension stands for verdicts — it certifies nothing on my project — while reproduction asks only whether an outsider can re-run what we shipped. Where a visitor would get stuck, that is a defect in my work, and I fix it.

Our own audits have already told me the honest status once: the project was auditable, not yet fully re-runnable. I published that gap instead of hiding it, and closing it is the work now.

On December 3 I present this work at the F50 Physical AI Summit at UT Austin. My commitment is plain: after that talk, anyone who sees it — in the room or online — gets public access to completely reproducible versions of the experiments I present. Training. Simulation. Everything. If you cannot re-run it, I should not be on stage claiming it.

## Reproduce it yourself

Everything above is checkable. Here is the path a visitor follows:

1. **The code and records.** The zk0 repo is public: github.com/ivelin/zk0. Experiment records live on their own branches, one experiment per branch, with logs, decisions, and traces.
2. **The data.** The certified Study 001 dataset is public on Hugging Face under the zk0bot organisation: `zk0bot/certified-study001-five-tasks` (239 training + 90 held-out episodes, each referenced by file, episode index, pinned revision, and SHA-256 hash) and the source recordings in `zk0bot/armnetbench_v01_lerobot_so101`. The sim solutions record is `zk0bot/sim-scene-solutions`. The stage-four experiment's nine checkpoints — five specialists, the centralized model, and the federated arm at rounds 10, 20, and 30 — are at `zk0bot/smolvla-qa-20261127`, byte-identical to the checkpoints the evaluation ran, and its reproduction package (REPRODUCE-qa.md, the eval code, environment lockfiles, execution records) lives on the repo branch `experiment/qa-adamw-carry-20261125`.
3. **The protocol.** The sim verification protocol — admission, enforced replay, two-judge certification — is the canonical document in the project record (`sim-verification-protocol-ssot.md`, Decision 129). The judging rules in this article are that protocol, not my summary of it.
4. **The judge test.** The local-judge evaluation set was 25 episodes I verified myself; the per-model verdict sheets, telemetry, and re-download manifest (Hugging Face repo + pinned revision per model) are preserved in the project records, so the bake-off table above can be re-run arm by arm.
5. **The sim solve.** The ep453 scene, the seat contract (`DRIVER_SEAT.md`), the full driver notes including the playbook, and the certified episode are preserved in the sim seat records; the certified episode, its replay record, and its certification record are public in `zk0bot/sim-scene-solutions` under `certified/ep453/`. Re-running means: admit the scene, drive or replay the cleaned trajectory through the enforced replay, and put the replay video in front of two judges who did not drive it. The replay runs on MuJoCo 4.0.1 under the protocol-v2 enforced harness (P1+P3+D2+P4+P5). This part reproduces today: an outside-context guest pass started from the public files alone and reproduced the official replay record on every field that matters — the final cube position came out bit-identical. What does not yet reproduce end to end is the whole project around it (point 6).
6. **Where it does not yet reproduce, say so.** Our independent audits found the project auditable but not yet re-runnable end to end from public artifacts alone. Closing that gap is assigned, tracked work — and GrokBot's standing verification role (below) exists to keep proving it, as a visitor would. The stage-four package is one step further: it was independently verified through three review rounds — the first round failed it, on an unpublished eval script and private paths in the guest instructions; the fixes were re-verified; a regeneration smoke test — run by the builder and recorded in the verification file — showed the fixed split builder reproducing the shipped eval split exactly. Its VERIFICATION.md is in the package, findings included.

## What I take from this

Frontier models did not arrive at robotics all at once. They arrived in the order a good apprentice would.

First, they learned to see — to watch work and judge it honestly.

Then, the best of them learned to do — to solve a physical problem under real constraints, without getting lost.

Then they started to teach — leaving notes that make the next model, and the next scene, cheaper and faster.

I did not learn this from a benchmark announcement. I learned it by firing the ones that failed, in public, with the numbers attached.

The models that remain on my project earned their seats the same way I ask anyone to: show me, on my data, with my eyes on the disputes.

If you build robots, run a lab, or hold data nobody else has, zk0 is open. The repo is public. The records are public. Come check my work — that is the point of it.

And there is a fourth lesson, the one December taught me: a model can learn to imitate a task without learning the task. My best policies matched human trajectories and completed almost nothing, because I had trained them on whole routines indexed by whole sentences. The fix is not a bigger model or a longer run. It is smaller pieces, honestly cut, in a language all three roles share — and that is the work now in progress.

## Founding design partners

zk0 is recruiting founding design partners: operators with an SO-100 or SO-101 arm (or an equivalent) who run a node and train with the federation. Your recordings stay on your machine; only the learning moves. The commitment target is **December 10, 2026**. Start with the node guide — [zk0.bot/docs/NODE-OPERATORS.html](https://zk0.bot/docs/NODE-OPERATORS.html) — and the design partners page: [zk0.bot/docs/DESIGN-PARTNERS.html](https://zk0.bot/docs/DESIGN-PARTNERS.html).

## Get in touch

To collaborate — data, compute, review, or reproduction — open an issue on the public repo, [github.com/ivelin/zk0](https://github.com/ivelin/zk0), or reply on any channel where this article appears. If a number here does not match a record there, the record wins and I will fix the post.

## How to cite this article

Ivanov, I. (2026). *Frontier Models Became Robot Teachers: What I Measured Judging, Solving, and Teleoperating a Robot Arm.* zk0.bot. First published November 27, 2026; updated December 3, 2026. https://zk0.bot/frontier-models-became-robot-teachers/

```bibtex
@misc{ivanov2026frontier,
  author       = {Ivelin Ivanov},
  title        = {Frontier Models Became Robot Teachers: What I Measured Judging, Solving, and Teleoperating a Robot Arm},
  year         = {2026},
  howpublished = {zk0.bot},
  url          = {https://zk0.bot/frontier-models-became-robot-teachers/},
  note         = {First published November 27, 2026; updated December 3, 2026}
}
```

— Ivelin Ivanov, founder, zk0.bot

*zk0 is open source. Experiment records, certification ledgers, and the sim verification protocol are public in the zk0 repo and on Hugging Face under zk0bot. Update note, November 28: the first version of this article closed by saying federated results would be reported separately and making no claim about federated model performance. That disclaimer is superseded by stage four above, which reports the federated results in full — including the gap. What has not changed is the standard: every number in this update carries its label, its denominator, and its source, and the claims that are still single-legged or pending say so where they stand. Update note, December 3: stage five, the completion test, the wording ladder, and the primitives program are added above. One status inside them is live: EXT-MATCHED is still training under its registered round-200 cut rule, and its determination will be reported when round 200 banks. This edition is published on December 3, 2026.*
