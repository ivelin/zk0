# Lessons — Sims + Federated Learning Era

What follows is what happened, in the order it taught us something. The
full tables and per-scene detail live in the underlying records; this
document states the results and the lessons, and names the records that
are not yet public in [HELD.md](HELD.md).

## 1. The sim matrix, and the overclaim that came first

We started by reporting more than we had. In late November 2026 we
described 93 sim solutions as complete. Under the certification protocol
we then adopted — a solution must pass an enforced physics replay and a
two-judge panel, with both judges agreeing — none of those 93 counted.
Four videos presented as blind-judge passes were flagged as defective by
the founder's own viewing. That failure changed how certification works
here: the person or model that produces a solution never certifies it,
and a claim is only ever quoted for the exact inputs it was checked
against.

After that rebuild, the matrix was filled scene by scene under the new
protocol. It reached 100 of 100 at its cap (20 scenes per task across
block, eye, tool, ring, and cable) on 2026-12-01, and the certified
corpus now stands at 103 packages including overflow scenes. An
independent auditor rechecked the count on 2026-12-04 from the package
manifests, the corpus index, and the matrix log. All three agreed.

**Lesson:** a count is only as good as the protocol behind it. We now
state the protocol next to every count, and we treat an old count made
under a weaker protocol as history, not as a result.

## 2. The FL grid: parity missed, and no verdict available

The grid asked one question: can a federated setup match centralized
training of the same model on the same certified data? The setup was
five simulated clients on one machine, each holding one task's data —
239 certified episodes split by task (block 49, eye 50, ring 50,
tool 50, cable 40). One honest label matters here: the clients' data was
normalised using statistics pooled across all five clients in advance,
so this was a simulation of federation, not the real thing. The record
calls every cell in the grid NOT BENCH-EQUIVALENT, and that label was
never withdrawn.

Offline results (mean trajectory error on an 88-episode held-out pool,
lower is better; all single-seed):

| Run | Score |
|---|---|
| Untrained base | 102.35 |
| Centralized | 19.85 |
| Best federated (S1-K25-QA, 120 rounds) | 28.86 |
| S1-K25-INC | 30.24 |
| S1-K50-QA / S1-K50-INC | 30.91 / 31.63 |
| S1-K100-INC / S1-K100-QA | 35.51 / 36.40 |
| Extended run, read at round 200 | 32.29 |
| LoRA scope run (SC-LORA64, merged) | 41.53 |
| S2-COMP10 probe | 44.43 |

What failed, plainly:

- **Parity was missed.** The target was within 10% of centralized. The
  best federated score, 28.86, is 1.45 times the centralized 19.85.
- **No formal verdict exists.** The registered verdict required a
  confirmation step — top cells rerun on two seeds, plus a judged
  completion test. That step never ran. The grid ran one seed only, so
  the honest output is a screening result, not a verdict.
- **One whole arm produced nothing.** SC-FULLFT was voided after the
  training process was killed. The postmortem records the kill as
  earlyoom-class — consistent with the machine's memory protection
  running under stale thresholds, but not proven, because the killer's
  journal was never read. Its record also carries an unresolved
  conflict: one ruling says paused, the close-out table says void.
- **S2-K100-QA-STEP ended at 25 of 30 rounds** by founder ruling on
  2026-12-03. A resume defect had overwritten two clients' round-25
  optimiser states with un-aggregated round-26 states, in place. The
  files' hashes matched every check. Their round counters did not, and
  nobody had been checking the counters.
- **The extended run was cut at round 200** of a planned 600. Its scores
  had flattened (34.43, 32.61, 32.63, 32.29 at rounds 50, 100, 150,
  200). The postmortem panel later found the cut rule compared a
  mid-schedule checkpoint against a finished one — a comparison that
  measured the wrong thing. The cut stands as a founder judgment on
  opportunity cost. It is not a measurement that longer training fails.
- **A scoring artifact was caught and thrown out.** SC-LORA64 first read
  104.73, near the untrained base. The scoring code had loaded the
  checkpoint without its adapters, so it scored a mostly untrained
  model. The corrected, merged read is 41.53.

**Lessons:**

- More, shorter federated rounds read better than fewer, longer ones at
  the same total step budget. That is a screening finding on one seed,
  one dataset. It is not an optimum — smaller round sizes were never
  tried, and the learning rate was never varied in any completed cell.
- Hash equality is not resume-readiness. Check the state a resume
  actually depends on: round counters, optimiser steps.
- A scoring path that fails quietly is worse than one that crashes. The
  LoRA load produced a plausible number. Every scoring run now has to
  assert an exact parameter census before any episode is scored.
- A check that fails something is a prompt for a closer look, never a
  final verdict by itself. The round-200 cut rule is our own example.

## 3. The closed-loop test: the offline metric is a screen, not a judge

We ran centralized and the two best federated checkpoints live in
simulation: 100 scenes each, 300 episodes, two judges per episode, no
split verdicts. The result was 4 passes out of 300 — centralized 2,
each federated checkpoint 1 — and all four passes were eye scenes. No
checkpoint completed a single block, tool, ring, or cable scene.

Behaviour differed even where scores did not. The federated checkpoints
rarely engaged the task objects at all. The centralized checkpoint
grasped, lifted, and carried, then failed on alignment or release.

Two caveats travel with this result wherever it is quoted:

- The ranking is budget-dependent. At the applied 60-second cap,
  centralized leads 2–1–1. Re-scored at 30- or 45-second caps from the
  judges' completion frames, the tally ties 1–1–1.
- The serving path is not deterministic. Two identical runs of the same
  checkpoint on the same scene diverged from the first frame, and one
  pair landed on opposite sides of the pass line. Single-run outcomes
  are what happened in that run. Rates need repetitions, and repetition
  quoting is now the workaround of record until a determinism control
  exists.

**Lesson:** a roughly 9-point offline gap (19.85 against 28.86) bought
one extra completion in 100 scenes. We no longer select checkpoints on
the offline metric. Closed-loop completion, with repetitions, is the
deciding read — and before scaling federated training, the open
question is why even the centralized checkpoint completes only 2 of 100.

## 4. Smoothing: mechanical first, then a frontier model

Pilot 1 used mechanical transforms — removing pauses, and re-planning
paths between waypoints. Of 11 attempts across 4 scenes, 5 completed and
improved on their certified baselines. Packaged with a short terminal
hold variant each, all 10 packages passed the two-judge panel. Two of
them did not survive the founder's eyes: both cable packages were
disputed, because the gripper had not cleanly let go of the cable. The
panel judges had noticed the same defects in their written notes. Their
verdict form had no field those notes could change. That is a form
defect, and it is fixed in how packages are judged now.

The founder-eye review produced rulings we now work under:

- A task undone after completion is a failure, in its own class:
  fail-after-complete. Its window is 8.2 seconds — the longest delay
  before a post-completion catch seen in the certified corpus. That
  number came in two steps: a criteria measurement pass measured it
  and filed it as a candidate, adopting nothing itself, and the
  founder then ratified it as the set value on 2026-12-03.
- Brief contact and sustained contact are separated at about 1 second.
  That boundary came from the same two steps: the measurement pass
  measured contact-episode durations and filed the boundary as a
  candidate, and the founder ratified it at the same time on
  2026-12-03.
- Contact through the retreat is a defect in the certified cable
  baseline itself, not acceptable execution. The baseline is flagged
  for re-solving.

Pilot 2 put a frontier model in the smoother's seat, working from
everything the first pilot produced. It delivered 10 packages, all
queued for the panel and none yet judged — this pilot certifies
nothing. Per scene: eye 2 completions in 5 attempts, block (spec03) 2
in 5, block (ep411) 1 in 5, cable 0 in 5. On eye, one completion
(Y1) beat the certified baseline on every metric; the other (Y5)
completed but regressed on reversals — 37 against the baseline's
27 — so it is not an improvement over the baseline, as its own
package card states. On spec03 both completions beat the certified
baseline. All of them lost to the mechanical pilot's best on path
quality. It completed ep411, the scene
where every mechanical attempt had failed. By changing one variable at
a time it also showed why: a short hold at the start of that scene's
certified solution looks like wasted time and is not — remove it, and
the arm drops the cube in the same spot every time.

The cable result from this pilot was negative. At
the end of the best cable stream, the gripper jaw is still carrying the
cable's weight. Seating only completes if the retreat stays in contact
with the cable. Any clean lift afterwards pulls the cable back out of
its clip, fast or slow. A retreat designed to let go cleanly works, but
then the front of the motion no longer seats the cable. The two halves
have to be designed together. Nobody has done that yet.

**Postscript, 2026-12-04.** The ten pilot-2 packages have since gone
to the two-judge panel: 10 of 10 passed, both legs, no splits. They
stand as panel-certified smooth solutions. The pilot still produced
no cable package — the cable slot in the ten is empty, and the
count reached ten through the ep411 package.

**Lessons:**

- Pauses in a working solution can be load-bearing. Treat each one as a
  hypothesis, remove it alone, and watch what breaks.
- A still-time win is a smoother solution, not proof that a smoothing
  skill is improving. Skill credit needs a path improvement.
- Judge forms shape judge verdicts. If an observation cannot change the
  verdict, the form is wrong.
- Report the denominator with every count: attempts per scene, not just
  completions.

## 5. Architecture: who decides "done"

One finding shaped the design work. No current driver model — the
families we checked include SmolVLA, NVIDIA's GR00T line, and the π
family — outputs a signal that its task is done. Their output is
actions. Stopping always comes from outside: a time budget, a success
checker, a person, or a watcher layer. So the watcher layer is not a
patch. It is a permanent part of the design, and we named it:

- **Planner** — prepares the map and the plan ahead of time.
- **Navigator** — reads the plan, hands the Driver one subgoal at a
  time, confirms each one before releasing the next, and decides when
  the task is done and the arm stops. (An earlier separate Checker role
  was merged into the Navigator on 2026-12-02.)
- **Driver** — the trained model. It sees the current camera views and
  the current subgoal, and nothing else.

Inside the Navigator sits the **Safety Guard**. It watches the Driver's
actions against the environment and any people nearby. It can only
stop the Driver; it cannot command motion. On loss of its sensors or
its gating path it fails closed — commands are not applied. After a
safety stop on a real arm, a person must confirm the scene is clear;
that confirmation starts a new run. There is no automatic resume. Two
honest gaps: the danger criteria are not yet derived, so the Guard's
human half is recorded as uncovered, and safety-stop latency has not
been measured.

The primitive work that sits under this design (PRIM-001) set a
provisional target of 80% chained whole-task success, with its founder
decisions D1–D8 ruled on 2026-12-02. Its records are public; see
[REPRODUCE.md](REPRODUCE.md).

## 6. What is still open

- Why the centralized checkpoint completes only 2 of 100 scenes
  closed-loop. No record establishes the cause. This is the bottleneck
  question for the next era.
- Whether federated training can match centralized under any data
  conditions. This grid answers it for one condition only — a
  per-task split of one dataset — and the answer there is no.
- Cable smoothing, stated in section 4.
- Determinism of the serving path, or a settled repetition protocol in
  its place.
- The FL research agenda that came out of the grid postmortem: ten
  open questions, each with the experiment that would settle it. The
  agenda itself is published with the FL records on branch
  `experiment/fl-grid-20261128`
  (`experiments/fl-grid-20261128/RESEARCH_AGENDA.md`).
