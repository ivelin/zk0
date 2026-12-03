# POSTMORTEM 3 — Grok Build (adversarial / red-team)

- **Produced by:** Grok Build CLI (grok 1.0.92, Grok-family frontier model) running on the DGX Spark (spark-9045, user openclaw) — NOT by Muse. Coordinator staged the files and retrieved the output verbatim; no coordinator opinion is included.
- **Date/time:** run launched 2026-12-03 12:15 CT, completed 2026-12-03 12:31 CT (EXIT=0).
- **tmux session:** `pilot-postmortem-grok` on the DGX (working dir `~/muse-work/pilot-postmortem-grok-20261203/`); session cleaned up after retrieval.
- **Files Grok actually read (staged to the session working dir, read in full per its own header):** PILOT_DESIGN.md, RESULTS.md, LEG_A_VERDICTS.md, LEG_BPRIME_VERDICTS.md, FOUNDER_RULINGS_EXTRACT.md (the PROGRESS_LOG.md founder-ruling entries of 2026-12-03 ~11:57 / ~12:05 / ~12:06 / ~12:13 CT).
- **Integrity:** raw output retrieved from the DGX, 49,309 bytes, md5 a56a6d0043253449f468ddd69178db65 (DGX copy and VM copy identical). Body below is verbatim.

---

# POSTMORTEM (red team) — zk0.bot PRIM-001 hint-guided smooth re-solve pilot

Independent adversarial review of the completed pilot. Sources, all read in full: `PILOT_DESIGN.md` (pre-registration, including Amendment 2), `RESULTS.md`, `LEG_A_VERDICTS.md`, `LEG_BPRIME_VERDICTS.md`, `FOUNDER_RULINGS_EXTRACT.md`. No run logs, videos, or manifests beyond what those files state were available here. Physics claims below are the engine reads those files already record. No new pass band, score, or numeric cutoff is introduced. Where this memo multiplies frames by the design period, that period is the one `PILOT_DESIGN.md` §3 states: duration = frames × 0.05 s at 20 Hz.

**Spine.** On this generator set, on these eleven attempts, the dominance inequalities and the founder's later duration rule reject nobody. Task completion is the only filter that fired. Five completions, on three of four scenes, are real engine outcomes of driver-authored transforms. They are evidence about those transforms. They are not evidence about a smoothing solver, and the 10/10 panel result does not supply that evidence.

---

## (a) What 5-of-11 on four scenes actually establishes

### A1. The numerator is five completions. The inequalities did not select them.

`RESULTS.md` reports eleven attempts: A and B on each of four scenes, plus a B2 on the three scenes where B failed (eye had no B2 because eye B completed). Five completed and were called Pareto-dominant: eye A, eye B, spec03 A, spec03 B2, cable A. Six did not: ep411 A, ep411 B, ep411 B2, spec03 B, cable B, cable B2.

Acceptance, pre-registered in `PILOT_DESIGN.md` §3 from Expert A §4.1, is completion under the route of record **and** reversals ≤ baseline **and** still-time ≤ baseline **and** path efficiency ≥ baseline, all from `kin_measures` on the five arm channels of the command stream. Duration was descriptive only, until the founder ruling at ~12:06 CT (`FOUNDER_RULINGS_EXTRACT.md`).

Every row in the four `RESULTS.md` tables already satisfies the three inequalities, completions and failures alike:

| attempt | still vs baseline | reversals vs baseline | efficiency vs baseline | outcome |
|---|---|---|---|---|
| ep411 A | 3.40 ≤ 5.70 | 24 ≤ 24 | 0.262 ≥ 0.262 | FAIL, dropped |
| ep411 B | 0.00 ≤ 5.70 | 7 ≤ 24 | 0.470 ≥ 0.262 | ABORT |
| ep411 B2 | 0.00 ≤ 5.70 | 11 ≤ 24 | 0.351 ≥ 0.262 | ABORT |
| eye A | 3.75 ≤ 6.45 | 27 ≤ 27 | 0.255 ≥ 0.255 | COMPLETE |
| eye B | 0.00 ≤ 6.45 | 10 ≤ 27 | 0.348 ≥ 0.255 | COMPLETE |
| spec03 A | 3.50 ≤ 82.35 | 450 ≤ 450 | 0.360 ≥ 0.360 | COMPLETE (mirror) |
| spec03 B | 0.00 ≤ 82.35 | 3 ≤ 450 | 0.606 ≥ 0.360 | FAIL, no stack |
| spec03 B2 | 0.00 ≤ 82.35 | 11 ≤ 450 | 0.458 ≥ 0.360 | COMPLETE (mirror) |
| cable A | 1.45 ≤ 40.90 | 51 ≤ 51 | 0.333 ≥ 0.333 | COMPLETE |
| cable B | 0.00 ≤ 40.90 | 18 ≤ 51 | 0.395 ≥ 0.333 | FAIL, seated [] |
| cable B2 | 0.45 ≤ 40.90 | 25 ≤ 51 | 0.378 ≥ 0.333 | FAIL, seated [] |

The best command-stream scores in the pilot sit on failures. Highest path efficiency is spec03 B at 0.606 (both cubes grounded, no contact). Next is ep411 B at 0.470 (shoulder × cube_b abort). Lowest reversal count is spec03 B at 3, and it did not stack. Zero still-time occurs on six attempts; four of those six are aborts or task failures. `kin_measures` never rejected a candidate. "5 of 11 Pareto-dominate" is true under the written conjunction only because completion is in the conjunction. Quoted without that, it describes a filter that did not operate.

This is the generator, not a run of bad luck in the inequalities. `RESULTS.md`'s own honest reading: A cannot change reversals or path efficiency by construction, so A's "dominance" is a still-time decrease plus two ties. B's time budget is per-segment duration = recorded duration minus recorded still-time (`PILOT_DESIGN.md` §2), and B's measured still-time is 0.00 s on all four scenes. A family built to delete still-time will look dominant on a metric suite whose moving part, for A, is still-time.

### A2. Duration shortness is also built into the generators. The new clause rejects nobody here.

At ~12:06 CT the founder ruled that smoother means strictly shorter than the baseline, completion and the three metric inequalities still required, dwell excluded from the solution duration (`FOUNDER_RULINGS_EXTRACT.md`). The ruling is a founder decision. It binds the next pre-registration. The same entry checks the five completers in frames: eye A 642<695, eye B 565<695, spec03 A 461<2024, spec03 B2 377<2024, cable A 277<1002.

The other six attempts are shorter too: ep411 456, 385, 387 all < 501; spec03 B 375 < 2024; cable B 183 and B2 191 both < 1002 (`RESULTS.md` tables). All eleven streams satisfy "strictly shorter." The clause closes the slow-crawl hole the extract attributes to Expert 1. These generators cannot exhibit that hole. They delete time on purpose.

B's durations match the deletion budget. Baseline duration minus baseline still-time, using frames × 0.05 s:

| scene | baseline duration | baseline still | difference | B frames (s) | B2 frames (s) |
|---|---|---|---|---|---|
| ep411 | 501 × 0.05 = 25.05 s | 5.70 s | 19.35 s | 385 (19.25 s) | 387 (19.35 s) |
| eye | 695 × 0.05 = 34.75 s | 6.45 s | 28.30 s | 565 (28.25 s) | not run |
| spec03 | 2024 × 0.05 = 101.20 s | 82.35 s | 18.85 s | 375 (18.75 s) | 377 (18.85 s) |
| cable | 1002 × 0.05 = 50.10 s | 40.90 s | 9.20 s | 183 (9.15 s) | 191 (9.55 s) |

spec03 B2 lands on the difference exactly. ep411 B2 lands on it exactly. eye B and the three pure B failures (ep411 B, spec03 B, cable B) land one or two frames under it. Cable B2 is 7 frames over it (191 × 0.05 − 9.20 = 0.35 s) and is the B-family stream that reintroduced still-time (0.45 s). That pattern is what §2's budget produces. It is not an independent discovery that a solver found a shorter motion.

A is a different operation (duplicate 6-channel frames removed, path unchanged). Its duration drop and its still-time drop are not the same number, because they are not the same predicate: deletion requires all six channels identical to the previous frame; still-time is exact-zero steps on the five arm joints (`PILOT_DESIGN.md` §2–§3).

| A attempt | frames removed | duration drop | still-time drop | still-drop minus duration-drop |
|---|---|---|---|---|
| ep411 A | 501 − 456 = 45 | 2.25 s | 5.70 − 3.40 = 2.30 s | 0.05 s (1 frame) |
| eye A | 695 − 642 = 53 | 2.65 s | 6.45 − 3.75 = 2.70 s | 0.05 s (1 frame) |
| spec03 A | 2024 − 461 = 1563 | 78.15 s | 82.35 − 3.50 = 78.85 s | 0.70 s (14 frames) |
| cable A | 1002 − 277 = 725 | 36.25 s | 40.90 − 1.45 = 39.45 s | 3.20 s (64 frames) |

On the two scenes where A deleted the bulk of the stream, the still-time drop exceeds the time actually removed by 0.70 s and 3.20 s. `RESULTS.md` treats "still-time fell" and "the pauses are gone" as one finding. The tables do not support identity of those quantities. Both quantities are large on spec03 and cable; the qualitative removal claim survives; the numerical equation does not.

Quotation trap in the same tables: the seconds figure leading each scene header (5.70 s, 6.45 s, 82.35 s, 40.90 s) is still-time, not duration. Eye's duration is 34.75 s. spec03's is 101.20 s. A sentence that "smooths the 82.35 s solution" has mixed the two.

### A3. What the five completions are, scene by scene.

The result that survives is an existence result for two mechanical families on a four-scene convenience sample. It is not a rate. The eleven attempts are a pre-registered budget of dependent shots (`PILOT_DESIGN.md` §6): B2 exists only because B failed, and it is authored after the measured failure (§2). Pooling them into 5/11 treats a conditional rescue as another i.i.d. draw.

Split that the headline erases:

- **A, path unchanged, three completions (eye, spec03, cable) and one failure (ep411).** Dominance is still-time plus two ties. The engine outcome is: exact-duplicate command frames were not required for the route-of-record completion read on three scenes, and were required for ep411's carry (`RESULTS.md`: jaw contact lost mid-carry, re-grasp, cube unstacked, enforce success FALSE). Completion shows those frames were dispensable for that read. It does not show they were finder-thinking. The design's hypothesis ("if the removed time was thinking, the task still completes; if it was load-bearing, physics fails it") is asymmetric, and `RESULTS.md`'s honest reading then equates the three completions with thinking pauses having been removed. The engine records necessity, not the author's intent during the original solve.
- **B, one completion (eye), three failures.** Eye B is the only attempt that is a pure waypoint re-plan, strict on all three metrics (still 0.00 < 6.45, reversals 10 < 27, efficiency 0.348 > 0.255), shorter (565 < 695), and enforce-success TRUE. That is the entire strict re-plan win under the enforce route.
- **B2, one completion (spec03), two failures (ep411, cable).** spec03 B2 is the second strict metric completion (still 0.00 < 82.35, reversals 11 < 450, efficiency 0.458 > 0.360, 377 < 2024). It is a rescue shot. Its completion route is the mirror read, not enforce success. The ~11:57 CT founder summary ("de-pause dominance on 3 scenes, one all-metric re-plan win on eye") omits this row. The row belongs in the mechanical-baseline tally, with the rescue and the route written on it.

Scene score, which is the one a program can act on: eye has two completers; spec03 has two under the mirror route; cable has de-pause only; **ep411 has zero.** ep411 is the smoke scene, the one whose baseline reproduced an enforce-route certification exactly, including final cube_b position and grasp/release frames (`RESULTS.md` K1 table). The scene with the cleanest gate is the scene the generators did not pass.

### A4. Four scenes, ring out, and spec03 is not in the same gate as ep411.

Inclusion was "a reproducible baseline read exists" (`PILOT_DESIGN.md` §1), drawn from the slicing pilot's ten picks. Left out, with stated reasons: both ring packages (contact-episode convention undecided; ep31's dominant contact spans are single unbroken spans so segment-boundary waypoints do not exist; replay is 50 Hz against this pilot's 20 Hz stack); tool.twin.ep885 (canonical D2 enforce aborts at frame 754, fixed_jaw × slot_floor, −0.078 µm, and the certification stream is not the package trajectory); two Tier-G packages with no contact channel and no enforce certification record; cable spec17 dropped for scale. The pilot covers one twin-block enforce scene, one eye scene, one spec-block mirror scene, one cable scene. Ring, the family whose contacts the segment mechanism cannot even address, is outside the claim. Any sentence about "the" certified-solution corpus is a sentence about the scenes whose records were already easy to segment and re-read.

spec03 was included under a pre-registered mirror/distill route (`PILOT_DESIGN.md` §1; `RESULTS.md` route note). That inclusion is not a silent cheat. It is a different gate, and the headline pools it with enforce-route results. Canonical D2 aborts **every** spec03 stream, including the certified baseline at frame 441 (−4.857 µm, fixed jaw × mat), A at frame 56 (−10.5 µm), B at frame 84 (−0.58 µm), B2 at frame 348 (−0.49 µm). The dwells abort at the parents' frames (`RESULTS.md`). tool.twin.ep885 was excluded for a D2 abort in this magnitude class plus a non-reproducible canonical read. spec03's two completers are two of the five. They never had to survive the contact rule that killed ep411 B and B2 and that the baseline of ep411 itself survives. "5 completions" mixes enforce-success (eye A, eye B, and ep411's failures) with mirror-success-while-D2-aborts (spec03 A, spec03 B2). Cable is a third route (`replay19.py`, seated [24, 25]). Three routes, one numerator.

Final-state quality inside a "complete" is unscored. spec03 xy offsets, published in `RESULTS.md`: baseline 8.13 mm, A 5.19 mm, B2 0.88 mm. The acceptance predicate is stacked-with-contact, not the offset. A looser stack than the baseline would have dominated equally. Eye carton positions are published and also unscored: baseline [0.1809, 0.14168, 0.0151], A [0.1807, 0.14178, 0.0151], B [0.18228, 0.14047, 0.0151]. Using the same meters-to-mm xy hypotenuse that `RESULTS.md` uses for the 8.13 mm figure: A differs from baseline by dx = −0.20 mm, dy = +0.10 mm; B differs by dx = +1.38 mm, dy = −1.21 mm (xy hypotenuse √(1.38² + 1.21²) = √3.3685 ≈ 1.84 mm). No band is stated for these, and none is proposed here. The point is that the acceptance bit does not contain them.

There is no replication beyond what `RESULTS.md` states. Render re-executions reproduced the five completers' official final-state reads. The six failure signatures are not described as re-run. Contact depths that decide aborts are micrometres. One settled run is one settled run.

### A5. What is being over-claimed when this is called a smoothing-solver result

Calling these streams the smoothing solver asserts all of the following, each of which the record contradicts:

1. **A frontier model emitted the commands.** `PILOT_DESIGN.md` §2: "The driver (this pilot's author) authors each candidate stream from the hint by one of two stated mechanisms." `RESULTS.md` gap #2: the trajectory-hint solver is not a callable; the skill is a doctrine document; the historical generators are per-lane and hint-blind; the pilot ran hint-as-waypoints and hint-as-seed instead. Founder, ~11:57 CT: A/B/B2 are mechanical baselines, "NOT the smoothing solver of record and must not be quoted as it." The method of record stated there is a frontier model in the original solution-finding harness, developing a reusable smoothing skill, taking the certified trajectory as a hint, optimizing whole-scene, consistent with the standing ARM TRAJECTORY BY AI ONLY rule. Layered hints named in the brief for that solver — cameras, telemetry, certified trajectory, solving notes, decision traces — were not the pilot's hint. The pilot's hint was the 20 Hz command stream alone (§2).
2. **The panel certified smoothness.** It certified a four-clause visual completion rubric on a pre-filtered queue (section (c)). `FOUNDER_RULINGS_EXTRACT.md` at ~12:13 CT then says the five solutions are "certified smoother in the full sense of the current definition" by combining that PASS with the duration check. The duration check is arithmetic the judges did not do. The metric check is `RESULTS.md`, which the judges were forbidden to use as the verdict source. The composition is a narrator's sum, not a panel finding.
3. **`RESULTS.md` is still the live wording.** It still says, of the three A completions, "a genuine smoother whole-scene solution, not an edited recording," and its headline still says the five are queued and none is panel-certified. Both sentences are stale relative to the 11:57 and 12:13 entries. Stale headlines are how the overclaim travels. A is a new execution of a frame-deleted command stream: the re-execution is real (ep411 A can drop a cube, which a spliced video cannot), and the deletion is still a cut of the hint. The design's "what this pilot is NOT" paragraph (`PILOT_DESIGN.md`, opening) blocks the recording-splice accusation and is silent on driver-authored streams.
4. **10/10 is ten solutions.** Five streams, each with a 12-frame append of its own final command (`PILOT_DESIGN.md` Amendment 2). The dwells are a treatment check.

The claim that is available, and that the ~11:57 entry already makes, is narrower: these dumb transforms produced shorter completing streams on three scenes, including one strict all-metric re-plan on eye, and they produced no completing stream on ep411. That claim is a mechanical-baseline claim. It answers "what does pause-deletion and blind min-jerk do to these four hints under physics?" It does not answer "does a smoothing skill exist?"

---

## (b) The method deviation: where the process gave way

The deviation is not a mid-run cheat. It was written into the pre-registration and then executed. §2 names the driver as the author of A, B, and B2 before any candidate ran. Gap #2, after the runs, records that the solver the harness doctrine describes was not callable, and that the pilot "ran the smallest runnable version" anyway. At ~11:57 CT the founder named the same fact as the deviation: no frontier model exercised judgment, no smoothing skill was developed, and that is why ep411's re-plans grazed cube_b. A blind interpolation has no notion of "carefully."

The 08:52 CT order, as quoted in `PILOT_DESIGN.md`, was to pilot a certified trajectory used as a hint for a fresh whole-scene re-solve that is smoother, logged and measured, and to make the pilot part of the harness. "Fresh whole-scene re-solve" is the phrase a driver-authored transform can hide inside. The standing ARM TRAJECTORY BY AI ONLY rule, which the 11:57 entry treats as standing rather than newly invented, appears nowhere in the design's kill list or in its "what this is NOT" list. The design is scrupulous about the rejected composition stage (no slicing-and-gluing, no cosmetic frame-cuts of a recording) and scrupulous about invented numbers (K4). It spends no sentence on the identity of the author of the trajectory.

**Weakest point.** The process can absorb a missing object-under-test by logging it as a gap and running a substitute under the same pilot name. K1 stops a bad baseline. K2 stops patching a failed attempt. K3 fires only if *no* attempt on *any* scene both completes and dominates — and because the metric half is automatic here, K3 reduces to "did anything, on any scene, complete?" Eye A alone would have vetoed a negative pilot. K4 stops an undervied constant. Nothing stops an undervied solver. Gap #2 is written as a blocker and used as the authorization ("smallest runnable version per the design"). A control that the operator can satisfy by relabeling the workaround is not a control. Same-morning authorship made this cheap: the person who wrote the design wrote the streams and wrote the honest-reading section that still calls A's outputs whole-scene smoother solutions. There was no second gate whose job was to refuse the title.

The expensive discovery time was after the renders. By 11:57 the attempts, the dwells, and the panel packages existed. The category error was correctable at pre-registration for the price of not starting.

**Cheapest structural fix.** One kill, checked before any candidate stream is authored, by someone who is not authoring it:

- **K-identity.** The design quotes the standing solver rule and names a callable: model, original solution-finding harness entry point, and the hint channels that callable actually consumes. If that callable cannot be invoked, the pilot stops. The filing is "solver absent." That filing cannot be converted into a mechanical run under the same pilot ID. A and B and B2, if they are wanted as controls, are a separate pre-registered protocol whose headline cannot use the solver protocol's name, success count, or panel queue.

Cost is a checklist and a legal one-page negative result. No model, no GPU, no new metric. The founder has already done the classification in prose at ~11:57. The fix is making the classification structurally earlier than the runs, so the next absence cannot be "the smallest runnable version" of a different method.

Secondary, still cheap, and not a substitute for K-identity: the RESULTS headline is a form, not a sentence. Mandatory fields before any narrative paragraph: solver identity (callable name or MECHANICAL BASELINE), per-scene completion (zeros included), per-mechanism split, route of record per scene (enforce / mirror / replay19), and whether each inequality is a tie. `RESULTS.md` as it stands leads with "5 … Pareto-dominate … on 3 of 4 scenes" and puts the construction limits and gap #2 below the fold. That order is how a category error gets quoted.

---

## (c) The 10/10 readout

Both legs returned PASS on all ten packages, no INDETERMINATE, no unwatchable video (`LEG_A_VERDICTS.md`, `LEG_BPRIME_VERDICTS.md`; combined in the extract at ~12:13 CT, "zero splits"). Sandbox separation is taken as stated: each file says the other leg's output was not read. The disagreement this section is about is not between the legs. They agreed. The problem is what they were agreeing about.

### C1. The rubric certifies completion of a queue that was built from completers.

The PASS standard, same substance in both files: the task is visibly completed end to end; at the end the gripper is visibly open and released; the jaw is clearly disengaged from the manipulated object; there is a contact-free tail. Anything not establishable from the video is INDETERMINATE. A visibly wrong end state is FAIL. Telemetry is supporting context and is not the verdict source. spec03's enforce-abort history is context, not a verdict input. No smoothness, duration, reversal, still-time, path-efficiency, or baseline-comparison clause exists in either standard.

The queue was the five streams that had already completed under the route of record, plus five dwell appends (`RESULTS.md` panel section; design §3: completers are what get packaged). The six failures were not in the queue. The founder had not watched any of the clips at the time of the ~12:05 entry and was not to be shown them as pre-decided.

A rubric applied only to items pre-screened to satisfy it will return PASS when the video matches the screen. That is evidence about video–telemetry agreement on completion. It is the expected value of this design, not a quality distribution. The legs' method (full multiview, tail stacks, enlarged cable crops) is real work, and it is aimed at a question the mechanical table had already answered for these ten packages.

The dwell half of the 10 is a weaker test still. A D-variant fails this rubric only if the 12 appended frames (0.60 s, the Amendment 2 proxy) show drift, re-contact, or a gripper that stops looking released. Object drift on eye and spec03 dwells is the published 0.0 mm (`RESULTS.md`). Both legs report those dwells static. Confirming a hold the position log already calls motionless, on the same execution the parent package already passed, is five dependent checks. Counting them inside "10/10" doubles the completions.

### C2. The observations both legs bothered to write down cannot flip a PASS.

This is the part of the record that shows the standard's boundary, because the judges saw the issues and the verdict field had nowhere to put them.

**Eye carton, resting flat.** Leg B′, on both A and B: the carton comes to rest lying flat on its side inside the basket rather than upright; the task sentence ("place the carton in the basket") is satisfied as shown. Leg A: the carton settles lying inside the basket; "no defect seen." Grasp, in Leg B′'s A read, held the carton upright. The end state both judges independently described is a pose change the task sentence does not mention. The standard's escape hatch — "visibly wrong end state" — was interpreted as "inconsistent with the one-line task," so the observation was filed as a non-defect and the verdict stayed PASS. Joint-space `kin_measures` cannot see this either (section A4: carton xyz is outside acceptance). Two instruments, same blind spot, same scenes. Whether flat is a regression against the certified baseline is not settled by anything in these files: no baseline orientation is published, and the engine read for eye is enforce success TRUE plus a position. That comparison is an open fact, not a failure declared here. What the 10/10 already demonstrates is that a pose property both judges called out is invisible to the verdict.

**spec03 releases land late, and a long hold survives "dominance."** Leg A on A: after a long held carry, placement lands near the very end; the tail after release is short but complete. Leg B′ on A: the cube is carried in a long suspended hold (~frames 130–420 of 461) and released at ~frame 450. Leg A on B2: the jaw stays around the placed cube for roughly the first two seconds of the final window, then opens; "the late release within the tail is noted." Leg B′ on B2: contact at ~frames 240–260, gripper stays around the cube ~frames 260–350, opens ~frames 355–370; "the shortest tail of the block packages"; the linger is "roughly a third of the run." Both legs passed both packages.

The rubric says "a contact-free tail." It states no minimum length. None is invented here. Under that wording a tail of the last few frames of a 377-frame stream is a PASS, and both judges did exactly that while writing down that the release was late. The standard cannot fail a late release of a candidate that does, eventually, show an open jaw and a standing stack.

The dominance metrics do not catch the same observation. spec03 A's still-time is 3.50 s, which is 3.50 / 0.05 = 70 frames of exact-zero arm steps, against a video description of a suspended carry spanning on the order of frames 130–420. spec03 B2's still-time is 0.00 s against a judged linger of roughly a third of the run. Exact-zero command still-time and "the arm is sitting there with the object" are different predicates. A candidate can dominate still-time, including dominate it all the way to zero, while a judge describes a long settle. The panel then has no clause for the settle. Both filters the program is using as smoothness evidence are blind to the pause the video actually contains. spec03's top camera, Leg A notes, is dark and contributes little; front and wrist carried the verdict. "Full three-camera" on this scene is two views.

**Cable tail, opening width, and segment identity.** Leg B′: the post-release tail is short — the video ends ~0.9 s after the release begins — and this scene's gripper opens less wide than in the eye and block scenes; disengagement is plainly visible, and the cable stays seated. "Visibly open" absorbed a narrower opening with no stated reference width. The published grip_q at that end is 1.2, equal to the certified record (`RESULTS.md`), so the narrower look may be the certified end state itself. The standard cannot tell those apart, and it cannot fail a short tail.

Segment identity is the clean internal break. The scene was admitted under replay19's `final_criterion`: seated segments [24, 25] (`PILOT_DESIGN.md` §1). Leg A's rule: anything not establishable from the video is INDETERMINATE, and telemetry is not the verdict source. Leg A's cable finding: the video cannot count segments, so the 24/25 identity rests on the replay record, not on the video read; the visible outcome (routed, seated, released, retained) is what was passed. The package is PASS anyway. Leg B′ restates the task as including segments 24 and 25 and passes from the clip looking occupied, without a segment count. A criterion the video cannot establish was certified by narrowing the criterion until the video could establish it. Under the legs' own written rule, that element is an INDETERMINATE. Zero INDETERMINATEs means the rule was not applied to the one admission criterion the medium cannot see. A wrong pair of segments that still looks like "cable in the clip" cannot fail this panel. The agreement of the two legs is agreement on the proxy.

### C3. spec03 PASS coexists with an enforce abort, by instruction.

A at frame 56 and B2 at frame 348 abort D2 on micrometre-scale jaw contact, as does the certified baseline at frame 441 (`RESULTS.md` route note). Both legs were told the abort history is not a verdict input, and spec03 was "judged on what the video shows." Video PASS and enforce-route abort are simultaneously true of the same streams. "Panel-certified" does not mean "cleared the contact rule the twin-block scene is judged under." Quoting spec03's four PASSes (A, B2, AD, B2D) next to eye's PASSes without the abort frames upgrades a visual completion into a clearance claim the judges were instructed not to make.

### C4. "Held through the dwell" is stronger than the grip column, and empty for cable position.

`RESULTS.md` summarizes "all five D-variants held." The table is narrower. Eye A+D and B+D: carton position identical to the parent, drift 0.0 mm, no final contacts, grip qpos 1.4499 equal to the parent. spec03 A+D and B2+D: stack maintained, object drift 0.0 mm, final contacts only cube_a × cube_b. Achieved grip qpos is not the parent's: A+D 1.4443 against parent 1.4275, B2+D 1.4417 against parent 1.4147, command unchanged by construction. No pass band exists for that delta, and this memo does not make one. The deltas are in the table the summary rounds off. Both legs, from video, say the spec03 dwells are static and the gripper does not move. The position log and the video agree about the cubes. They are not reconciled on the gripper qpos. Cable A+D: seated [24, 25] maintained, jaw-cable pairs 0, grip_q 1.2; positional drift is "n/a" because replay19's record has no per-frame positions — a named gap in `RESULTS.md` and in the extract. The only cable hold evidence is the video. That is a real use of the panel, and it is not a replay-proven 0.0 mm.

The dwell length itself remains the proxy Amendment 2 names: median of the pooled still-run distribution of the four hints (n = 92), 12 frames = 0.60 s, with real Navigator wait time flagged as unmeasured. The hints' own terminal stills (0 s, 0.50 s, 2.35 s, 11.45 s) were rejected as the source, spec03's because it is finder-thinking bloat. The pool the median comes from is the same population of holds A exists to delete. Five end states that do not move during a 12-frame append of the final command show that these five end states were already stable for 0.60 s. They do not measure Navigator wait, and they do not promote 0.60 s from proxy to doctrine.

### C5. What 10/10 is, in one paragraph.

It is evidence that two sandboxed judges, applying one shared four-clause completion rubric to ten watchable videos of five pre-screened completing streams and their holds, both saw completion, release, disengagement, and a tail, and that neither used INDETERMINATE. It is evidence they both noticed the flat carton, the late spec03 releases, and (Leg B′) the short cable tail, and that those observations have no verdict consequence. It is not a measure of smoothness, not a solver result, not ten solutions, and not a clearance result on spec03. The valuable product of the panel is the observation list. The score field discarded it. A standard that returns PASS on every queued package while its own notes carry the reservations is a standard those candidates cannot fail.

---

## (d) What the six failures falsify

They falsify properties of the mechanical generators and of the decision rules wrapped around them. They do not falsify a frontier-model smoother. That solver was not in the loop. A min-jerk abort is silent about what a model with the cameras and the contact would have refused to command.

**ep411 A falsifies universal removability of duplicate command frames.** Settled state (`RESULTS.md`): grasped, jaw contact lost mid-carry, re-grasped, cube_b on the mat unstacked, enforce success FALSE. Metrics would have "dominated" via a still-time drop and two ties (3.40 ≤ 5.70, 24 ≤ 24, 0.262 ≥ 0.262) had completion been ignored. Because A does not change the path, this failure is timing. On the one scene whose baseline is an exact enforce-route reproduction, at least some held frames are load-bearing for the carry. The three A completions do not generalize across the pilot's own scene set. "Removable in 3 of 4" is the result; "held frames are thinking" is not, and is not established by the successes (section A3).

**ep411 B falsifies segment-boundary waypoints as a sufficient free-space skeleton.** Settled state: enforcement abort at frame 94, shoulder × cube_b, −1.21 µm. The certified hint, re-executed on this seat, does not abort and ends at the certified cube_b pose (`RESULTS.md` K1). The hint's path cleared that contact; the min-jerk transit between slicing-pilot segment-boundary poses did not. The founder's ~11:57 reading — blind interpolation wandered off the proven path — agrees with that contrast on this scene. The micrometre figure is the engine's reported depth, not a clearance margin this memo interprets. The same D2 rule fires on spec03's certified baseline at −4.857 µm, and the program does not treat that firing as "the trajectory left the corridor." The ep411 contrast is valid because the hint on ep411 does not fire the rule and B does. Exporting "µm contact means geometrically illegal" to spec03 would condemn the certified baseline the pilot is using as the thing to beat. The failure falsifies clearance of B relative to this hint under this rule. It does not, by itself, write a new contact tolerance.

**ep411 B2 falsifies the rescue rule on a clearance abort.** Same contact pair, frame 143, −0.54 µm, after mid-segment hint poses were added to the segments whose B execution faulted — the procedure §2 pre-registered. One extra waypoint per faulted segment, duration split by the hint's own sub-span timing, did not restore the hint's clearance. B2 is not an independent replication of B. It is a second shot aimed at a known failure, and on ep411 the second shot dies the same way later in the stream. The rescue does not transfer: the same rule saved spec03's stack (a different failure mode) and did not save ep411 or cable.

**spec03 B falsifies two transfers people will want to make.** First, from "A completes on this scene" to "the scene is easy to re-plan." A keeps the certified path and completes under the mirror predicate; B, with the prettiest metric row in the pilot (still 0.00, reversals 3 against a baseline of 450, efficiency 0.606 against 0.360), ends with both cubes grounded, apart, no stack, no contact. Path-identical deletion and joint-space re-plan are different interventions; A's result says nothing about B's. Second, from metric dominance to "near-solution." This row is what the three kin_measures do when the task has been abandoned. Ranking the pilot by efficiency or by reversals puts this failure first.

**Cable B falsifies grip-profile time-warp as a carrier of seating.** §2 warps the hint's grip values linearly onto the shortened segment. Settled state: seated []. Command-stream metrics dominate (still 0.00 ≤ 40.90, reversals 18 ≤ 51, efficiency 0.395 ≥ 0.333). The seat did not survive the retiming. The engine does not say which ingredient of the original timing was load-bearing. It says this stream did not seat.

**Cable B2 falsifies "add the mid-segment poses" as a repair for that seating failure.** Settled state: seated [], grip closed on the cable, 17 jaw-cable pairs at the end. Still-time is no longer zero (0.45 s); reversals 25 and efficiency 0.378 still beat the baseline; the task ends with the cable in the hand. More of the hint's samples, under the same min-jerk-and-warp construction, did not produce a seated cable. This is also the negative control the panel rubric never saw: a stream that finishes not released. Had it been in the queue, the "gripper visibly open / jaw disengaged" clauses would have had something they could actually fail. Their toothlessness is about quality above completion, and it has not been tested against non-completion, because non-completions were not submitted.

**What the six together do to the pilot's decision rules.**

- They falsify K3 as a pilot-level alarm. K3 fires only when no attempt on any scene achieves dominance-with-completion (`PILOT_DESIGN.md` §5). It did not fire (`RESULTS.md`). Eye's completions, and the A completions, hide a total loss on ep411 and a B-family record of two completions out of seven B/B2 attempts (eye B, spec03 B2; failures ep411 B, ep411 B2, spec03 B, cable B, cable B2). A kill that is an OR across mechanisms and scenes cannot see "the re-plan failed on the enforce-clean scene."
- They falsify any readout that leads with the three kin_measures or with duration. All six failures already satisfy the inequalities and are already strictly shorter than their baselines (section A1–A2). The generators' failure mode is geometric and task-level: a dropped carry, a shoulder graze, a missed stack, a missed seat, a cable left in the hand. The acceptance metrics are defined on the arm command stream specifically so they will not see that until the boolean completion read, and on spec03 the completion read is the mirror predicate while D2 is aborting in parallel.
- They falsify B2-as-method. One rescue in three, on the mirror-route scene, after the driver had seen the failure. Pre-registered, so it is not a protocol violation. It is not a property of the B mechanism, and it is not a skill.

They leave the next solver with a concrete bar the founder already pointed at: ep411 first. A solver that "smooths" eye and spec03 and cable the way A did, and does not complete ep411, has reproduced the mechanical baseline's contour. The failures are the contour.

---

## (e) Ordered next steps

Falsification tests first. They use records this pilot already produced. Improvements for the next iteration follow. Nothing below adds a threshold. Where a number would become a gate, it is marked as needing a founder decision.

### Falsification tests, cheapest first

**F1. File the arithmetic audit that `RESULTS.md` does not contain. No new simulation.**
Put sections A1 and A2 into the pilot record as a cross-check: all eleven attempts meet the three inequalities; all eleven are strictly shorter than baseline in frames; B-family durations cluster on baseline duration minus baseline still-time; A's duration drop and A's still-time drop differ by 1 frame on ep411 and eye, by 14 frames (0.70 s) on spec03, and by 64 frames (3.20 s) on cable, under the design period of 0.05 s. If that audit is wrong, the tables will show it. If it is right, the live headline can no longer say the metrics selected five winners or that duration supplied an independent smoother test for these generators.

**F2. Settle the carton pose against the certified baseline video. One question, no new criterion.**
Both legs saw the eye carton end lying flat after an upright grasp (`LEG_BPRIME_VERDICTS.md`; Leg A "lying inside the basket"). The mechanical record has positions and enforce success, not orientation. Play the certified eye baseline multiview beside eye A and eye B and record whether the baseline carton ends upright or flat. If the baseline ends upright, the candidates change a task-visible end-state property that acceptance and the panel both dropped, and the founder decides whether that property is in the task. If the baseline also ends flat, the observation is not a regression. Either answer kills a speculation. Guessing the answer now would not.

**F3. Re-issue the cable verdict from the legs' own rule. No re-render.**
Leg A wrote that segments 24/25 are not establishable from the video and rest on the replay record, and the written standard says that condition is INDETERMINATE. Re-issue cable A and cable AD as PASS on the visual proxy (routed, retained, released, jaw clear) and INDETERMINATE on the admission criterion (seated [24, 25]). Stop counting those two packages inside a clean 10/10 against the criterion the scene was admitted under. If the founder accepts the visual proxy as the criterion, that is a founder decision, recorded as a change of criterion, not as a video finding that 24 and 25 were seen.

**F4. Repeat the six failure executions once, on the same seat, from the filed streams.**
Render re-execution already reproduced the five completers' official final-state reads (`RESULTS.md`). The failure signatures — ep411 A's drop, ep411 B and B2's shoulder × cube_b aborts at the stated frames and depths, spec03 B's unstacked cubes, cable B's empty seat, cable B2's 17 jaw-cable pairs — are not stated to have been repeated. One more execution each. The comparison standard is the one K1 already uses: the settled read either reproduces or it does not. If a signature flips, the 5-of-11 table is a single-sample contact outcome and does not support even the mechanical-baseline claim at face value. If all six reproduce, the contour in section (d) is the generators' contour.

**F5. Run the existing failure clips through the same four-clause rubric, blind, mixed with completers.**
The founder viewing package was already specified to contain passes and failures (`FOUNDER_RULINGS_EXTRACT.md`, ~12:05 CT, step 2), and the founder had not judged them. The additional use is a rubric test, not a smoothness judgment. Clips that already have a settled non-completion (ep411 A, spec03 B, cable B or B2) go to a leg under the written standard. A rubric that returns FAIL on those has a working completion clause, and its weakness is confined to the unscored observations in section (c). A rubric that returns PASS on a stream the engine left unstacked, unseated, or dropped has a broken completion clause too. ep411 B/B2 are aborts mid-stream; include them only with the video actually rendered, and do not treat a missing failure video as a PASS.

**F6. Quote-strip spec03.**
Every sentence that calls spec03 A, B2, AD, or B2D certified gets the abort in the same sentence: A frame 56 (−10.5 µm), B2 frame 348 (−0.49 µm), baseline itself frame 441 (−4.857 µm), dwells unchanged, completion = mirror stack-with-contact (`RESULTS.md` route note). If, after that, the program still wants those four PASSes in the same numerator as eye's enforce successes, the founder says so. Until then the scoreboard is split by route. This is a labeling test, not a new physics rule. The route split was pre-registered; the pooling is what the headline added.

### Improvements for the next iteration, in the order they bind

**I1. Install K-identity before anyone authors a stream.**
Text in section (b). The next pilot does not start without a callable frontier model in the original solution-finding harness. Absence is a filed negative, "solver absent," and is not a license to re-run A/B/B2 under the solver's name. Mechanical controls, if run, carry a different protocol ID into the headline, the manifest, and the panel queue. ep411 is first when the callable exists, as the ~11:57 entry already orders, because it is the scene where every mechanical attempt died under the enforce route and the baseline itself stands.

**I2. Pre-register two questions with two kill rules.**
Q_pause: on a given scene, are exact-duplicate 6-channel frames dispensable for the route-of-record outcome? A's results already answer this for these four scenes (dispensable on eye, spec03, cable; load-bearing on ep411). Further A runs do not answer the solver question. Q_solver: does the named callable complete the scene, dominate the three `kin_measures` inequalities, and finish strictly shorter than that scene's baseline duration, on the solution stream with dwell excluded? That conjunction is the founder's ~12:06 definition plus the existing completion rule. K3 is rewritten per scene and per question. A completion on eye must not be able to cancel a failure on ep411. No new numeric cutoff: the kill is "this question, this scene, the pre-registered attempts, none completed under the conjunction."

**I3. Pre-register the duration rule, and report the deletion decomposition beside it without making the decomposition a gate.**
Duration strictly shorter than the baseline is founder-ruled and belongs in the acceptance section that `PILOT_DESIGN.md` §3 currently contradicts (that section still says duration is not an acceptance metric). Beside it, report candidate duration and (baseline duration − baseline still-time), both in frames and in frames × 0.05 s, as descriptive numbers. On this pilot that decomposition shows the B-family "shortening" is the still-time budget. Turning "must be shorter than the non-still portion" into a gate would be a new bar. It needs a founder decision. It is not made here. The slow-crawl hole is already closed by the founder's clause; the fast-cut hole is closed by refusing to read a built-in deletion as evidence of a solver, which is I1 and I2, not a tighter number.

**I4. Hint contract matches the solver the founder named.**
Cameras, telemetry, certified trajectory, solving notes, decision traces, whole-scene, the model emitting the command stream inside the original harness (`FOUNDER_RULINGS_EXTRACT.md`, ~11:57 CT). A trajectory-only waypoint list is the mechanical protocol, not a reduced form of this one. Ring stays out until the contact-episode convention is decided (`PILOT_DESIGN.md` §1). Deciding that convention is a predecessor task with its own record, not a scene added to the solver pilot to enlarge n. One cable scene and the spec03 route split stay as they are until the founder changes them; spec03 results, if the scene is re-run, keep the enforce abort and the mirror read in separate columns (F6).

**I5. Fix the panel so the verdict can represent what the judges already see. No new tail length, no new score.**
- Name the current rubric a completion panel. "Certified smoother" is unavailable from it. Smoothness language in a panel report requires the founder definition (completion, three inequalities, strictly shorter duration) computed outside the video, cited from the tables, and labeled as such.
- Give every package a mandatory observation field that is allowed to be INDETERMINATE when the video cannot establish the scene's admission criterion. Cable segment identity uses that field (F3). Do not let the judge narrow the task until PASS becomes available.
- When both judges independently record an end-state property the task sentence does not mention (the flat carton), the package cannot be a bare PASS on that property. The holding value is INDETERMINATE pending a founder decision on whether the property is in the task. That is the F2 comparison, not a pose tolerance.
- Release timing and tail length stay descriptive, in the verdict line, in the judge's own words. A minimum tail is a threshold and is not invented here. The related unmeasured quantity is Navigator wait time, already an open gap (Amendment 2). Filling it with another proxy drawn from the hints' own stills would repeat the dwell-length circularity. Measure Navigator wait, or leave the gap open.
- D-variants are a treatment report. They stay out of the success numerator. Object drift, grip qpos versus the parent (the spec03 deltas in section C4), and the cable position-gap stay in the dwell sentence. "All five held" is replaced by the table.
- The queue for any future completion panel includes the failure streams as labeled negative controls (F5), so a leg that passes everything is a detectable event.
- spec03 packages carry the route note inside the verdict header, including the abort frame, even though the abort is not a video verdict. The header stops the PASS from being quoted alone.

**I6. Revise the stale claims in `RESULTS.md` before anyone reconciles from it.**
The headline and the "genuine smoother whole-scene solution" sentence predate the 11:57 reclassification and the 12:13 panel composition. Gap #2 and the construction limits are already in the file; they are below a headline that contradicts them. Bring the headline into line with the mechanical-baseline ruling, the route split, the ep411 zero, and the panel's actual rubric. Until that edit lands, `RESULTS.md` and `FOUNDER_RULINGS_EXTRACT.md` disagree in public, and the disagreement is an invitation to quote the older sentence.

**I7. Do not spend the next iteration re-proving the mechanical contour.**
F1–F6 either confirm or kill the reading in this memo. The solver run, when K-identity passes, is ep411 first under Q_solver, with the layered hint contract, judged by the founder's conjunction against the certified baseline, on the enforce route that baseline already survives. Matching eye-A-style pause deletion on the other scenes is a Q_pause result the program already has. Another B3 with denser waypoints would be a new mechanical protocol and would need its own pre-registration; it is not a cheap form of the solver, and it is not authorized by B2's failure. The micrometre aborts stay the engine's settled reads. Nobody writes a clearance epsilon to make them go away.

### What this memo is not claiming

The five completions happened. The baselines re-verified as `RESULTS.md` states, including spec03 via the mirror route it names. The dwells' object positions held where the position record exists. Both legs watched the videos and agreed. The founder rulings at ~11:57 and ~12:06 are taken as binding on what the next pilot is and on what "smoother" means. The attack is on what the eleven attempts, the pooled headline, and the 10/10 are allowed to mean: a mechanical existence result on pause-deletion and one enforce-route re-plan, a total loss on the cleanest scene, a completion rubric that could not express the defects its own judges recorded, and a process that let a missing solver be replaced by a generator without changing the pilot's name.
