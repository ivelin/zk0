---
id: SEGMENT-THESIS-AND-CEILING-QA
kind: ruling
state: ruled
source: founder-ruling
source_ref: "Founder rulings, 2026-12-25 (segment thesis finite-primitives and composability clauses, frontier virtual-driver ceiling QA protocol, standing materiality re-run rule) and 2026-12-26 (composition execution-loop redesign amendment, paired settings control decision, and independent three-family governance/design panel reconciliation)"
scope: [floor-4-evaluation, floor-2-real-to-sim, floor-3-training, evaluation-readouts, segment-vocabulary]
owner: floor-4-evaluation
implementation: none
operative: "Validate the segment thesis (finite primitives and one-at-a-time composability) via the frontier virtual-driver ceiling protocol — one segment at a time with strict interface parity, merit-based blind border assessment from the achieved settled state, frontier time policy with cost fuses, three-way start-state-blind failure attribution, continuous stitched replay, and independent two-family panel judging — and re-run it whenever the segment vocabulary, cutter, or judging brief changes materially."
---

# Segment Thesis and Frontier Virtual-Driver Ceiling QA

## The segment thesis (two clauses)

The factory's Planner → Navigator → Driver decomposition and its
full-task qualification standard (`FULL-TASK-QUALIFICATION-STANDARD`)
rest on two explicit, testable claims:

1. **Clause 1 — Finite primitives.** Full task solutions decompose into
   a small finite set of atomic primitives following a
   `move / gripper-act / hold` pattern: the arm moves from its current
   position to a target region, acts with the gripper, moves to a
   destination, acts with the gripper, and so on — or holds still. The
   active nine-verb atomic vocabulary (`approach`, `grasp`, `lift`,
   `carry`, `move`, `place_release`, `hold`, `hold_position`,
   `retreat`) is a structured refinement of that finite pattern. Any
   future change to the vocabulary is a change to Clause 1 and
   re-triggers this quality-assurance test.
2. **Clause 2 — Composability.** Back-to-back segments drawn from that
   finite vocabulary reconstitute a complete task solution when
   executed one at a time without resets.

Until tested directly, composability is an assumption rather than a
verified claim.

## Frontier virtual-driver ceiling protocol

To test the segment thesis and separate plan or segmentation defects
from small-Driver capability limits, Floor 4 runs the **frontier
virtual-driver ceiling QA protocol** over the identical full-task plan
suite used for Driver qualification:

1. **One segment at a time (strict interface parity).** A single
   frontier model acts as the virtual driver. It receives **only** what
   a candidate Driver receives: the current camera views (plus
   robot-intrinsic proprioception where the real Driver receives it)
   and the **current segment prompt alone**. It is memoryless across
   segments — it never sees future segments in the plan, and it
   receives **no privileged state** (no ground-truth object poses, no
   target coordinates, no scene graph beyond the camera views) and
   **zero resets** within an episode. Any deviation from interface
   parity is recorded in the run record and voids the affected scene's
   ceiling claim.
2. **Follow each segment through the same harness and low-level
   control.** The virtual driver executes each segment to the best of
   its understanding through the same continuous evaluation harness and
   low-level robot control layer used for candidate Drivers.
3. **Record every segment in full.** Each segment implementation is
   recorded in full — all camera views and telemetry — as its own
   trajectory record.
4. **Stitch and replay the continuous whole.** The recorded back-to-back
   segment trajectories are stitched into one continuous full-task
   trajectory and replayed as a single end-to-end run, including the
   required post-release contact-free settle tail.
5. **Independent two-family panel judges the whole.** An independent
   judging panel — at least two independent frontier model families in
   separate contexts, neither sharing the builder or subject context,
   reading full video under the certified-data-gate standard and the
   governing whole-task judging brief (including the no-undo tail) —
   rules whether each stitched replay is a genuine full-task solution.
   Mechanical scorer readouts are supporting evidence only; **the
   panel's verdict is the result of record**.

## Three-way diagnostic split and defect routing

Comparing the panel's verdicts on the frontier ceiling run against a
candidate Driver's panel verdicts on the identical plans produces a
per-scene three-way split:

- **Both pass:** Plan is valid and Driver satisfies it.
- **Ceiling passes, Driver fails:** Plan and segmentation compose; the
  gap is a **Driver capability gap**.
- **Neither passes:** Even a frontier segment-follower failed to
  reconstitute a solution; the defect lies in the **plan, segment
  boundaries, segment definitions, or connective motion**. Mandatory
  per-segment boundary attribution names the exact segment where
  composition broke, routing the defect back to the cutter and plan
  repair loop as successor-record work (existing frozen seals are never
  mutated).

## Execution-loop redesign (2026-12-26 amendment & panel standard)

Chained composition evaluation tests whether a memoryless subject can execute an
ordered sequence of self-contained atomic prompts from start to finish with zero
simulator resets. To prevent brittle border-pose scoring and specialist-clock
truncation, the execution loop follows these tool-neutral rules:

1. **Merit-based border assessment and achieved-state continuity.** Every
   segment is judged solely against the completion condition stated in its own
   prompt, plus standing cleanliness checks (no regression of prior achieved
   conditions and no unintended disturbance of non-target objects). Reference or
   demonstration trajectories are never shown to judges and never enter scoring.
   Each subsequent segment starts from the simulator's actual, settled physical
   state at the prior segment's end, verified by cryptographic state hashes
   across every boundary. Before judging, the harness enforces a fixed
   post-action settle window with the last command held; all simulation steps,
   including settle windows, appear in the stitched whole-task video. Every
   deterministic boundary check retained alongside model judges must be
   explicitly enumerated in the run manifest; unenumerated deterministic border
   checks are prohibited.
2. **Evidence integrity and judge blinding.** Every blind judging pack (border
   and whole-task) binds the verbatim prompt hash, trajectory hash, and state
   hash to a clause-decomposed structured verdict record with timestamp and
   camera citations, supplying synchronized multi-view video and full-resolution
   settled end keyframes. Where judge-side physical end-state telemetry
   (never exposed to the subject — target/destination coordinates, datum
   clearance, overhang, gripper angle, separate fixed- and moving-jaw contact
   counts, environment contact counts, explicit end-effector reference labels,
   and separate initial-achievement vs. regression booleans for whole-task
   packs) is configured as required by the governing run standard, judges must
   cite it on depth- or seating-sensitive clauses; a positive verdict rendered without required telemetry on such
   clauses is flagged contested and excluded from headline rates until
   re-judged. Telemetry supplements video and never overrides visually
   observable disturbance. Judges remain strictly blind to subject identity,
   experimental arm, scene/task identifiers, other segments, prior verdicts, and
   the subject's own completion declarations or reasoning.
3. **Independent cross-family judging and drift controls.** Primary and
   confirming border judges must belong to distinct model families, neither
   matching the subject's family, running in fresh blind contexts; any uncertain
   or unverifiable clause fails closed. Missing or corrupt evidence is an
   evidence void (never a subject failure) and is re-judged cleanly before any
   verdict is finalized. A second independent judge confirms all non-passing
   border verdicts and audits a random sample of passing verdicts. Disagreements
   between the two independent judges fail closed in primary border metrics and
   escalate to offline human quality review, with both strict and sensitivity
   counts reported alongside the whole-task panel verdict. Before execution,
   every judge must pass a frozen, balanced external calibration set (disjoint
   from the evaluation pool) meeting accuracy, zero critical false-positive, and
   inter-rater agreement gates; during execution, blind seeded control clips
   detect leniency drift and trigger pause, recalibration, and retrospective
   re-judging of the affected block when thresholds trip. Whole-task panel
   verdicts always outrank border verdicts.
4. **Border progression mode and intent-to-treat reporting.** Depending on the
   ratified progression rule for the run, a confirmed failing border either
   halts the chain (stop-on-border-fail mode, stitching approved segments only)
   or records its clause verdict and initial attribution immutably at the
   breaking border while allowing subsequent segments to continue from the
   achieved settled state (evidentiary attribute-and-continue mode, where the
   sole hard border stop is an unjudgeable evidence void, stitching all executed
   segments with border tags restricted to coordinator metadata). In all modes,
   headline whole-task rates use an intent-to-treat denominator excluding
   unresolved infrastructure-class exits
   (`whole_task_PASS / (scenes_attempted − INFRA_EXHAUSTED − INCOMPLETE_TIME)`),
   published alongside a strict sensitivity bound retaining both
   `INFRA_EXHAUSTED` voids and `INCOMPLETE_TIME` wall-guard exits as failures
   (`whole_task_PASS / scenes_attempted`); when continuation mode is active,
   border-failure rate and recovery rate (scenes earning whole-task PASS after
   at least one failing border) are published as named co-statistics.
5. **Frontier time policy and explicit cost fuses.** Wall-clock time and turn
   counts are cost telemetry, never pass criteria. The simulator must remain
   paused while the subject is reasoning so latency cannot induce physical
   drift. Per-turn timeouts, dead-socket heartbeat aborts, undisclosed
   per-segment turn caps, consecutive no-progress stall guards, and per-segment
   and per-scene wall-clock guards bound runaway execution as explicit cost
   decisions — not capability bars — and per-segment turns versus merit outcomes
   are logged to calibrate future bounds. At any cap or wall guard, the produced
   state is judged on merit first; unresolved wall-guard exits are classified as
   infrastructure-class incomplete-time events (never subject failures).
   Infrastructure timeouts re-queue from hash-verified snapshots under the run's
   ratified retry cap without scoring against the subject; wave-level cap-hit
   tripwires trigger extended-cap re-runs on affected segments so caps never
   silently truncate capability.
6. **Three-way failure attribution and start-state-only blind adjudication.**
   Per-border failures are attributed in strict ordered precedence:
   (a) **Infrastructure** (timeouts, crashes, tool or evidence defects, and
   unresolved wall-guard `INCOMPLETE_TIME` exits), (b) **Plan/Contract**
   (either a **Segment-1 canonical initial-state break** where the opening
   prompt is infeasible or ambiguous from the canonical `t = 0` start state, or
   a **post-transition break** where prior segment `k` was verified met yet
   prompt `k + 1` is infeasible or ambiguous from the achieved start state —
   confirmed in both cases by an explicit start-state `Leg 0` ambiguity
   re-screen and affirmative positive evidence), and (c) **Subject/Execution**
   (residual default when positive plan-defect evidence is absent). A separate
   fresh-context non-subject adjudicator rules on Plan/Contract using
   start-state-only blinding: for post-transition breaks, it sees prior prompt
   `k`, prior verified clause record, `k`'s settled end stills, breaking prompt
   `k + 1`, achieved start frames (plus first-frame telemetry where
   configured), and the achieved-state `Leg 0` ambiguity re-screen; for
   Segment-1 breaks (no prior segment `k`), it sees the Segment-1 prompt
   verbatim, the canonical `t = 0` camera frames (plus first-frame telemetry
   where configured), and a fresh `t = 0` `Leg 0` ambiguity re-screen. In all
   cases it remains strictly blind to the breaking segment's execution video
   and subject declarations to prevent hindsight bias. All Plan/Contract
   rulings require independent second-reviewer confirmation (disagreement
   defaults to Subject/Execution plus human review), supplemented by random
   blind audits of Subject/Execution and Infrastructure bins. When an upstream
   failure or infrastructure event transmits a false presupposition to a
   downstream prompt, a linkage marker attributes the transmitted mismatch to
   the originating segment without adding a fourth attribution bucket.
   At the **scene level**, when distinct border-level `Infrastructure` and
   `Subject/Execution` failures co-occur within the same chain (for example, an
   infrastructure trigger followed by a downstream execution recovery failure),
   reports may attach a secondary **`mixed`** compound-cause annotation while
   keeping primary per-border attribution strictly three-way.
7. **Stratified sampling, pacing, and pilot gating.** Evaluation subsets are
   drawn deterministically and hashed before launch across balanced task and
   distribution strata, keeping any previously inspected continuity cohort and
   any held-out read-only slice strictly unpooled from the fresh headline
   cohort. Optional secondary cross-family subjects run on isolated budgets with
   judge families rotated to prohibit self-judging. Full-scale sweeps remain
   gated behind a small pilot wave verifying continuity hashes, settle checks,
   blinding integrity, calibration health, latency, turn distributions, host
   utilization ceilings, and isolated per-unit resource cost under
   operator-configured pacing and quota-reserve gates.

## Distinguishing segment-contract ceilings from whole-task search ceilings (mandatory settings control)

1. **Separate two distinct capability claims.** Multi-stage evaluation
   protocols must never blur a **segment-contract ceiling** with a
   **whole-task search ceiling** under a single unqualified label. A
   **segment-contract ceiling** evaluates a memoryless subject executing one
   atomic prompt per segment under interface parity (camera views and
   robot-intrinsic proprioception only — no privileged scene or object
   telemetry — no cross-segment memory, single pass, achieved-state chaining). A
   **whole-task search ceiling** evaluates the same subject in one continuous
   task-level episode with generous frame/step budgets, bounded multi-attempt
   resets with persistent same-scene notes, and explicit declaration of whether
   ground-truth search hints are enabled or disabled. Reference demonstrations
   produced by privileged numerical or sampling-based trajectory optimizers
   must be recorded as optimizer products — never cited as evidence that a
   vision-driven subject previously solved the identical scenes end to end.
2. **Gate large composition sweeps behind a paired settings control.**
   Whenever a prior composition run exhibits material cap-termination, timeout
   loss, or degraded visual fidelity, it must be permanently labeled a
   **starved lower bound** — never a capability ceiling — and any plain re-run
   under starved settings is retired. Before scaling to a larger stratified
   evaluation subset, execute a small, paired, same-subject **settings control**
   contrasting whole-task continuous conditions against adequate-budget
   segmented composition at matched camera resolution, matched per-turn
   timeout, and identical blind telemetry-complete whole-task judging. Use a
   pre-registered decision matrix separating four outcomes: (i) whole-task
   succeeds where segmented fails (implicating segmentation, memorylessness, or
   missing retries — pause the sweep and diagnose), (ii) both succeed
   (confirming prior starvation — proceed on adequate-budget segmented terms),
   (iii) neither succeeds (indicating true task difficulty — revise programme
   expectations and study design before spending larger budgets), and (iv)
   segmented succeeds where whole-task fails (demonstrating positive
   decomposition lift — proceed and report the lift). Any ground-truth
   telemetry provided during search in the whole-task arm must be explicitly
   declared and kept isolated from perception-matched comparisons to avoid
   confounding sensing advantages with continuity or retries.
3. **Mandatory funnel telemetry alongside every headline rate.** No ceiling or
   composition score may be published as a headline number alone. Every
   per-scene and cohort report must carry: (a) turns and physics steps consumed
   relative to their caps, (b) cap-, stall-, wall-guard-, and
   timeout-termination counts and rates (including false completion-declaration
   rates), (c) attempt counts with separate first-attempt and best-of-`k` pass
   rates where resets are allowed, (d) stage-by-stage physical capture
   conversion funnels showing where chains convert or stall, and (e) strict
   three-way per-border failure attribution (`Infrastructure`, `Plan/Contract`,
   `Subject/Execution`, plus secondary scene-level `mixed` compound-cause
   annotations when distinct infrastructure and execution failures co-occur in
   the same chain, and upstream-transmitted-mismatch linkage markers).

## Strict separation from single-segment certification

Chained composition evaluation (`SEGMENT-THESIS-AND-CEILING-QA`) and standalone
single-segment certification (`TWO-LEG-SEGMENT-CERTIFICATION` /
`LEG0-AMBIGUITY-SCREEN`) govern distinct claims and never substitute for each
other. Single-segment blind execution (`Leg 2`) remains isolated single-segment
execution from canonical starting states; border verdicts inside a chained
composition run never certify `Leg 2`, and `Leg 2` passes never certify
composability. The two layers share versioned merit rubrics, settle/no-undo
checks, frontier time policy, and the Leg 0 ambiguity harness while keeping
start states, claims, denominators, and records strictly separate. Prompts
repaired from composition Plan/Contract findings are brand-new uncertified
prompts that must pass fresh single-segment certification before re-entering
composition evaluation (one-way valve; historical records are never mutated).

## Standing QA-test re-run rule

- **Full-path smoke first:** Before launching a full ceiling sweep, run
  a small end-to-end pilot wave with every production path active
  (one-at-a-time execution, per-segment recording, border judging,
  achieved-state chaining, stitched replay, attribution, blind-pack
  export, and record write).
- **Materiality re-run trigger:** Re-run the ceiling QA test whenever
  the segment vocabulary (Clause 1), the cutter, or the governing brief
  changes materially. A new seal constitutes a new claim; an
  independent auditor rules on materiality per the seal registry.
- **Record of verdict:** Every ceiling QA verdict (intent-to-treat
  pooled and per-task panel PASS rates, strict sensitivity bound,
  three-way attribution breakdown, border-failure and recovery
  co-statistics when applicable, boundary failure map, subject model
  and tier, harness hash, and any parity deviations) is recorded in the
  eval-floor readout archive beside the qualification standard and in
  the research record.
