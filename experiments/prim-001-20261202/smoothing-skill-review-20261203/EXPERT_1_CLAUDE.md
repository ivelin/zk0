# Expert Opinion 1 — The layered-hint, skill-developing frontier-model smoother

**Reviewer:** Expert 1 — a **Muse subagent session (Muse, Muse Wonder)**, independent,
blind to Experts 2 and 3. (Model source stated plainly per the brief: the earlier
review round was faulted for missing model-source headers; this file does not
repeat that defect.)
**Date:** 2026-12-03.
**Scope:** read-only review. No runs, no edits outside this file.
**Evidence base, read fresh for this opinion:**
`~/workspace/custom-skills/solution_finding_harness/SKILL.md` (in full);
`smooth-resolve-pilot-20261203/PILOT_DESIGN.md` and `RESULTS.md`;
the founder-correction entry at the end of `primitive-grid-search-20261202/PROGRESS_LOG.md`
(2026-12-03 ~11:57 CT); skim of `composition-smoothing-review-20261203/` for context only —
the positions below are my own, and where I agree with Expert A §4.1 it is because the
pilot already adopted it and the record supports it, not by inheritance.
**Standing directive observed:** no invented rules, thresholds, bands, or scoring
numbers. Every numeric quantity below is a measurement from the cited records or a
founder decision; where a needed quantity does not exist, I flag it as a GAP.

---

## Verdict in one paragraph

The founder's proposal **fits the harness's architecture surprisingly well — because
the harness already *is* a skill-accumulation device for frontier models that cannot
be fine-tuned** (SKILL.md, opening section: "the harness is how their solution finding
improves over time"). The case library, the primitive ledger, the session protocol,
and the rule "the harness improves only by measured cases" are exactly the substrate
a developing smoothing skill needs. What does **not** exist yet is the smoothing
*session type*: the harness is written for finding a first solution to an unsolved
scene, and nothing in it defines (i) how a certified trajectory is presented to the
model as a hint, (ii) how the model authors and iterates a candidate against physics,
or (iii) how a smoothing outcome is recorded as a case with lineage to its hint.
The mechanical pilot failed on ep411 for a reason the harness itself predicts: the
harness's own trajectory-recording section warns that a hold must never be classified
by duration or arm speed, because physics settles and finder-thinking look identical
in the command stream and differ only in the telemetry signature. Attempt A classified
by command-stream identity alone and removed a load-bearing settle; Attempt B threw
away the hint's geometry and interpolated through space the hint had proven clear.
An intelligent smoother is not a nicer-to-have here — it is the only proposed mechanism
that can make the discrimination the record says must be made. But it will only work
if the hint is presented in a form the model can actually reason over, and if its
authorship loop is whole-trajectory with physics feedback, not span assembly.

---

## (a) Fit with the existing harness — what fits, what must change

### What already fits, unchanged

1. **The improvement mechanism.** SKILL.md's model of progress — cases appended per
   session, negative cases first-class, curation visible, superseded cases marked
   never deleted — is precisely "a skill that gradually improves as layers of
   supporting information accumulate." The founder's proposal does not need a new
   learning theory; it needs a new *case type* inside this one.
2. **The roster evidence base.** Cases already record "Driver — the model and tier
   that drove the attempt," and the Continuous Improvement section already treats
   re-probing a failed case with a stronger model as a named activity. The founder's
   "multiple frontier models may be tried in the harness" is native to the design.
3. **Authorship doctrine.** Session protocol step 3: "cases advise, never bind…
   static guidance never substitutes for the driver's own familiarization." The
   certified trajectory should enter under exactly this doctrine, one level stronger:
   it is not a case about a *similar* scene, it is a certified solution of *this*
   scene — but it still advises rather than binds, with departures stated and
   measured (see the form-deviation point below).
4. **The trajectory-recording section is the smoother's classification doctrine,
   already written.** "Thinking is not acting" establishes the two kinds of pause
   (finder-thinking held commands vs physics settles), states the discriminating
   signature (state/contacts evolving through the interval), and prohibits
   classifying by duration or velocity. The intelligent smoother is the first
   consumer that must apply this doctrine *retrospectively* to an existing certified
   trajectory. The doctrine needs no change; the pilot's Attempt A is what happens
   when a mechanism ignores it.
5. **Acceptance.** Expert A §4.1 dominance (completion AND reversals ≤ AND
   still-time ≤ AND path efficiency ≥ the scene's own certified baseline), adopted
   verbatim by the pilot, is model-agnostic. It judges the intelligent smoother's
   output exactly as it judged the mechanical output. No change.

### What must change — specific to the files as they are

**Change 1 — a smoothing session type in the Session Protocol.** The protocol's five
steps assume an unsolved scene: familiarization (§2B of the protocol SSOT), plan,
solve, append case. A smoothing session differs in kind: the scene is solved, the
familiarization object is the *hint execution* (its video, telemetry, and solve
history), and the plan is stated **against the hint** — which spans the model judges
exploration vs load-bearing, and what it will do differently, span by span, in
ledger vocabulary. Without this, a smoothing session run "under the harness" will
silently improvise its own protocol, which is how the mechanical pilot happened:
PILOT_DESIGN §2 defines two transform families and no model session at all.
Concretely, SKILL.md needs a short subsection — parallel to the existing advisory
subsections ("Grab depth before lift", "Minimise mid-flight pauses") — defining the
smoothing session: read order, plan-against-the-hint statement, authoring loop,
case-append obligation. Until that subsection exists, each pilot design doc will
re-invent it, and the skill will accumulate in the pilot folders instead of in the
harness where the founder wants it.

**Change 2 — lineage fields in the case format.** The case format (Task family /
Scene type + hash / Arm version / Approach family / Primitive sequence / Outcome /
Quality attributes / Try-avoid / Verdicts / Date / Driver) has **no field that can
point at a hint**. A smoothing case needs, at minimum: parent case (the certified
solution smoothed), hint trajectory hash (the pilot already hashes hint npz files —
PILOT_DESIGN §1's table is the model), approach family = hint-guided smoothing with
the model's span-decision log referenced, and the harness/skill version in force
(the pilot already logs harness file hashes in its run manifest; the case should
carry the skill version so improvement claims can be tied to a recorded skill state).
Without lineage, the library cannot answer the founder's core question — *is the
smoother getting better as layers accumulate?* — because its cases cannot be ordered
along a hint→candidate chain.

**Change 3 — the form-of-record discipline must be applied to the hint.** The
harness's SOLUTION FORM OF RECORD block exists because sessions drifted from the
recorded form for 10 sessions (ring wall) before anyone checked. The smoothing
analogue: the hint's primitive sequence *is* the form of record for the scene, and
a smoother plan that changes the sequence (drops a stage, reorders contact events,
substitutes a different strategy) is a **FORM DEVIATION** under the existing rule —
flagged in the brief's first section, proceeding only with a founder ruling or a
panel requirement. Within-sequence optimization (re-timing, path refinement, pause
removal) is not a deviation; sequence change is. This single rule, applied from the
existing text, is the strongest available guardrail against the smoother "improving"
a solution into a different, unproven one.

**Change 4 — a model-facing execution loop must be specified somewhere.** RESULTS.md
gap #2 is the honest core of the problem: "the trajectory-hint solver… does not exist
as a callable (the skill is a doctrine document; its historical generators are
per-lane and hint-blind)." The founder's proposal does not require a deterministic
solver — the model is the solver — but it does require a defined *tool surface*
through which the model (i) inspects the hint, (ii) submits a whole candidate stream,
and (iii) receives the execution record (abort frame, contact pair, penetration,
grasp events, final state, kin_measures). The pilot's `harness/` executors already
do (ii)/(iii) for authored streams; what is missing is the loop contract — who calls
what, in what order, with what read-back — written down once, in the harness or in
a pilot design that the harness references. If this is left implicit, each model
session will wire its own loop and the results will not be comparable across models,
which defeats the roster-evidence purpose.

**What does NOT need to change:** the primitive ledger (no new primitives are needed
to *describe* smoothing; if a smoothing move recurs across cases, the ledger's own
rule — composed primitives enter when a case evidences them — admits it then), the
hard boundaries section (it binds the smoother verbatim: physics enforcement on,
measured arm only, success criterion unchanged), and the second-consumer section
(smoothed solutions enter VLA training data only through the same certified +
CLEAN selection rule — a smoothed candidate is *uncertified* until the panel route
says otherwise, and the case library must not let "smoother" blur that).

---

## (b) Presenting the certified trajectory + notes + traces to the model

The raw hint is a 20 Hz, 6-channel command stream of 501–2024 frames (PILOT_DESIGN
§1). Pasting that into context as numbers is the one presentation guaranteed to fail:
the model cannot see a graze corridor or a settle in 12,000 joint values, and the
context cost crowds out the notes and cases that carry the judgment-relevant content.
Present in layers, ordered by the reasoning the model must do:

**Layer 1 — the map (always, in full).** The hint expressed in ledger vocabulary:
its primitive segmentation (the slicing pilot's `segments_final.json` already
provides frame ranges per segment for these scenes), with per-segment measured
attributes the slicing pilot already computes — duration, still-time inside the
segment, reversal count, contact events (grasp/release frames), and the segment's
end-state predicate. This is the object the model's plan is stated against, span by
span. It is also small.

**Layer 2 — the telemetry signature per span (always, in full).** For each segment
and each maximal still run: whether object pose/velocity and contact state were
*evolving* through the interval or static — the harness's own discriminating
signature between a physics settle and a held command. The pilot's
`harness/still_runs.py` already enumerates the still runs (n=92 across the four
hints); what the dossier must add is the per-run state-evolution read. This layer is
what converts the founder's "like a human who understands which parts were wandering"
from an aspiration into an evidence-based judgment: the model classifies, but it
classifies *from the signature*, and its classification is checkable against physics
when the candidate executes.

**Layer 3 — the think-gap sidecar, where it exists (always, when present; its
absence stated when not).** The recording practice already defines it: for every
thinking interval, its position on the physics timeline, wall-clock duration,
planner identity, and the action set it produced. A thinking interval sitting on top
of a still run is near-direct evidence the pause was exploration, not physics. Most
certified trajectories predate the practice — for those, the dossier must say
"no sidecar; classification rests on Layer 2 alone," and the case must record the
classification as inference, not measurement. Do not let the model silently treat
an inferred classification with the same confidence as a sidecar-backed one; the
case format's Outcome field already demands "the measured reason… where a field is
not in the record, it is marked unrecorded, never inferred" — apply that sentence
to span classifications.

**Layer 4 — visual evidence at decision points (selected, not exhaustive).** The
hint execution's multi-camera video already exists as a rendering route (the pilot
rendered 3-camera video of every candidate from its own execution). For the hint,
the model needs: the full video available, plus *cued* frames/clips at the spans
where judgment concentrates — segment boundaries, the longest still runs, reversal
clusters, and any span where Layer 2 shows small object clearance (the ep411 transit
past cube_b is the type specimen: the model should *see* how close the proven path
passes before it proposes a straighter one). Who selects the cues: the dossier
builder, mechanically, from the measured attributes (longest still runs, densest
reversal clusters, minimum-clearance spans) — selection by measurement, not by an
editor's taste.

**Layer 5 — history (summarized, never raw).** The scene's case(s): the original
solve's case, any prior smoothing attempts on this scene with their measured failure
reasons, and same-family smoothing cases (see (c)). Solving notes and decision
traces enter **as the case library already formats them** — outcome + measured
reason + try/avoid — not as raw session transcripts. Raw transcripts are the
context-blowup failure mode again, and worse, they let a vivid narrative outrank a
measured outcome. The one exception: the original solver's notes *for this scene's
certified solve*, where they speak to why a span looks the way it does (e.g. a
recorded struggle at a grasp) — included as an appendix to the dossier, labelled
as narrative evidence subordinate to telemetry.

**Exclude:** other scenes' raw trajectories; wall-clock durations presented as
trajectory time (the recording section: trace time is physics time; wall clock lives
in the sidecar); any pre-computed "smoothness score" for the hint (none exists in
the record legitimately — the descriptors are reversals / still-time / path
efficiency, reported as themselves); and the mechanical attempts' candidate streams
as *authoring material* (their outcomes belong in Layer 5 as cases; their streams
must not become a second hint the model averages with the certified one — the
certified trajectory is the only proven path in the room).

**On-demand access:** the model must be able to pull the raw numeric window for any
span it intends to modify (frame-range slice of the command stream + object poses),
because its authored candidate has to be *quantitatively* near the hint where it
claims to preserve geometry. Layer 1–2 reasoning with no numeric access produces
plausible prose and unexecutable streams; numeric access with no map produces
Attempt B. The dossier design is the map *plus* the drill-down.

---

## (c) How the skill persists and improves

**The artifact that accumulates is the harness itself, in three strata:**

1. **Smoothing cases** (per attempt, appended by the driving session per protocol
   step 4 — a smoothing session that files no case has not finished). These are the
   primary accumulation: each carries the lineage fields of Change 2, the model's
   span classifications with their evidence class (sidecar-backed vs inferred), the
   plan-against-the-hint, and the measured outcome including the physics read on
   failure (abort frame/contact/penetration, as the pilot's RESULTS.md already
   reports for mechanical attempts).
2. **A smoothing advisory section in SKILL.md**, grown the way the existing advisory
   sections grew: "Grab depth before lift" and "Minimise mid-flight pauses" both
   began as a founder observation over a measured failure and were written as
   guidance *with their measured basis cited in the section*. Smoothing guidance
   enters the same way — e.g., if cases accumulate showing that still runs inside
   carry phases in block scenes are load-bearing while still runs in approach phases
   are not, that becomes a cited advisory paragraph. **Not before.** The harness's
   own rule governs: "A technique enters the library when a session ran it and
   recorded the outcome, never by being proposed." This opinion, accordingly,
   proposes no advisory content — only the container.
3. **Ledger entries**, only if a smoothing move recurs across cases and earns a name
   under the ledger's existing admission rule. Expected to be rare; do not seed it.

**Who updates what:** the driving model session appends its case (existing
obligation). Advisory-section edits are curation acts — done periodically, visibly,
per protocol step 5 — and should be done by a session other than the one whose case
motivates the edit, or at minimum with the motivating cases cited in the edit so a
reader can audit the inference. (This mirrors the program's builder≠verifier
posture without inventing a new gate: the citation requirement is what makes the
edit checkable.)

**How a skill update is validated:** three checks, all from existing machinery —
(i) *citation check*: every advisory claim names the case(s) that measured it; an
uncited claim is the underived-number defect in prose form and is removed, per the
pilot's K4 discipline generalized. (ii) *Contradiction check*: curation marks a
claim superseded when a later case contradicts it (existing step 5), never edits it
silently — the library keeps "the record of what was believed and when it changed,"
which is what lets a later reader distinguish a skill that improved from a skill
that was merely rewritten. (iii) *Version binding*: every smoothing run records the
skill version (file hash, as the pilot already hashes harness files), so a claim
"the skill improved outcomes" is testable as: outcomes under skill version N+1 vs N
on comparable scenes, read from cases. If the versions aren't recorded, the
improvement claim is unfalsifiable and should not be made.

**Cross-model persistence:** because the skill lives in files (cases + advisory
section), not in any model's context, a different frontier model picking up the
harness cold is the natural transfer test — see (e). This is the property that makes
the founder's "feed them the smoothing skill as a continuously improving skill"
implementable at all: the skill is a document set with provenance, not a fine-tune
and not a chat history.

---

## (d) Failure modes and guardrails

**F1 — Leaving the proven corridor (the ep411 graze).** Attempt B aborted at frame
94, shoulder × cube_b, −1.21 µm; B2 at frame 143, −0.54 µm (RESULTS.md). Cause:
minimum-jerk interpolation between sparse waypoints is a *new* path, and in joint
space it cuts corners the hint's executed path went around. An intelligent model
can repeat this failure in a more articulate dialect — a reasoned, confident
shortcut is still a shortcut. Guardrails:
- The plan-against-the-hint statement (Change 1) must classify every span as
  *preserve geometry*, *re-time only*, or *re-plan*, with the reason. Re-plan of a
  span whose hint telemetry shows small object clearance requires the model to say
  what the hint's detour was buying; "the direct line looks clear in the top view"
  is not an answer to a 3D clearance fact.
- Deviation from the hint is **measured and reported descriptively** per candidate:
  the executed candidate's path read against the hint's (the pilot already computes
  kin_measures on both; a per-span correspondence read is a reporting addition, not
  a new metric family). **No corridor band is proposed here** — any numeric
  "too far" bound would be an invented constant. GAP, flagged: if the program later
  wants a hard corridor bound, its derivation source exists in principle (the
  distribution of clearances along certified hints) but has not been measured for
  that purpose; until it is, deviation is evidence for the panel and the case
  record, not a gate.
- The execution loop is the real protection: candidate executes under full physics
  enforcement (harness hard boundary, unchanged), the abort read comes back with
  frame/contact/penetration, and the model's next attempt is a *new whole attempt*
  with its change stated in advance (the pilot's K2, which should carry over
  verbatim). What the intelligent smoother adds over B is not immunity — it is that
  it can *read* the abort ("shoulder, frame 94, transit span") and revise the span
  it re-planned instead of adding a blind mid-waypoint (B2's fix, which moved the
  graze from frame 94 to frame 143 without removing it).

**F2 — Removing a load-bearing settle (the ep411 drop).** Attempt A dropped the cube
mid-carry: jaw contact lost after the pauses were removed. Guardrails:
- Span classification from the Layer-2 signature, never from command-stream identity
  (A's rule) and never from duration (the recording section's prohibition).
- **Asymmetric default under ambiguity:** where the signature is ambiguous (no
  sidecar, weak telemetry), keep the settle. The cost asymmetry is measured, not
  rhetorical: a wrongly kept pause costs still-time on one metric and the candidate
  may still dominate or trade off; a wrongly removed settle costs the attempt
  (completion is a conjunct of dominance — F3). The model should state, per removed
  still run, which evidence class licensed the removal.
- Carry-phase still runs get explicit attention in the plan statement, because the
  one measured load-bearing case in the record is a carry (ep411) and the grasp
  primitive's ledger entry already records lift-retention failures from shallow
  engagement — a settle immediately after grasp closure is where grip consolidation
  would live, and the model should have to argue, not assume, that it was thinking
  time.

**F3 — Trading completion for smoothness.** Prevented structurally by the acceptance
rule: dominance requires completion as a conjunct; a smoother non-completion is a
failure, a completing trade-off is recorded as a trade-off for the panel/spec, never
as a win. Two softer versions need naming: (i) *metric gaming* — the three
kin_measures can be jointly improved by a slow continuous crawl (never exactly-zero
joint steps → no still-time; smooth arc → few reversals, high path efficiency)
while total duration grows. Duration is currently "reported descriptively; it is
not an acceptance metric" (PILOT_DESIGN §3). I flag this as a real hole in the
acceptance read for an *intelligent* optimizer specifically — mechanical transforms
could not aim at it; a frontier model told to dominate on three metrics can find
it. Remedy without inventing a number: duration stays reported beside every
dominance claim (it already is, via frames), and the panel — which watches the
video — is the arbiter of whether a dominating-but-slower candidate is a smoother
solution or a crawl. If the program wants duration inside the dominance rule, that
is a founder/panel decision on this flagged gap, not a constant I will supply.
(ii) *Strategy smoothing* — Expert A §5.3's warning, which I endorse from the
record: pressure toward low-reversal motion selects against dynamic maneuvers like
the ring pop-out, the program's own solution form of record. Change 3's
form-deviation rule is the guardrail; the smoother may not re-plan a dynamic stage
into a static one without flagging it as a deviation.

**F4 — Skill poisoning / confident drift.** A wrong advisory paragraph propagates to
every future session and every model — the ring-wall episode is the program's own
proof that uncorrected framing compounds across sessions. Guardrails are (c)'s
citation/contradiction/version discipline, plus: negative smoothing cases are
first-class (existing rule) and must be *read* in the smoothing session's read order,
not merely filed. A smoother that has only seen successes will repeat A and B's
failures with better vocabulary.

**F5 — Self-certification creep.** The harness never certifies; the panel route is
unchanged; a candidate's dominance read is a mechanical replay-verification read,
labelled as such (RESULTS.md's own labelling discipline). The smoother's narrative
about its candidate ("clean, confident, human-like") is not evidence and must not
appear in the case's Outcome field, which takes measured reasons only.

**F6 — Hint worship (the opposite failure).** A model over-corrected by F1/F2 may
return the hint nearly untouched — trivially "safe," zero improvement, and the
pilot's compute spent re-deriving the baseline. The dominance criterion already
handles the extreme (no metric improvement = no dominance = no claim), and the case
record makes timidity visible across scenes. Worth naming because guardrails
F1–F3 all push toward conservatism; the balance is struck by judging outcomes, not
by instructing boldness.

---

## (e) Ordered changes before the next pilot, and the pilot design that tests the claim

### Changes, in order (all before any run)

1. **Write the smoothing-session subsection into the harness** (Change 1): read
   order (form of record → scene case(s) → hint dossier → same-family smoothing
   cases, negative cases included), plan-against-the-hint statement with per-span
   preserve / re-time / re-plan classification and evidence class per removed still
   run, whole-trajectory authorship through the execution loop, case-append with
   lineage. Keep it short and procedural, in the SKILL.md's existing register.
2. **Extend the case format with the lineage fields** (Change 2) and file the four
   mechanical-pilot scenes' A/B/B2 attempts *as cases* retroactively — they are
   measured outcomes with reasons, they belong in the library the smoother reads,
   and ep411's three failures are the single most valuable negative cases the next
   pilot owns. (Filing them is record work, not a re-run.)
3. **Build the hint dossier for the four pilot scenes** from artifacts that already
   exist (segmentation, kin_measures, still-run enumeration, replay records,
   rendered video) plus the one new read identified in (b): per-still-run
   state/contact-evolution signature. State per scene whether a think-gap sidecar
   exists (for these four, expect: none — say so in the dossier rather than letting
   the model assume).
4. **Specify and wire the model-facing execution loop** (Change 4) reusing the
   pilot's `harness/` executors: hint-window pull, candidate submission, execution
   record read-back. Smoke it end-to-end on one scene with the *hint itself* as the
   submitted candidate (must reproduce the certified read — the pilot's K1 smoke,
   which already passed for all four scenes on this stack) before any model attempt.
5. **Pre-register the pilot design** (below) before the first model session,
   including the attempt-budget logistics stated in advance as the first pilot did
   (A, B, ≤1 B2 per scene was its stated budget). The intelligent pilot's budget
   value is a logistics/founder decision for the design to state — **it has no
   derivation in the current record and I do not supply one**; what I do require is
   that it be stated before runs begin, because "the model iterates until it
   succeeds" is not a falsifiable design.

### Pilot design — does the intelligent smoother beat the mechanical baselines?

**Scenes:** the same four (block.twin.ep411.texvar2, eye.spec.spec00.texvar1,
block.spec.spec03.texvar1, cable.spec.spec19), ep411 first (per the founder
correction entry: "Next pilot iteration re-runs the scene set — ep411 first").
Same scene XMLs, same routes of record, same acceptance (dominance vs the scene's
certified baseline), same K1–K4 discipline carried over. Baselines of record are
the filed mechanical results: de-pause dominance on 3 of 4 scenes (still-time-carried
only); B's all-metric dominance on eye alone; B2's rescue on spec03; **zero
completers on ep411**.

**Arms, designed to separate the founder's claims:**
- **Arm 1 — full layered hint** (dossier Layers 1–5 + execution loop), sessions run
  in scene sequence with cases appended and the advisory container in force between
  scenes — this arm tests the proposal as stated, *including* skill accumulation
  across the sequence.
- **Arm 2 — hint-only control** (Layer 1 + raw window access; no cases, no notes,
  no accumulated skill), on the same scenes, ideally with the same model. This arm
  is what makes the result interpretable: if Arm 1 ≈ Arm 2, the layers aren't
  carrying the improvement — the trajectory alone is — and the founder's layered
  thesis, as distinct from "give the model the hint," is not supported. Skipping
  the control arm is how this pilot becomes a demo instead of a measurement.
- **Model axis:** run Arm 1 with one frontier model end-to-end; then a **cold
  transfer read**: a *different* frontier model, given the accumulated skill
  artifact (cases + any advisory content) but no session history, attempts the
  scene the first model found hardest. If the cold model performs at the level the
  warm model's later scenes reached, the skill lives in the artifact; if it
  performs at the warm model's *first*-scene level, the improvement was in-context
  learning that will evaporate between sessions — a decisive, cheap discriminator
  for the "continuously improving skill" claim, run once, at pilot scale.

**Reads, all from the existing record machinery:** per scene — completion (route of
record), dominance vs certified baseline, dominance vs the *mechanical frontier*
(the best mechanical candidate per scene, as filed), duration beside every claim
(F3's gaming hole), attempts-to-first-completion per scene in sequence order
(the accumulation trend), span-classification accuracy as settled by physics
(each removed still run either was or wasn't load-bearing — the attempt's outcome
reads it), and form deviations flagged vs unflagged.

**What falsifies the approach (stated in advance):**
- **Falsifier 1 (judgment claim):** on ep411, the intelligent smoother — with the
  graze and the drop both in its read set as negative cases — still fails to
  produce a completing candidate within its stated attempt budget. The central
  promise is that judgment fixes exactly these two failures; failing both, on the
  scene chosen first *because* it discriminates, falsifies the promise at pilot
  scale.
- **Falsifier 2 (layering claim):** Arm 1 does not beat Arm 2 on the reads above
  (scenes completed-and-dominating, attempts-to-first-completion). Then the notes,
  traces, and accumulated cases are decoration on a hint, and the program should
  invest in the hint presentation only.
- **Falsifier 3 (skill claim):** no improvement trend across Arm 1's scene
  sequence, **or** the cold-transfer model gains nothing from the accumulated
  artifact. Either result says the "skill" is not accumulating in the harness —
  the founder's mechanism, as distinct from the model's raw ability, is not
  working, and the honest report is that finding.
- **Falsifier 4 (classification claim):** the model's physics-settled span
  classifications (exploration vs load-bearing) are wrong at a rate no better than
  Attempt A's blanket rule achieved on the same scenes (A: removable in 3 of 4
  scenes, load-bearing in 1 — RESULTS.md). If Layer-2/3 evidence does not beat the
  dumb rule's discrimination, the dossier is not earning its construction cost.
- **Non-falsifier, named to prevent goalpost drift:** a completing candidate that
  trades one metric against another is a trade-off for the panel, per the adopted
  acceptance rule — not a falsification and not a success. And a model *swap*
  mid-pilot (a stronger model lands) re-opens roster questions; it does not rescue
  a falsified arm retroactively — the cases record which model did what, and the
  reads stay separated by Driver field.

**Panel:** intelligent candidates that complete are packaged for the two-judge
sandboxed panel exactly as the mechanical ones were (10 packages from the first
pilot remain QUEUED ahead of them; panel order is the panel lane's business, but
no smoothed solution — mechanical or intelligent — enters Tier-2 segmentation or
training data before that route clears it, per the certified-data gate).

---

## Closing note

The founder's human-operator analogy is, in this record, more literal than it may
sound: the harness was *built* because frontier sessions kept re-deriving what
earlier sessions had measured, and its entire design — cases, ledger, form of
record, curation — is an answer to "how does a model that cannot be fine-tuned get
better at this over time." The smoothing proposal asks that machinery to grow a new
session type and a new case lineage, nothing more exotic. The mechanical pilot,
read generously, was the control condition the founder didn't know he was running:
it measured what the hint is worth with no judgment applied (real, but capped —
dominance on 3 of 4 scenes, all-metric improvement on 1, total failure on the one
scene where judgment was the whole game). The next pilot should be designed, as
above, so that its result — in either direction — is a measurement of the judgment
layer itself.

— Expert 1 (Muse subagent session), 2026-12-03
