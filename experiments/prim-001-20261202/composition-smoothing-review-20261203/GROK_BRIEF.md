# EXPERT CONSULTATION BRIEF — for Grok Build (advisory only)

You are an independent expert consultant asked for an ADVERSARIAL RED-TEAM / FALSIFICATION
review of a proposed pipeline step in the zk0.bot robotics program (PRIM-001). This is an
advisory opinion, not a certification. You cannot see the project's filesystem; everything
you need is in this brief. Answer from the evidence given; where the evidence is missing,
say so — do not fill gaps with plausible invention.

## Hard constraint (verbatim, binding on your answer)

Do not make up rules, thresholds, bands, or numbers. Any numeric constant you introduce
needs a recorded derivation (a measurement or a founder decision) cited beside it. An
underived number is a defect, never a value. Flag gaps instead of inventing values.

## Program context

zk0 trains a SmolVLA driver for an SO-101 robot arm (one measured real-arm model; arm
realism is paramount). Architecture: PLANNER (frontier model, authors subgoal plans) /
NAVIGATOR (gates between subgoals at runtime, confirms each subgoal's end-state before
releasing the next; termination is external — no driver model emits a stop signal) /
DRIVER (SmolVLA, memoryless: current camera views + ONE current subgoal). PRIM-001 seeks
the smallest set of task-agnostic PRIMITIVES — subtask segments cut at contact-event
boundaries, labelled in one canonical language (verb + generic referent + observable
end-state predicate) — so the Driver can execute tasks as short chained primitives
instead of whole-episode routines. Diagnosis behind the program (two stacked bindings
found by a wording-ladder experiment): dataset-word fragments trigger whole-episode
routines (scope binding) and non-dataset words select nothing (lexical binding).

## The corpus proposal (under review)

Build the Tier-2 primitive training corpus from the ~103 CERTIFIED SIM SCENE SOLUTIONS
rather than by slicing the 239 recorded human teleop episodes (slicing recordings risks
state jumps/"teleports" at stitches and teaches fumbled human contacts). Pipeline:
(1) RE-SOLVE each certified scene for a NEW smooth solution — smoothness achieved by
solution search under the physics engine and the arm's limits, NEVER by cosmetic
post-smoothing of a recorded trajectory; (2) certify each smooth solution via replay +
two-judge sandboxed panel (full three-camera video, telemetry supporting) BEFORE use;
(3) segment certified smooth solutions at contact-event boundaries into contiguous
primitives with true initial states — no internal deletions, no stitching; (4) label in
the canonical primitive language. Federated construction: five clients, one task family
each (block, eye, tool, ring, cable); ~10% of scenes locked as holdout (stratified,
lineage-group-aware) before any re-solving; training runs only the best FL configuration
(S1-K25-QA recipe).

## The slicing pilot (completed 2026-12-03; analysis only, on the OLD certified solutions)

10 certified solutions (one twin + one spec per family, seeded draw, substitutions
flagged) were segmented at contact-event boundaries read from each package's own
telemetry, and each segment judged by a segment-quality gate (contact transition
occurred; end-state predicate held; single contact attempt). Results: **66 segments →
48 kept, 2 excluded, 16 unverifiable.** Load-bearing findings:

- Telemetry richness decides slice quality. Packages without an object/contact channel
  (two of the ten picks) yield merged grasp+carry+release spans whose contact segments
  are UNVERIFIABLE — unjudgeable from the record, not failed. 16 of 66 segments are in
  this class; 9 of the 13 segments of one cable pick are unverifiable.
- 19 of 103 certified packages carry NO trajectory at all — slicing cannot even start
  there. One tool package's replay record covers only frames 0–757 of 990 and records no
  release; its final ~34 s cannot be sliced or verified.
- Ring contact FLICKERS: brief jaw–ring contact episodes (0.48 s, 0.56 s) around grasps
  were sliced as their own spans and gate-excluded as touches. There is no adopted
  contact-episode convention for flicker; the pilot flagged it as an open spec decision.
- Cable author phases are NOT contact-free where named: one package's census records
  jaw–cable contact through most of its phase NAMED "retreat" (measured contact fraction
  0.959 of that phase). The two cable picks share a phase segmentation identical to the
  frame while their joint trajectories differ — the segmentation behaves as a shared
  template whose fit to each trajectory is questionable.
- Gate-KEPT ring spans include internally messy content: kept spans with 501 and 687
  direction reversals at path efficiencies of 0.100 and 0.076 respectively (measured on
  the pilot's own trajectory metrics). The gate judges contact transitions and
  end-states; it does not judge internal motion quality.
- One boundary (an eye spec's lift-off) was a DETECTOR ARTIFACT — a 2×10⁻⁵ m z-rest-band
  threshold fired ~23 frames before true lift-off; caught ONLY by the independent
  verifier re-checking the raw replay, not by the slicing pipeline itself.
- Corpus phase-duration reference (measured): phase median 2.5 s; per-class medians
  close 1.4 s, lift 2.44 s, release 2.64 s, carry 6.5 s; outliers cable steer ~22 s,
  tool insert ~38 s. No absolute duration cap is adopted; budgets are relative.

## The proposed step under review (the founder's)

Add a **"primitives composition smoothing"** stage to the loop: after slicing, COMPOSE
the kept primitives back into a continuous, uninterruptible, physics-realistic solution
that is smooth (no jitter, no big pauses, no backtracking). A SOLUTION FINDER closes any
gaps at the seams. The composed solution is then REPLAYED and reviewed by the pass/fail
judge panel; any gap found sends it back. Founder's stated purpose: ensure slices are
composable into a continuous solution, and catch big gaps early, before scaling from the
10 pilot solutions to all 103.

Founder rulings already in force (the step must not contradict them): smoothing only via
re-solving under the physics engine, never cosmetic post-processing; no stitching across
episodes; arm realism paramount (one measured SO-101 model); two-judge panel
certification for anything entering the corpus; holdout locked before smoothing work.

## Your assignment — adversarial red-team / falsification lens

Form your OWN view first, from the evidence above. Be as hostile as the evidence
warrants; the founder wants the weak points found, not validated. Answer at least:

1. What is the STRONGEST case against this step? Steelman the opposition.
2. How could composition smoothing actively HARM the corpus or the program — false
   confidence, wasted compute, evidence substitution (a weaker check quietly replacing
   a stronger one), perverse selection pressure on which primitives/solutions survive?
3. What is the CHEAPEST DECISIVE EXPERIMENT that would falsify the step's value BEFORE
   building it? It must be runnable with assets that already exist (the pilot's 66
   segments, the certified corpus, the replay/panel machinery) — describe it concretely:
   what runs, what is measured, what result kills the step.
4. What evidence, if it appeared later, should KILL the step outright (pre-registered
   kill conditions)?
5. Where is the proposal confusing a DATA-QUALITY problem with a COMPOSITION problem?
   Use the pilot findings as evidence.
6. End with a one-paragraph VERDICT: adopt as proposed / adopt with changes (list them) /
   reject (why).

## Final section (after your verdict): react to two prior expert opinions

Two earlier experts (robotics/physics lens; ML training-data lens), briefed separately,
both concluded "adopt with changes." Their convergent conclusions: (i) composing
primitives cut from ONE trajectory back into that same trajectory is near-vacuous as a
composability test — it re-tests the solver/slicer, and real composability evidence is
chained-mode execution on held-out scenes; (ii) NO local seam patching — a failed seam
invalidates the episode, re-solve whole (patching = stitching under another name, and
finder-authored bridge content would carry a certified label without provenance);
(iii) rest-to-rest seams (near-zero velocity at every boundary) REJECTED — contradicts
the measured corpus (contact atoms flow through at 1.4–2.6 s medians) and would exclude
legitimate dynamic solutions; (iv) seam contracts (end-state of primitive N must satisfy
preconditions of N+1) demoted from a composition stage to a QA checklist INSIDE the
slicer, applied before slicing; (v) training samples stay per-primitive with TERMINAL
HOLD FRAMES at the boundary (the sample ends dwelling in its end state) — continuity
lives between samples, never inside one, or the corpus rebuilds scope binding.

In your final section: where do you AGREE, where do you DISAGREE, and what did BOTH of
them miss? Do not defer to them — if their consensus is wrong somewhere, say so and why.
