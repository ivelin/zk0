# Panel Synthesis — The LeRobot Folding Recipe on Floor 1

Reconciled 2026-12-09 from three blind, independent seats: Seat 1 — Claude (Muse Wonder), SEAT1_MUSE.md · Seat 2 — Gemini 4 Neon XHigh (agy, NUC Pool B), SEAT2_GEMINI.md · Seat 3 — Grok Build 1.0.92 / Grok 4.7 (DGX), SEAT3_GROK.md. Brief: PANEL_BRIEF.md.

## The unanimous core (3 of 3)

1. **Do not adopt the recipe as a package.** It solved an abundance-and-noise problem — ~131 h of uncertified, single-task footage from eight hired stations, where dropping data is cheap. Floor 1 is the inverse regime: ~1.47 h already certified, five task families, community sourcing, and a production rate set by two-judge certification capacity. The embodiment doesn't transfer (known); the operating point doesn't either.
2. **No step may discard, and no score may certify.** Every seat anchored on the hard constraints independently. Any screen's only lawful act is ordering a queue that is still drained in full.
3. **End-state image filtering does not transfer as a filter.** A final-image test is structurally blind to record-only segments — 1.14 of our 1.47 certified hours (77%) — and is a weaker version of a check the panels already apply. Its lawful remnant is a telemetry-sufficient end-state *check* (gripper state + settle, from telemetry, passable on telemetry alone) used to order or annotate, never to veto.
4. **Length-outlier removal does not transfer as removal.** Durations are per-family, per-tiling, per-operator; long takes include recoveries and multi-attempt successes — among the most instructive data we own. At most: stratified flags, and (Gemini) dead-air re-trimming at the belt.
5. **If a progress score earns any post, it is judge-queue ordering** — ranked first by all three seats, aimed at the binding constraint. And all three name the same price of admission: judges never see the score, the queue tail is audited forever, and tail age is reported beside certification counts.
6. **The decisive test is retrospective and free.** All three seats independently designed the same experiment: score the belt's 170 already-dispositioned packages offline, compare orderings against the verdicts that already exist, zero judge hours spent — with a record-only harm check as a co-primary or kill criterion.
7. **Unified strategy does not transfer as motor monoculture.** The honest community analogue is specification-level: a capture standard + per-family task-definition cards. Enforcement-by-rejection would be a discard gate and would tax the scarcest thing the floor has — contributor willingness.
8. **DAgger does not transfer.** No policy is rolled out on community arms; correction fragments would break the certification format. (Adaptation split below.)
9. **The worst failure mode is the same in all three files, under three names** — shadow certification (Claude), green-dashboard hollowing (Gemini), shadow certification by the visual score (Grok): the score quietly becomes the gate, record-only starves in the tail, both judge families anchor on the same signal and stop being independent — while headline throughput *improves*. Early warning, agreed in substance: the age of the oldest unjudged package, the record-only share of new certifications vs. intake, and inter-judge disagreement collapsing toward the score.

## Where the seats split — and the reconciled position

**The learned scorer's fate.** Claude: build it — retrained on our own panel verdicts, telemetry-aware — contingent on the retrospective test. Gemini: reject CLIP-SARM today; a zero-training telemetry baseline may already capture the gain, and any learned scorer must beat *telemetry*, not chance. Grok: strictest — nothing deploys, not even queue ordering, until a stream-disjoint holdout test beats the cheap baselines; and run a kill test first (does a visual score even rise across certified record-only segments? If not, it is "not visible means bad" in continuous form).

*Reconciled sequence (satisfies all three):* (1) build the deterministic telemetry triage first — it is free, covers record-only, and is every seat's baseline; (2) run the kill test on any visual score against certified record-only segments; (3) a learned multimodal scorer is fit offline only, and earns a live post only if it beats the telemetry baseline on stream-disjoint data with record-only parity. No live use before that chain completes.

**Training-sample weighting.** Claude ranks it second (cheap, safe, downstream of certification). Gemini ranks it last (wrong floor; down-weighting shrinks a 0.31 h trained pool and zero-weights record-only's decisive moments). Grok: third, a training-floor hypothesis, camera-checkable only, and secondary to the unique-stream question. *Reconciled:* not a Floor 1 action. At most, validated progress curves may one day be published as optional metadata; any weighting decision belongs to the training floor, after unique-stream accounting.

**Segmentation boundaries.** All three place it second or third, as a *proposal* layer with a human cutting — telemetry-led, not CLIP-led. Adopted as such, behind the triage.

**Operator feedback.** All three rank a learned score last for this post, and agree the valuable feedback is capture hygiene (keep the decisive moment and the gripper-open end on camera) delivered by deterministic checks — a different, simpler instrument than a progress score.

**Cable strategy — the one genuine disagreement.** Gemini: cable benefits *most* from a canonical macro-playbook (grasp-point order, routing sequence) because deformable branching mode-averages worst at small scale. Grok: motion unification is *least* plausible exactly where the material is deformable. Claude between them: cable gets a loose spec — subgoal order only, routing free. *Reconciliation:* the disagreement dissolves at the level of abstraction — Gemini's playbook is a subgoal sequence, not joint paths; Grok's objection is to motion strategy. Subgoal-sequence cards for cable/eye/tool are in; trajectory prescription is out for every family. Whether even sequence-level unification pays is a measurement (Grok's: do certified episodes within a family take contradictory actions at matched states?), not a premise.

**Correction episodes.** Claude's adaptation survives reconciliation: verdict-triggered targeted re-record requests — when panels return a split, a dispute, or a near-miss on a task, the floor requests a fresh recording of that task. Gemini and Grok both reject DAgger proper but neither forbids ordinary re-recordings entering through the same gate (Grok explicitly: corrections are new recordings, certified the same way). This also gives split/disputed packages a productive exit besides re-judging.

## Flags on our own record (two seats, independently)

- **The one-line PASS sentence contradicts the record-only asset class.** The brief's "task visibly completed, gripper visibly open" cannot be literally true of segments certified on telemetry with the key moment off-camera. The lanes' rubric documents should state the two certification paths explicitly; every future brief written from the one-liner will rebuild this confusion. (Record-keeping fix, lane-owned.)
- **Units discipline:** packages ≠ segments ≠ streams; "not among the certified" is not a negative label — the experiment's labels are the verdicts actually stored, nothing else.
- **Holdout hygiene (Gemini's Step 0):** before the holdout is used to judge any scorer, verify it is parent-stream-disjoint from the fit set; alternate tilings of a training stream in the holdout would manufacture a pass.
- **Operations fragility (Claude):** this floor lost ~9 hours this week to two dead scripts and has an empty coordinator chair. Any scorer is new machinery that can die silently; it ships with a watcher or it doesn't ship.

## The actionable set, sequenced

1. **Reject as designed:** image end-state filtering, length-outlier removal, CLIP-SARM import, DAgger. (Unanimous.)
2. **Build the telemetry-first triage** — stream-relative terminal gripper opening, active-vs-idle duration decomposition, integrity checks, observability tagging that is forbidden from penalizing record-only. Posts: judge-queue ordering + belt dead-air re-trim. Deterministic, zero-ML, covers 100% of the corpus including record-only.
3. **Run the retrospective experiment** on the 170 verdicts (stream-grouped; telemetry baseline vs. any learned scorer; kill test for visual scores on certified record-only; harm metrics co-primary). Holdout untouched until its stream-disjointness is verified. A "promising" result earns a shadow run, not a switch-on.
4. **Publish the capture standard + per-family task-definition cards** for new recordings (framing, gripper-open end hold, boundary ritual; opt-in macro-playbooks for cable/eye/tool; capture-only for block/ring). Publish metadata tiers (camera-checkable / record-only, strategy tags) in the Hugging Face collection instead of suppressing subsets.
5. **Adopt verdict-triggered re-record requests** as the correction mechanism.
6. **Guardrails, pre-committed, if any score ever goes live:** judges blind to scores; a protected record-only lane; a permanent random tail audit; queue-tail age and record-only share reported beside the certified-hours metric in Floor 1's daily reporting.
7. **Fix the rubric wording** (two certification paths stated explicitly) in the lane records.
