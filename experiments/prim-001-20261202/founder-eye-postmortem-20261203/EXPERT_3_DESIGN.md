# EXPERT 3 — Pilot design & training-data lens
## Postmortem: smooth re-solve pilot (2026-12-03), after the founder's own viewing

- **Lens:** pilot design and what the pilot's outputs are worth as training data. Solver mechanics and certification-rubric wording belong to the other experts; I cite them only where they change a design decision.
- **Sources read at the file:** `smooth-resolve-pilot-20261203/FOUNDER_REVIEW.md`, `PILOT_DESIGN.md`, `RESULTS.md`; `postmortem-panel-20261203/POSTMORTEM_1_CLAUDE.md` (PM1); `postmortem-panel-20261203/RECONCILIATION.md` (16 improvement items, disagreements D1–D8, founder decisions F1–F10).
- **Discipline:** no number below is introduced by me. Every quantity traces to a cited measurement or a founder decision; where a size must be chosen and the record does not derive it, it is flagged as a founder decision, not filled in.

---

## Findings (cited evidence)

**Finding 1 — The founder's eye is now a measured instrument, and it disagreed with the panel on the pilot's weakest-evidenced family.**
The panel certified 10/10, both legs, zero splits (PM1 §a.6). The founder then viewed the same packages and disputed **both cable packages**: cable A — "the jaws appear to still support the cable at the end instead of disengaging completely" (FOUNDER_REVIEW, 13:14 CT), which conflicts with the panel PASS under his own standing jaw-disengagement standard; cable AD — smooth, but "after seating the cable and disengaging, the jaws lift up and accidentally catch the cable which may count as fail after complete" (13:16 CT). He passed eye ×4 and block A/B2/AD (block B2D unreviewed). The disputes landed exactly where the record was already thinnest: cable A was "the thinnest-evidenced solution of the five on three independent channels (short tail, narrower visible release, telemetry-carried identity, unmeasurable dwell drift)" (PM1 §d.3), and its admission criterion (seated segments [24, 25]) rests on the replay record, not on video (RESULTS dwell table; RECONCILIATION C8, D2). Design fact: the one family whose certification could not be fully established from video is the one family the founder's eye caught. That is not a coincidence to note and move past; it is a measurement of where panel-only certification is weak.

**Finding 2 — The founder's first viewing question was a design failure, not a viewing failure.**
His reaction to eye AD and BD was to ask whether it was the same scene, and to state he "expected multiple different scenes" (FOUNDER_REVIEW, 13:08–13:09 CT). The 10 certified packages are 5 completers × (plain + dwell variant) across only 4 attempted scenes (PILOT_DESIGN §1; RESULTS headline). The dwell variant is a *treatment appended after the solution* (PILOT_DESIGN Amendment 2; dominance read on the pre-dwell stream) — it adds no new scene, no new motion, and no new smoothing evidence. Counting it as a package doubled the certified count while adding zero scene coverage. Package count was allowed to masquerade as pilot breadth.

**Finding 3 — Scene selection selected for record quality, and the record says so.**
Inclusion required (a) a trajectory in the package and (b) a baseline replay record reproducible on the seat stack (PILOT_DESIGN §1). PM1 §a "Not proved" 2: the pilot's scenes "are drawn from the best-documented tail of the corpus, and its success rates must not be projected onto the 103" — 19 of 103 certified packages carry no trajectory at all. The exclusions were honest and measured (ring: contact-episode convention undecided + 50 Hz route vs the pilot's 20 Hz stack; tool ep885: baseline not reproducible under the canonical harness; eye ep1643 + tool spec06: Tier G, every contact segment UNVERIFIABLE; PILOT_DESIGN §1), but the consequence stands: the pilot measured the smoother question only on scenes pre-screened to be measurable. A pilot designed this way cannot distinguish "the method works" from "the method works where the record is rich."

**Finding 4 — Two of five families contributed nothing.**
Ring and tool are entirely absent (PM1 §a.2; RECONCILIATION C9). The pilot's family coverage is block ×2, eye ×1, cable ×1 of the five task families. Any family-level claim from this pilot — including any corpus-construction claim for Tier-2 — rests on three families, one of which (cable) is now founder-disputed on both its packages.

**Finding 5 — The scene with the most design value produced no certified artifact.**
Block ep411 failed all three attempts (A dropped the cube mid-carry; B and B2 aborted on shoulder × cube_b grazes — RESULTS ep411 table) and is the consensus discriminating scene for the intelligent smoother (RECONCILIATION C4; PM1 §c: the two mechanical families failed there for opposite reasons — one removed time the task needed, the other removed path the task needed). Because it produced no completer, it produced no panel package and no founder viewing. The pilot's viewing/certification pipeline only ever sees completers — by construction, the most informative scene was invisible to both QC layers.

**Finding 6 — The founder caught a metric blind spot with his eye, in words, on a PASS.**
On block spec03 A he passed it but noted "still a long pause before the final stacking motion" (FOUNDER_REVIEW, 13:11 CT). The measured still-time for that stream is 3.50 s while the visible hold runs far longer — the exact-zero still-time predicate does not register a suspended carry as a hold (RECONCILIATION C6; PM1 §d.2). Training-data consequence, agreed by all three earlier postmortems: slices inherit the hold while the metric calls the solution smoother. The founder's note is the third independent eye (after both panel legs) to register the same defect the metric missed — evidence that eye review catches a class of defect that no current deterministic screen in this lane can.

**Finding 7 — Founder viewing happened after certification, as an epilogue, and still changed the record.**
The founder's sequence was certification → founder viewing → postmortem (RECONCILIATION header; FOUNDER_REVIEW timestamps 13:06–13:16 CT, after the ~12:13 CT panel). His stochastic-QC role already exists in the program (he randomly reviews panel verdicts). This pilot shows what that role yields when exercised on a full set rather than a sample: 2 of 10 packages disputed, both in the family the record flagged as thin. Post-certification viewing caught it this time; nothing in the design guaranteed it would be exercised before the packages were quoted as 10/10.

**Finding 8 — The pilot's real output is baselines, and the design of the next pilot must treat them that way.**
Per the founder's ~11:57 CT correction and RECONCILIATION C1, A/B/B2 are mechanical baselines only; the frontier-model smoother has never run. The next pilot is therefore not a scale-up of a proven method — it is the first test of the method, with unusually good baselines to beat (per-scene mechanical deltas filed, RECONCILIATION Item 13). Any next-pilot design that sizes itself like a confirmation run (many scenes, thin per-scene scrutiny) misreads what this pilot established.

---

## What we learned (pilot-design lessons)

1. **Package count is not coverage.** A treatment variant of a completer is evidence about the treatment, not about a new scene. Pilot breadth must be reported in scenes and families first, packages second — the founder's confusion at the viewing table is the receipt for getting this backwards.
2. **Inclusion criteria are a hypothesis.** Requiring a trajectory + a reproducible baseline record is necessary for a dominance read, but it silently restricts the pilot to the best-documented tail (19/103 excluded before the question is even asked). The next design must state, per family, what fraction of the family's certified corpus its scenes represent — or admit it cannot.
3. **The scenes a pilot excludes for record poverty are the scenes that predict corpus trouble.** Cable entered with the richest cable record available (spec19 chosen over spec17 for exactly that reason, PILOT_DESIGN §1) and still produced the only disputes. Record poverty is not a reason to look away; it is where certification disputes are manufactured.
4. **Failure scenes must be first-class pilot citizens.** ep411 carried the pilot's discriminating power and got zero QC visibility because the pipeline only packages completers. A design that routes only successes to judges and founder trains everyone to equate "certified" with "the method works."
5. **Founder QC is a detection layer with a measured hit, not a courtesy step.** On this pilot it was the only layer that disputed anything, and it disputed exactly the packages the telemetry record could not independently support. In pipeline-design terms: founder viewing belongs where its detection power is highest — on thin-record packages and on any package whose admission criterion is not video-establishable — and its placement relative to certification is a design variable, not a fixed epilogue.
6. **A pilot that ends with the founder asking "same scene?" has under-communicated its own design.** Scene/variant structure must be legible at the viewing surface itself (labels naming scene, variant, and treatment), because the founder's verdicts are only interpretable against what he believes he is looking at.

---

## Next-pilot design (numbered, concrete)

**D-1. Solver first, pilot second — no scene runs before the method gate.**
Adopt RECONCILIATION Items 1–2 unchanged as preconditions: the callable frontier-model smoothing loop exists and is smoked (hint submitted as candidate reproduces the certified read), and the pre-registration carries the method-of-record gate checked by a non-author. The next pilot's track is `AI_SOLVER_SKILL`; the mechanical A/B/B2 results enter only as filed baselines to beat (Item 13 lineage). If the loop cannot be invoked, the pilot files "solver absent" and stops — it does not degrade into another mechanical run.

**D-2. ep411 is the pilot's first and gating scene.**
Run block ep411 first, alone, as the falsifier (RECONCILIATION Item 3 / Probe N staging; C4 consensus): telemetry-and-trajectory hint only, no notes/traces/history layers, attempt bound as pre-registered there. Rationale in design terms: it is the only scene where both baseline families failed for opposite, diagnosed reasons, and the only one whose baseline reproduced exactly under the canonical enforce route. If the frontier smoother cannot produce a completing, mechanism-distinct stream on ep411, the pilot reports that and stops before spending on breadth. No other scene's result can substitute for this one.

**D-3. Scene set: the four pilot scenes, re-run scene-for-scene — breadth comes from a held-out phase, not from swapping scenes.**
After D-2, run eye spec00, block spec03, cable spec19 with the frontier smoother, reported against both the certified baseline and the best mechanical candidate per scene (RECONCILIATION Item 4). Scene-for-scene continuity is what makes the mechanical baselines usable as controls. Breadth/generalization is tested separately in a held-out phase: cable spec17 (already first in line per PILOT_DESIGN §1) plus one further scene drawn from a family already covered, selected by the same inclusion criteria with the selection logged. Held-out scene count beyond that is a founder decision (see Open Questions) — the record derives no number, and I invent none.

**D-4. Family coverage: ring and tool enter only through their predecessor decisions — never as filler.**
Ring enters when the contact-episode convention is decided as its own predecessor task (RECONCILIATION Item 9; C9) and its 50 Hz route mismatch is resolved or explicitly carried. Tool enters when a tool scene has a baseline reproducible under the canonical harness (ep885's blocker, PILOT_DESIGN §1) or a Tier-G record is upgraded to carry the channels verification needs. Until then the pilot states its family coverage as 3 of 5 in every headline — the absence is reported, not padded over with extra block/eye scenes.

**D-5. Dwell is one package with two segments, not two packages.**
Each completer is filed as a single package containing (i) the solution segment and (ii) the dwell segment, with the dwell reported as a treatment report (drift, grip qpos vs parent, contact-free tail) outside the success numerator (RECONCILIATION Item 7(iv)). The certified count is then a count of solutions. This removes the variant-multiplication defect (Finding 2) at the filing layer, where it occurred. Dwell length stays the measured 12-frame proxy, tagged `PROXY_PENDING_NAVIGATOR_MEASUREMENT` until Navigator wait time is measured (Item 16) — the next pilot does not re-derive it from a new pool, and does not quote it as the ruled quantity.

**D-6. Founder viewing moves before certification closes — in two passes.**
- *Pass 1 (pre-panel, thin-record priority):* before the panel convenes, the founder views every package whose admission criterion is not establishable from video alone, plus every package from a family whose record channel is flagged thin (this pilot: cable-class). His verdicts are recorded as founder-QC reads in the package, so the panel judges with the dispute already visible rather than discovering it afterward.
- *Pass 2 (post-panel, stochastic QC as standing):* the founder's random-sample review of panel verdicts continues as his standing role, unchanged.
This ordering costs the founder viewing time only where detection power is proven (Finding 1, Lesson 5) and keeps panel certification as the gate for everything else. It does not make founder viewing a universal pre-gate — his time is the scarcest resource in the pipeline, and the pilot's evidence supports targeting, not blanket review.

**D-7. Failure streams enter the viewing and judging queue as labeled negative controls.**
ep411's three failed streams (and any next-pilot failures) are packaged through the same rubric, blind and mixed with completers (RECONCILIATION Item 7(v)), and included in the founder's Pass-1 viewing set for their scene. A rubric — or a founder — that passes a stream the engine left unstacked is a detected defect in the QC layer itself. "Certified" counts never include them; their role is calibration of the judges.

**D-8. Every package is self-labeling at the viewing surface.**
Package and clip labels state: scene ID, family, variant mechanism, treatment (dwell segment present/absent), baseline it is compared against, and route of record (including the spec03-class D2 abort record in the verdict header, per Item 7(vi)). The founder should never have to ask "same scene?" — the answer is on the label. Verdicts are logged against these labels in a founder-review file, as this pilot's FOUNDER_REVIEW.md did after the fact; next pilot, the file is created with the queue, not after viewing.

**D-9. Scene-selection transparency: publish the denominator.**
The pre-registration lists, per family, how many certified packages exist, how many carry a trajectory, how many pass the inclusion criteria, and which were drawn — the 19/103 figure and its per-family split on the page. Success rates are quoted only against that denominator. This is the design-level fix for Finding 3: selection bias cannot be eliminated at pilot scale, but it can be made impossible to forget.

**D-10. Acceptance is the reconciled conjunct, with screens re-roled.**
Completion (route of record) ∧ dominance ∧ strictly-shorter duration, duration as simulated physics time on the pre-dwell stream, trade-off category preserved and panel/founder-routed (RECONCILIATION Items 5–6; founder decisions F1–F3 still govern scope). Deterministic screens prioritize and route failures to intelligent-eye review; they never finally condemn (founder ruling 2026-12-03 ~12:28–12:31 CT). The caught-imperfect still-time predicate is revised or dual-reported before the pilot runs, not after the founder spots the hold again.

**D-11. "Done" for the next pilot means all of the following, filed:**
1. ep411 gate result filed either way (completing mechanism-distinct stream, or a falsification report) — the pilot is not "done" while its discriminating scene is unattempted.
2. Every attempted scene has a per-scene read against both baselines (certified + best mechanical), including failures, with negative controls judged.
3. Every completer package carries: panel verdict under the revised rubric, founder Pass-1 verdict where D-6 applies, and any element the video cannot establish marked INDETERMINATE rather than passed by proxy (cable-class elements first).
4. Zero unresolved certification disputes at close: any founder/panel disagreement is either adjudicated on the record or the package is carried as disputed in every count that quotes it. A pilot that closes with "10/10" while two packages are founder-disputed is, by this pilot's own evidence, not done.
5. The skill-accumulation read is filed: scene sequence, skill-artifact version/hash per run, attempts-to-first-completion per scene, and the cold-transfer read if run — so "the skill improved" is a claim about a record, not an impression (subject to F8's seed/repetition ruling).
6. Corpus disposition per completer is stated (sliced/tagged/held, per RECONCILIATION Item 14) — no solution silently crosses into training data on a telemetry read.

---

## Open questions for the founder

1. **Founder viewing placement (D-6):** adopt the targeted pre-panel Pass 1 (thin-record and non-video-establishable packages only), keep viewing purely post-certification as stochastic QC, or extend Pass 1 to all packages? The pilot's evidence supports targeted; the cost of the blanket version is your viewing time on every package.
2. **Held-out phase size (D-3):** how many held-out scenes, and from which families, once the four-scene core completes? No derivation exists in the record; cable spec17 is queued first by PILOT_DESIGN §1, the rest is your call.
3. **Cable criterion (carried F6):** is the visual proxy (seated appearance, jaw clear) the admission criterion for cable — recorded as a criterion change — or does seated [24, 25] stand with the video element INDETERMINATE? Both disputed packages hang on this, and so does every future cable certification.
4. **Duration-rule scope (carried F1–F3):** the next pilot's pre-registration needs your scope ruling (universal definition vs legacy-baseline gate vs reporting column) plus the baseline-tail and dwell-boundary items before acceptance can be written.
5. **Repetition/seed policy (carried F8):** without one, no "skill improved" claim can be filed from the next pilot. What policy — or do we file runs without improvement claims until one exists?
6. **Attempt budget and model roster (carried F9/F10):** Probe N carries its own bound; the comparative phase's budget and the model(s) for the smoother and the cold-transfer read are yours to set in pre-registration.
7. **Block B2D:** still unreviewed by you. View it before the next pilot's design is finalized, or carry it as unreviewed in the record? (Its parent B2 was your "smoother, less pause" pick of the block pair — the dwell segment is the only new evidence in it.)
