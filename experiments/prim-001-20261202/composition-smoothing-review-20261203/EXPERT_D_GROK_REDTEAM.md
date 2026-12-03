# EXPERT D — Grok Build, adversarial red-team / falsification lens

**Source:** Grok Build CLI v1.0.92 (b06756fd6256) [stable], run on the DGX Spark
(spark-9045, user openclaw) on 2026-12-03 ~08:24–08:31 CT.
**Role:** ADVISORY consultation only. Grok is excluded as a certifying/judging leg until
2026-12-23; advisory consultation is explicitly permitted by founder ruling.
**Lens:** adversarial red-team / falsification — a new lens, not used for the prior
opinions (A: robotics/physics; B: ML training-data).

**Exact invocation (on the DGX):**

```
cd ~/muse-work/grok-redteam-20261203
nohup grok --prompt-file brief.md --output-format plain --disable-web-search \
  --no-subagents --permission-mode dontAsk > grok_out.txt 2> grok_err.log &
```

(A first attempt with `grok -p --prompt-file …` failed immediately — the CLI rejects
`--single` combined with `--prompt-file`; the corrected invocation above was used.)

**DGX artifacts:** brief at `~/muse-work/grok-redteam-20261203/brief.md` (transferred
verbatim from this VM; also kept locally as `GROK_BRIEF.md` beside this file); raw
stdout at `~/muse-work/grok-redteam-20261203/grok_out.txt` (20,363 bytes); stderr log
`~/muse-work/grok-redteam-20261203/grok_err.log` (empty).

**The opinion below is Grok's output, verbatim.**

---

The composition-smoothing stage should be rejected. The pilot shows missing records, an unfinished contact spec, and a blind gate. It does not show seam gaps between good primitives, and the proposed finder would paper over those defects.

## 1. Strongest case against the step

The stage tests the wrong object, with a repair the program has already forbidden.

A primitive cut from one certified solution, with no internal deletions, is a partition of a trajectory that already passed replay and the two-judge panel. Concatenating those cuts recreates that same trajectory, minus whatever the segment gate dropped or could not judge. Where successive kept segments are adjacent in the original record, there is no physical gap for a solution finder to close. Where they are not adjacent, the hole is an excluded span or an unverifiable span. Filling it is either putting rejected motion back, or authoring new motion across a hole the record could not support. The first undoes the gate. The second is stitching, which the founder ruling forbids, whether or not a later panel likes the video.

The corpus plan already requires a new smooth solution by search under the physics engine and the measured SO-101 limits, before segmentation. Post-slice "composition smoothing" is a second smoothness pass aimed at defects measured on the old certified solutions. Those old solutions are not the artifact this stage would receive. The pilot never ran on a re-solved smooth solution, so it cannot show that re-solving leaves seams.

The stage's own success words are not operational. "No jitter, big pauses, backtracking" has no recorded derivation in this brief. Phase durations were measured — median 2.5 s; close 1.4 s, lift 2.44 s, release 2.64 s, carry 6.5 s; cable steer ~22 s; tool insert ~38 s — and the brief states that no absolute duration cap is adopted and that budgets are relative. An undefined smoothness bar will be filled by invented numbers. Under the constraint you set, that bar is a defect.

"Uninterruptible" contradicts the runtime architecture in the brief. The navigator's job is to stop at subgoal boundaries and release the next primitive only after the end-state predicate holds. The driver is memoryless and emits no stop. A stage that rewards one uninterruptible solution certifies the property the deployed system is built to break.

The scale-up story (10 → 103) is already answered by a census, and the answer is not "seams." Nineteen of the 103 certified packages carry no trajectory, so slicing cannot start. Upper bound on packages a composer could even see: 103 − 19 = 84, and only if every remaining package is actually complete. The pilot shows they are not.

## 2. How the stage can harm the corpus

**False confidence.** A panel pass on a recomposed full-scene video is a weaker instrument than the segment gate (contact transition occurred, end-state predicate held, single contact attempt) plus raw telemetry. The eye-spec lift-off was a detector artifact: a 2×10⁻⁵ m z-rest band fired ~23 frames before true lift-off, and only the independent verifier on the raw replay caught it. A finder that "closes" that boundary removes the symptom and retires the only check that worked. Scaling on a green composition light would mean "a smooth movie passed judges," which the parent certification already meant.

**Evidence substitution.** Sixteen of 66 segments are unverifiable because the package has no object/contact channel, including 9 of 13 segments of one cable pick. Two of the ten picks are in that class. The panel watches three-camera video. It cannot see a missing channel. Finder-authored bridge frames would enter under a certified solution's label without their own replay provenance. One tool package's replay covers only frames 0–757 of 990, records no release, and leaves the final ~34 s unslicable. Composing a "complete" solution there manufactures a release the record does not contain.

**Wasted compute.** Whole-scene re-solving and a two-judge panel are already mandatory before slicing. This stage pays that cost again to reconstruct a partition. The failures that actually block scale-up — no trajectory, truncated replay, absent contact channel — are countable now, with no finder.

**Perverse selection.** The gate kept ring spans with 501 and 687 direction reversals at path efficiencies 0.100 and 0.076. It does not judge internal motion. A smoothness stage either rewrites those interiors (replacing certified arm motion; realism loses) or rejects them (a new acceptance rule with no derivation). Ring flicker contacts of 0.48 s and 0.56 s were sliced as their own spans and gate-excluded, and there is still no contact-episode convention. Bridging across them teaches a continuous success where the gate saw a touch. Long measured phases — carry median 6.5 s, cable steer ~22 s, tool insert ~38 s — are what an undefined "big pause" rule will treat as defects. Cable and tool are two of the five federated families. Dropping or rewriting them because their telemetry is poor, or because their phases are long, changes the S1-K25-QA training mix. A single "best" FL recipe then has no unsmoothed control, so a cleaner loss can coexist with worse scope binding.

**Scope binding.** The diagnosis you are trying to escape is that dataset-word fragments trigger whole-episode routines. An artifact whose admission test is "these slices form one continuous uninterruptible solution" puts the episode back in the success criterion. The canonical label is verb + generic referent + observable end-state predicate, on a short segment. The stage's product is a full solution.

**Holdout.** About 10% of scenes are locked, stratified and lineage-group-aware, before any re-solving. This brief does not say the finder is forbidden from those scenes or from being tuned on them. A compose/re-solve loop is re-solving. Running it on holdout, or choosing finder behavior from holdout panel results, burns the lock. The exact holdout count is not in this brief.

## 3. Cheapest decisive experiment

Do not build a finder. Use the pilot's 66 segments, their source telemetry, and the existing replay path. Spend the two-judge panel only if a replay is not the already-certified video.

For each of the 10 pilot packages, mark every segment kept (48), excluded (2), or unverifiable (16).

Build two concatenations from original recorded states only. No interpolation, no timestep rewrite, no new frames.

- **A, kept-only.** In time order, place each kept segment's original states end to end. Leave a marked hole where an excluded or unverifiable segment sat. Do not fill the hole.
- **B, control.** Concatenate every segment, including excluded and unverifiable. This should rebuild the sliced original timeline if the slicer only partitioned.

At every junction, measure only quantities the telemetry already stores. This brief does not say velocity is recorded; if it is absent, do not infer it. Record frame gap, joint-position delta between the last recorded state of segment *i* and the first of segment *i+1*, and the class of the span that occupied that gap (kept-adjacent, excluded, unverifiable, or truncated). Compare each kept-kept delta to frame-to-frame deltas inside kept segments of the same package. That comparison is the continuity test. There is no absolute millimeter threshold in the evidence, so do not adopt one.

Replay B. If it matches the certified solution, do not re-panel it. Replay A only to see whether the video differs solely by the holes you already marked.

In parallel, a table on all 103 packages: trajectory present or absent, replay frame coverage versus solution length, object/contact channel present or absent. The pilot already implies this table will be ugly. Count it before anyone re-solves.

**Result that kills the stage.** Kept-kept junctions are no larger, in the telemetry's own frame-to-frame sense, than interior steps of the same kept segments, and every large hole lines up with an excluded span, an unverifiable span, the missing contact channel, or the truncated tool replay (frames 0–757 of 990). Then the "gaps" are the data-quality events already found. A finder would be synthesizing across rejects and blanks. Stop.

**Result that would leave a narrower bug, still not this stage.** Kept-kept junctions that the slicer claims are contiguous jumps more than the interior of kept segments, on packages that do have contact telemetry. That is a slicer bug or an original-record break. Fix the slicer or reject the package. Do not add a seam author.

The 10-pick draw may overlap the future holdout. This brief does not say. Run the audit only on the already-sliced pilot packages, and do not re-solve anything.

## 4. Pre-registered kill conditions

Kill the stage outright if any of these appear. No new numeric cutoff is declared here; the comparisons use the pilot's own records.

1. Kept-kept seams on the pilot are continuous once excluded and unverifiable spans are accounted for. The finder has no job except to invent motion the gate rejected or could not see.
2. Any seam is closed by motion that is not part of one whole-scene physics-engine solution. A later panel pass does not redeem it. That includes one "small" local bridge.
3. A panel-passed composition contains any span that was excluded or unverifiable under the segment gate, or any release the replay never recorded (the tool package's missing ending is the template).
4. A solution that was already certified, and whose kept segments are frame-contiguous, is sent back for jitter, pause, or backtracking. The stage has applied an underived aesthetic. The kept ring spans at 501 and 687 reversals are the canaries: rewriting or dropping them under this stage is a kill.
5. Family survival tracks telemetry richness or short phase duration. Cable (contact fraction 0.959 inside a phase named "retreat"; 9 of 13 segments unverifiable on one pick) or tool (insert ~38 s; truncated replay) dies while block-like short phases survive, without a seam discontinuity on the rich packages.
6. The known eye-spec false lift-off (2×10⁻⁵ m band, ~23 frames early) is "fixed" by bridging, while the slicer's cut stays on the detector frame instead of the verifier's frame.
7. A contact-episode rule for ring flicker (measured episodes 0.48 s and 0.56 s) is still absent, and the stage ships anyway. Boundaries are not yet defined; composing them is premature.
8. Holdout scenes are composed, re-solved, or used to choose finder behavior.
9. The stage edits the interior of gate-kept segments. That is a new solver wearing this step's name. Whole-scene re-solve is already pipeline step (1).
10. A later wording-ladder on this corpus shows more whole-episode routine triggering than per-primitive cuts from the same solutions with no composition pass. Directional kill. This brief gives no ladder threshold, and none should be invented.
11. Operational criteria appear that require rest at boundaries, an absolute duration cap, or a minimum path efficiency, without a measurement or a recorded founder decision beside the number.

## 5. Data quality is being treated as composition

The composability failure this stage imagines would be: two successive primitives, each internally verified against telemetry, whose recorded end state does not meet the next primitive's recorded start, on a package that has a full trajectory and a contact channel. The pilot does not report one of those.

What it reports, and what a composer would do with each:

- **No measurement.** Two picks have no object/contact channel. Sixteen of 66 segments are unverifiable, not failed. Nine of 13 segments of one cable pick are in that class. Nineteen of 103 packages have no trajectory. One tool replay stops at frame 757 of 990, with no release and ~34 s missing. A finder cannot compose evidence that was never captured. It can only skip the package or write a story.
- **The cut definition is open.** Ring jaw contact flickered for 0.48 s and 0.56 s and was sliced as its own span, then excluded as a touch. No contact-episode convention exists. That is a spec hole at the boundary, not a gap in the motion.
- **The phase names are a template.** One cable package shows jaw–cable contact for a measured fraction 0.959 of the phase named "retreat." The two cable picks share a phase segmentation while their joint trajectories differ. Seams taken from those names compose the template. They do not compose contact events.
- **The gate cannot see messiness inside a span.** Kept ring motion at path efficiencies 0.100 and 0.076, with 501 and 687 reversals, already satisfied the gate. Smoothness is a different problem, and it belongs to the whole-scene re-solve you already required, or it is out of scope. It is not a seam.
- **The boundary detector is wrong.** The eye-spec lift-off cut is an instrument error. The composition loop does not include the independent raw-replay check that caught it.

Slicing a continuous solution into contiguous pieces does not create a composition problem. Dropping unverifiable pieces and asking a finder to heal the drop does.

## 6. Verdict

Reject the stage. Do not build a solution finder, do not close seams, and do not make "uninterruptible smoothness" an admission test. The pilot's load-bearing facts are incomplete records (19 of 103 with no trajectory; replay frames 0–757 of 990; 16 of 66 segments unverifiable), an unadopted flicker rule, a shared cable phase template that does not match contact (fraction 0.959 inside "retreat"), a segment gate that ignores internal motion, and one detector bug caught only outside the slicer. None of those are healed by recomposing kept slices, and the repair the founder described — a finder closing gaps — is stitching under a new label, aimed at old solutions, downstream of a whole-scene re-solve the pipeline already demands. Before any scale-up, census the 103, decide the contact-episode spec, correct the lift-off detector, and assert inside the slicer that a cut is emitted only when telemetry shows the boundary you claim. Fail closed: if the assert fails, the package does not enter. It is not patched. Real composability, later, is navigator-gated execution of one primitive at a time on locked holdout scenes. Reassembling one trajectory cannot show that, and this brief contains no such run.

## Prior opinions

I agree with the substance of (i) and (ii), and I agree with where (iv) puts the check. I reject their verdict label, I reject terminal hold frames, and I treat their rest-to-rest argument as only partly supported.

**Agree.** Reassembling primitives cut from one trajectory is not a composability test. It re-tests the solver and the slicer. If the cuts are a true partition, the test is vacuous. If the gate dropped spans, the test stops being vacuous and becomes harmful, because the only remaining work is to invent the drop. Their phrase "near-vacuous" is slightly soft: vacuous on the honest cuts, harmful on the others, informative in neither case. Local seam patching is stitching. A bridge that inherits a certified label has no provenance. A failed seam invalidates the package. The already-required whole-scene re-solve is the only legal way back, and it is a prior pipeline step, not this stage. A seam contract is a fail-closed check, not a smoother. Training targets stay one primitive, one subgoal, ending at the boundary. Continuity between primitives belongs to the navigator. Baking a full solution inside the sample rebuilds scope binding.

**Disagree.**

Their "adopt with changes" is the wrong verdict. The changes delete the finder, delete local repair, delete rest-to-rest, move the contract out of the stage, and forbid continuity inside the sample. What remains is a slicer assert plus the re-solve you already specified. That is a rejection. Calling it adoption gives a quotable approval for a stage that should not exist.

"Before slicing" is the wrong time for a contract between primitive N and primitive N+1. Those primitives do not exist yet. The legal check is during boundary admission: candidate cut, predicate holds on the telemetry, end state of the left piece is the start state of the right piece, otherwise emit nothing. On a single trajectory with no deletions, that equality is true by the cut. It becomes evidence about the canonical language only when labels are checked against predicates. It becomes evidence about cross-scene composability only in chained execution. It is not a composition stage.

Rest-to-rest should not be adopted, but not for the reason they gave. This brief reports phase durations, not boundary velocities. Short medians (close 1.4 s, lift 2.44 s, release 2.64 s) do not show that contact boundaries are in motion. A short phase can still end at rest; the record here does not say. The clean objection is the one your constraint already states: rest-to-rest is an underived extra rule, and forcing a dwell would change the corpus that was actually measured, including carry at 6.5 s and the long tails at ~22 s and ~38 s. Do not claim the kinematics contradict it until velocity at the cuts is measured.

Terminal hold frames are the same idea in training-sample clothing, and they contradict the experts' own rejection of forced rests. A hold is synthesized dwell at the cut. No measurement or founder decision in this brief specifies it. If the arm was moving at the boundary, duplicated frames are a velocity lie, and they are not a physics-engine re-solve. The driver is forbidden to emit a stop; termination is external. A sample that always ends in a dwell teaches "completion looks like stopped," which replaces the observable end-state predicate with a settle. The sample should end on the frames where the predicate holds, and then stop, with no padded tail.

**What both missed.**

The marginal value of this stage is ~0 because pipeline step (1) has not been done on these packages. The pilot sliced old certified solutions. Messy interiors, flicker, and truncated replays are properties of that old record. Adding a post-slice composer, tuned on those defects, assumes the pre-slice re-solve failed before it has run.

They underweighted the census. The next decision is not how to reshape the composer. It is that a composer cannot see 19 of 103 packages at all, cannot verify 16 of 66 pilot segments, and cannot finish the tool replay that dies at frame 757 of 990. "Adopt with changes" still adopts a stage. The scale-up gate is a data census and an instrument fix.

They did not kill undefined smoothness. "No jitter, big pauses, backtracking" will become numbers unless someone forbids that explicitly. The kept efficiencies 0.100 and 0.076 are the proof the current gate will not stop it. They also did not say the two-judge video panel is blind to the real failure mode: a missing contact channel is invisible in the movie, which is why the verifier had to leave the slicing pipeline to catch a 2×10⁻⁵ m band error.

They did not treat the contact spec as a blocker. Ring flicker has no episode convention. Cable "retreat" is in contact for a measured fraction 0.959, and the two cable picks share a phase segmentation across different joint trajectories. Any seam checklist, wherever you house it, certifies a template until cuts are defined from measured contact. Relocating the checklist does not fix that.

They did not follow selection pressure into the federation. Five clients, one family each, and training runs only S1-K25-QA. Cable and tool are the families the pilot cannot verify or cannot fully replay. A composer that drops or rewrites them changes that single recipe's mix with no paired unsmoothed run. They also did not bind the stage to the holdout ruling. Chained-mode evaluation on locked holdout scenes is the right later test of composability, and it is not a cheap falsifier of this stage. The cheap falsifier is the no-finder concatenation audit on the 66 segments that already exist. They skipped it, and it is the experiment that can kill the stage before anyone builds it.

They did not take the founder's word "uninterruptible" as an architecture break. Even a declawed version of this stage has to delete that requirement. The navigator exists to interrupt. A corpus step that punishes interruption trains against the system you described.
