# Addendum — Expert 1 reaction to the founder's duration ruling ("smoother means shorter")

**Reviewer:** Expert 1 seat — a **Muse subagent session (Muse, Muse Wonder)**,
fresh context, reacting as the Expert 1 seat to the ruling below. **Blind to
Experts 2 and 3's reactions** — I have not read them and do not know whether
they exist yet.
**Date:** 2026-12-03 (in response to the founder ruling of 2026-12-03 ~12:06 CT).
**Scope:** read-only review; this file is the only output.
**Evidence base, read fresh for this addendum:** `EXPERT_1_CLAUDE.md` (the
Expert 1 opinion of record, whose §(d) F3 flagged the slow-crawl hole and
deliberately left the fix to the founder/panel) and
`smooth-resolve-pilot-20261203/RESULTS.md` (all frame counts and outcomes
quoted below are from its tables).
**Standing directive observed:** no invented thresholds, bands, or numbers.
Every quantity below is a measurement from RESULTS.md, a representability
fact of the 20 Hz stream, or the founder's ruling itself. Where a quantity
would be needed and does not exist, I flag it as a GAP.

---

## The ruling, restated operationally

A candidate counts as *smoother* than its scene's certified baseline only if
it (i) completes the task under the route of record, (ii) dominates on
reversals / still-time / path efficiency (the Expert A §4.1 test the pilot
adopted), **and** (iii) its solution duration is **strictly shorter** than the
baseline's own duration. Duration is read on the solution stream, excluding
the ruled +0.60 s terminal dwell. This supersedes PILOT_DESIGN §3's "duration
is reported descriptively; it is not an acceptance metric."

## Verdict in one paragraph

**The ruling holds up, and it does close the hole I flagged — by the cheapest
sound mechanism available: it makes the baseline's own duration the bar, so
it introduces no invented constant.** The slow crawl I described in F3
(dominate all three kin_measures while total duration grows) is now
impossible *as a dominance claim*, because the crawl's defining move —
trading time for metric smoothness — violates conjunct (iii) directly. The
costs are real but bounded, and they land in places the existing machinery
already has categories for: lean-baseline scenes where a genuinely smoother
solution may not be shorter (those candidates become trade-offs, not
failures — provided the trade-off category is preserved, see §4), and a new
rushing pressure that pushes against exactly the load-bearing settles the
ep411 drop exposed (mitigated, not eliminated, by the completion conjunct and
physics enforcement, see §3). One scope caution matters most for the long
run: the ruling encodes an empirical property of *this* corpus — its
certified baselines are exploration-bloated — and that property decays as
smoothed solutions become the next generation's baselines (§6).

## 1. Does it close the slow-crawl hole?

Yes, the hole as specified. F3's crawl worked because the three kin_measures
are all improvable by slowing down: never-exactly-zero joint steps yield zero
still-time, a continuous arc yields few reversals and high path efficiency,
and duration — the one quantity that would expose the trade — was descriptive
only. Under the ruling, any candidate whose duration is ≥ the baseline's
cannot be claimed as smoother, whatever its metrics say. The crawl is not
merely discouraged; it is definitionally excluded.

Two honest qualifications:

- **The hole is closed at the claim level, not the behaviour level.** A
  candidate could still be *locally* crawl-like — dawdling through a hard
  span while rushing elsewhere to net a shorter total. Conjuncts (ii)+(iii)
  both pass such a stream. Whether it is "really smoother" remains, as it was
  before the ruling, a judgment the two-judge panel makes from video; the
  ruling removes the case where the *metrics alone* would have certified a
  slower solution as smoother. That was the dangerous case, because metrics
  are what the accumulating skill (see §7) learns from.
- **The ruling does not disturb any filed result.** All 5 mechanical
  completers already satisfy conjunct (iii) against their baselines
  (RESULTS.md frame counts: eye A 642<695, eye B 565<695, spec03 A 461<2024,
  spec03 B2 377<2024, cable A 277<1002). The bar the intelligent smoother
  must beat in the next pilot — the mechanical frontier — is therefore
  unchanged by the ruling on these four scenes. The ruling binds the future,
  not the record.

## 2. Why the form of the bar is sound

The bar is *the baseline's own duration, strictly less* — a comparison
against a measured artifact of the same scene, in the same spirit as §4.1
dominance (which also compares only against the scene's own baseline and
contains no absolute constants). No threshold had to be derived, because none
was introduced. This is the correct way to close F3: my opinion declined to
supply a number, the panel-arbitration remedy I offered instead was weaker
(it left the metric claim standing and asked humans to override it case by
case), and the founder's definitional fix is stronger than both — it
prevents the bad claim from being *statable*, rather than policing it after
the fact.

**Strictly-shorter vs shorter-or-equal:** strict is the right form, and the
founder's wording ("if they're the same or longer, they're not really
smoother") is doing real work. Under shorter-or-equal, a grey zone opens: a
candidate could hold duration exactly constant while converting still runs
into slow motion — still-time falls, duration unchanged, and the stream is a
crawl redistributed rather than a solution improved. Strict inequality
forecloses that zone at no cost on this corpus (no filed completer sits at
equality). Note what "strictly" means at the record's granularity: streams
are 20 Hz (PILOT_DESIGN §1), so the smallest satisfiable margin is one frame
= 0.05 s. That is a representability fact, not a threshold — but it does
create the degenerate satisfier of §5, first bullet.

## 3. The cost: rushing pressure against load-bearing settles

This is the ruling's sharpest edge, and the pilot's own record names it.
ep411 Attempt A removed the hint's pauses and dropped the cube mid-carry:
the pauses were load-bearing (RESULTS.md). Duration pressure is, in effect,
an instruction to go looking for time — and the largest time deposits in
these streams are still runs, some fraction of which are physics settles.
Before the ruling, keeping an ambiguous settle cost a candidate some
still-time and possibly its dominance; my F2 guardrail (asymmetric default:
when in doubt, keep the settle) was cheap to follow. After the ruling,
keeping settles can cost the candidate its *smoother* status outright if
duration lands at or above baseline — even when it completes and dominates
all three metrics. The incentive gradient now points, measurably, toward
gambling on settle removal.

Why I judge this cost acceptable rather than a defect in the ruling:

- **Completion remains a conjunct, and physics remains the arbiter.** A
  rushed carry that drops the cube is not a smoother solution under any
  reading — it is a failed attempt, recorded as one (the pilot's K2). The
  ruling cannot convert a drop into a win; it can only increase the number
  of dropped attempts the smoother files on its way. Attempt budget, not
  solution quality, is what rushing spends.
- **The failure is legible.** A settle-removal gamble settles itself in the
  execution record (jaw contact lost, frame, span), and under the Expert 1
  design those become negative cases the skill reads. The ep411 A attempt is
  already exactly such a case.
- **The pressure is not new in kind.** Still-time was already a dominance
  metric; the ruling adds duration as a second, correlated pressure in the
  same direction. It steepens an existing gradient rather than creating a
  perverse new one.

One genuine hazard to name: on scenes read by the mirror/final-state route
(spec03's route of record, per the RESULTS.md route note), completion is
read from the settled final state while micrometre-scale grazes are reported
alongside rather than aborting. Duration pressure pushes candidates toward
the enforcement boundary generally; on mirror-route scenes the boundary is
softer, so the temptation to accept a faster, grazing candidate as a
"smoother" win is higher. The panel — which sees the spec03 packages with
their route note — is the control. I flag it; I do not propose a graze
number, because none exists in the record to derive one from (GAP, same as
the corridor band flagged in my main opinion).

## 4. Interaction with load-bearing settles and the trade-off category

The ruling changes what a completing, metric-dominating, not-shorter
candidate *is*: previously a dominance claim with a duration caveat for the
panel; now, by definition, **not smoother** — it falls into the trade-off
category the adopted acceptance rule already maintains ("a candidate that
completes the task but is worse on any one metric is a trade-off, recorded
as such"). Duration is now effectively a fourth axis on which a candidate
can be "worse" (or here, not-better) and land in trade-off.

This makes preserving the trade-off category **load-bearing for the
program**, in a way it wasn't before: it is now the only home for
genuinely-better-motion solutions on lean baselines (§6). If trade-offs are
recorded, panel-reviewed, and eligible to become training corpus through the
usual certified route, the ruling costs those solutions a label, not their
existence. If the program ever collapses trade-off into failure, the ruling
will silently delete a real class of improvements. The next pilot's
pre-registration should state the trade-off disposition explicitly — that
is a wording requirement, not a number.

## 5. Edge cases and remaining gaming surface

- **The one-frame satisfier.** A candidate identical to a dominating
  candidate plus one fewer frame (drop a single held frame anywhere) meets
  conjunct (iii) with a 0.05 s margin. On a bloated baseline this is
  harmless noise around a real win. On a lean baseline it invites
  minimal-edit "wins": shave one frame, keep metrics equal-or-better,
  claim smoother. The dominance conjuncts still require the three metrics
  to be no worse, so the claim is never *false* — but the case library
  could accumulate trivially-shorter cases that teach the skill almost
  nothing (see §7). Mitigation is record discipline, not a margin: cases
  already report frames for both streams, so a reader can see the margin's
  size. I do not propose a minimum margin; any such number would be
  invented.
- **Baseline shopping.** The comparison is only ever against the scene's own
  certified baseline, so there is no cross-scene shopping. Within a scene,
  if multiple certified solutions exist, *which* is the baseline of record
  decides how hard conjunct (iii) bites (a 2024-frame baseline vs a leaner
  certified sibling). The pilot fixed one baseline per scene in
  PILOT_DESIGN §1; the next design should keep that discipline and name the
  baseline of record per scene before runs — a bookkeeping requirement,
  already the pilot's practice.
- **Dwell-boundary classification.** What counts as "solution stream" vs
  appended dwell is an authoring convention (the D-variants append the
  parent's own final command for 12 frames, per Amendment 2 as executed).
  A candidate author could in principle end the "solution" early and let
  the dwell carry a slow final settle — but the completion read for
  D-variants runs *through* the dwell and the dwell repeats the final
  command verbatim, so the object must already be in its end state, with the
  required grip state, before the dwell begins. The convention as executed
  does not leave room to hide task work inside the dwell. See §6 for the
  one direction in which this could change.

## 6. The dwell exclusion — sound, with one scoped warning

Excluding the +0.60 s terminal dwell from the duration read is **sound**,
for the reason the dwell ruling itself gives: the dwell is a uniform,
separately-ruled treatment appended *after* the solution (its length
derived from the pooled still-run distribution of the certified hints —
median 12 frames, RESULTS.md dwell section — not chosen per candidate). It
is identical for every candidate on every scene, so including it would
change no comparison's outcome while conflating two distinct founder
rulings in one number. A constant added to both sides of a strict
inequality is not a loophole.

The warning is about **scope creep, not the current exclusion**: the
exclusion is justified because the terminal dwell is (a) post-solution,
(b) uniform, and (c) not task work. The Tier-2 design contemplates
Navigator-gated holds at *interior* seams as well. If a future design
extends the duration exclusion to interior seam holds, all three
justifications weaken — interior holds are inside the task, could vary per
candidate, and could absorb exactly the settle time the duration rule is
trying to price. Total stream duration (solution + all holds) must in any
case remain reported beside every claim — it already is, in the panel
packages, where the dwell is the final 0.60 s of each D-variant's video.
Recommendation, stated as a design note for the next pre-registration: the
ruling's exclusion should be quoted as scoped to *the ruled terminal
treatment*; any interior-hold exclusion is a new decision, not an
inheritance.

## 7. Where a genuinely smoother solution might not be shorter

The ruling's empirical premise — the certified solution contains removable
exploration — is well-supported for *these* baselines: the harness's
recording doctrine documents finder-thinking held commands, spec03's hint
carries 82.35 s of still-time in 2024 frames, and cable's carries 40.90 s in
1002. But it is a premise about how these baselines were *produced*, not
about smoothness itself. Counter-classes exist and should be expected:

- **Deliberate-contact tasks.** Cable seating is the type specimen in this
  very record: the B and B2 re-plans were far *shorter* than baseline
  (183 and 191 frames vs 1002) and both failed — the cable never seated.
  The baseline's length is partly load-bearing coaxing. A future smoother
  cable solution that seats reliably with fewer reversals and a cleaner
  path at, say, near-baseline duration is a real improvement the ruling
  classifies as a trade-off. (§4 is why that classification is survivable.)
- **Precision terminal approach on a lean baseline.** Slowing the final
  approach is the standard way to buy placement accuracy and fewer
  correction reversals. spec03 B2 in fact got both shorter *and* tighter
  (0.88 mm offset vs baseline 8.13 mm) — because the baseline was bloated.
  Against a lean baseline, the same trade would bind, and the ruling would
  price the accuracy out of the "smoother" label.
- **Dynamic maneuvers.** The program's form of record includes dynamic
  stages (the ring pop-out of my main opinion's F3). A smoother execution
  of a dynamic stage — a fuller arc, a cleaner release — can take longer
  than a jerky snap that happens to work. The form-deviation rule already
  protects the maneuver from being smoothed *away*; the duration rule adds
  pressure against smoothing it *properly*.
- **Lean baselines generally.** ep411's baseline is 501 frames with only
  5.70 s of still-time — the least bloated of the four. It is also the scene
  with zero completers. Some of that is the load-bearing carry, but the
  structural point stands: the ruling's bite is inversely proportional to
  baseline bloat. The scenes most in need of smoothing get the easiest bar;
  already-lean scenes may have *no* admissible smoother solution even when
  better motion exists.

**Generational decay (the long-run cost).** The Tier-2 programme's purpose
is to replace rough certified solutions with smooth ones. If a smoothed,
panel-certified solution becomes the baseline for a later smoothing pass,
the removable-exploration premise is spent: second-generation smoothing
must find its gains in geometry, not in deleted thinking time, and
strictly-shorter will reject some genuine second-generation improvements
into the trade-off bucket. This does not argue against the ruling now —
generation-1 hints are what the program actually has — but the ruling
should be re-read when the first second-generation smoothing is proposed,
and the case format's lineage fields (Change 2 of my main opinion) are
what will make that moment recognizable in the record.

## 8. What the ruling does to the smoothing skill's incentives

The skill accumulates through cases, and cases record wins. The ruling
sharpens the win definition in ways that cut both ways:

- **Protective:** it keeps crawl-shaped cases out of the library. Under the
  old acceptance read, a slow-crawl "dominance" case would have been filed
  as a success and read by every future session and model — F4 skill
  poisoning with a measured-looking pedigree. The ruling makes such a case
  unfileable as a win. This is, in my judgment, the ruling's largest
  long-term benefit, larger than its effect on any single pilot.
- **Distorting:** duration is the *easiest* conjunct to satisfy on a
  bloated baseline (delete held frames; A did it on 3 of 4 scenes with
  still-time carrying dominance and reversals/efficiency merely equal —
  RESULTS.md's own honest reading). A skill trained on this corpus's cases
  will learn "smoothing = remove pauses, re-time" far faster than it
  learns geometric improvement, because that is where the measured wins
  are. The one all-metric improver in the record (eye B) came from
  re-planning, the riskiest mechanism. The case library will therefore
  over-represent re-timing skill and under-represent path judgment unless
  the next pilot's reads separate *which conjuncts carried each win* (the
  pilot's tables already report the three metrics per attempt; the case
  format should carry the same decomposition, plus the duration margin in
  frames — all measured, all already computed).
- **Avoidance pressure:** lean, load-bearing scenes (ep411 class) are where
  the ruling makes wins scarcest. A skill — or a session planning its
  attempt order — optimizing for filed wins will drift toward bloated
  scenes. The pilot design counters this structurally by fixing the scene
  set and order in advance (ep411 first); keep that. What the skill
  *believes* about ep411-class scenes will be written mostly by negative
  cases, which is correct — provided negative cases are read, per F4.

## 9. Changes to Expert 1's next-pilot design

My main opinion's §(e) stands except for the following, which the ruling
directly amends:

1. **Acceptance in the pre-registration** must be restated: completion ∧
   dominance (reversals ≤, still-time ≤, path efficiency ≥) ∧ duration
   strictly shorter than the baseline of record, duration read on the
   pre-dwell solution stream, both streams' frame counts reported. The
   sentence in PILOT_DESIGN §3 ("duration… is not an acceptance metric")
   is superseded and should be marked as such in the new design, not
   silently dropped — the record keeps what was believed and when it
   changed.
2. **F3's remedy is replaced.** My main opinion left slower-but-dominating
   candidates to panel arbitration. That remedy is moot: the founder has
   ruled, the candidates are trade-offs by definition, and the panel's
   role reverts to certifying completion and end-state quality from video.
   (I note for the record that the founder's fix is stronger than the one
   I proposed, for the reason given in §2 above.)
3. **Falsifier 1 sharpens.** On ep411, the intelligent smoother must now
   produce, within its stated budget, a completing candidate that also
   beats 501 frames. The falsifier's logic is unchanged; its bar is now
   fully specified by the ruling plus the filed baseline.
4. **Reads add two fields**, both already computed in the pilot's
   machinery: duration margin in frames per candidate, and the
   which-conjuncts-carried-the-win decomposition per dominance claim (§8).
   The trade-off disposition (§4) must be stated in the pre-registration.
5. **Unchanged by the ruling:** the two-arm design (full layered hint vs
   hint-only control), the cold-transfer read, the span-classification
   falsifier (Falsifier 4), the corridor-reporting position (deviation
   measured and reported, no band — the duration ruling does not supply
   the missing corridor derivation, and the two should not be conflated),
   and the dwell treatment itself.

## Closing

The founder was handed a flagged gap and closed it with a definition
instead of a number. That is the right instrument: the slow-crawl hole
existed because "smoother" was defined by three metrics that time could
buy, and the fix makes time itself part of the definition, priced against
the only honest reference the record contains — the baseline's own
duration. The ruling's costs (rushing pressure, lean-baseline false
negatives, generational decay) are the costs of that honesty, and each one
lands in a category the program already keeps: failed attempts, trade-offs,
and lineage-marked baselines. Adopt it as ruled; preserve the trade-off
category as if it were part of the ruling, because functionally it now is.

— Expert 1 seat (Muse subagent session, Muse Wonder), 2026-12-03
