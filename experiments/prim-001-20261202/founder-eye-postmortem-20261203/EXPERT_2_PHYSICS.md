# Founder-eye postmortem — Expert 2: sim physics & contact evidence

**Scope:** the physics/contact-evidence lens only. Why the two cable packages
(`cable.spec.spec19__A`, `__AD`) could be panel-certified 10/10 PASS and yet
founder-disputed on viewing, and what evidence the next pilot's cable-class
packages must carry so these questions are settled *before* judging.
No thresholds are invented below; every number is read from the records
cited, and every quantity the record does not contain is flagged as a gap.

---

## Findings (cited evidence)

**F1. In the judged stream itself, the cable candidates never have a
contact-free tail. The zero-contact read exists only in a post-stream settle
window the judges never saw.**
`panel-queue/cable.spec.spec19__A/replay_verification.json` records the
retreat phase (the final phase of the 277-frame candidate stream) with
`frac_any_jaw_cable = 1.0` over all 1,800 physics substeps, and its
`retreat_contact_tail` block reads: contact in 1,800 of 1,800 retreat
substeps, last contact at substep 1,799 (the last one), **contact-free tail
= 0 substeps**. The AD variant is identical in kind: retreat grows to 3,000
substeps (the 12 dwell frames are inside it), contact in 3,000 of 3,000,
last contact at substep 2,999, contact-free tail = 0. Against this, the
package's headline mechanical reads — `jaw_cable_pairs_final: 0`,
`grip_q_final: 1.2` — are a **single final snapshot**, and the replay
description states it is taken after the stream ends ("distilled ctrl at
20 FPS pacing … then 2000 settle steps"). The same record's post-stream
`settle` census still shows jaw–cable contact in 78.6% (A) / 63.6% (AD) of
its substeps. So the package contains two mutually irreconcilable-looking
reads — contact through the last judged substep vs. zero pairs at the end —
and the difference is entirely a **timebase mismatch**: disengagement, if it
completes, completes in unrecorded, unrendered settle physics after the
video stops. The founder's "the jaws appear to still support the cable at
the end" (FOUNDER_REVIEW.md, 13:14 CT) is exactly what the in-stream
telemetry says; the panel's "jaw fully clear … contact-free tail confirmed"
(Leg B′) is exactly what the final frames + post-stream snapshot suggest.
Both were reading real evidence; the package never put the two on one clock.

**F2. The packaged candidate stream contains no contact, position, or
aperture series at all — the questions the founder asked are unanswerable
from the package.**
`candidate.npz` in both cable packages contains exactly two arrays: `gt`
(277×6 command stream) and `frame_phase` (per-frame phase labels). There is
no per-frame jaw–cable contact series, no gripper aperture (qpos) trace —
`grip_q` appears once, as the final scalar 1.2 — and no cable segment
positions. The AD PACKAGE.md states the last gap itself: "replay19's record
carries no per-frame object positions, so a positional dwell-drift number
is not available for cable." Contrast eye/block: their replay records carry
per-frame object positions, and the dwell pilot measured 0.0 mm drift on
the eye and block variants. Cable is the only family whose end-state
criterion (segments 24 and 25 seated in the clip) is defined over internal
states of a deformable body that neither the video nor the packaged
telemetry exposes — Leg A said this in its own verdict: the video "cannot
count individual cable segments, so the per-segment identity (24/25) rests
on the package's replay record, not on this leg's video read."

**F3. The only per-phase contact evidence is aggregate fractions, which
saturate exactly where the dispute lives.**
The `per_phase_census` reports, per author phase, the *fraction* of
substeps with jaw–cable contact. In both cable candidates the retreat
fraction is 1.0 and the release-phase fraction is 1.0. A fraction of 1.0
cannot distinguish (i) continuous load-bearing support of the cable,
(ii) light brushing contact, or (iii) a discrete post-release catch of the
kind the founder saw in AD ("after seating the cable and disengaging, the
jaws lift up and accidentally catch the cable", 13:16 CT). All three
saturate the same number. Nor can the census localize an event in time:
there is no episode list (onset/offset per contact episode), so "contact
after completion" is not even an expressible query against the filed
record. The frame-granular counters that do exist (`nonjaw_arm_cable_frames`)
run at the 20 fps render rate while physics runs at 100 substeps per frame,
so sub-frame contact events are structurally invisible to them.

**F4. Contact-through-retreat is inherited from the certified baseline,
not introduced by the re-solve — and the candidates are worse on that axis
than the hint they re-solved.**
The slicing pilot's census of the *certified* spec19 solution records
jaw–cable contact through 95.9% of its 'retreat' phase (12,089 of 12,600
substeps; only the last ≈0.26 s contact-free), with the slicer's note that
"the label 'retreat' overstates the separation" (`slicing-pilot-20261203/
solutions/cable.spec.spec19.md`). The re-solve candidates show 100% retreat
contact with a 0-substep contact-free tail (F1). So the execution signature
the founder disputed is the family's normal way of finishing the task —
the gripper leaves with the cable still in or on the jaws and lets go
late — and a rubric whose PASS standard is "jaw clearly disengaged with a
contact-free tail," judged on video, will systematically collide with
cable-class executions while passing rigid-body families, regardless of
solver quality. This is a property of the task family's physics, surfaced
— not caused — by the pilot.

**F5. The discriminating power of contact telemetry is proven inside this
same pilot — where it was recorded as a series endpoint, it decided
outcomes.**
The agy postmortem's failure table records cable B2 ending with "grip
closed on the cable, 17 jaw-cable pairs at end," `seated []` — an
unambiguous FAIL read from contact state that no one disputed. The A/AD
dispute is therefore not "telemetry can't judge cable"; it is that for the
passing candidates the contact record was reduced to a post-settle snapshot
plus saturating fractions (F1, F3), while for the failing candidate the
end-state contact count happened to be decisive. Same instrument, different
packaging, opposite dispute outcomes.

**F6. There is still no contact-episode convention, and the flicker
problem is already on record in a second family.**
The slicing pilot found ring jaw-contact episodes of 0.48 s and 0.56 s
around the grasps of `ring.twin.ep31.brave3`, sliced as their own spans
and gate-excluded as touches, with the explicit note: "A Tier-2 segmenter
needs an explicit contact-episode convention; that is a spec decision,
flagged, not invented here" (INDEX.md, finding 4). No convention has been
adopted since. Without one, "flicker," "touch," "sustained support," and
"post-completion catch" are undefined terms, and every judge — human,
panel, or founder — supplies their own. The cable dispute is this missing
convention arriving at certification scale.

**F7. The surrounding measurement gaps compound the cable gap.**
Per the earlier postmortem panel (agy): no measured real-arm dynamics
exist in the record, and command-level stillness is not physical
equilibrium under the arm's position-servo dynamics (the ep411
load-bearing-pause lesson). For cable this means the command stream `gt` —
the only per-frame series the package *does* carry — cannot stand in for
contact state even in principle: jaw commands say nothing about whether
the compliant cable is resting on, hooked on, or clear of the jaw. And the
sim-side question the founder's AD observation raises — did the rising jaw
geometrically intersect the seated cable's swept volume? — is answerable
from physics state (jaw pose series × cable segment positions) that the
package does not record (F2).

---

## What we learned

1. **Cable-class completion is a contact-history property, not an
   end-pose property.** For eye/block (rigid objects), the end state is a
   pose readable from one frame in any camera, and disengagement is
   geometric separation of rigid bodies — visible at video resolution.
   That is why those packages read cleanly. For cable, "seated" is defined
   over internal segment positions, "disengaged" is defined over a contact
   process that runs to the last substep of the stream, and "caught after
   completion" is defined over the *order* of contact episodes relative to
   the release event. None of the three is a property of a final frame.
2. **The pilot's cable evidence failed by timebase and by aggregation, not
   by absence of physics.** The engine resolved every contact; the record
   kept a post-stream snapshot and per-phase fractions. The snapshot
   answered a question about a window outside the judged motion; the
   fractions saturated at 1.0 precisely in the phases under dispute.
3. **The founder's two disputes are the two distinct failure modes of that
   packaging:** A = sustained contact misread as disengagement (the tail
   that isn't there), AD = a transient post-completion event that no filed
   channel can confirm, deny, or localize (the catch no instrument
   recorded as an event).
4. **The baseline itself finishes cable tasks in sustained jaw contact
   (95.9% of retreat).** Until the program decides whether that is
   acceptable execution or a defect of the certified solutions, every
   cable candidate — however solved — will re-litigate the same dispute at
   judging time.

---

## Evidence / packaging changes for the next pilot (numbered, mechanical)

These change what a cable-class package *records and files*. They set no
pass/fail numbers: per the founder's deterministic-checks ruling, telemetry
flags prioritize and route to intelligent-eye review; they do not condemn.

1. **Per-substep contact series in every contact-family package.** Record,
   at physics-substep resolution, for the full stream: jaw-left ×
   manipulated-object contact, jaw-right × object contact, non-jaw arm ×
   object contact pairs, and jaw × fixture contacts — as a time series in
   the candidate file, alongside `gt` and `frame_phase`. (Closes F3: events
   shorter than a rendered frame, and episodes inside a phase, become
   representable.)
2. **Gripper aperture trace.** Record gripper qpos (measured aperture) per
   frame next to the commanded channel, so "opened" is a trace, not the
   single final scalar `grip_q_final`. Aperture and contact series are
   filed together; neither alone settles disengagement (cf. cable B2,
   which ended clamped at 17 pairs despite a jaws-open hint).
3. **Per-frame object-state series for deformables.** For cable, record
   every cable segment's position per frame (at minimum the segments named
   in the task criterion — 24, 25 — and their neighbours), so seated
   identity, dwell drift, and post-release disturbance of the seated cable
   are measurable from the package. This closes the replay19
   no-per-frame-positions gap the AD package itself names, and puts cable
   on the same footing as the eye/block dwell-drift reads.
4. **One clock for video, telemetry, and criterion.** The end-state
   criterion must be evaluated at a stated frame inside the judged stream,
   and the package must state that frame. If a post-stream settle window
   is part of the criterion, that window is rendered and recorded as part
   of the package (frames + series), not summarized as a snapshot. No
   final-state scalar may be quoted in a package without the frame/substep
   index it was taken at. (Closes F1.)
5. **A contact-episode list replaces phase fractions as the filed contact
   evidence.** From the series in (1), file the episode list: onset
   substep, offset substep, contact pair class, for every jaw–object and
   arm–object episode, with the release event (item 6) marked on the same
   axis. Per-phase fractions may stay as a summary but are never the only
   contact evidence.
6. **An explicit release-event marker and a post-completion contact
   section.** Each package names the frame at which release begins (start
   of the sustained aperture-opening that ends the final grasp episode)
   and lists every contact episode whose onset is after that marker,
   through the end of the stream including any dwell. This makes
   "fail after complete" a checkable property of the record instead of a
   viewing impression — in either direction: it would have confirmed or
   cleared the founder's AD catch from telemetry before judging.
7. **The retreat is judged motion, end to end.** The package's judged
   span is the full candidate stream, explicitly including the retreat
   phase and any appended dwell; the contact-free tail is *measured from
   the series* (last jaw–object contact substep → stream end) and printed
   in the package header next to the stream length, so a 0-substep tail
   is visible on the face of the package rather than discoverable only by
   re-opening the replay JSON. Phase names carry no evidentiary weight:
   a phase called "retreat" with contact in 95.9–100% of its span is
   reported as a contact phase.
8. **A contact-episode convention, adopted as a spec decision before the
   next pilot is judged.** It must define, in terms of the episode list:
   (a) *flicker/touch* vs *sustained contact* — the boundary must be
   derived from measured episode-duration distributions in the existing
   records (the ring 0.48 s / 0.56 s flickers and the cable sustained
   episodes are the current data points) or explicitly flagged as needing
   a measurement pass; no duration is proposed here; (b) *support* —
   contact that is load-bearing, distinguishable in the record via the
   object's motion/position response during the episode (requires item 3's
   series), vs incidental contact; (c) *post-completion catch* — any
   episode with onset after the release marker (item 6), reported as its
   own class regardless of duration; (d) how episodes separated by brief
   gaps merge or stay separate. Until this convention exists, cable-class
   packages should be expected to dispute at judging.
9. **Baseline contact signature filed beside every candidate.** Each
   cable package includes the certified hint's own episode list and
   retreat contact read (e.g. spec19 hint: 95.9% retreat contact, ≈0.26 s
   contact-free tail) next to the candidate's, so judges see whether a
   disputed signature is inherited, improved, or worsened — the A
   candidates' 100% / 0-tail read is only interpretable against the hint's
   95.9% / ≈0.26 s.
10. **Keep the video, demote nothing, add the missing view of the
    interface.** The three-camera video stays the primary judging surface.
    For cable-class packages, add enlarged wrist/front crops of the
    release-and-retreat span as a standard package element (both legs
    already improvised these ad hoc), aligned to the same frame axis as
    the episode list, so a judge can cross-read a flagged episode against
    the exact frames.

---

## Open questions for the founder

1. **Is contact-through-retreat acceptable execution for cable, or a
   defect of the certified baselines?** The certified spec19 solution
   itself carries jaw–cable contact through 95.9% of its retreat. If that
   signature is acceptable for this task family, the jaw-disengagement /
   contact-free-tail PASS language needs a cable-specific form; if it is
   a defect, the defect predates the pilot and sits in the certified
   corpus, and re-solves should be asked to *beat* the hint's tail, not
   merely match its end state.
2. **Does a post-completion catch count as fail-after-complete?** (The
   founder's own AD wording: "may count as fail after complete.") If yes,
   item 6's post-completion contact section becomes part of the judged
   record for every family, not just cable — rigid-body packages can
   re-contact on retreat too; cable is simply where it was first seen.
3. **What is the cable admission criterion: the visual proxy (routed,
   retained, released, jaw clear) or segment-level seating (24/25 in
   volume)?** The video cannot establish the second; the telemetry
   currently packaged cannot either (F2). Item 3 makes the second
   judgeable from the record — but which one *is* the criterion is a
   founder decision, and it decides what the next pilot's packages must
   prove.
4. **Who adopts the contact-episode convention, and on what
   measurements?** The flicker/sustained boundary needs either a
   derivation from the episode-duration distributions already in the
   records or a dedicated measurement pass over the certified corpus.
   Flagged, not proposed: no duration in this report is a recommendation.
5. **Does the judged motion end at the stream's last frame, or does the
   post-stream settle belong to the task?** The current packages quietly
   used the settle for the final criterion while judging the stream.
   Either answer is workable; the package must say which one it is
   (item 4), because the A dispute is precisely the seam between them.
