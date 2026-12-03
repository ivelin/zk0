# Criteria measurement pass — REPORT

**Commission:** founder, 2026-12-03 ~13:37 CT — derive, from the certified
corpus's existing records, the quantities the clean-solution criteria need:
(1) contact-free tail lengths after release, (2) the contact-episode duration
distribution (flicker/sustained boundary), (3) post-completion contact onsets
(fail-after-complete window). **This pass sets no thresholds.** Every number
below is a measurement of the existing record; §6 collects the candidate
values, each with the distribution evidence behind it, for founder
ratification. Method was fixed before extraction in
[PHASE1_INVENTORY.md](PHASE1_INVENTORY.md) §4; definitions follow Expert 2
(founder-eye postmortem): tail = last jaw–object contact → end of the judged
stream; release = start of the sustained aperture-opening that ends the final
grasp; a post-completion catch = an episode whose onset is after the release
marker. Measurement only — no training, no solving, no judging, no replays
re-run.

## 1. Denominators (what the record can and cannot carry)

103 certified packages = **56 parent groups** (54 distinct motion hashes);
ring's 21 packages are only **4 distinct trajectories**. All distributions
are reported at group level (one representative per parent group — the
honest sample size) with package-level reads alongside.

| quantity | measurable | not measurable from the record |
|---|---|---|
| Q1 tail | **33 packages / 17 groups** — ring 20 pkgs / 4 groups, cable 13 / 13 | block, eye, tool entirely (60 pkgs); 18 no-trajectory + 1 tier-X + gripper-only packages elsewhere |
| Q2 episodes | ring substep census 19 pkgs / 4 groups; cable frame series 8; cable phase-bounded 5 | same 60 + gripper-only |
| Q3 onsets | 11 groups with validated release markers + series (ring 4, cable 7 of 8 frame-series; spec03's gripper marker failed validation) + 5 cable census packages at phase resolution | harness packages yield events only (§5) |

**The structural gap:** block/eye/tool packages record grasp/release *events*
and the weld `attached` state, never a jaw–object contact series. For those
families, tails, episodes and catches are **not derivable from existing
records by any method** (§7 names the measurement that would close it).

## 2. Validation (why the reads can be trusted)

- **Ring census channel read cross-checked against the lane's own recorded
  tails: 17 of 17 exact matches** in substep units (rd_spec12 group 14,073;
  s1_spec01 waves 7,310; ep31 waves 14,880 substeps), plus the aggregate-only
  s1_spec01.brave3 endstate read (7,310) agreeing with its wave siblings.
- **Cable census pacing cross-check:** spec19's tail block converts at the
  file's stated pacing (100 substeps/frame, 20 fps) to 0.2555 s vs the
  recorded ≈0.26 s of record.
- **Release markers were validated, not assumed:** a gripper-derived release
  is believed only if a grasp episode straddles it or ends within
  [−0.5 s, +5 s] of it. Two markers failed and were dropped rather than
  believed: `ring.twin.ep31` (teleop starts mid-motion; the frame-0-plateau
  convention misfires — its episodes and tail are still used, its onsets are
  not classified) and `cable.spec.spec03`.

## 3. Q1 — Contact-free tail after release

Group-representative tails (17 groups), seconds:

```
0, 0, 0, 0, 0, 0.26, 3.09, 3.35, 3.66, 4.25, 4.50, 4.75, 5.00, 5.80, 6.15, 7.04, 18.55
```

- **Bimodal.** Five of 17 certified trajectories (29%) — all cable
  (spec03, spec07, spec08, spec09, spec21) — have **no contact-free tail at
  all**: jaw–cable contact runs to the last substep of the judged stream.
  The other 12 form a positive cluster from **0.26 s to 18.5 s**
  (median 4.6 s).
- **Per family:** ring (4 groups) — 3.66, 5.00, 7.04, 18.55 s; every ring
  trajectory disengages well inside its stream. Cable (13 groups) — five
  zeros, then 0.26 (spec19, the disputed baseline itself), 3.09, 3.35, 4.25,
  4.50, 4.75, 5.80, 6.15 s.
- Package level (33) tells the same story (five zeros; the ep31 parent's
  47.0 s tail is a teleop recording overrun — the distilled wave read of
  18.5 s is the group value used).
- Reading: a contact-free-tail criterion is **not a description of current
  certified practice for cable** — it is a bar 5 of 13 cable trajectories
  currently fail outright, and the family's best-known baseline (spec19)
  clears it by only 0.26 s. For ring it is already satisfied with ≥3.66 s
  everywhere. This is Expert 2's F4, now measured across the corpus.

## 4. Q2 — Contact-episode durations → flicker/sustained boundary

Episode pools (durations in seconds; raw = no gap merging, bridged =
1-frame / 40-substep gap bridging):

| pool | n episodes | structure found |
|---|---|---|
| ring substep, group reps, bridged | 22 | **clean bimodal split:** touches ≤ **0.45 s**, sustained ≥ **13.2 s** (gap ratio 29×, geometric midpoint **2.44 s**) |
| ring substep, package level, bridged | 87 | same split: ≤ **0.63 s** / ≥ **5.42 s** (ratio 8.6×, midpoint **1.84 s**) |
| ring substep, raw | 87–451 | touch population extends to 0.0005 s (single substeps); fragmentation blurs the gap at package level |
| cable frame series (8 pkgs) | 17–18 | weak gap **0.30 → 1.30 s** (ratio 4.3×, only 4 episodes below it, midpoint **0.62 s**); durations otherwise continuous 0.05–25.8 s |
| pooled ring+cable | 39–469 | **no gap** at either level — cable's 1.3–4.4 s manipulation/catch episodes fill the ring gap |

Measured touch populations behind the split: rv06's approach flickers
0.0015–0.058 s (27 raw episodes, gripper still open); rd_spec12's transition
flickers ≤0.45 s bridged; ep31 parent's touches 0.27, 0.51, 0.63 s — the
slicing pilot's 0.48/0.56 s ring flickers sit inside this cluster, as
expected. Sustained episodes are ≥5.4 s in every ring read and ≥1.3 s in
cable (whose mid-range episodes are manipulation and catch episodes, not
approach touches).

**Channel-sensitivity caveat (material):** the ep31 *wave* censuses register
one unbroken contact run (~106 s) where the parent's `jr` channel resolves
5 episodes — the wave census counts contact points over mesh-decomposed jaw
geoms and micro-breaks never reach zero. Episode structure is therefore
reported per channel, and the ep31 group contributes its parent's read.
Any future census-based convention inherits this sensitivity question.

## 5. Q3 — Post-completion contact onsets → fail-after-complete window

Series-level onsets (validated release markers; group representatives):
**7 onsets in 5 of 11 measurable groups** (cable 4 of 7, ring 1 of 4):

| group | delay after release (s) | episode duration (s) |
|---|---|---|
| cable.spec.spec08 | 0.20 | 0.05 |
| cable.spec.spec08 | 0.35 | 2.05 |
| ring.spec.rd_spec12 | 0.43 | 0.013 |
| cable.spec.spec06 | 1.45 | 1.30 |
| cable.spec.spec04 | 4.10 | 0.05 |
| cable.spec.spec07 | 6.70 | 1.80 |
| cable.spec.spec08 | 8.20 | 0.30 |

Delays span **0.20–8.20 s** (median 1.45 s); durations 0.013–2.05 s. Two are
single-frame/single-millisecond brushes (spec08 at +0.20 s; rd_spec12's
13 ms touch at +0.43 s — a certified ring solution carries one too); three
are substantial re-contacts of 1.3–2.05 s. **Post-completion contact is not
a cable-only or a marginal phenomenon in the measurable record: it occurs
in 45% of measurable trajectories.**

Phase-resolution evidence (cable census packages; onsets localizable only
to a phase): spec19's retreat contact is one contiguous run straddling the
release (contact substeps = last-contact index + 1 exactly) — a
never-disengaged grasp, not a catch. spec20's stream contains a named
re-grasp phase (`repinch`) after its `release` phase — task-continuation
contact, a different animal from a catch, and the reason a phase named
"release" cannot serve as the completion marker for every cable stream.
spec13/spec17 phase *order* is unverified in their records, so no
phase-level onset claims are made for them (their tails in §3 stand).

Harness families (block/eye/tool + cable spec00): 20 of 24 packages carry a
recorded release event; release-to-end spans run 2.05–13.65 s (median
5.55 s). **Zero post-release contact-type events are recorded in any of the
24** — no re-grasp after release appears in the event record. That is a
statement about the event record's coverage (grasp events and attach state
only), not proof that no jaw contact occurred; these families' catches, if
any, are invisible to their records (§7).

## 6. Candidate values for founder ratification (NOT adopted)

1. **Flicker/sustained boundary — candidate ≈ 1 s.**
   Evidence: every observed touch cluster ends by 0.63 s (ring substep
   reads, both levels); the smallest sustained-class episodes are 1.3 s
   (cable) and 5.4 s (ring); the ring gap midpoints read 1.84–2.44 s and
   cable's weak gap midpoint 0.62 s. A boundary at ~1 s classifies every
   measured episode the way its context reads (approach/transition touches
   below; grasps, manipulations and catches above). The pooled distribution
   has no natural gap, so this is a *judged* read of two family structures,
   not a pooled derivation — if the founder prefers the purely structural
   ring read, it is 1.8–2.4 s; if cable's, ~0.6 s.
2. **Contact-free tail — candidate = the floor of the disengaging cluster:
   0.26 s pooled (cable), 3.66 s ring.**
   Evidence: §3's distribution. Any positive pooled candidate is a new bar
   for cable (5 of 13 at zero; the spec19 baseline at exactly the 0.26 s
   floor). A family-split criterion (ring 3.66 s / cable 0.26 s) describes
   what each family's disengaging trajectories already achieve; a single
   pooled number above 0.26 s would fail at least one currently-certified
   disengaging trajectory in each family read.
3. **Fail-after-complete window — candidate = 8.2 s after release onset.**
   Evidence: §5's onset delays; a window must cover the observed catches,
   and the maximum observed delay is 8.2 s (spec08's third onset; next
   largest 6.7 s). Incidence behind it: 5 of 11 measurable groups show at
   least one post-completion onset. The window is measured from the
   release marker (start of the final opening), on the judged stream.

## 7. What the records cannot support — and what would measure it

1. **Block/eye/tool tails, episodes, catches** (60 packages): no jaw–object
   contact series exists in their packages. What would measure it: a
   contact-census pass over the 35 trajectory-carrying block/eye/tool
   packages using the ring lane's construction (qpos-driven `mj_forward`
   census at physics-substep resolution, as in `replay_census.npz`), or
   Expert 2's packaging items 1–6 applied at the next certification. That
   is a new measurement run over existing trajectories — no re-solving —
   and is outside this pass's existing-records commission.
2. **Cable episodes inside partial phases** (5 census packages): the
   per-phase census saturates (Expert 2 F3); only the 8 frame-series cable
   packages localize episodes, and only 13 of 22 cable packages carry any
   tail-grade record.
3. **Support vs incidental** (Expert 2 item 8b): not derived — it needs
   object-motion response during episodes, and the families with object
   series (rigid) have no contact series to classify.
4. **Measured (not commanded) aperture**: only ring qpos packages carry
   it; release markers elsewhere rest on recorded events and commanded
   channels, with the validation rule of §2 as the guard.

## 8. Files

- `PHASE1_INVENTORY.md` — inventory + method, fixed before extraction.
- `RUN_LOG.md` — workstream log.
- `work/inventory.json` / `work/inventory.py` — per-package channel census.
- `work/extracted.json` / `work/extract.py` — per-package tails, episodes,
  onsets, phase tables, validation fields.
- `work/aggregate.json` / `work/aggregate.py` — distributions + gap scans.
