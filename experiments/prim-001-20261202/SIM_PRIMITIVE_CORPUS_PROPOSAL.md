# PRIM-001 — PROPOSAL: certified sim scenes as the primitive-training corpus (smooth re-solves, then contact-event segmentation)

**Status: PROPOSED by the founder, 2026-12-03 ~07:20 CT (voice discussion) — recorded for the
Tier-2 spec. NOT yet a formal ruling.** It conflicts with the earlier Tier-2 plan (re-segment
the 239 ArmnetBench teleop episodes at contact transitions + canonical relabel + paraphrase;
redesign SYNTHESIS, 2026-12-02 ~20:47 CT). **The conflict is flagged, not resolved here** —
the Tier-2 training-data spec must resolve it explicitly before any training cell is
designed. Nothing in this filing alters any frozen Step 0 cell, the segment-quality gate,
or D1–D8.

**Founder confirmations appended 2026-12-03 ~07:21 CT (voice, same call):** (1) the holdout
fraction is **settled at ~10%** of the scenes (§3); (2) the **federated construction is
confirmed** for the sim primitive corpus — five clients, one task family each (§2A). Both
are recorded below as the founder's decisions within this proposal; the proposal itself
remains unruled as a whole.

**Founder ruling appended 2026-12-03 ~07:24 CT (voice, same morning) — TRAINING ONLY ON
THE BEST FL CONFIGURATION:** the first training cell on this corpus is
**single-configuration** (§2B): the best FL configuration (S1-K25-QA) only. The Tier-2
two-init comparison carried in the earlier Tier-2 plan (base SmolVLA vs the centralized
CKPT-B init) is **RETIRED** — there is no centralized init arm. This ruling is program-wide
(full record in the FL log of record, `fl-grid-20261128/PROGRESS_LOG.md`, entry
2026-12-03 ~07:24 CT) and binds whatever corpus the Tier-2 spec adopts.

---

## 1. The problem (founder, voice, 2026-12-03 ~07:17–07:20 CT)

Two defects stack against building the Tier-2 primitive corpus by cutting the 239 recorded
human teleop episodes:

- **Cutting recorded episodes breaks trajectory realism.** A recorded episode is one
  continuous physical trajectory. Chopping pieces out and removing or stitching fragments
  does not yield a realistic trajectory: at a stitch the arm's state can jump — the arm
  effectively **teleports between frames** — and the result is a motion no real execution
  produced. Selecting whole segments avoids internal stitches, but any pipeline whose unit
  of work is "remove the bad pieces of a recording" is exposed to exactly this failure.
- **The human demonstrations themselves are imperfect.** The teleoperator does not always
  make contact smoothly — missed or awkward first contact on the cable, the ring, and other
  task objects (the same imperfection class the founder named in the certified sim
  solutions: long pauses, jitter, backtracking). Fragments cut from such episodes can teach
  **primitives that do nothing useful** — a "grasp" segment whose content is a fumbled
  approach is a demonstration of fumbling, whatever its label says. The segment-quality
  gate (`STEP0_SCOPING.md`, filed ~07:19 CT) excludes such segments, but exclusion shrinks
  an already finite corpus and still leaves the corpus's source as recordings that cannot
  be improved — only filtered.

## 2. The proposal

**Make the certified SIM SCENES the primary primitive-training corpus.** The sim
environments are ours, the scenes are certified, and — decisively — a sim solution is not a
fixed recording: it can be **re-solved**. The pipeline:

1. **Re-solve for smooth solutions; do not train on the current certified solutions.**
   The 103 certified solutions are technically correct but carry the named imperfections
   (long pauses, jitter, backtracking). They are **not** used as training trajectories.
   Instead, search each scene for a **new** solution that is smooth end-to-end: minimal
   long pauses, low jitter, minimal backtracking. "Smooth" is achieved by **re-solving /
   trajectory search and optimisation under the physics engine and the arm's limits** —
   the smooth trajectory must be a trajectory the physics actually executes — **never by
   cosmetic post-smoothing of a recorded trajectory** (no editing a messy trajectory into
   a clean-looking one; arm-realism rule: selection and genuine solution search, not
   fabrication).
2. **Certify the smooth solutions before any use.** Each new smooth solution is
   replay-verified and certified through the standing route (two-judge sandboxed panel,
   full three-camera video, telemetry supporting) before it enters the corpus. An
   uncertified smooth solve is a candidate, not data.
3. **Segment only certified smooth solutions, at contact-event boundaries.** Once a smooth
   solution is certified, cut it into primitives at contact-state transitions (the adopted
   event definition: one contact transition ending in a stable, verifiable state). Every
   primitive segment is **one contiguous subtrajectory with its true initial state** —
   **no internal deletions, no stitching** — so no segment contains a state jump, by
   construction.
4. **Labels** follow the adopted canonical primitive language (verb + generic referent +
   observable end-state predicate), shared by Planner authoring, Driver labels, and
   Navigator verification, as in the existing Tier-2 design.

## 2A. Federated construction (FOUNDER-CONFIRMED, 2026-12-03 ~07:21 CT)

The sim primitive corpus trains under the **same federated construction as the accepted
Stage-1 construction** (founder-accepted 2026-12-02: one author-collection per node
operator; partitioning a collection by task across clients is accepted):

- **Five clients, each handling ONE of the five distinct task families** — block, eye,
  tool, ring, cable. The by-task client partition is unchanged from Stage 1; only the data
  inside each client's partition changes (smooth certified primitive segments instead of
  full-task-labelled episodes).
- **Each client trains on its own family's smooth certified primitive segments only** —
  segments cut from that family's certified smooth solutions under §2. No client sees
  another family's segments.
- **Holdout scenes (§3) are excluded from every client's data** — the locked ~10% is drawn
  before segmentation and training, and no segment derived from a holdout scene enters any
  client's training set.
- **Per-client preprocessor statistics are built in from the start** (carried from the
  Tier-2 design, founder-confirmed 2026-12-02 ~21:02 CT — the per-client preprocessor
  question folds into the Tier-2 build; it is not re-opened here).

## 2B. Training configuration (FOUNDER RULING, 2026-12-03 ~07:24 CT)

- **Single-configuration training.** Any training cell built on this corpus runs the
  **best FL configuration only — S1-K25-QA**: FedAvg + fixed-μ FedProx μ=0.1 + AdamW
  carry, K=25 local steps, cosine schedule (the configuration EXT-MATCHED extends).
- **No centralized init arm.** The Tier-2 plan's two-init comparison (base SmolVLA vs
  CKPT-B, the centralized checkpoint) is **retired** by this ruling: CKPT-B remains a
  settled baseline and a measurement comparator, but no new training cell initialises
  from it as a comparison arm, and no new centralized training runs anywhere in the
  program. No per-task fine-tuned specialists either (SC-EXPERT settled: overfits).
- This section binds the training design whichever way §6 item 1 resolves the corpus
  question; it does not itself resolve that question.

## 3. Holdout (locked before any smoothing, segmentation, or training)

- **Randomly select ~10% of the ~100 certified scenes as a locked holdout BEFORE any
  re-solving/smoothing, segmentation, or training touches them.** The holdout scenes are
  never solved-for-training, segmented, or trained on; they exist for **pass/fail testing**
  — to measure whether the primitives learned from the smooth corpus transfer to scenes the
  pipeline never trained on (and they complement, and do not replace, the D4 lockbox
  discipline for chained end-to-end evaluation).
- **The fraction is SETTLED at ~10% (founder decision, 2026-12-03 ~07:21 CT).** This closes
  the open choice recorded at first filing (the founder's initial words were "10% or
  whatever, maybe 10–20%"; on confirmation he settled on ~10%). The exact scene count
  follows from the stratified draw over the certified corpus; the draw, its seed, and the
  scene list are filed as a record when executed.
- **Selection must be stratified by family** (block · eye · tool · ring · cable), so the
  holdout represents every family, and **group-aware by parent/lineage**: photoreal and
  derived variants of one parent scene are a single group and are assigned **together** —
  a parent and its derived variants never split across train and holdout (a variant in
  training with its parent in holdout would leak the scene and inflate the transfer read).
- The draw itself, its seed, and the resulting scene list are filed as a record when
  executed — before the smoothing search begins, so the split is provably prior.

## 4. Role of the 239 teleop episodes under this proposal

- **Not cut-and-stitched.** The teleop episodes are not segmented into the training corpus
  under this proposal.
- **Retained as full-episode reference and validation**: whole-episode trajectory
  matching / comparison material, and a source of **contact-event statistics** (phase
  durations, contact-attempt patterns — the measurements the S0-g fumble census and the
  segment-quality gate's reference distributions draw on).
- This retention holds **unless the founder rules otherwise**; a later ruling could still
  admit gate-passing teleop segments as a minority component (the redesign consultation's
  staged-combination answer), but that is a separate decision, not assumed here.

## 5. Risks (recorded honestly)

- **Sim-only training can overfit**: to sim visuals, to sim physics, and to the solver's
  style — smooth solver trajectories are a narrower motion distribution than human
  demonstrations, and a driver trained only on them may not transfer to teleop-style or
  real-world execution.
- **Mitigations of record:** certified photoreal variants in the corpus (appearance
  variation under the existing provenance ruling — generative/appearance variation labels
  and parent-hash discipline already adopted); appearance variation across the corpus
  rather than a single canonical render per scene; and **later transfer checks against
  teleop and real data** (the retained 239 episodes serve as the first transfer reference)
  before any claim that sim-trained primitives generalise.
- **Coverage risk:** the sim corpus is ~100 scenes across five families; the smooth
  re-solve may fail or stay imperfect on some scenes, shrinking the usable corpus further.
  A scene whose smooth solve cannot be certified is a finding for the spec (the D6
  discipline applies: the pipeline did not find a solution — the scene is never declared
  unsolvable).

## 6. What the Tier-2 spec must resolve

1. **This proposal vs the earlier Tier-2-from-239 plan** (re-segment + relabel + paraphrase
   of the teleop episodes, with the segment-quality gate and S0-g census as filed): adopt
   the sim corpus as primary, keep the teleop route, or combine (sim-primary with
   gate-passing teleop as a minority component). The spec states the choice and its
   grounds; until it does, both plans stand in the record and neither is silently
   superseded.
2. ~~The holdout fraction (10% vs 20%)~~ — **RESOLVED 2026-12-03 ~07:21 CT: ~10%** (§3).
   What remains for the spec is the stratified, lineage-grouped draw itself (seed + scene
   list, filed before the smoothing search begins).
3. **The smoothness criteria for re-solving** — measured quantities (pause/dwell, jitter,
   backtracking) with derivations, per the no-invented-numbers rule; the certified-solution
   corpus measurements in `~/workspace/research_notes/primitive-length-20261202/` are the
   starting reference.
4. **Consequences for Step 0 cells**: S0-g (fumble census) and the segment-quality gate
   were scoped against the teleop route; if the sim corpus is adopted as primary, the spec
   states what happens to them (the census still informs contact-event statistics and the
   transfer reference; the gate's criteria transfer to smooth-solve acceptance in adapted
   form). No Step 0 cell is edited by this proposal.

*Filed 2026-12-03 ~07:21 CT. Source: founder voice discussion, same morning (~07:17–07:20
CT), continuing the segment-quality-gate amendment filed at ~07:19 CT in
`STEP0_SCOPING.md`.*
