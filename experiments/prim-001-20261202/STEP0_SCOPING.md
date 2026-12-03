# PRIM-001 — STEP 0 zero-training diagnostics: SCOPING + PREREGISTRATION + FIRST RESULTS

**Filed 2026-12-03 ~07:17 CT**, under the founder's no-idling order of the same morning.
Design of record: `~/workspace/research_notes/grid-search-redesign-20261202/SYNTHESIS.md`
(Step 0 definition), read with `PREREGISTRATION.md` (D1–D8 as ruled), `DESIGN.md`,
`P0-P2_SCOPING.md`, `LADDER_PREREGISTRATION.md` / `LADDER_RESULTS.md` (the frozen ladder —
the assay and the pipeline this scoping reuses), `P1_PIN_RECORD_POPOS.md` (pin
`P1-PIN-20261202-03`).

**Seat for all Step 0 execution: popos!** (RTX 3090, account `fleetbots`, pin -03 GPU
configuration, job guard on every job: `launch_dgx_job.sh` popos! copy, guard mode `active`,
`JOB_LOCK=0`, preflight min-avail 40,000 MB, watchdog floor 16,000 MB, waves of ≤6 — the
seat's demonstrated configuration, `POPOS_SEAT_RUN_RECORD.md`). **The DGX and EXT-MATCHED
are not touched by Step 0** — FL training holds absolute priority and no Step 0 cell needs
the DGX. All three pins are PINNED-BUT-NONDETERMINISTIC: every execution cell runs **n = 6
repetitions** and reports **rates over repetitions**, never single-run reads.

**Judging routes (standing):** outcome reads = the two-judge sandboxed panel (Leg A + Leg B′
pattern, checkpoint-blind, full three-camera video, telemetry supporting only — the ladder
route, unchanged). Determinism/reproducibility-class measurements = numeric, against the
filed record. Nothing in Step 0 writes to memory as a solution record (D8).

---

## S0-a · CHUNKCFG — chunk-configuration read of CKPT-B + CKPT-C — **EXECUTED 2026-12-03 ~07:1x CT**

- **Procedure:** read `chunk_size` / `n_action_steps` from the actual `config.json` of each
  checkpoint at its staged popos! location; verify `config.json` and `model.safetensors`
  sha256 against the pin values before reading (no config is read from an unverified copy).
- **Seat / inputs:** popos! `fleetbots` seat; CKPT-B at
  `~/muse-work/zk0-qa-resume-20261126/runs/centralized/out/checkpoints/015000/pretrained_model`;
  CKPT-C at `~/muse-work/zk0-flgrid-20261128/configs/S1-K25-QA/outputs/2026-11-29_22-18-24/models/checkpoint_round_120`.
- **Judging route:** numeric (config read at source, hash-gated).
- **Output artifact:** this section.

### Result (measured on the seat, 2026-12-03)

| Checkpoint | config.json sha256 | model.safetensors sha256 | `chunk_size` | `n_action_steps` |
|---|---|---|---|---|
| CKPT-B (centralized) | `2049307a…` = pin ✓ | `a1933bd2…` = pin ✓ | **50** | **50** |
| CKPT-C (S1-K25-QA) | `13187763…` = pin ✓ | `ab8babec…` = pin ✓ | **50** | **50** |

(Full hashes: `LADDER_PREREGISTRATION.md` §4 table; both seat copies match them exactly.)

**Reading.** Both checkpoints execute the **full 50-step chunk open-loop**
(`n_action_steps` = `chunk_size` = 50) before the next inference. At the harness's 20 fps
one chunk spans **50 frames = 2.5 s** — longer than the shortest contact atoms measured in
the certified corpus (close ≈ 1.4 s ≈ 28 frames; lift ≈ 2.44 s; primitive-length corpus
medians, `~/workspace/research_notes/primitive-length-20261202/SYNTHESIS.md`). Grok's Step 0
concern is therefore confirmed as a configuration fact for both checkpoints: at this chunk
configuration, a supervised grasp-phase target necessarily spans the phase boundary into
the next phase's onset. The chunk configuration is **identical across the checkpoint axis**
— it does not differ between the centralized and federated checkpoints, so no ladder
difference is attributable to it. Any Tier-2 training cell design must state its chunk
configuration against this read (Tier-2 spec item, not decided here).

---

## S0-b · DECOMP — noun × verb-frame decomposition probe — **PREREGISTERED BELOW; LAUNCHED 2026-12-03**

- **Question.** The ladder isolated the noun phrase with the verb frame held constant
  (R4b "Grasp and lift the eye drops" 6/6 vs R3a "Grasp and lift the blue box" 0/6, CKPT-B)
  but **verb-frame novelty was never isolated** (redesign SYNTHESIS, Grok item (ii)). DECOMP
  completes the 2-axis decomposition: verb-frame novelty with the noun held constant, and
  noun novelty with the verb frame held constant at finer grain than the ladder's single
  generic noun.
- **Checkpoint / scene:** CKPT-B first (it is the checkpoint that engages — CKPT-C showed
  no engagement under any wording, ladder addendum §A5; running DECOMP on CKPT-C before B
  would measure the known floor). Scene `eye.spec.spec00` (canonical sha256 `97d1c19b…`),
  seed base 0, budget 1,200 frames, isolated mode (partials fed one at a time from the
  scene's initial state — the ladder's discipline, single-subgoal unit).
- **Pipeline:** the ladder's own runner on the seat (`ladder/run_ladder.sh`, pin -03
  configuration, guard settings as filed in the header of this document), new cells file
  `cells_decomp_B.txt`. Runs proceed in the background under the guard.
- **Judging route:** two-judge sandboxed panel (ladder route). Per-string DONE standard =
  the ladder judge brief's grasp-and-lift standard applied to each new string's named
  action and named referent: jaws on the named object, lifted clear of its support, held;
  the frozen BEHAVIOUR class list is recorded per run (a partial that triggers the whole
  routine is visible as FULL-ROUTINE — scope is S0-c's question, not this probe's). Cell
  rate = both-legs DONE / 6; splits reported as splits, never forced.
- **Output artifacts:** run packages on the seat (`runs/decomp_B_*`: `replay_grid.mp4`,
  `trace.npz`, `manifest.json`); case records (schema v1) + INDEX lines on extract; results
  filed as `DECOMP_RESULTS.md` in this folder after the panel reads.

### The grid (frozen by this filing — written BEFORE any DECOMP run)

**Adopted controls (existing data, verified — the ladder's credit pattern; no new runs):**

| Cell | String (exact) | Source | Panel rate (CKPT-B) |
|---|---|---|---|
| CTRL-D (dataset noun × dataset frame) | `Grasp and lift the eye drops` | Ladder R4b, n=6, pin -03 | **6/6 DONE** |
| CTRL-G (generic noun × dataset frame) | `Grasp and lift the blue box` | Ladder R3a, n=6, pin -03 | **0/6 DONE** |

**Axis V — verb-frame novelty, noun held constant at the dataset noun ("the eye drops"):**

| Cell | String (exact) | What varies |
|---|---|---|
| V1 | `Pick up the eye drops` | single-verb paraphrase of grasp+lift |
| V2 | `Grab and lift the eye drops` | one verb substituted (grasp→grab), frame structure identical |
| V3 | `Lift the eye drops` | reduced frame — the grasp conjunct dropped |

**Axis N — noun novelty, verb frame held constant at the proven frame ("Grasp and lift the ___"):**

| Cell | String (exact) | What varies |
|---|---|---|
| N2 | `Grasp and lift the blue carton` | generic head noun + colour adjective |
| N3 | `Grasp and lift the carton` | bare generic head noun |

**Cells:** 5 new cells × n = 6 = **30 new runs**, CKPT-B only. (N1 is CTRL-G, already
measured; the ladder's R3b/R3c verb phases are different actions, not paraphrases, and are
not part of this decomposition.)

### Pre-registered interpretation (qualitative, ladder §8 practice — no numeric delta asserted)

| Observed pattern | Interpretation |
|---|---|
| Axis V passes at rates comparable to CTRL-D | The binding is **localized to the noun phrase**; the verb frame generalizes. Tier-2 paraphrase must vary referents; verb-frame variety is secondary. |
| Axis V fails (0/6-class) while CTRL-D stands at 6/6 | The binding is to the **whole string / verb frame**, not the noun alone. Tier-2 segment-level paraphrase must vary verb frames as well as referents, or the binding survives relabelling. |
| Axis N gradient (carton forms pass, "blue box" fails — or the reverse) | Localizes **which noun-phrase component** carries the binding (dataset head noun vs colour adjective vs category word). |
| All generic-noun cells fail, all dataset-noun cells pass regardless of verb frame | **Head-noun binding**: the dataset's object word is the key; generic referents select nothing even in a proven frame. |
| Anything else / borderline | **Mixed — describe, don't force** (ladder practice). |

---

## S0-c · HANDOFF — forced-handoff test — DESIGN COMPLETE; launch gated on one prep item (named)

- **Question (Grok, redesign record):** on a dataset-word arc that currently scores 6/6 as a
  whole routine, can execution be **cut at the phase boundary** and still yield the named
  atom? Judges score whether the executed prefix **is** the atom or whether the memorized
  arc is entangled from the first frames. If the prefix is not a usable atom, no wording
  axis rehabilitates this checkpoint as the driver.
- **Procedure (frozen):** CKPT-B × `eye.spec.spec00` × `Grasp and lift the eye drops`
  (CTRL-D string), n = 6, pin -03, fleetbots seat. Two cut forms, run as separate cells:
  (i) **predicate cut** — stepping halts when the end-state predicate (carton grasped,
  lifted clear, held) is first satisfied, then the last stable command is held;
  (ii) **duration ablation** — fixed budget cut at the phase's certified duration.
  Judges score each run's prefix: **ATOM-CLEAN** (named phase completed, nothing beyond it
  began) vs **ENTANGLED** (carry/transport onset inside the prefix, or the phase not
  completable inside its own window), with the frozen BEHAVIOUR classes recorded.
- **Judging route:** two-judge sandboxed panel on the prefix videos; telemetry supporting.
- **Output artifact:** `HANDOFF_RESULTS.md` + case records.
- **Gate — why this cell is design-only today (evidence, not preference):** neither cut
  form has its boundary value in the record for the eye scene. The primitive-length corpus
  measurement found **phase labels exist for only part of the certified corpus and for no
  eye package** (`primitive-length-20261202/EVIDENCE_CORPUS.md`: labels for 10/54 distinct
  trajectories, none for eye or ring) — so eye.spec.spec00 has no certified grasp+lift
  boundary frame and no certified phase duration to cut at, and no number is invented here.
  **Prep item S0-c-prep (the launch gate):** derive the grasp+lift boundary from the
  certified eye.spec.spec00 trajectory's own telemetry (`spec00_traj.npz`, 695 frames,
  corpus export — gripper/lift event read at the source) and file it in this folder; the
  runner variant with per-cell budget (the ladder runner hardcodes the 1,200-frame budget)
  is built with it. (c) launches the same day the prep item files.

---

## S0-d · NAV-REPLAY — Navigator offline replay on the 103 certified solutions — DESIGN COMPLETE; gated on the verifier build

- **Question (agy, redesign record):** what are the Navigator's completion-verification
  precision, recall, and detection lag against known phase boundaries? Cheapest decisive
  measurement of the stop-authority design (founder-confirmed 2026-12-02 ~19:11 CT: the
  Navigator must determine timely when a primitive is done and instruct stoppage; STOP
  LATENCY is a reported P2 quantity).
- **Procedure (frozen):** for each certified solution in the corpus whose record carries
  phase-level segmentation, replay the recorded frame sequence (three-camera frames +
  telemetry, in order, no sim) through the Navigator's end-state predicate verification
  using the canonical primitive language (verb + generic referent + observable end-state
  predicate per phase — Q1 schema). At every ground-truth phase boundary record the
  verifier's state; measure **(a)** false-positive early stops (completion declared before
  the boundary), **(b)** missed stops (no declaration before the next phase's boundary),
  **(c)** detection lag in frames (declaration frame − boundary frame), reported per phase
  class (contact vs transport — the lag budget differs by class, per the founder's
  latency-balance framing: contact atoms run 28–52 frames).
- **Seat / inputs:** popos! (GPU inference under the pin -03 configuration class; no sim
  runs, no guard contention with anything). Inputs: corpus packages
  (`~/workspace/zk0-corpus-20261201/` export, 103 certified packages), their phase
  segmentation records, the canonical predicates per phase.
- **Judging route:** **numeric** — ground truth is the recorded phase boundary; no panel.
  Coverage is reported as-is: phase labels cover only part of the corpus (see S0-c gate
  evidence), so the replay's n is the labelled subset, named in the results — never
  extrapolated to the 103 silently.
- **Output artifact:** `NAV_REPLAY_RESULTS.md` + a structured per-phase decision log
  (schema-v1-style records, training-data usable per the ~13:45 CT standing instruction).
- **Gate — why design-only today:** the replay needs a **named Navigator verifier
  implementation** to run over the frames. The fast-gear verifier choice is an open item
  in the record (the Jev-Vision-0.8B probe recommendation is filed in
  `~/workspace/research_notes/navigator-checker-fast-model-20261202/REPORT.md`; the
  founder's choice on it is pending). Building or selecting the verifier is the gating
  work item; the replay launches the day a verifier is named and staged on the seat.

---

## S0-e · SEGVAL — segmentation-detector validation on a hand-segmented teleop subset — DESIGN COMPLETE; gated on staging + labelling

- **Question (Wonder, redesign record — the gate before any bulk Tier-2 relabelling):**
  does the automatic segmenter find the same contact-transition boundaries a human finds
  in teleop episodes? A segment that silently contains two contact transitions teaches
  the scope binding again, one level down — boundary quality is measured before it is
  trusted.
- **Procedure (frozen):** (1) hand-segment a validation subset of teleop episodes,
  stratified per family (subset size is a pilot quantity, set at run setup and filed with
  the results — not asserted here); (2) run the automatic segmenter over the same
  episodes — **gripper events + EE-kinematic change points** (dwell/velocity minima at
  phase transitions) **+ a vision check** (Wonder Caveat 1: gripper-only segmentation is
  measured too coarse — median open↔close interval 16.3 s merges grasp/carry/release);
  (3) report **boundary agreement in both directions**: detector boundaries falling
  within a small window of a human boundary, and human boundaries with a detector
  boundary within the same window (window = pilot quantity, set at setup, filed with
  results). Per family, never pooled silently.
- **Seat / inputs:** offline analysis; the vision check runs on popos! GPU under
  `fleetbots`. Inputs: the 239-episode ArmnetBench LeRobot dataset (the FL lane's copy,
  DGX-resident; staging to popos! is a read-only copy — EXT-MATCHED is not touched).
- **Judging route:** **numeric** agreement against the human segmentation, which is the
  ground truth of this exercise by construction; no panel.
- **Output artifact:** `SEGVAL_RESULTS.md` (per-family agreement table) + the
  hand-segmented subset filed as a record in this folder.
- **Gate — why design-only today:** three work items precede any run: dataset staging to
  the seat, the hand-segmentation labour itself, and the detector implementation. None
  is a guarded sim launch; each is named here so the cell's launch day is a checklist,
  not a design session.

---

## S0-f · ATOM-AUDIT — audit of the 103 against the event-defined atom definition — DESIGN COMPLETE; records work, launchable on filing of the audit script

- **Question:** do the phases already labelled in the certified corpus actually satisfy
  the adopted primitive definition — **one contact-state transition ending in a stable,
  visually verifiable state** (primitive-length consultation, founder-adopted
  2026-12-02 ~19:36 CT)?
- **Procedure (frozen):** for every labelled phase in the 103 certified packages'
  segmentation records, classify the phase against the definition from the record
  (trajectory telemetry + phase labels): **ATOM** (exactly one contact transition, ends
  in a stable verifiable state) · **MERGED** (contains >1 contact transition — a
  re-segmentation target for Tier 2) · **NO-CONTACT** (pure transport/dwell — classified,
  not failed; transport atoms are legitimate under the definition as measured) ·
  **UNVERIFIABLE-END** (end state not checkable from the record). Tallies per family and
  corpus-wide; every MERGED phase is listed by package + phase, since those are the
  concrete Tier-2 re-cut list.
- **Seat / inputs:** records analysis over the local corpus export
  (`~/workspace/zk0-corpus-20261201/`) and the primitive-length corpus measurements
  (`primitive-length-20261202/measure_out.json` + appendix) — no sim, no checkpoint, no
  guard slot needed.
- **Judging route:** **numeric / records audit** against the filed definition. A phase
  whose classification is disputed on the record goes to the two-judge panel route
  (video read) for adjudication; undisputed classifications stand on the telemetry.
- **Output artifact:** `ATOM_AUDIT.md` — per-package phase table + corpus tally + the
  MERGED re-cut list for Tier 2.
- **Coverage caveat (filed, not smoothed):** phase labels exist for only part of the
  corpus (10/54 distinct trajectories; none for eye or ring — same evidence as S0-c).
  The audit reports the labelled coverage as its n and names the unlabelled remainder a
  **coverage gap** feeding the Tier-2 data spec — it is not a pass for the unlabelled
  packages.

---

## TIER-2 PREREQUISITE — SEGMENT-QUALITY GATE (founder direction, 2026-12-03 ~07:18 CT)

**Why this gate exists (founder, voice, 2026-12-03 ~07:17–07:18 CT).** The certified sim
solutions carry imperfections (long pauses, jitter, backtracking), and — the point of this
amendment — **the 239 ArmnetBench teleop episodes do too**: the human teleoperator's
contact is not always clean (missed or awkward first contact on the cable, the ring, and
other task objects). Naive segmentation of those episodes would cut fumbled attempts into
"primitives" that teach the driver a motion that does nothing useful. Segmentation alone
is therefore not sufficient for Tier 2: **every candidate segment passes a quality gate
before it may enter training data.**

**The gate.** A candidate segment (a contact-transition-bounded span produced by the
segmentation step) enters the Tier-2 training data **only if all three hold**, each read
from the episode's own record (telemetry + end-state), never from impression:

1. **The contact transition actually occurred.** The segment's defining contact-state
   change (e.g. gripper close onto the object, object leaving its support) is present in
   the telemetry — a segment whose named contact never happened is not a demonstration of
   that primitive, whatever its label says.
2. **The end-state predicate held at segment end.** The segment ends in the stable,
   verifiable end state its canonical label claims (the Q1 schema's observable end-state
   predicate) — the same predicate the Navigator verifies against at run time.
3. **The segment is clean by measured criteria:**
   - **Single successful contact attempt** — exactly one contact attempt inside the
     segment; a missed/awkward first contact followed by a retry inside the same span
     fails the segment (the retry is a separate candidate segment, judged on its own).
   - **Duration within the family's measured phase-duration distribution** — the
     reference distribution in the record is the primitive-length corpus
     (`~/workspace/research_notes/primitive-length-20261202/SYNTHESIS.md` +
     `EVIDENCE_CORPUS.md`, measured on certified solutions): phase median 2.5 s
     (Q1 1.45 s, Q3 5.5 s); per-label medians — close ≈ 1.4 s, lift ≈ 2.44 s,
     release ≈ 2.64 s, carry ≈ 6.5 s, descend ≈ 8.5 s, retreat ≈ 6.25 s; irreducibly
     long atoms exist (cable steer ~22 s, tool insert ~38 s), so duration is judged
     **against the phase-class distribution, never against an absolute cap** (D5's
     relative budget governs length, per the corpus recommendation). **No numeric
     duration cut is asserted in this filing** — the census (S0-g) reports the teleop
     per-family distributions themselves, and the gate's exact duration criterion is a
     Tier-2-spec item derived from those measurements and ratified with the spec.
     Caveat filed with the reference: the corpus distribution was measured on certified
     **sim solutions**, not on teleop; it is the only measured phase-duration
     distribution in the record, and S0-g measures the teleop distributions directly so
     the Tier-2 spec can adopt teleop-derived references.
   - **No backtracking span inside the segment** — no sub-span in which the end-effector
     reverses along its approach path and re-executes ground already covered (the
     backtracking defect class the founder named in the certified solutions applies to
     teleop segments identically). Dead pauses and jitter are handled the same way the
     founder directed for the cutting pass: dead time at segment edges is trimmed by the
     cut itself; a segment whose interior is dominated by pause/jitter fails the
     duration/contact criteria above on measurement, not on a separate invented rule.

**Selection, never fabrication (arm-realism rule).** Fumbled segments are **EXCLUDED**,
never smoothed, retimed, or edited into fake-clean motion. The gate *selects* clean
demonstrations that the human actually performed; it does not manufacture demonstrations
nobody performed. A family whose clean yield is too small is a **data finding for the
Tier-2 spec** (collect or derive more, per the spec's own governance) — it is never
fixed by relaxing the gate silently or by cleaning fumbles into passes.

**Tier-2 spec obligation (founder review).** The Tier-2 training-data spec (PRIM-001's
D3 output to the FL lane) **must report this gate's per-family yield and exclusion
counts** — candidates in, segments passed, segments excluded per failure reason
(no-contact / end-state-not-held / multi-attempt / duration-outlier / backtracking) —
so the founder reviews what the gate kept and what it threw away, per family, before
any training cell is designed on the surviving data. The census below produces those
numbers.

---

## S0-g · FUMBLE — fumble census over the 239 teleop episodes — DESIGN COMPLETE; gated on dataset staging + candidate segmenter (S0-e gate items)

- **Question (founder, 2026-12-03 ~07:18 CT):** how much of the 239-episode teleop corpus
  survives the segment-quality gate? Per family, how many candidate segments pass, and
  how many fail — and for which measured reason? This is the yield number the Tier-2 spec
  is written against; without it, the spec would assume the full 239 episodes are usable
  demonstrations, which the founder's observation says they are not.
- **Procedure (frozen):** (1) produce candidate segments for every episode with the
  automatic segmenter of S0-e (gripper events + EE-kinematic change points + vision
  check — the same candidate boundaries SEGVAL validates against hand segmentation);
  (2) score every candidate segment against the segment-quality gate above, from the
  episode telemetry: contact-transition presence (gripper/object-contact state change
  inside the span), contact-attempt count (distinct approach-and-contact attempts inside
  the span), end-state predicate at segment end (object state vs the canonical
  predicate), segment duration against the measured phase-class distribution (corpus
  reference filed above; the census also **outputs the teleop per-family duration
  distributions** — medians + quartiles per family × phase class — as the Tier-2 spec's
  derivation input), backtracking spans (EE path reversal with re-coverage inside the
  span); (3) tally per family (block 49 · eye 50 · ring 50 · tool 50 · cable 40 episodes
  — the ArmnetBench construction of record): candidates, passes, exclusions by reason.
- **Seat / inputs:** offline telemetry analysis; the vision check runs on popos! GPU
  under `fleetbots` (same seat class as S0-e). Inputs: the 239-episode ArmnetBench
  LeRobot dataset (`armnet/armnetbench_v01_lerobot_so101`; FL lane's copy, DGX-resident).
- **Judging route:** **numeric** — every gate criterion is a telemetry/record read.
  Segments whose gate read is disputed or unclassifiable from telemetry go to the
  two-judge sandboxed panel route (video read) for adjudication, per the S0-f practice;
  undisputed reads stand on the telemetry.
- **Output artifact:** `FUMBLE_CENSUS.md` — per-family yield table (candidates / pass /
  excluded-by-reason), the teleop per-family × phase-class duration distributions, and
  the excluded-segment list by episode + span (the concrete record the Tier-2 spec's
  yield reporting is built from).
- **Gate — why this cell does not execute today (evidence, verified 2026-12-03
  ~07:19 CT):** the census's two inputs are not in place. (i) **Dataset staging:** the
  239-episode dataset is DGX-resident (the FL lane's copy); it is **not staged on
  popos!** (checked the `fleetbots` seat tree this morning — no dataset directory) and
  not held locally — staging it is S0-e gate item (1), a read-only copy that does not
  touch EXT-MATCHED. (ii) **Candidate segmenter:** the census consumes the automatic
  segmenter's candidate boundaries, which are S0-e gate item (3) (detector
  implementation); scoring hand-cut boundaries instead would measure a different
  pipeline than the one Tier 2 will use. The census launches the day both S0-e items
  land — it is queued directly behind SEGVAL's staging + detector work, and its output
  is a named Tier-2-spec input.

---

## Step 0 status summary (2026-12-03 ~07:17 CT; S0-g + quality gate added ~07:19 CT)

| Cell | Name | State |
|---|---|---|
| S0-a | CHUNKCFG | **EXECUTED** — both checkpoints chunk 50 / steps 50 (result above) |
| S0-b | DECOMP | **PREREGISTERED + LAUNCHED** — 30 runs, CKPT-B, popos! under guard |
| S0-c | HANDOFF | Design complete — gated on S0-c-prep (boundary derivation from certified telemetry) |
| S0-d | NAV-REPLAY | Design complete — gated on a named Navigator verifier implementation |
| S0-e | SEGVAL | Design complete — gated on dataset staging + hand-segmentation + detector build |
| S0-f | ATOM-AUDIT | Design complete — records work; runs on the audit script's filing |
| S0-g | FUMBLE | Design complete — gated on dataset staging + candidate segmenter (S0-e gate items 1 + 3); produces the segment-quality gate's per-family yield for the Tier-2 spec |

*End of scoping. The (b) grid above is frozen as written; any change to a string, cell, or
the interpretation table after the first DECOMP run is a new filing, never an edit.*
