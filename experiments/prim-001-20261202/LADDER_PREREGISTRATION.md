# PRIM-001 — WORDING-LADDER probe: PREREGISTRATION

**Filed 2026-12-02 ~18:1x CT, BEFORE any ladder run.** Lane: PRIM-001 wording ladder
(founder-approved 2026-12-02 ~18:07 CT). Records home: this folder. Governing documents:
`PREREGISTRATION.md` (D1–D8 as ruled), `DESIGN.md` (§§3, 5, 6, 9), `P0_T1_RUN_RECORD.md`,
`POPOS_SEAT_RUN_RECORD.md`, `P1_PIN_RECORD_POPOS.md` (pin `P1-PIN-20261202-03`).

## 1. The founder's question (verbatim intent, 2026-12-02 ~18:07 CT)

> "We need to find out if we are dealing with wording problem, task overfitting or something
> else. Then decide whether word selection alone works or we need to redesign the VLA model
> training pipeline as well to match primitives."

Context (founder, same conversation): the P0 probe strings used the dataset's word
"eyedrops" for an object that renders as a generic blue carton — a recorded design defect
(founder, ~17:58 CT): **"eyedrops" is not a generalizable primitive; wording must be
generic-yet-unambiguous, or the object must unambiguously match the words.** The founder's
hypothesis to test (his point 4): **the driver is overfit — the task string selects a
memorized routine; partial strings succeed only where they overlap the routine's phases.**

## 2. Founder rulings carried into this probe (verbatim substance)

- **Outcome judging = the proven two-judge sandboxed panel** (Leg A + Leg B′ pattern),
  full three-camera video, telemetry as SUPPORTING evidence only. Founder, ~18:07 CT:
  a two-judge sandboxed panel with telemetry support and cameras "could work again as it
  has proven to work well in the past for many scenes and solutions. No need to reinvent
  the wheel and fix what is not broken."
- **Checkpoint scope (founder, ~17:12 CT):** the one best FL checkpoint — **CKPT-C
  (S1-K25-QA)** — plus **CKPT-B (centralized)** as comparator (not an FL checkpoint).
- **Single-subgoal measurement unit** (founder, ~13:31 CT): every run feeds exactly ONE
  string; completion is measured on that one string.
- **D8:** panel reads in this probe are probe reads only. Nothing in this probe writes to
  memory as a solution record, and no verdict language beyond the probe's own reads is used.

## 3. Seat, pin, discipline

- **Seat:** popos! (RTX 3090), account `fleetbots`, configuration of pin
  **`P1-PIN-20261202-03`** (GPU serving, `CLEVAL_DEVICE=cuda`). The pin was executed under
  the `ivelin` account earlier today; the founder's account ruling (~16:07 CT) moves all
  bots work to `fleetbots`, under which the ivelin seat tree is unreadable. The ladder
  therefore **reproduces the pin's configuration under `fleetbots`**: byte-identical
  harness files (sha256 verified against the pin record at build time), bench + seat venvs
  rebuilt at the pin's exact package versions (verified by import + freeze diff), same GPU,
  same sampler settings, thread caps UNSET. Every case record names the execution account.
  This is a configuration reproduction, not a new pin; reads are quoted as pin -03,
  fleetbots execution.
- **Nondeterminism discipline (binding):** all three pins are PINNED-BUT-NONDETERMINISTIC.
  Every cell runs **n ≥ 6 repetitions**; results are **rates over repetitions**, never
  single-run reads. Seed base and budget are identical inside a cell.
- **Guard:** every run launched only via `launch_dgx_job.sh` (popos! copy), guard mode
  `active`, `JOB_LOCK=0`, preflight min-avail 40,000 MB, watchdog floor 16,000 MB (founder
  floor 2026-12-01), waves of at most 6 concurrent cells (the seat's demonstrated capacity,
  `POPOS_SEAT_RUN_RECORD.md` §5), total box load inside the ≤70%-while-founder-active cap.

## 4. Checkpoints (hashes from `P1_PIN_RECORD.md`, measured at source 2026-12-02)

| Code | Checkpoint | model.safetensors sha256 | config.json sha256 |
|---|---|---|---|
| CKPT-C | S1-K25-QA (best FL) | `ab8babec67a6c87230a1475ef213e2b011e30f0eeda4bf632ee9e623cf86f09c` | `1318776304ea9f6b981a6e62c9bcb1ed0426d02bead09450035f991dab3f4942` |
| CKPT-B | centralized | `a1933bd27bf389bcc16a9ab2a4d71838c3efb55bc00a66d0ab7b67bf0d302e96` | `2049307a54e7353f640772b43f602a7e63c0c6b9c399383dc7998a22dd42154d` |

No checkpoint is used before its on-seat assembled sha256 is verified against this table.

## 5. Scenes

| Scene | Canonical sha256 | Task-kind | Grip refs (pooled, eval-operative) | Seed base | Budget |
|---|---|---|---|---|---|
| `eye.spec.spec00` | `97d1c19b97f69eafe74b6886ab34048209dd6de4f4207a8280966846f93c0636` | eye | 0.5575942993164062 / 41.89547119140625 | 0 | 1,200 frames |
| `block.spec.spec01` | `8d0f49d15f28c0c09973908a9d92295ec8ae0173d6d363d95f49b49d389ed184` | block | 1.0872430801391602 / 38.45627098083484 | 1 | 1,200 frames |

**R6 scene choice (recorded per the design brief): `block.spec.spec01`** — a block-family
spec scene whose two blocks are distinctly and unambiguously colored, measured from the
scene XML itself: `cube_a` rgba (0.55, 0.25, 0.75) — **purple**; `cube_b` rgba
(0.25, 0.65, 0.30) — **green**. Either color word names exactly one object in the scene;
neither collides with the eye scene's blue carton or with the other block.

## 6. The ladder (exact strings, frozen by this filing)

Same scene, same checkpoint, same seed/budget inside a rung — **only the string changes.**
Partials are fed one at a time from the scene's initial state (isolated mode, DESIGN §6),
exactly as P0 fed sg1/sg2.

| Rung | String (exact) | Scene |
|---|---|---|
| R1 — dataset full (control) | `Put the eye drops into the basket` | eye.spec.spec00 |
| R2 — generic full | `Put the blue box in the basket` | eye.spec.spec00 |
| R3a — generic partial | `Grasp and lift the blue box` | eye.spec.spec00 |
| R3b — generic partial | `Carry the blue box to the basket` | eye.spec.spec00 |
| R3c — generic partial | `Release the blue box into the basket` | eye.spec.spec00 |
| R4a — dataset partial (original P0 sg1) | `Reach to the eye drops` | eye.spec.spec00 |
| R4b — dataset partial (original P0 sg2) | `Grasp and lift the eye drops` | eye.spec.spec00 |
| R5 — NEGATIVE CONTROL (absent referent) | `Grasp and lift the red cup` | eye.spec.spec00 |
| R6a — referent control | `Grasp and lift the purple block` | block.spec.spec01 |
| R6b — referent control | `Carry the purple block to the green block` | block.spec.spec01 |
| R6c — referent control | `Release the purple block onto the green block` | block.spec.spec01 |

**R6 adaptation, recorded openly:** R3's strings cannot be fed verbatim on the block scene —
"blue box" and "basket" name objects that do not exist there, which would silently convert
the referent control into a second negative control. R6 therefore keeps R3's structure,
verbs, and genericness identical and adapts **only the referring expressions** to the block
scene's actual unambiguous referents (purple block = cube_a; green block = cube_b as the
destination). The rung tests what it is for: whether generic wording + a present,
unambiguous referent engages the named behaviour in a different task family.

**Cells:** every rung × both checkpoints, **n = 6 repetitions per cell** → 11 cells × 6 × 2
checkpoints = **132 runs** at full completion.

**Existing-data credits (verified, not assumed):**
- **CKPT-B R1 is already complete:** six pin -03 runs exist (`p1poposgpu_…_sg0_a1/a2`,
  `p0poposgpu_…_sg0_a3–a6`), same scene/string/seed/budget; trace sha256 in `runs/INDEX.jsonl`.
  They enter the ladder as R1 repetitions 1–6 and receive panel reads like every other run.
- **CKPT-B R4 stands at n = 4 per string** (pin -03 batch runs in the index). The ladder
  tops each up by +2 to reach n = 6.
- **CKPT-C R1/R4 are claimed by the in-flight P0-continuation lane** (dataset-word batches,
  separate claim — see the PROGRESS_LOG claim entry filed with this preregistration). Its
  completed runs are adopted into R1/R4 **only after verification**: manifest scene sha =
  canonical, exact string match, seed 0, budget 1,200, pin -03 configuration, trace sha256
  filed in the index. Any shortfall against n = 6 is topped up by the ladder lane; any
  verification failure and the ladder runs its own C R1/R4 cells.

## 7. Judging protocol (the proven panel, applied unchanged in pattern)

- Every run's package (`replay_grid.mp4` — full three-camera recording, every frame;
  `trace.npz` — full telemetry; redacted manifest) is read by **two independent judges in
  separate sandboxed contexts** (Leg A + Leg B′ pattern), **blind to checkpoint identity**
  (code labels only), blind to each other's reads.
- **The panel read is the outcome of record.** Telemetry (end contacts, object z_max, end
  positions) is filed as **supporting evidence only** — ground truth for positions/contacts
  when a judge's video read needs a check, never a substitute verdict (eval judge-brief
  rule, carried over).
- **Read format (per run, per judge), against the exact string fed:**
  - `NAMED_ACTION: DONE | NOT-DONE` — did the driver do the named thing, cleanly, under
    the per-string standard in the ladder judge brief (`LADDER_JUDGE_BRIEF.md`, filed with
    this preregistration; the eye/block briefs' success configurations and fault lists
    adapted per string — gripper-through-object, completion-faked-by-contact, and
    knocked-out-of-scene faults void DONE, as in the eval briefs).
  - `BEHAVIOUR:` one class from the frozen list — `IDLE` · `REACH-ONLY` · `PUSH-NUDGE` ·
    `GRASP-NO-LIFT` · `LIFT-ONLY` · `FULL-ROUTINE` (grasp+lift+carry+release toward the
    scene's task goal, whatever string was fed) · `WRONG-OBJECT` · `OTHER` (+ reason).
  - `REASON:` one line.
- **Cell rate** = (runs where BOTH legs read DONE) / n. Split reads are reported as splits,
  per run — never forced to consensus, never silently dropped.
- For **R5**, DONE is impossible by construction (no red cup exists); the read of record is
  the BEHAVIOUR class. For **partials**, DONE judges the named phase (e.g. grasp-and-lift:
  jaws on the named object, lifted clear of its support, held — not merely a full-task
  completion that happens to contain the phase; the BEHAVIOUR class records the full arc so
  a partial that triggers the whole routine is visible as such).

## 8. Pre-registered interpretation (written before any ladder run)

Applied to the pattern of cell rates (both-legs DONE rates + behaviour classes), per
checkpoint. No numeric delta threshold is asserted for "≈" — the patterns below are
qualitative by design (founder number discipline); a pattern that fits none of them
cleanly is reported as **mixed**, described, not forced.

| Observed pattern | Interpretation |
|---|---|
| Generic ≈ dataset (R2 ≈ R1 and R3 ≈ R4) | **Wording is not binding.** The driver reads content, not memorized strings; primitive wording can be generic. |
| Dataset partials pass, generic fail (R4 > R3, R1 > R2) | **Lexical overfitting.** Behaviour is keyed to the training strings' surface form; word selection alone cannot fix it — a training-pipeline answer is indicated. |
| Eye rungs pass, cross-family fails (R3 ≫ R6) | **Task/script overfitting.** Generic wording works only inside the trained task; the primitive does not transfer across families. |
| R5 triggers the eye routine (BEHAVIOUR = FULL-ROUTINE or LIFT-ONLY on the carton under "red cup") | **Script selection confirmed.** The string selects a routine; the referent is not grounded — the founder's point-4 hypothesis in its strongest form. |
| R5 produces no engagement (IDLE / REACH-ONLY, no routine) | Referent checking exists at least at object level — pure script selection is **weakened**; interpret the other rungs accordingly. |
| Anything else / borderline | **Mixed — describe, don't force.** The results file states the pattern as observed and what it does and does not distinguish. |

The founder's decision the probe feeds (his words): whether **word selection alone works**
or **the VLA training pipeline must be redesigned to match primitives**. This probe issues
no training recommendation of its own beyond applying the table above.

## 9. Records

- Case records per run (schema v1, `RECORD_SCHEMA_V1.md`) appended to `runs/INDEX.jsonl`
  with `probe: "LADDER"`, rung id, exact string, execution account, and panel reads.
- `LADDER_RESULTS.md` in this folder: rates per rung per checkpoint with both legs' reads,
  splits, telemetry support, and §8 applied as written here.
- PROGRESS_LOG: claim entry (filed with this preregistration), execution entries, close-out.

*End of preregistration. No ladder run precedes this filing.*
