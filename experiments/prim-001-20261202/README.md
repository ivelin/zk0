# Experiment PRIM-001 — Subtask Primitive Optimization

**Branch:** `experiment/prim-001-20261202` (this branch is the experiment's public record home — every experiment gets a dedicated branch; the records live here. This branch is not a PR.)
**Base:** `main` @ `0a3ce1827a0b6a50ecb19b64bc61c307493032d3`.
**HF pointer:** [zk0bot/prim-001-20261202](https://huggingface.co/datasets/zk0bot/prim-001-20261202) @ [`b5bab46d`](https://huggingface.co/datasets/zk0bot/prim-001-20261202/tree/b5bab46d8980d61dc5ba077713debcdae1c43ccd) — a link-only pointer card on Hugging Face; the records live only on this branch (one canonical public home per record).

## The experiment

PRIM-001 searches for the smallest set of task-agnostic subtask primitives — and the subgoal wording/packaging for each — that lets the existing checkpoints (centralized + federated) execute whole tasks reliably as chained single-subgoal runs under the plan–navigator–driver loop. The search runs on the checkpoints that already exist, before any training or architecture change is considered (founder directive, registered in `PREREGISTRATION.md`). Founder reliability bar (decision D1, provisional): **80% success on the full chained task**. The founder decision set D1–D8 was completed on 2026-12-02 and is registered as amendments in `PREREGISTRATION.md` and aligned notes in `DESIGN.md`.

## Records in this folder

- `PREREGISTRATION.md` — the pre-registration, including the founder decision set D1–D8 as dated amendments (the decisions of record)
- `DESIGN.md` — the experiment design, aligned to the D1–D8 rulings
- `EXPERT_VERIFICATION.md` — independent expert verification of the design (verdict: sound as revised, not as stated)
- `P0-P2_SCOPING.md` — scoping of the precondition probes: P0 subgoal-addressability, P1 determinism/serving pin, P2 measured pilot (which derives the lockbox size, kill-criteria margins, and trial counts for founder ratification)
- `P1_PIN_RECORD.md` — P1 pin `P1-PIN-20261202-01` (DGX seat, CPU serving): checkpoint/harness hashes, serving configuration, and the determinism demonstration result
- `P1_PIN_RECORD_POPOS.md` — P1 pin extension for the popos! seat (CPU + GPU serving configurations), filed before the first popos! run
- `P0_T1_RUN_RECORD.md` — the P0-T1 probe run record (DGX, throttled alongside live FL training)
- `RECORD_SCHEMA_V1.md` — the record schema every run is filed under (complete-reproducibility + training-data-usability standards)
- `runs/INDEX.jsonl`, `runs/*.case.json` — the per-run index and case records for the P0-T1 runs

## Status (2026-12-02)

- Decision set D1–D8: **complete** (all ruled 2026-12-02).
- P0-T1: **executed** on the DGX seat — CKPT-B (centralized) × `eye.spec.spec00` × three subgoal strings, 4/4 runs complete (see `P0_T1_RUN_RECORD.md` and `runs/`).
- P1 determinism demonstration on the DGX CPU-serving pin: **FAILED** — the identical seeded pair diverged from frame 0 and straddled the PASS end-state, so the pin stands as **pinned-but-nondeterministic** and no P0 verdict is issued from single runs under it. The P0-T1 measurements are provisional observations. (See `P1_PIN_RECORD.md` for the evidence and the filed follow-ups.)
- Derived quantities (D4 lockbox size, D7 kill-criteria margins, D1 trial counts) are **not yet numbers**: they are derived from the P2 pilot and ratified by the founder at pre-registration finalization.

## What is not in this folder

The lane's internal progress log and internal placement/hand-off notes are not published: they contain personal-machine administration detail and internal board mechanics that are not part of the reproducibility package. Every claim a visitor needs to verify — the design, the decisions, the pins, the run records — is in the files above.

## Update 2026-12-02 (evening) — wording ladder, CKPT-B complete

- `LADDER_PREREGISTRATION.md` — wording-ladder preregistration (rungs R1-R6, frozen strings, interpretation table).
- `LADDER_JUDGE_BRIEF.md` — two-judge sandboxed panel brief (full three-camera video; telemetry supporting only).
- `LADDER_RESULTS.md` — CKPT-B ladder judged 66/66 by both panel legs: R4a/R4b (dataset partials) 6/6 DONE; R1/R2/R3/R5 0/6; R6a 2/6. CKPT-C ladder COMPLETE + judged 66/66 (LADDER_RESULTS Addendum A1-A6): R4a 2/6, all other rungs 0/6, total DONE 2/66 - no lexical binding for CKPT-C (pre-lexical). Wording ladder fully closed, 132/132 runs.
- `POPOS_SEAT_RUN_RECORD.md`, `RECORD_SCHEMA_NAV_SPEC_NOTE.md` — seat + record-schema records.
- `runs/` — INDEX.jsonl extended (+66 ladder lines); 52 new `ladder_*.case.json` case files.
- Held locally (unchanged): PROGRESS_LOG.md, BET_PLACEMENT.md, D1_RULING_NOTE.md.

## Update 2026-12-03 — Step 0 scoped; Tier-2 sim-corpus proposal

- `STEP0_SCOPING.md` — Step 0 diagnostics scoped: S0-a chunk-config executed (both checkpoints chunk_size 50 / n_action_steps 50); S0-b noun x verb decomposition preregistered and launched on popos! (30 runs, CKPT-B); S0-c/d/e/f/g design-complete with launch gates named; segment-quality gate filed as a Tier-2 prerequisite.
- `SIM_PRIMITIVE_CORPUS_PROPOSAL.md` — Tier-2 corpus proposal: certified sim scenes re-solved smooth as the primitive corpus (not cut-and-stitched teleop fragments); ~10% stratified holdout locked out; federated construction = five clients, one per task family; training configuration = best FL only (S1-K25-QA configuration).

## Update 2026-12-03 — slicing pilot, composition-smoothing review, smooth re-solve pilot

- `slicing-pilot-20261203/INDEX.md`, `slicing-pilot-20261203/VERIFICATION.md` — slicing pilot index + independent verification (10 certified solutions drawn, one twin + one spec per family; SELECTION.md held locally this pass — it carries local private paths).
- `composition-smoothing-review-20261203/` — four-expert review of the composition-smoothing proposal (all four rejected the stage as drawn): `EXPERT_A_ROBOTICS.md`, `EXPERT_D_GROK_REDTEAM.md`, `GROK_BRIEF.md` (EXPERT_C_AGY_SIM2REAL.md held locally this pass — it carries a private machine path).
- `smooth-resolve-pilot-20261203/PILOT_DESIGN.md` — smooth re-solve pilot design (certified trajectory as solver hint; Pareto dominance over each scene own certified baseline; terminal dwell ruled: actively simulated settles only, 12 frames = 0.60 s derived from the pooled still-run median).
- `smooth-resolve-pilot-20261203/RESULTS.md` — pilot results: 5 of 11 attempts completed + dominate on 3 of 4 scenes; 5 dwell variants all held; 10 packages queued for the two-judge sandboxed panel, none judged yet.
- `smooth-resolve-pilot-20261203/runs/RUN_MANIFEST.md` — run manifest for the pilot batches.

## Records update — 2026-12-03 15:43 CT pass

- Smooth re-solve pilot panel: panel-results/LEG_A_VERDICTS.md + LEG_BPRIME_VERDICTS.md (10/10 PASS both legs) and panel-results/FOUNDER_REVIEW_20261203.md (cable A / cable AD re-issued DISPUTED by the founder); updated smooth-resolve-pilot-20261203/RESULTS.md + FOUNDER_REVIEW.md.
- Postmortem panel: postmortem-panel-20261203/ (3 expert postmortems + RECONCILIATION.md).
- Smoothing-skill review: smoothing-skill-review-20261203/EXPERT_1_CLAUDE.md (+ duration addendum), EXPERT_3_GROK.md (+ duration addendum). The agy expert files are held this pass (private machine paths), named in the staging manifest.
- Founder-eye postmortem: founder-eye-postmortem-20261203/ (3 experts + RECONCILIATION.md).
- Criteria measurement pass: criteria-measurement-pass-20261203/REPORT.md (+ PHASE1_INVENTORY.md, RUN_LOG.md) — candidates derived, no thresholds set.

## Update 2026-12-03 — frontier-model smoother pilot 2

- `smooth-resolve-pilot-2-20261203/PREREGISTRATION.md` + `ATTEMPTS.md` — pilot 2 pre-registration (roster frozen per F10; criteria as ratified 2026-12-03) and every attempt design logged before execution.
- `smooth-resolve-pilot-2-20261203/panel-queue/*/PACKAGE.md` — 10 panel-ready packages (ep411 E5 + dwell, eye Y1/Y5 + dwells, spec03 P1/P5 + dwells), QUEUED, not judged; cable slot is a shortfall (0/5 completers, mechanism in the lane RESULTS, held locally this pass — it carries a private machine path).
