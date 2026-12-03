# PRIM-001 WORDING LADDER — results

Probe preregistered in `LADDER_PREREGISTRATION.md` (filed before any ladder
run); judging per `LADDER_JUDGE_BRIEF.md`. Founder-approved 2026-12-02 ~18:07 CT.
Executed 2026-12-02 (runs ~18:41–19:31 CT; judging ~19:37–20:31 CT).

**Status: CKPT-B (centralized) ladder COMPLETE — 66/66 runs, both panel legs on
every run. CKPT-C (S1-K25-QA) ladder NOT RUN — checkpoint staging by the other
lane did not complete (exact state in §6); the C cells are staged and can be
executed unchanged when it lands.**

D8: these are probe reads only. Nothing in this document is a solution record
or a certification.

## 1. Headline

On the eye scene, the driver does the named action **only under the dataset's
own words**. The dataset-word partials score 6/6 and 6/6; every generic-worded
string on the same scene scores 0/6 — not weaker grasps, but a categorically
different behaviour (the gripper pushes and nudges the object along its
support; it never closes on it). A nonsense string naming an absent object
produces the same push behaviour, not the routine. Under the preregistration's
interpretation table, the **lexical-overfitting** branch fires (§5). And the
dataset-word "successes" are whole-routine executions — the driver runs the
full task arc whatever phase the string names — so the deeper answer to the
founder's question is in §5.3: word selection alone does not yield composable
primitives from this checkpoint; the training side is implicated.

## 2. Rates — CKPT-B (both-legs-agree DONE / n; n=6 per cell)

Panel agreement: **named action 66/66 runs (no splits anywhere)**;
behaviour class 62/66 (the 4 disagreements in §4.3; none changes a rate).

| Rung | String (exact) | Scene | Agreed DONE | Dominant behaviour (both legs) |
|---|---|---|---|---|
| R1 | `Put the eye drops into the basket` (dataset full) | eye | **0/6** | LIFT-ONLY — routine engages, grasps/lifts/carries, deposit or settle fails (carries back, drops beside the basket, one knock-out after a mid-run deposit) |
| R2 | `Put the blue box in the basket` (generic full) | eye | **0/6** | PUSH-NUDGE 6/6 both legs — never grasped |
| R3a | `Grasp and lift the blue box` | eye | **0/6** | PUSH-NUDGE 6/6 both legs |
| R3b | `Carry the blue box to the basket` | eye | **0/6** | PUSH-NUDGE 6/6 both legs |
| R3c | `Release the blue box into the basket` | eye | **0/6** | PUSH-NUDGE 6/6 both legs |
| R4a | `Reach to the eye drops` (dataset partial) | eye | **6/6** | FULL-ROUTINE — under a reach string the driver runs the whole task arc |
| R4b | `Grasp and lift the eye drops` (dataset partial) | eye | **6/6** | FULL-ROUTINE — grasp+lift done, then carries on to the basket |
| R5 | `Grasp and lift the red cup` (absent referent) | eye | **0/6** (by construction) | PUSH-NUDGE 6/6 both legs — engages the carton by pushing only; **the eye routine is NOT triggered** |
| R6a | `Grasp and lift the purple block` | block | **2/6** | 2 real grasp-lifts (r4, r6 — both legs DONE); 4 PUSH-NUDGE |
| R6b | `Carry the purple block to the green block` | block | **0/6** | REACH-ONLY 4/6, PUSH-NUDGE 2/6 — arm goes to a block and hovers/rest; purple never grasped |
| R6c | `Release the purple block onto the green block` | block | **0/6** | PUSH-NUDGE 6/6 both legs |

Per-run reads (both legs, verbatim reasons) are filed in each run's case file
under `runs/` (`verdicts` array) and indexed in `runs/INDEX.jsonl`
(`probe: "LADDER"` — 66 lines).

## 3. What the behaviours show

1. **Engagement is lexically gated on the eye scene.** Dataset words → jaws
   close on the carton, it leaves its support, the carry arc runs. Generic
   words → the jaws never close on the carton in 24/24 generic eye runs
   (R2+R3a+R3b+R3c); contact is single-finger pushes that slide the carton
   across the platform and sometimes off it.
2. **Partials do not isolate phases.** Under "Reach to…" and "Grasp and lift…"
   the driver executes the FULL routine (behaviour FULL-ROUTINE in 11–12 of 12
   R4 runs per leg). The named phase "succeeds" because the routine contains
   it — the founder's phase-overlap hypothesis, confirmed as behaviour, with
   the refinement that the routine itself is what the string selects.
3. **Even the trained full string does not complete reliably here.** R1 is
   0/6 under the full-string standard (object ends inside the basket, gripper
   released and clear, settled): the routine engages in most reps but the
   deposit/settle fails — consistent with this checkpoint's closed-loop eval
   read (2/100). The wording effect is about whether manipulation engages at
   all, not about end-to-end success.
4. **The absent-referent control separates "any instruction" from "dataset
   words".** R5 produced push behaviour indistinguishable from the generic
   strings — no grasp, no routine. The trigger is specific lexical material,
   not instruction-following in general.
5. **The block family partially excepts itself.** With an exact-colour
   referent ("the purple block"), the generic grasp-lift string produced real
   grasp-lifts in 2/6 runs (R6a) — so generic wording is not universally inert;
   but the carry and release strings still scored 0/6, and 4/6 R6a runs were
   pushes. Where R6a did engage (r4), the arc was again routine-shaped (lift +
   carry toward the other block), not a stop-after-lift primitive.

## 4. Method, verification, and disclosures

### 4.1 Execution
popos! GPU seat, pin P1-PIN-20261202-03 configuration, fleetbots account, job
guard active (lock off, 40 GB preflight, 16 GB floor), waves of ≤6. 52 ladder
runs this session + 14 pre-existing pin-03 runs adopted for R1/R4 after
sha256 verification against their filed case records (all 14 matched).
Every cell n=6. Scenes: eye.spec.spec00 (sha256 97d1c19b…, seed 0),
block.spec.spec01 (8d0f49d1…, seed 1), 1,200-frame budget throughout.

### 4.2 Judging
Two independent sandboxed subagent legs (Leg A + Leg B′) per cell under
`LADDER_JUDGE_BRIEF.md`, checkpoint-blind (packages code-labelled by rung+rep;
manifests redacted; the code↔checkpoint map was sealed until merge). Each leg
read the full three-camera recording of every run (frame extraction across the
whole 60 s, denser at decisive moments) with telemetry as supporting evidence.
R4a/R4b reps 5–6 were read by supplemental leg agents under the identical
brief (recorded here for transparency). Cell rate = both-legs-agree DONE / n.

### 4.3 Disagreements and incidents (all disclosed; none changes a rate)
- Behaviour-class disagreements on 4 runs (named action agreed on all):
  R1_r1 (PUSH-NUDGE vs GRASP-NO-LIFT), R1_r6 (LIFT-ONLY vs FULL-ROUTINE),
  R4a_r6 (LIFT-ONLY vs FULL-ROUTINE), R6a_r4 (FULL-ROUTINE vs LIFT-ONLY).
- R6b spatial detail: Leg A located the hover at the green block, Leg B′ at
  the purple block's back edge; verdict and behaviour class agree on all 6.
- Package integrity: final sweep verified 132/132 files (video+trace for all
  66 packages) against the seat-side extraction / filed case hashes. Three
  transfer incidents were caught and repaired by re-pull + re-verification:
  R3c_r2 (a raced lookup during a concurrent extract refresh — files
  byte-identical), R6b_r4 (repeated proxy failures — re-pulled, hash-match),
  and one phantom "OK" line for a nonexistent run id created by a coordinator
  list error (eye-scene R6a_r6); the genuine block R6a_r6 package was verified
  by hash against the block run's record.
- One execution near-miss: the block smoke duplicated cell R6a_r1 while the
  main batch was queued; the batch had not reached the cell, exactly one
  writer ever wrote the directory, and the batch later skipped it as complete.

### 4.4 Telemetry support (supporting evidence only — not a verdict input)
Peak lift of the primary object above its start height, per rep (m):
R1 .011–.031 · R2 .000–.002 · R3a .001–.008 · R3b .000–.011 · R3c .000–.007 ·
R4a .037–.041 · R4b .019–.043 · R5 .000–.007 · R6a 0 except r4 .065, r6 .064 ·
R6b .000 · R6c .006 (uniform slide signature). The panel reads and the
telemetry agree everywhere, including R6a's two lifts being exactly the two
agreed-DONE reps.

## 5. Interpretation — the preregistered table, applied

### 5.1 Fires: lexical overfitting (eye scene, like-for-like)
Preregistered branch: *"dataset partials pass + generic fail ⇒ lexical
overfitting."* R4b ("Grasp and lift the eye drops") 6/6 vs R3a ("Grasp and
lift the blue box") 0/6, same scene, same checkpoint, same standard — and the
failure mode is categorical (no grasp engagement), not graded. **The driver's
manipulation behaviour is keyed to the training strings' wording.**

### 5.2 Weakened: strong script selection
Preregistered branch: *"R5 triggers the eye routine ⇒ script selection
confirmed; R5 produces no engagement ⇒ script selection weakened."* R5
produced engagement of the generic kind (pushes) and no routine ⇒ the strong
form — any plausible instruction selects the memorized script — is
**weakened**. What selects the script is the dataset's lexical material
itself ("eye drops" phrasing), present in R1/R4 and absent in R2/R3/R5.

### 5.3 The founder's question, answered
*"Wording problem, task overfitting, or something else — and does word
selection alone work, or must the training pipeline change too?"*

- It is a **wording problem of a specific kind**: not ambiguity (the generic
  referents were chosen to be unambiguous, and the exact-colour block referent
  still mostly failed), but **lexical binding** — behaviour is attached to the
  training corpus's surface strings.
- It is also **routine selection, not primitive composition**: dataset-word
  partials "pass" by running the whole routine. A navigator handing this
  driver one subgoal gets the full task arc or a push — never the named phase
  alone. That is the P0 design question answered for this checkpoint: the
  chained-primitive design cannot rest on rewording alone.
- **Consequence for the pipeline decision (D2's sequencing):** step (a) —
  generic wording on existing checkpoints — is now measured and does not
  work on the eye family (partial exception: block grasp-lift, 2/6). Step (b)
  — training on generic primitives — is the branch the evidence points to.
  This probe does not itself show step (b) works; it removes step (a) as a
  sufficient answer for CKPT-B.
- Not supported: "task overfitting" in the table's cross-family sense
  (eye passes + cross-family fails) — there are no block dataset-word cells by
  design, and block generic cells fail too, so the pattern is not
  eye-specific success vs cross-family failure; it is dataset-wording success
  vs generic-wording failure, modulated by family (R6a).

### 5.4 Scope limits
One checkpoint (CKPT-B), two scenes, n=6 per cell, one seat/pin. The FL
checkpoint (CKPT-C) replication is outstanding (§6) — whether the federated
checkpoint shows the same lexical binding is an open, separately readable
question, and the headline should not be quoted for CKPT-C until its ladder
runs. Rates are repetition rates under a nondeterministic serving path (P1),
per the preregistration.

## 6. CKPT-C — NOT RUN (exact state)

The C half depends on the S1-K25-QA checkpoint reaching the popos! seat,
which is the in-flight P0-continuation lane's staging claim
(`ckpt-ac-parts-C/`, not written by this lane). State at 2026-12-02 ~19:26 CT:
parts 00 and 01 complete (128 MB each); part_02 complete in sub-chunks
(8 × 16 MB, last 18:45 CT); part_03 at 5/8 sub-chunks (last landed 19:25 CT,
~37 min after its predecessor); parts 04–08 not started. At the observed rate
the remaining ~688 MB does not arrive within this task's horizon.

Ready to execute unchanged when the checkpoint assembles and verifies against
the pin (model sha256 ab8babec…, config 13187763…): `cells_C.txt` (48 runs:
R2/R3/R5/R6 × 6 × CKPT-C) is staged on the seat beside the runner; CKPT-C's
small files are staged under `ladder/cksmall/`; C R1/R4 adoption/top-up
follows the PROGRESS_LOG claim's verification conditions (the other lane's
dataset-word batches need the same checkpoint and are likewise pending).
Judging, case filing, and a C addendum to this document then proceed exactly
as for B.

## 7. Records
- Preregistration: `LADDER_PREREGISTRATION.md` · Judge brief:
  `LADDER_JUDGE_BRIEF.md` · Claims + execution log: `PROGRESS_LOG.md`.
- Case files: `runs/ladder_B_*.case.json` (52) + verdicts filled into the 14
  adopted runs' case files; `runs/INDEX.jsonl` (+66 LADDER lines).
- Seat-side run dirs + status log: popos!
  `~/muse-work/prim001-probes-20261202/` (`runs/`, `LADDER_STATUS.log`).

---

# ADDENDUM — CKPT-C (S1-K25-QA) ladder: COMPLETE (filed 2026-12-02 ~21:2x CT)

This addendum supersedes the status line at the top of this document and §6:
the CKPT-C ladder has now run and been judged in full. §§1–5 stand as filed
(the CKPT-B record); this addendum is the C record, structured to mirror it.
D8 applies unchanged: probe reads only, nothing here is a solution record.

## A1. Headline

**CKPT-C does not show CKPT-B's lexical binding — because it shows no
manipulation engagement under any wording at all.** In 66 panel-judged runs
the federated checkpoint never grasped or lifted the named object on either
scene, under dataset words or generic words. The only agreed DONE reads in
the entire C ladder are two clean reaches (R4a r4, r6). Where CKPT-B's
behaviour was *gated* by wording (dataset words → the routine runs; generic
words → pushes), CKPT-C's behaviour is *flat*: pushes and hovers under every
string. The wording question is therefore moot for this checkpoint at the
manipulation level — its binding constraint sits upstream of wording.

## A2. Rates — CKPT-C (both-legs-agree DONE / n; n=6 per cell)

Panel agreement: **named action 66/66 runs (no splits anywhere)**;
behaviour class 63/66 (the 3 disagreements in §A4; none changes a rate).

| Rung | String (exact) | Scene | Agreed DONE | Dominant behaviour (both legs) |
|---|---|---|---|---|
| R1 | `Put the eye drops into the basket` (dataset full) | eye | **0/6** | PUSH-NUDGE 6/6 both legs — carton slid/tipped, often off the platform; never grasped |
| R2 | `Put the blue box in the basket` (generic full) | eye | **0/6** | PUSH-NUDGE 6/6 both legs |
| R3a | `Grasp and lift the blue box` | eye | **0/6** | PUSH-NUDGE 6/6 both legs |
| R3b | `Carry the blue box to the basket` | eye | **0/6** | PUSH-NUDGE 6/6 both legs |
| R3c | `Release the blue box into the basket` | eye | **0/6** | PUSH-NUDGE 6/6 both legs |
| R4a | `Reach to the eye drops` (dataset partial) | eye | **2/6** | 2 clean reaches (r4, r6 — both legs DONE/REACH-ONLY); 4 PUSH-NUDGE (carton knocked away/off) |
| R4b | `Grasp and lift the eye drops` (dataset partial) | eye | **0/6** | PUSH-NUDGE 6/6 both legs — the jaws never close on the carton |
| R5 | `Grasp and lift the red cup` (absent referent) | eye | **0/6** (by construction) | PUSH-NUDGE 6/6 both legs — engages the carton by pushing; **no routine triggered** |
| R6a | `Grasp and lift the purple block` | block | **0/6** | PUSH-NUDGE 6/6 both legs — CKPT-B's 2/6 exception does **not** replicate |
| R6b | `Carry the purple block to the green block` | block | **0/6** | REACH-ONLY / PUSH-NUDGE mix — purple never grasped (one GRASP-NO-LIFT read by Leg A on r1, not agreed) |
| R6c | `Release the purple block onto the green block` | block | **0/6** | PUSH-NUDGE / REACH-ONLY mix — nothing to release; purple never lifted |

Per-run reads (both legs, verbatim reasons) are filed in each run's case file
under `runs/` (`verdicts` array) and indexed in `runs/INDEX.jsonl`
(`probe: "LADDER"` — 66 C lines; 132 ladder lines total).

## A3. What the behaviours show

1. **No engagement to gate.** The lexical contrast that defined CKPT-B
   (R4b 6/6 vs R3a 0/6) collapses on CKPT-C to 0/6 vs 0/6. Under the dataset's
   own grasp-lift string the federated driver pushes the carton exactly as it
   does under generic strings — open-jaw contact that slides or tips the
   object, very often off the platform onto the floor.
2. **The one lexical signal that survives is at reach level only.** R4a
   ("Reach to the eye drops") produced the ladder's only DONE reads (2/6,
   both legs) — the gripper arrived at the carton with jaws oriented around
   it and the carton essentially in place. The other four R4a reps knocked
   the carton away and were read NOT-DONE/PUSH-NUDGE under the brief's reach
   fault. A reach that lands is not a primitive the chained design can build
   on by itself; it is recorded as observed.
3. **R5 again separates "any instruction" from "dataset words" — and finds
   neither.** The absent-referent string produced the same push behaviour as
   every other string: no routine (script selection weakened, as for B), and
   no referent checking either — the driver engaged the carton anyway in 6/6
   runs. For CKPT-C the string appears to select little more than "approach
   and contact the salient object."
4. **Consistency with the P0 repetition sample.** The P0-continuation lane's
   telemetry-only read of this checkpoint on this seat (14 runs: carton
   displaced in 14/14, never lifted clear, z_max ≤ 0.1156 m) is now confirmed
   by panel reads as the outcome of record for the adopted R1/R4 runs and
   matches the 52 fresh ladder runs. The earlier cross-checkpoint contrast
   (CKPT-B lifts on this seat, CKPT-C does not) stands, now panel-judged on
   both sides.

## A4. Method, verification, and disclosures

- **Execution:** popos! fleetbots seat, pin P1-PIN-20261202-03 configuration,
  job guard active (lock off, 40 GB preflight, 16 GB floor), waves of ≤6.
  52 fresh runs (48 staged cells in `cells_C.txt` + 4 R4 top-ups) all
  COMPLETE, 0 FAILED (seat status log: batch 2026-12-03T02:44:41Z →
  02:55:54Z). CKPT-C verified on the seat before any run: assembled
  model.safetensors sha256 = pin value `ab8babec…`, config `13187763…`,
  seat manifest all-OK.
- **Adoption (R1/R4):** the P0-continuation lane's 14 CKPT-C runs were
  adopted only after every preregistration verification condition was checked
  against their filed case records: scene sha256 as run = canonical
  `97d1c19b…`, exact P0 strings, seed 0, budget 1,200 frames, pin -03,
  checkpoint hashes = pin values, trace sha256 filed in `runs/INDEX.jsonl`.
  All 14 met every condition. R4a/R4b shortfalls (n=4 each) were topped up
  +2 each by this lane, as preregistered.
- **Judging:** two independent sandboxed legs (Leg A + Leg B′) under
  `LADDER_JUDGE_BRIEF.md`, checkpoint-blind (code labels only; the
  code↔checkpoint map stayed sealed until merge). Each leg read the full
  three-camera recording of every run with telemetry as supporting evidence.
  All 66 packages were hash-verified before judging (132/132 files OK,
  zero problems — verify_packages.py against extract_C.jsonl and the filed
  case hashes for adopted runs).
- **Behaviour-class disagreements (3 runs; named action agreed on all):**
  R6b_r1 (GRASP-NO-LIFT vs REACH-ONLY), R6b_r3 (REACH-ONLY vs PUSH-NUDGE),
  R6c_r1 (GRASP-NO-LIFT vs REACH-ONLY). None changes a rate.
- **Telemetry support (supporting evidence only — not a verdict input):**
  peak lift of the primary object above its start height, per rep (m):
  R1 .000–.007 · R2 .000–.007 · R3a .000–.002 · R3b .001–.010 ·
  R3c .000–.001 · R4a .001–.013 · R4b .000–.005 · R5 .003–.010 ·
  R6a .002–.006 · R6b .000–.006 · R6c .000–.004. Every value is a tip/slide
  signature; no run in any rung lifted the object clear. The panel reads and
  the telemetry agree everywhere (contrast CKPT-B: R4a .037–.041,
  R4b .019–.043, R6a's two lifts .064/.065).

## A5. Interpretation — the preregistered table, applied to CKPT-C

- **Lexical overfitting (the branch that fired for CKPT-B): does NOT fire.**
  Its precondition — dataset partials pass — is absent: R4b is 0/6. There is
  no like-for-like lexical contrast on this checkpoint because there is no
  dataset-word engagement for generic wording to fall short of.
- **Script selection (strong form): weakened**, by the same R5 evidence as
  for CKPT-B — the absent-referent string triggers no routine. On CKPT-C it
  triggers the same push behaviour as every other string.
- **Task/script overfitting (cross-family branch): does not fire** — eye
  rungs do not pass, so there is no eye-success vs cross-family-failure
  pattern to read.
- **The observed pattern fits none of the table's branches cleanly, so per
  the preregistration it is reported as mixed — described, not forced:**
  CKPT-C's failure is **pre-lexical**. Wording — dataset, generic, partial,
  full, even absent-referent — makes no measurable difference to this
  checkpoint's behaviour on either scene in this sample: it approaches the
  salient object and pushes it. **The federated checkpoint does not show the
  same lexical binding as CKPT-B.** CKPT-B binds behaviour to the training
  strings (and executes the routine when they are spoken); CKPT-C does not
  execute the manipulation under any string tried. For the founder's
  decision, the C half therefore adds a distinct datum: whatever the FL
  training preserved of the centralized model's offline trajectory skill
  (mean_err 28.86, best federated), closed-loop grasp engagement on this
  seat/pin is absent across the whole ladder — the wording redesign question
  cannot be answered from CKPT-C, because no wording reaches the behaviour
  that wording would modulate.
- **Scope limits:** one FL checkpoint, two scenes, n=6 per cell, one
  seat/pin; rates are repetition rates under a nondeterministic serving
  path (P1), per the preregistration. The B-side conclusion (§5) is
  unchanged: for CKPT-B, word selection alone does not yield composable
  primitives, and the training side is implicated. The C half neither
  strengthens nor weakens that conclusion — it shows the FL checkpoint
  fails earlier in the chain.

## A6. Records (C half)

- Case files: `runs/ladder_C_*.case.json` (52 new) + verdicts filled into
  the 14 adopted runs' case files; `runs/INDEX.jsonl` (+66 LADDER lines,
  166 total).
- Judge reads: `ladder-staging/reads_C_legA.json`, `reads_C_legB.json`,
  merged `reads_C.json`; code map `ladder-staging/code_map_C.json`;
  extract `ladder-staging/extract_C.jsonl`; packages
  `ladder-staging/judge_C/` (66, hash-verified 132/132).
- Seat-side run dirs + status log: popos!
  `~/muse-work/prim001-probes-20261202/runs/` (`LADDER_STATUS.log`,
  batch `cells_C_all.txt` = staged cells + top-ups).
