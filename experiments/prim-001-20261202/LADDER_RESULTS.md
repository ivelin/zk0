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
