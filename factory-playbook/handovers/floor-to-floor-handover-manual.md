# Floor-to-Floor Handover Manual

## The factory in brief

The factory has six floors:

- **Floor 1 — Data sourcing:** certifies real-world episodes.
- **Floor 2 — Real-to-sim:** physical twins, specification-only scenes, scene solutions, the segmentation belt, and corpus entries.
- **Floor 3 — Training:** runs training on frozen snapshots.
- **Floor 4 — Evaluation:** holdout governance, readouts, and chained evaluation.
- **Floor 5 — Inference:** the Planner → Navigator → Driver chain and deployment.
- **Floor 6 — Quality and operations:** audits, the Verification Desk, and seals.

Work crosses floors only through gates. This manual defines, for every boundary, what crosses, in what form, what gate checks it, and what happens on rejection.

## General handover discipline

These rules apply at every boundary, in addition to the boundary-specific gate.

1. **Completion is verification by the receiver, not a claim by the sender.** A handover is complete only when the receiver has verified the artifact at the source — its hash, its manifest, and its record — not when the sender says it was sent.
2. **Triggers live where the receiver can read them.** Triggers and handoff markers are stored where the owning seat can access them. A trigger stored on a machine the receiver cannot access is a defect. Its name in the drift vocabulary is **chain drift**.
3. **Every handover is logged by both sides.** The sender logs what was handed over, in what form, and when. The receiver logs what was verified, against which record, and the outcome — accepted or rejected, with the reason.
4. **Rejection is a return, not a dead end.** Every boundary below names its return path. A rejected artifact goes back to the producing floor with the gate's finding attached; it does not sit at the boundary and it does not cross by another route.
5. **No side channels.** An artifact that failed a gate does not cross informally — not as a copy, not as a "temporary" input, not as an exception for one run. If the gate is wrong, the gate is changed through the escalation manual; the artifact still waits.

---

## Boundary: Floor 1 → Floor 2

**What crosses:** Individually certified episodes, each with its certification record.

**Required form:** One record per episode, identifying the episode, its source, its duration and frame record, and the certification that was applied to that episode individually. Bulk claims — a dataset described as certified without per-episode records — do not cross.

**Quality gate — the certified-data gate:**

- Who checks: Floor 2, on receipt, and Floor 6 on audit.
- What is checked: that every episode in the handover has an individual certification record, and that the record matches the episode handed over.
- Against which rule: no episode is used for any downstream purpose — training, evaluation, twin building, or segmentation — without individual certification that it passes its task. There are no exceptions and no shortcuts.

**On rejection:** The uncertified episode returns to Floor 1. It may re-cross only after it has been individually certified and its record filed. A handover containing a mix of certified and uncertified episodes is split: the certified episodes may cross, the rest return, and the split is logged by both sides.

## Boundary: Floor 1 → Floor 3 (partition source)

**What crosses:** The clean certified dataset, as the source pool from which training and holdout partitions are drawn.

**Required form:** The certified pool with its per-episode certification records, in the form Floor 4's holdout governance can fence.

**Quality gate — partition governance:**

- Who checks: Floor 4 governs the partition; Floor 3 confirms the fence before consuming a training partition.
- What is checked: that partitions were drawn and fenced by Floor 4's holdout governance, and that no episode appears on both sides of the fence.
- Against which rule: **Floor 3 never draws its own holdout.** The floor that trains does not choose what it will be judged against.

**On rejection:** A partition not drawn and fenced by Floor 4 is void. Training on it does not start, or stops if discovered mid-run, and Floor 4 re-draws the partition. The void partition and the reason are logged by both floors.

## Boundary: Floor 2 → Floor 3

**What crosses:** Certified corpus packages and corpus entries.

**Required form:** A **frozen, hash-pinned snapshot** with a freeze record. The freeze record lists the packages included and the manifest hash of the snapshot. Training consumes the snapshot, not a live directory.

**Quality gate — entry certification plus the freeze:**

- Who checks: Floor 3, on receipt, verifies the freeze; Floor 6 audits entry certification.
- What is checked:
  - Every entry in the snapshot carries entry certification to the two-judge panel standard: two judges from different model families, in separate contexts, unanimous.
  - The snapshot's manifest hash matches the freeze record.
  - The training run record cites the freeze record it consumed.
- Against which rule: training runs on frozen snapshots only, so that a result can always be traced to exactly the corpus it trained on.

**On rejection:** If the hash does not match the freeze record, the snapshot is not consumed; Floor 2 re-issues the freeze or Floor 3 re-fetches the pinned snapshot from the canonical store. If an entry lacks certification, the snapshot is returned to Floor 2 — Floor 3 does not train on a snapshot with the uncertified entry merely excluded, because that would silently change the frozen corpus; Floor 2 issues a new freeze without it, or with its certification completed.

## Boundary: Floor 2 → Floor 4

**What crosses:** Matched evaluation scenes — scene assets produced by Floor 2, to be scored by Floor 4.

**Required form:** Each scene with its scene record, including the success predicate for that scene.

**Quality gate — the scene contract:**

- Who checks: Floor 4, on receipt.
- What is checked: that the scene carries a **success predicate derived from the record** of the real episode or specification the scene matches — what counts as success, stated in advance, from the source record.
- Against which rule: a scene without a record-derived success predicate does not cross. Floor 4 does not invent a predicate at scoring time, and a scene scored against a predicate written after the run is not a measurement.

**On rejection:** The scene returns to Floor 2 to have its predicate derived from the record and filed in the scene record. It re-crosses when the contract is met.

## Boundary: Floor 3 → Floor 4

**What crosses:** Trained checkpoints, with their run records.

**Required form:** A checkpoint with a full-state manifest — weights, optimizer state, scheduler state, random-number-generator state, and step and data position — plus the run record citing the freeze record the run consumed, its configuration, and its smoke-test record where applicable.

**Quality gate — checkpoint verification:**

- Who checks: Floor 4, before scoring.
- What is checked: the full-state manifest is complete, and every file in it is hash-verified against the manifest.
- Against which rule: a checkpoint that cannot be verified cannot be scored as the checkpoint it claims to be.

**On rejection:** A staged copy that fails verification is **restored from the canonical store's pinned copy** and re-verified before scoring. If the canonical copy itself fails verification, scoring does not proceed; the failure returns to Floor 3 as a run defect, and the incident is a candidate for an end-of-run postmortem — a checkpoint save path that was never exercised end to end is exactly the failure the full-path smoke rule exists to prevent.

## Boundary: Floor 4 → Floor 3

**What crosses:** Registered readouts, and the sufficiency definition derived from measured variance — the feedback that steers the next training round.

**Required form:** A readout filed against its preregistration, stating the design it measured, the numbers, and the population those numbers cover.

**Quality gate — preregistration, and the scored-classes rule:**

- Who checks: Floor 3, before acting on a readout; Floor 6 on audit.
- What is checked:
  - The readout was **preregistered** before the numbers it reports were seen.
  - Its numbers obey the scored-classes rule: each reported number states the class of episodes it was computed over, classes ruled to be reported separately are reported separately, and no headline number silently averages across classes the ruling keeps apart.
- Against which rule: a readout that was not preregistered does not steer anything. An unregistered observation may motivate a preregistration for the next round; it does not redirect the current one.

**On rejection:** Floor 3 does not adjust training on the basis of an unregistered or mis-scoped readout. The readout returns to Floor 4 to be registered properly for a future round, or corrected to state its scored classes.

## Boundary: Floor 4 → Floor 5

**What crosses:** Models cleared for chained runs.

**Required form:** The model, its checkpoint verification record, and the chained evaluation record that clears it.

**Quality gate — chained end-to-end performance:**

- Who checks: Floor 4 performs the chained evaluation; Floor 5 confirms the record before deployment use.
- What is checked: chained end-to-end performance — Planner, Navigator, and Driver composed — measured against the registered bar of **80% chained whole-task success (provisional, ruled 2026-12-02)**.
- Against which rule: composability is judged only by chained whole-task performance against that bar. Component results alone — a certified segment, a strong single-stage score — do not clear a model for deployment claims, and are not evidence of composability.

**On rejection:** The model does not cross for deployment claims. The chained record, with its decision traces, returns with the model to Floor 3 and Floor 4 jointly: chain failures are attributed back to components through the decision traces, and the next training or design round addresses the attributed component. The model may still be used in further chained evaluation — rejection is of the deployment claim, not of further measurement.

## Boundary: Floor 5 → Floor 4

**What crosses:** Decision traces and performance records from chained runs and real-arm runs.

**Required form:** For each run, the full decision trace — the decisions logged at each stage of the Planner → Navigator → Driver chain — with the run's performance record.

**Quality gate — trace completeness:**

- Who checks: Floor 4, on receipt.
- What is checked: that the trace is complete for the run — every stage's decisions present, in order, attributable to the run and the model version that produced them.
- Against which rule: a run without its decision trace cannot be attributed or scored. An unattributed failure teaches nothing, because no component can be assigned the fix.

**On rejection:** The run is recorded as unscored and unattributed, with the missing trace noted. It does not enter any readout. Floor 5 fixes the trace capture before the next run whose results are intended to count.

## Boundary: Floor 6 ↔ all floors

**What crosses, in both directions:** Audit findings, verdicts, and seals.

**Required form:**

- A **finding** states what was checked, at the source, what the source showed, and the drift class or rule it falls under.
- A **verdict** names the judges, the model families behind each seat, and the exact input set judged.
- A **seal** binds a verified claim to its exact input set — the object, the version, the thresholds, and the verification package itself.

**Quality gate — sealing:**

- Who checks: the Verification Desk, which sits on Floor 6 and **reports to no floor it certifies**.
- What is checked: any claim relied on across a boundary is either sealed to its input set, with the seal intact, or freshly verified for the use now being made of it.
- Against which rule: a claim quoted outside its sealed input set — a different object, version, scene, or threshold set — is a new claim, not a sealed one, and needs its own verification. Whether a change is material enough to break a seal is judged by an independent auditor in a separate context, never by the claim's builder or its verifier.

**On rejection:** An unsealed or out-of-scope claim does not cross as evidence. The relying floor either obtains fresh verification or proceeds without the claim, and states plainly that the point is unverified. Findings themselves are never rejected at a boundary: a floor that disputes a finding answers it with evidence at the source, through the escalation manual.

---

## Handover log — minimum fields

Every handover log entry, on both sides, carries:

- The artifact and its identifier.
- Its form: manifest, freeze record, or record reference, as the boundary requires.
- The verification performed by the receiver, and its result.
- On rejection: the gate finding and the return path taken.
- The date and the roles of sender and receiver — roles, not personal names, in any public copy of this manual or its logs.
