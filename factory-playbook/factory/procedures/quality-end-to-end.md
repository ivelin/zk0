# Quality, End to End

Quality is not a final inspection. It is a gate at every conveyor
belt, a record at every step, and an independent check on every claim
the factory makes about itself.

## The four dimensions of quality

Quality is defined on four dimensions (founder designation,
2026-12-07):

1. **Quality of data** — episodes and segments are what they claim to
   be, recorded completely, and individually certified.
2. **Quality of real-to-sim** — simulation twins and specification
   scenes faithfully represent the task and the scene they stand for.
3. **Quality of training** — runs consume exactly the certified corpus
   snapshot they name, under the configuration they record, with
   checkpoints that reload and resume.
4. **Quality of inference** — the deployed Planner → Navigator →
   Driver chain performs whole tasks end to end, with decision traces
   that explain what it did.

A weakness in an earlier dimension is fixed upstream first. A model
that scores badly is a reason to inspect the data, the scenes, and
the recipe before it is a reason to train longer.

## Individual certification before any use

No episode, segment, scene, or solution is used for training or
evaluation without individual certification that it actually passes
its task. Certification is per item, not per batch: a dataset is not
certified because a sample of it passed, and an item is not certified
because the dataset it arrived in is generally good.

Certification evidence is the full record of the item — for a
recorded episode, the full video from all cameras plus the full
physics or motion telemetry where it exists — judged against the
task's own success condition. For segmented data, certification runs
through **three ordered blocking legs** under
[LEG0-AMBIGUITY-SCREEN.md](../rules/LEG0-AMBIGUITY-SCREEN.md) and
[TWO-LEG-SEGMENT-CERTIFICATION.md](../rules/TWO-LEG-SEGMENT-CERTIFICATION.md):
**Leg 0 (Ambiguity Screen)** — a blind fresh-context frontier checker
receiving only the prompt and starting camera frames, failing closed
into the minimal-touch enrichment pass whenever referent or destination
is not uniquely identifiable (never substituting for Leg 2) —
**Leg 1 (Review)** — cross-family two-judge review of the recorded
demonstration against the prompt — AND **Leg 2 (Blind Execution)** — a
blind frontier model executing the segment from prompt and current
camera views alone (memoryless, no plan or scene files), certified by a
blind judge from a different model family. The separate prompt-quality
flag is abolished; executability lives inside certification, and every
count must state explicitly which canonical leg-status label it reflects
(**`authored pending certification`**, **`Leg 0`**, **`Leg 1 only`**,
**`Leg 0 + Leg 1`**, or **`Leg 0 + Leg 1 + Leg 2`**). Silent placeholder
simplification is a disqualifying curation
defect recorded as the canonical Garbage Register anti-example in
[SELF-CONTAINED-SEGMENT-PROMPTS.md](../../floors/floor-4-evaluation/rules/SELF-CONTAINED-SEGMENT-PROMPTS.md).

## Two-judge panels

Certification is decided by a panel of two judges:

- The two judges come from **different model families**. A panel of
  two judges from the same family is not a panel; it is re-run.
- **Engines are named exactly** in the verdict file: which model, in
  which configuration, sat in each seat. "A frontier model judged it"
  is not a verdict.
- Each judge sees the **full video and the full telemetry**, never a
  summary, a thumbnail strip, or the builder's description of the
  item.
- Both judges must pass the item. A single-judge verdict is never
  final, and a split panel escalates rather than averaging out.

When a judging route is unavailable — for example a quota wall on one
provider — the judge fallback rule applies: judging re-routes to the
fallback routes instead of stopping, and capacity claims are made
only through the executable check specified in
[judge-capacity-check.md](judge-capacity-check.md).

For large, rate-tolerant bulk pools (such as large training corpora)
that clear the economic and homogeneity trigger, cross-family judging
may scale through the calibrated tiered-sampling standard in
[TIERED-JUDGING-STANDARD.md](../rules/TIERED-JUDGING-STANDARD.md):
100% full-fidelity frontier Tier-1 judging paired with a blind, seeded,
stratified cross-family Tier-2 audit, independent adjudication, and
pre-registered escalation — while evaluation sets, safety gates, and
high-risk census strata remain 100% two-judge cross-family.

## Independent verification

The builder never certifies its own work. Any new claim, result, or
change is verified by an independent verifier in a separate context,
briefed with the raw artifacts and the acceptance criteria — never
with the builder's conclusions. The verifier's certification, or its
corrections, is what ships. When builder and verifier disagree, the
disagreement is surfaced to the founder; the builder does not resolve
it unilaterally.

This applies to trained-model readouts, simulation solutions,
research conclusions, and code changes alike.

## Claim sealing

A verified claim is **sealed** to its exact input set: the specific
object, engine version, scene, data snapshot, and thresholds it was
verified against. The Verification Desk records the seal in the seal
registry, and a sealed claim is reused without re-verification while
its seal is intact.

A claim quoted outside its sealed input set — a different object, a
different engine version, different thresholds — is a new claim, not
a sealed one, and needs its own verification.

Whether a change is material enough to break a seal is ruled by an
independent auditor in its own separate context. Neither the builder
nor the verifier may rule on the integrity of a seal covering their
own work.

## Verify before asserting

Never state a state-of-world claim — sent or draft, merged or open,
running or queued, certified or pending — from a surface read, a
search snippet, or another worker's summary. Check the authoritative
field at the source first. If two findings conflict, resolve them
against the source before delivering either. If the decisive fact
cannot be verified, say exactly that.

Every state-of-world claim in a deliverable carries a
**claims-evidence line**:

```
source · field · timestamp
```

For example: the launch ledger · the job's exit record · the time it
was read. A state claim without its evidence line is not ready to
ship.

## Drift audits

Records drift: counts change, states move, rulings land, chains
break, and files are edited by other hands. The drift audit checks
five classes of drift — **counts, states, rulings, chains, and
records** — at the primary source, not against the factory's own
summaries of itself.

Drift that falls inside standing approvals is corrected in the same
run and the correction is verified. Drift in the founder's domain —
a ruling contradicted, a record that would change a decision — is
escalated as one decision, with the evidence attached. A clean audit
says nothing; silence is the clean result.
