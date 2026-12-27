---
id: SELF-CONTAINED-SEGMENT-PROMPTS
kind: ruling
state: ruled
source: founder-ruling
source_ref: "Founder rulings, 2026-12-17 (long prompts and memoryless Driver role-play gate) and 2026-12-25 (self-contained segment prompt requirement and Garbage Register for simplified prompts)"
scope: [floor-4-evaluation, floor-2-real-to-sim, floor-1-data-sourcing, floor-3-training, data-curation, evaluation-readouts]
owner: floor-4-evaluation
implementation: none
operative: "Every segment prompt served in training or evaluation must be self-contained and human-executable from the single prompt and camera views alone — identifying every referent visually, stating the end state and contact allowance, matching the certified dialect, and failing loudly instead of silently defaulting to unidentifiable placeholders."
---

# Self-Contained Segment Prompts and the Data-Curation Garbage Register

## Governing rule (human-executability and self-containment)

A segment that a human — or a memoryless Driver receiving only the
current camera views and that single segment prompt — could not execute
unambiguously from prompt and views alone is **not a valid segment**,
regardless of Leg 1 review certification of its parent data. Under the
three-leg segment certification rulings (`LEG0-AMBIGUITY-SCREEN` and
`TWO-LEG-SEGMENT-CERTIFICATION`), self-containment is enforced inside
certification by two blocking blind gates (the earlier `2026-12-17`
separate advisory prompt-quality flag is abolished): **Leg 0** (a fresh
blind frontier ambiguity check over the prompt and starting camera
frames alone) before **Leg 1** review, and **Leg 2** (a blind frontier
model executing the segment from prompt and current camera views alone,
certified by a blind cross-family judge). Segments failing **Leg 0** or
**Leg 2** enter the minimal-touch **enrichment pass** and restart
certification from **Leg 0** (passing prompts stay byte-for-byte
untouched).

Every segment prompt served to a Driver, in **training OR evaluation**,
must satisfy four mandatory requirements:

1. **Camera-visible referent identification.** Every object and
   destination is identified by what is visibly distinguishable in the
   camera views (for example, color plus workspace position, or a unique
   object type). Labels that exist only in a scene file and are
   invisible in the pixels (such as generic `"target block"` /
   `"base block"` when two blocks are visible) are prohibited.
2. **Explicit end state and contact allowance.** The prompt states the
   observable terminal condition and whether light contact is permitted
   at segment end, matching the governing segment brief.
3. **Dialect parity with the certified body.** Evaluation prompts match
   the rich, visually grounded dialect of the certified training body.
   Evaluating a checkpoint trained on rich prompts against shortened or
   simplified substitutes measures dialect shift rather than capability.
4. **Fail loudly — never silently degrade.** Any prompt builder or
   curation pipeline that lacks the scene information needed to produce
   a visually identifiable referent must **fail loudly with an error**.
   Silently falling back to generic placeholder labels is prohibited.

Simplification that strips information the memoryless consumer needs is
not simplification; it is data corruption.

## Canonical curation anti-example — Garbage Register (Simplified Prompt Body)

> **GARBAGE — DO NOT TRAIN ON. DO NOT EVALUATE AGAINST. DO NOT REUSE,
> ADAPT, OR TEMPLATE FROM.**
> Preserved permanently in the record solely as a reference example of a
> poorly designed data-curation step.

In an early chained evaluation harness (2026-12-25), a template-based
prompt builder served shortened prompts (~25 words vs. ~84 words in the
certified training body) and silently defaulted missing color metadata
to `"target"` and `"base"`:

- **Garbage anti-example (non-executable with two visible blocks):**
  *"Approach the target block resting on the work mat by descending
  smoothly with the gripper jaws open until the open fingertips frame
  the target block without disturbing it."*
- **Valid self-contained contrast (certified rich dialect):**
  *"Approach the blue block on the left side of the work mat by
  descending straight down with the gripper jaws open from above the
  mat until the open fingertips reach the sides of the blue block at
  mat level, with light first contact on the block allowed at the end."*

### Seven annotated defects of the Garbage body

1. **Referent ambiguity:** Names objects by scene-file labels invisible
   in the cameras (`"target block"`, `"base block"`), making same-type
   multi-object scenes unexecutable.
2. **Not self-contained for the actual consumer:** Fails the standing
   memoryless-Driver role-play gate (2026-12-17).
3. **Train/eval dialect mismatch:** Serves a short, colorless dialect
   the Driver never trained on, confounding capability measurement with
   dialect shift.
4. **End-state deletion and contradiction:** Omits terminal geometry
   and contradicts permitted light first contact.
5. **False provenance:** Stamps the active brief identifier onto
   template-generated text never authored, censused, or judged under
   that brief.
6. **Silent degradation by default:** Substitutes unidentifiable
   placeholder nouns instead of failing loudly when metadata is absent.
7. **Measured harm to the measuring instrument:** Manufactured
   first-boundary failures (`missed_target`, `approach_closed_empty`)
   across nearly an entire chained evaluation run, forcing suspension
   of capability attribution and requiring a clean re-run.

## What compliance looks like

- Evaluation harnesses and data-curation belts fail loudly whenever a
  segment prompt cannot uniquely identify its referent from prompt plus
  camera views alone.
- Chained evaluation runs and frontier ceiling QA runs serve frozen,
  hash-recorded, self-contained rich prompts matching the certified
  brief dialect (never template-defaulted placeholders).
- Any evaluation run discovered to have served non-self-contained
  prompts retains its mechanical telemetry only as a prompt-defect
  measurement; capability attribution is suspended until re-run under
  valid prompts.
- Labeled anti-examples are preserved under explicit `GARBAGE` banners
  rather than silently deleted so future contributors can inspect the
  failure mode.
