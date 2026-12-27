---
id: LEG0-AMBIGUITY-SCREEN
kind: ruling
state: ruled
source: founder-ruling
source_ref: "Founder amendment, 2026-12-25 21:10 CT (certification gains Leg 0 lightweight ambiguity screen before Leg 1 review and Leg 2 blind execution; amends 2026-12-25 21:00 ruling)"
scope: [floor-1-data-sourcing, floor-2-real-to-sim, floor-3-training, floor-4-evaluation, floor-6-quality-and-operations, data-curation, certification]
owner: floor-6-quality-and-operations
implementation: none
operative: "Before Leg 1 review and Leg 2 blind execution, every segment must pass Leg 0 — a blind fresh-context frontier checker receiving only the segment prompt and starting camera frames, failing closed whenever the referent or destination is not uniquely identifiable, and routing failures into the minimal-touch enrichment pass while leaving passing prompts untouched unless a later Leg-2 failure triggers enrichment."
---

# Leg 0 — Lightweight Blind Ambiguity Screen (Certification Entry Gate)

## Position in the three-leg certification pipeline

Under the `2026-12-25` founder rulings
(`LEG0-AMBIGUITY-SCREEN` and `TWO-LEG-SEGMENT-CERTIFICATION`), segment
certification runs in three ordered, blocking legs:

1. **Leg 0 — Ambiguity screen (fail-fast entry gate).** A frontier-model
   checker in a fresh context — strictly blind to scene files, ground
   truth, parent episode context, and the plan — receives **ONLY**:
   - the exact segment prompt text, and
   - the scene's first image (the starting frames from the same cameras
     the Driver sees).

   The checker answers one question: *from the prompt and starting
   images alone, is the goal unambiguous — does exactly one visible
   object fit the referent (and the destination, where the prompt names
   one)?*
   - **PASS** → the segment proceeds to **Leg 1 (Review)** and
     **Leg 2 (Blind Execution)**. Leg 0 is a fail-fast screen; it
     **never** substitutes for Leg 2 and never certifies a segment on
     its own.
   - **FAIL (ambiguous, or uncertain — fail-closed)** → certification
     **FAILS at Leg 0**. The segment routes immediately into the
     model-authored **enrichment pass** (`builder != verifier`, zero
     deterministic prose editing), and certification restarts on the
     enriched prompt from **Leg 0** → **Leg 1** (re-verifying the
     recorded demonstration against the enriched prompt) → **Leg 2**.
2. **Leg 1 — Review.** Cross-family two-judge review of the recorded
   demonstration (full multi-camera video + telemetry) against the
   prompt and governing brief.
3. **Leg 2 — Blind execution.** Blind frontier Driver executes the
   segment from prompt + current camera views alone; an independent
   blind judge from a different model family certifies the executed
   result (`TWO-LEG-SEGMENT-CERTIFICATION`).

## Application to the census over existing bodies

- **Screen first, enrich failures only:** Over existing Leg-1-certified
  bodies, the census runs **Leg 0** across the whole body first as
  cheap, fail-closed triage. **At the Leg-0 triage stage, only Leg-0
  failures** route immediately into the enrichment pass — prompts that
  pass Leg 0 stay **byte-for-byte untouched** unless a later Leg-2
  failure triggers enrichment (minimal-touch enrichment scope).
- **Leg 2 still required:** Following Leg 0 (and enrichment of any
  Leg-0 failures), **Leg 2 blind execution** runs per
  `TWO-LEG-SEGMENT-CERTIFICATION`.
- **Leg-qualified counts mandatory:** Every count, inventory, and status
  surface MUST state explicitly which canonical leg-status label it
  represents (**`authored pending certification`**, **`Leg 0`**,
  **`Leg 1 only`**, **`Leg 0 + Leg 1`**, or **`Leg 0 + Leg 1 + Leg 2`**).
  No undifferentiated `"certified"` counts are permitted.
