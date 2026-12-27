---
id: TWO-LEG-SEGMENT-CERTIFICATION
kind: ruling
state: ruled
source: founder-ruling
source_ref: "Founder rulings, 2026-12-25 (two-leg segment certification adding blocking blind-execution Leg 2, as amended by LEG0-AMBIGUITY-SCREEN adding the blocking Leg 0 fail-fast ambiguity entry gate; supersedes 2026-12-17 separate prompt-quality flag arrangement wherever they conflict)"
scope: [floor-1-data-sourcing, floor-2-real-to-sim, floor-3-training, floor-4-evaluation, floor-6-quality-and-operations, data-curation, certification]
owner: floor-6-quality-and-operations
implementation: none
operative: "A segment is certified only when all three ordered blocking legs pass — Leg 0 (fail-fast blind ambiguity screen, LEG0-AMBIGUITY-SCREEN), Leg 1 (cross-family two-judge review of the recorded demonstration), and Leg 2 (blocking blind frontier execution from prompt and current camera views alone, certified by a blind judge from a different model family); the separate prompt-quality flag is abolished, and every surface must state which exact leg(s) any count reflects."
---

# Three-Leg Segment Certification Standard (Leg 0 Screen + Leg 1 Review + Leg 2 Blind Execution)

## Why this rule exists

Reviewing a recorded demonstration is not the same as executing its
prompt. A reviewing judge sees the outcome in the video footage, which
silently disambiguates underspecified prompts (such as generic
`"target block"` / `"base block"` phrasing). A memoryless Driver holding
only the segment prompt and starting camera views must identify the
referent, destination, and completion state **before** moving.
**Reviewable is not executable.**

This ruling supersedes the `2026-12-17` separate prompt-quality flag
arrangement wherever they conflict: executability lives **inside**
certification as a blocking leg, not as an advisory flag beside it.

## The mandatory certification legs (`Leg 0` → `Leg 1` → `Leg 2`)

Under the `2026-12-25` ruling and its `Leg 0` amendment
(`LEG0-AMBIGUITY-SCREEN`), a segment counts as **CERTIFIED** only when
all three blocking legs pass in sequence:

0. **Leg 0 — Ambiguity screen (fail-fast entry gate, `LEG0-AMBIGUITY-SCREEN`).**
   A fresh-context frontier checker blind to scene files, ground truth,
   and plan receives **ONLY** the prompt + starting camera frames and
   checks whether exactly one visible object fits the referent (and
   destination). Fail-closed on ambiguity or uncertainty → routes into
   the enrichment pass and restarts certification from **Leg 0** →
   **Leg 1** (re-verifying the recorded demonstration against the
   enriched prompt) → **Leg 2**. PASS advances to Leg 1 and Leg 2
   (never substitutes for Leg 2).
1. **Leg 1 — Review (unchanged).** Cross-family two-judge review of the
   recorded demonstration against the segment prompt: full multi-camera
   video plus full physics or motion telemetry, checking correspondence
   and completion under the governing segment judging brief.
2. **Leg 2 — Blind execution (blocking).** A frontier model acts as a
   **blind Driver**: it receives **ONLY** the segment prompt and the
   current camera views — memoryless, with **no plan context, no scene
   files, no privileged state, and no parent episode context** — and
   executes the segment in the scene. An independent blind judge from a
   **different model family** than the executor (per the tiered-judging
   and cross-family standards) certifies whether the executed result is
   the expected solution.

A prompt that fails **Leg 0** (ambiguous or uncertain referent/destination)
or **Leg 2** (the blind Driver cannot execute it unambiguously) **FAILS
certification** until it undergoes a model-authored **enrichment pass**
(`builder != verifier`, zero deterministic prose editing) and restarts
certification from **Leg 0** → **Leg 1** (re-verifying the recorded
demonstration against the enriched prompt) → **Leg 2**.

## Distinct from the composition layer

Segment certification (**`Leg 0 + Leg 1 + Leg 2`**) and
**composition-thesis validation** (`SEGMENT-THESIS-AND-CEILING-QA` —
blind frontier drivers following ordered segments one at a time from
achieved states, stitched into one continuous full-task replay judged by
a two-family panel) are **distinct claims**. Neither substitutes for the
other: `Leg 2` remains standalone single-segment blind execution from
canonical starting states, border verdicts inside a composition run
never certify `Leg 2`, and prompts repaired from composition
`Plan/Contract` findings re-enter through fresh single-segment
certification starting at **Leg 0** → **Leg 1** (re-verifying the
recorded demonstration against the enriched prompt) → **Leg 2** as a
one-way valve without mutating historical certification records.

## Application to existing bodies and honest reporting

- **Existing Leg-1 bodies:** Previously sealed Leg-1 bodies advance
  strictly through the canonical status stages: **`Leg 1 only`** →
  **`Leg 0 + Leg 1`** (once the complete **`Leg 0` ambiguity census**
  passes across the body) → **`Leg 0 + Leg 1 + Leg 2`** (once the
  complete **`Leg 2` blind-execution census** passes across the body).
- **Minimal-touch enrichment scope:** Only segments that fail **Leg 0**
  or **Leg 2** enter the **enrichment pass** (restarting certification
  from **Leg 0** → **Leg 1** [re-verifying the recorded demonstration
  against the enriched prompt] → **Leg 2**). Prompts that pass stay
  byte-for-byte untouched.
- **No false full-certification claims:** No segment or dataset may be
  described as fully certified until **all three legs (`Leg 0 + Leg 1 +
  Leg 2`)** pass. Every status surface, inventory, and readout count
  MUST state explicitly which canonical leg-status label it reflects
  (**`authored pending certification`**, **`Leg 0`**, **`Leg 1 only`**,
  **`Leg 0 + Leg 1`**, or **`Leg 0 + Leg 1 + Leg 2`**).
- **Driver qualification unchanged:** Checkpoint qualification remains
  governed strictly by continuous chained whole-task completion
  (`FULL-TASK-QUALIFICATION-STANDARD`); checkpoints without a valid
  chained pass remain **UNQUALIFIED**.
