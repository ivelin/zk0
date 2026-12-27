---
id: FULL-TASK-QUALIFICATION-STANDARD
kind: ruling
state: ruled
source: founder-ruling
source_ref: "Founder ruling, 2026-12-25 (full-task plan-following eval is the qualification standard; rationale addendum 2026-12-25)"
scope: [floor-4-evaluation, floor-3-training, floor-5-inference, evaluation-readouts, architecture-cells]
owner: floor-4-evaluation
implementation: none
operative: "A Driver or checkpoint qualifies only by executing an ordered whole-task plan — back-to-back segment prompts continuously with zero resets — and passing the whole-task completion bar; segment-level scores are diagnostics only and never qualify, pass, or certify any checkpoint, cell, or claim."
---

# Full-Task Plan-Following Qualification Standard

## Why this rule exists

Atomic segment decomposition rests on an untested assumption: that
individually trained segments generalize and compose into complete task
solutions. Segment-level scores cannot test that assumption because
every segment starts from a clean state. Only continuous end-to-end
plan-following execution tests composability — if a Driver cannot chain
the ordered segments into a completed task without resets, the
composability claim is falsified regardless of how strong isolated
segment scores look.

## Mandatory clauses

1. **Qualification clause.** A Driver — or any checkpoint claiming
   Driver competence — qualifies only by following a plan: the ordered,
   back-to-back segment prompts representing a whole-task solution,
   executed continuously in one episode with **zero resets between
   segments**, and achieving whole-task PASS under the governing
   whole-task judging brief (clean object seating/engagement, gripper
   open/released, clean disengagement, contact-free settle tail, and no
   post-release undo). Pre-registered qualification bars: **≥50%
   pooled chained completion over ≥500 chains** and **≥40% per-task
   floor** (until revised through a formal panel and preregistration
   update), reported with **mandatory per-segment boundary attribution**
   (which transition failed and the re-entry state at each boundary).
2. **Diagnostics clause.** Per-segment and per-primitive scores remain
   valuable as **diagnostics only** (training signal, boundary
   attribution, failure localization) and must continue to be reported.
   They are **never** presented as qualification, passing, or
   certification on any surface — playbook, cell specification, readout,
   or status page.
3. **No-grandfathering clause.** Prior segment-based readouts retain
   their diagnostic status only; no prior checkpoint or claim is
   retroactively qualified by segment evidence. Any checkpoint lacking a
   chained readout under this standard is recorded as **UNQUALIFIED**.
4. **Inheritance clause.** Planner and Navigator competence claims that
   depend on Driver execution inherit this standard: a plan that the
   Driver cannot execute end to end is not a demonstrated solution. The
   same standard governs real-arm evaluation once the real chained
   harness is operational.
5. **Grid and architecture-cell consequence.** Architecture, perception,
   and training cells (including world-model and policy grid studies)
   are judged on chained whole-task completion under this standard. A
   cell that improves isolated segment scores without improving chained
   whole-task completion is **not a KEEP**.

## What compliance looks like

- Every Floor 4 qualification readout leads with continuous chained
  whole-task completion against the registered bar (pooled and per
  task) accompanied by per-segment boundary attribution.
- Any isolated segment or per-primitive figure printed in a readout,
  cell record, or status surface is explicitly labelled **diagnostic**.
- Any checkpoint without a passing chained readout is labelled
  **UNQUALIFIED** wherever its qualification status is stated.
- Verification records based on segment-only evidence are annotated as
  diagnostic rather than qualification (existing seals are never
  rewritten).
