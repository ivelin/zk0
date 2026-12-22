---
id: FRAME-BREAK-COMMISSIONING-GATE
kind: ruling
state: ruled
source: founder-ruling
source_ref: founder order, 2026-12-21 (structural first-principles commissioning gate)
scope: [brief-writing, commissioning, design-review, generation]
owner: main agent
implementation: none
operative: Before building, optimizing, or automating any pipeline or generation method, every commissioning record must pass the Frame-Break Gate — requirement interrogation in strict five-step order, deterministic-first and existing-component promotion check, and wrong-tool presumption on yield collapses.
---

# Frame-Break Commissioning Gate

First-principles questioning cannot rely on individual memory. A pipeline that spends days optimizing or automating a learned approach when deterministic math or an existing factory component can solve the problem at zero solver cost is a structural failure of commissioning, not merely a missed idea.

Every commissioning brief, pipeline proposal, or generation-scale-up record must clear three mandatory checks before build or execution starts.

## 1. Requirement Interrogation (Five-Step Order)

Every commissioning record lists its load-bearing requirements explicitly, and **every requirement names its owner** (person, ruling, or dated primary record). Unowned or inherited requirements are challenged before anything is built on them.

The five engineering steps run **strictly in order**:

1. **Question** every requirement (who owns it, why does it exist, what breaks if it is relaxed?).
2. **Delete** every part, step, or process that is not strictly necessary.
3. **Simplify and optimize** only what survived deletion.
4. **Accelerate** cycle time only after simplification.
5. **Automate** only last.

A commissioning design that optimizes, accelerates, or automates a step that was never deletion-tested is returned unexecuted.

## 2. Deterministic-First Check & Promotion Check

For every step a design assigns to a learned model, a foundation model, or stochastic search:

- **Deterministic-First Question:** Can deterministic math, kinematics, physics, or plain code compute this output directly from state the system already knows exactly? If yes, replace the learned/search step with deterministic code — or record an explicit, owner-backed justification for why deterministic computation cannot hold.
- **Promotion Check:** Before building a new generator, solver, or tool, search existing factory components, branches, and records to confirm whether the capability already exists and simply needs promotion or wiring. Building a duplicate or running a low-yield learned fallback while an existing zero-token deterministic solver sits unpromoted is a commissioning defect.

## 3. Wrong-Tool Presumption on Yield Collapses

A severe yield collapse in any data-generation, simulation, or verification pipeline is treated as a **wrong-tool signal first** and a data/tuning problem second, until a documented deterministic-first check proves that the current tool class is actually appropriate for the problem.

## Four Mandatory Commissioning Questions

Every commissioning record answers these four questions explicitly before launch:

1. **Which requirements are load-bearing, and who owns each one?** (Name the owner and dated record; delete any unowned requirement.)
2. **Which steps survived deletion, and are we optimizing or automating anything not yet deletion-tested?**
3. **For every step given to a model or search, why cannot deterministic code or an already-existing factory component compute it directly from known state?**
4. **If yield is low or unstable, have we ruled out a wrong-tool mismatch before tuning prompts, weights, or data volume?**

## Cadence & Operating Procedure

Operators pair this commissioning gate with a standing **weekly first-principles review routine** that audits active pipelines, yield collapses, and unpromoted components across the factory (including external/literature checks where warranted) and logs concrete structural recommendations in the record. Specific local review skills, checklists, and cron schedules are each operator's own runtime implementation choice.

## Why

Learned models and agentic search are expensive, stochastic, and slow compared to exact math and deterministic code. Making requirement interrogation, deterministic-first checking, component promotion, and wrong-tool presumption a structural commissioning gate prevents the factory from spending weeks scaling a weak learned workaround when an exact or existing capability already solves the bottleneck.
