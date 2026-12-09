---
id: VERIFY-BEFORE-ASSERTING
kind: ruling
state: ruled
source: founder-ruling
source_ref: founder ruling, 2026-11-09 (after contradictory status answers built on partial reads)
scope: [status reporting, deliverables, state-of-world claims]
owner: reporting lead
implementation: none
operative: Never state a state-of-world claim from a surface read — check the authoritative field at the source first.
---

## What the rule requires

- Never state a state-of-world claim from a surface read, a search
  snippet, or another agent's summary.
- State-of-world claims include, for example: sent vs draft, paid vs
  unpaid, merged vs open, blocked vs running, certified vs not.
- Check the authoritative field at the source first — the field that
  actually records the state, not a view derived from it.
- Every state-of-world claim in a deliverable carries a
  claims-evidence line: source · field · timestamp.
- If two findings conflict, resolve them against the source before
  delivering either.
- If the decisive fact cannot be verified, say exactly that. A short
  "unverified" beats a confident wrong answer.

## Why

Ruled 2026-11-09 after contradictory answers were delivered on
successive days because each was built on a partial read. Surface
views omit the field that decides the question, summaries compress
away the distinction that matters, and a confident wrong state
claim costs a correction cycle and trust in every other claim
around it.

## What compliance looks like

- Claims in reports and deliverables carry their evidence line.
- Conflicting findings are reconciled at the source before delivery,
  and the reconciliation is what gets reported.
- Unverifiable facts are labelled unverified, with what was checked.
- Summaries from other agents are treated as leads to verify, never
  as evidence.

## What this rule does not do

- It does not require re-verifying facts already sealed to the same
  input set; sealed claims are reused while their seal is intact.
- It does not slow down statements that are not state-of-world
  claims, such as plans, estimates labelled as estimates, or
  opinions labelled as opinions.
- It does not permit filling a gap with a plausible state. The gap
  is the report.
