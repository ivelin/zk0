---
id: SCENE-CONTRACT
kind: outcome-policy
state: ruled
source: founder-ruling
source_ref: "Expert panel recommendation adopted, 2026-12-09"
scope: [floor-2-real-to-sim]
owner: Floor 2 lead
implementation: none
operative: "Every scene carries a record-derived contract with immutable success predicates, and the scene generator never authors the success check it will be judged by."
---

# Scene contract

Every scene on this floor carries a scene contract (expert panel
recommendation, adopted 2026-12-09).

The contract is derived from the certified record of the scene's source
episode: what the task is, what the scene contains, and the success
predicates — the conditions that count as the task being done.

Three properties make the contract a contract:

- **Record-derived.** The contract's terms come from the certified
  original's record, not from the generated scene. If the scene and the
  record disagree, the record governs and the scene is wrong.
- **Immutable success predicates.** Once set from the record, the success
  predicates do not change to fit a scene that fails them. A predicate
  that turns out to be wrong is corrected through the record, with the
  correction itself recorded — never edited quietly to make a result
  pass.
- **The generator never authors its own success check.** The scene
  generator produces the scene; it does not write, choose, or adjust the
  check the scene will be judged by. A generator-authored check is not a
  contract and results judged by one are not certified results.

A structure guard enforces the contract at build time: it diffs the
generated scene against the certified original, including aperture
invariants — openings the arm must pass through keep their measured
dimensions from the record. A scene that fails the structure guard is
repaired or discarded before any solver or panel work is spent on it.

The contract's success predicates include the task's finish
definition — the end state that counts as finished — set from the
record before any judging. The default finish is the gripper
visibly open after release. A task whose correct finish is closed
or in contact (holding an object steady; a plug seated in its
socket) defines its own end state in the contract, and panels judge
against the contract's definition (founder ruling, 2026-12-09
18:08 CT).
