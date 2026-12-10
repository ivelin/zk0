---
id: SUBGOAL-CONTRACT
kind: outcome-policy
state: ruled
source: founder-ruling
source_ref: "Founder ruling, 2026-12-02"
scope: [floor-5-inference, certification, subgoals]
owner: floor-5-inference
implementation: none
operative: "A panel certifies only the verb of a subgoal; a usable subgoal also carries its referent, its destination, and its release or completion condition, and a pass requires that completion condition to be met at the end — by default, the gripper visibly open."
---

# Subgoal Contract

A certification panel certifies only the verb of a subgoal.

A verb on its own is not a usable subgoal. A usable subgoal carries, from the Planner's map:

1. The verb — the action to perform.
2. The referent — the object or target the action applies to.
3. The destination — where the referent is to end up. Move training and evaluation carry the target destination.
4. The release or completion condition — how the subgoal is known to be finished.

## The pass condition

On the camera-checkable path, a certified pass for an acting segment requires the subgoal's release or completion condition to be visibly met at the end of the segment. The default completion condition is the gripper visibly open at the end. Where the subgoal's record defines a different completion — a hold or an insert, whose correct finish is closed or in contact — that defined condition governs (founder ruling, 2026-12-09 18:08 CT).

If the governing condition is not visibly met at the end, the verdict is indeterminate — not a pass. An indeterminate verdict is not a failure verdict either; it means the evidence does not settle the outcome.

## What this means in practice

- Do not present a certified verb as a certified subgoal. The certification covers the verb only.
- Do not act on, train on, or evaluate a subgoal that is missing its referent, its destination, or its release or completion condition.
- Do not upgrade an indeterminate verdict to a pass because the rest of the segment looked correct. The completion condition — the default open-gripper condition, or the condition the subgoal's record defines — is part of the outcome definition.
