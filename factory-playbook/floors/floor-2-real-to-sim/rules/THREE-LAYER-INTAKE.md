---
id: THREE-LAYER-INTAKE
kind: procedure
state: ruled
source: founder-ruling
source_ref: "Expert panel recommendation adopted, 2026-12-09"
scope: [floor-2-real-to-sim]
owner: Floor 2 lead
implementation: none
operative: "Externally produced or generated scenes pass three intake layers in order — manifest/rig lint, physics check, operability probe — and a family at zero certifiable yield stops receiving work until its cause is fixed."
---

# Three-layer intake battery

Externally produced or generated scenes enter this floor only through the
intake battery (expert panel, 2026-12-09). The layers run in order, and a
scene that fails a layer does not proceed to the next:

1. **Manifest/rig lint.** The package is complete and self-describing:
   everything the later layers need is present and declared in the
   package itself.
2. **Physics check.** The scene loads and settles in the physics engine of
   record (MuJoCo), on its collision geometry — not on its rendered
   appearance.
3. **Operability probe.** The target arm can actually operate in the
   scene: it can reach, move, and act in the space the scene defines.

After intake, work on a scene proceeds in this order: physics, then
solver, then segmentation, then panels last.

## Zero-yield circuit breaker

A scene family that produces nothing certifiable stops receiving work:
the breaker stops pouring solver, segmentation, and panel effort into
that family until the cause is found and fixed at the scene or solver
level. The ring and cable families are the standing examples of families
that have sat at zero certifiable yield (expert panel, 2026-12-09).

The breaker is a production control, not a judgment on the family: the
family returns to work when its yield problem is fixed, and the fix — not
a larger pile of verdicts on the unchanged family — is what reopens it.
