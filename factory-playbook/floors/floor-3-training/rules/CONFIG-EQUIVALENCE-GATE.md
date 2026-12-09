---
id: CONFIG-EQUIVALENCE-GATE
kind: outcome-policy
state: ruled
source: founder-ruling
source_ref: "Founder rule, 2026-11-22: apples-to-apples pre-flight for comparative training runs"
scope: [floor-3-training, comparative-runs, all-arms]
owner: floor-3-training
implementation: none
operative: "No comparative training run launches until every important parameter has been compared across all arms against the registered design and every difference is either the one variable under study or a registered waiver."
---

# Config-Equivalence Gate

Before any comparative training run, compare all important parameters
across every arm, against the registered design:

- Input features and cameras.
- The preprocessor and its statistics hash.
- The trained-tensor census: which tensors are trained, and how many.
- The data episode lists each arm trains on.
- Optimizer and schedule semantics.
- The full budget accounting: steps × batch size × views = total images
  seen.

All else must be equal, so the comparison isolates the one variable
under study. The only permitted differences are that variable plus
registered waivers.

No launch on an unexplained difference. If a difference cannot be
explained as the studied variable or a registered waiver, the launch
waits until the difference is removed or registered.

Why this exists: a camera difference between arms, found only after a
run of about 10.7 hours (duration source: the incident record behind the
2026-11-22 rule), cost that run its clean comparison. The pre-flight is
cheap; discovering a confound after the run is not.

The gate's output is a pre-flight record filed with the run. A readout
from a comparative run must state the budget accounting for every arm,
so a budget difference can never pass silently as a result difference.
