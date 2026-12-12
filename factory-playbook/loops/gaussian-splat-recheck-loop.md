# Loop Blueprint: Gaussian Splat Re-Check Loop

## Purpose

Keep a parked direction honestly parked — or catch the month it stops deserving to be. The Gaussian-splat teleoperation direction is parked by founder ruling because community datasets carry no full-surround capture; this loop surveys monthly what changed in reconstruction from limited, fixed camera views, and measures the best current evidence against the founder's bar for reopening. Serves Floor 2 (real-to-sim) as a watch, and builds nothing.

## Ownership

The main runtime runs this loop; the oversight runtime reviews its records. The executing runtime chooses its own long-running mechanism for the loop, in its own native terms — this blueprint prescribes the routine, its cadence, its inputs and outputs, and its done conditions, never the mechanism.

## Trigger and cadence

- Monthly, on the 27th (America/Chicago).
- One re-check at a time, covering the last month's changes.

## Inputs

- The research record for the parked direction, in the bench design research records (`gaussian-splat-teleop-research-20261127/`), including the documented reason it is parked: the best measured photorealism-only transfer figure from the ablation of record.
- The factory's operating constraint, against which all evidence is read: reconstruction from two fixed cameras plus a moving wrist camera from ordinary episodes — no walkaround, no full-surround capture.
- The month's new public evidence: reconstruction methods that no longer need dense multi-view capture (pose-refinement successors, feed-forward splat predictors that need no structure-from-motion pass, frontier-model-assisted reconstruction) and any published transfer or realism results at the factory's operating point — tabletop manipulation, few scenes.

## State it persists (and where)

- A dated re-check entry appended to the direction's research record.

## Checkpoint and resume procedure

- The re-check is a single bounded survey; its entry is written once, whole, at the end.
- **Kill-and-resume expectation:** a killed re-check leaves no partial entry; the next run — or a re-run — surveys the same window from the research record's last dated entry.

## Sandbox bounds

- Survey and record only: this loop builds nothing and launches no judging or solving work.
- The bar is the founder's and is never softened: the direction reopens only on evidence of realism and transfer approaching the level the founder set when parking it. Evidence is reported at its source; no metric is invented and no figure is softened.

## Quality gate

Every claim in the month's survey is read against the operating constraint: a method that needs dense capture, a walkaround, or a studio rig does not meet the factory where it stands, however strong its headline results. The best current evidence against the bar is stated with its source.

## Escalation exits

- The delivery to the zk0 chat is the escalation: a short note — what changed this month (or that nothing material changed), the best current evidence against the bar, and a one-line recommendation: stay parked, or worth a fresh falsifiable experiment. Reopening the direction is the founder's decision.

## Records it writes

- The dated re-check entry in the direction's research record.
- The short note to the zk0 chat.

## Gaps and ambiguities

- The routine definition states the reopening bar in approximate terms (realism and transfer approaching the founder's stated level); this blueprint preserves that wording rather than sharpening it into a number the founder did not set.
