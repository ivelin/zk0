---
id: CENTRALIZED-FIRST-GATE
kind: ruling
state: ruled
source: founder-ruling
source_ref: founder ruling, ratified 2026-12-07 (centralized arm clears a registered bar before any federated launch)
scope: [federated training launches, centralized baselines, experiment sequencing]
owner: training lane lead
implementation: none
operative: No federated arm launches until the centralized arm on the same data has cleared a registered signal bar on the holdout.
---

## What the rule requires

- No federated training arm launches until the centralized arm on
  the same data has cleared a registered signal bar on the holdout.
- A weak centralized result routes effort upstream — to data, to
  fidelity, to recipe — not to federation.
- Only a strong centralized result earns the federated run.
- The bar is a sufficiency definition derived from measured
  variance.
- The bar is ratified before the numbers it judges are seen. A bar
  written after seeing results is not the registered bar.

## Why

Ratified 2026-12-07. On the factory's recorded comparisons, the
federated arm has never beaten the centralized arm on the same
data, at many times the wall-clock cost. Federation is the
expensive way to discover that the data or the recipe is weak;
the centralized arm is the cheap instrument that detects that
first.

Sequencing the cheap arm first protects the fleet's compute for
the runs that can actually answer the question.

## What compliance looks like

- A federated launch proposal cites the centralized result, the
  registered bar, and the holdout readout that cleared it.
- A centralized miss produces an upstream work plan — data,
  fidelity, or recipe — not a federated launch.
- The bar, its derivation from measured variance, and its
  ratification date are in the run's registration.

## What this rule does not do

- It does not forbid federated training; it sequences it.
- It does not judge results; it governs launch order. Gates in this
  factory judge what may be called certified — work itself runs as
  a loop, and this gate orders that loop's expensive steps.
- It does not apply across different data: the comparison is
  centralized vs federated on the same data, or it is not this gate.
