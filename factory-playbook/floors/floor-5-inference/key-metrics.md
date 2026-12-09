# Floor 5 — Inference: Key Metrics

This floor's metrics are the least settled in the factory. This page separates what is ruled from what is only recorded. Sections without a ruled target are marked as skeletons.

## Metric of record — measured by Floor 4

### Chained end-to-end whole-task performance

- **What it is:** The share of chained runs that complete the whole task end to end — Planner, Navigator, and Driver together — judged from logged state and full-video reading.
- **Computation:** Successful whole-task completions divided by chained runs attempted, over the registered evaluation set. Performed by Floor 4, not by this floor.
- **Source:** Registered bar, founder ruling, 2026-12-02.
- **Target:** 80% chained whole-task success. This bar is provisional. Source: founder ruling, 2026-12-02.
- **Note:** Component-level results are not a substitute for this metric. Composability is judged only by chained performance.

## Operational metrics — recorded, targets not yet ruled

> Skeleton: the metrics below are recorded for every run. No target has been ruled for any of them. Target: not yet ruled.

### Chained runs executed

- **What it is:** Count of chained end-to-end runs executed in the period.
- **Computation:** Count of run records with a complete decision trace.
- **Source:** Run records produced by this floor.
- **Target:** not yet ruled.

### Trace completeness

- **What it is:** Share of chained runs whose decision trace covers every decision in the run.
- **Computation:** Runs with a complete trace divided by runs executed.
- **Source:** Decision-trace logs produced by this floor.
- **Target:** not yet ruled.

### Safety Guard interventions per run

- **What it is:** Count of Safety Guard interventions in a run, recorded alongside runs where the guard stayed silent.
- **Computation:** Intervention events in the guard trace divided by runs executed, reported as a distribution, not only an average.
- **Source:** Safety Guard traces produced by this floor.
- **Target:** not yet ruled.

## Reporting rule

Report the Floor 4 measurement and the operational counts separately. Never present an operational count as evidence that the chained performance bar has been met.
