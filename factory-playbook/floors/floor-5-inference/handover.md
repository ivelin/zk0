# Floor 5 — Inference: Handover

## Receives

| From | What | Gate before use |
|---|---|---|
| Floor 3 — Training | Trained models | Model identity and training record confirmed |
| Floor 4 — Measurement | Measured models and holdout confidence readings | Measurement record present; responsibility sequencing follows measured confidence |
| Earlier floors | Certified scenes and task definitions | Certification record present |
| Planner function | Subgoals | Each subgoal carries verb, referent, destination, and release or completion condition |

## Delivers

| To | What | Form |
|---|---|---|
| Floor 4 — Measurement | Run records, decision traces, and guard traces for every chained run | Complete trace per run; no run delivered without its trace |
| Floor 6 — Quality and Operations | Operational records for audit | Records available at the primary source for the drift audit and routine quality control |
| Real-arm operations | Deployed models through the node harness | Same bridge, guard, and tracing discipline as simulation runs |

## Gates

- **Confirmation gate:** No plan becomes action without passing the confirmation-gated bridge.
- **Subgoal gate:** A subgoal missing its referent, destination, or release or completion condition is not acted on. It returns to planning.
- **Trace gate:** A chained run is not complete as a record until its decision trace and guard trace are logged.
- **Responsibility gate:** Per-family Driver responsibility expands only as measured chained-holdout confidence grows. Source: sequencing of record, 2026-12-02. Enthusiasm, availability, or a single good run do not open this gate.
- **No self-measurement:** This floor does not score its own chained performance against the registered bar. Floor 4 measures; this floor supplies the records.
