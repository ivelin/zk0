# The FL grid (November–December 2026)

This folder holds the records of a federated-learning grid search we ran for zk0 in late November and early December 2026. The question was a practical one: can a model trained the federated way — in rounds, across several clients that each see part of the data — get close to a model trained centrally on all the data at once? The grid varied how many steps each client took per round, how the data was sliced between clients, and a few related choices, and scored every finished cell the same way, offline, on the same pool of 88 episodes.

The short answer is that it did not get close. The centralized reference scored 19.85, and the best federated cell scored 28.86 — lower is better here, so the federated model was about one and a half times worse, and the parity bar the study had set for itself was missed by every completed cell. That said, this was a screening result on a single seed, not a formal verdict on federated learning: it tells us which configurations looked most promising in this setup, and the records below are careful about what it does and does not prove.

## What is in here

- `PREREGISTRATION.md` — the plan as written before the runs: the cells, the scoring, the budget, and the rules for what would count as a result. Later corrections and rulings are appended in place, so you can see how the plan changed and why.
- `PROGRESS_LOG.md` — the running log of the grid as it happened, entry by entry: launches, closures, incidents, audits, and the score table as it filled in.
- `LAUNCH_LEDGER.md` — the launch-by-launch record: which cell ran, where, under what guard, and what happened to it.
- `EXT_EVAL_LOG.md` — the log for the extended run of the best screened configuration and its intermediate scoring.
- `RESEARCH_AGENDA.md` — the questions the grid left open and the follow-up work they suggested.
- `POSTMORTEM.md` — the postmortem: what the grid actually showed, where the record is weak, and what we would do differently.
- `postmortem-panel-20261203/` — the independent panel that reviewed the postmortem. Three legs (`LEG_A_AGY`, `LEG_B_GROK`, `LEG_C_MUSE`), each with an addendum, written separately before being brought together.

## Related records

The closed-loop evaluation that followed this grid — actually running the trained checkpoints rather than scoring them offline — lives in this repository under `experiments/closed-loop-eval-20261201/RESULTS.md`. Its headline is worth holding next to this one: the offline gap above bought almost no practical difference in closed-loop completions.

These files are part of the era close-out package published on the branch `experiment/era-closeout-20261204`, in the folder `experiments/era-closeout-20261204/`, which puts this grid in the wider context of the work that closed out with it.

A note on the copies themselves: these are sanitized versions of private working records. Machine-specific paths, hostnames, and account details have been replaced with neutral placeholders such as `<run-home>/` and `<workspace>/`. No scores, counts, dates, hashes, verdicts, or rulings were changed.
