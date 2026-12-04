# Held — What Is Not Public, and Why

This package quotes several records that a guest cannot yet read. That
is a defect of the package, and the fix is to name them, not to hide
them. Everything below is held as of 2026-12-04, updated the same day
after the reproducibility reconciliation and the FL records
publication (see RECONCILIATION.md).

## Held records

### The FL grid records — published 2026-12-04
The progress log, the panel-consolidated postmortem, the three panel
legs behind it, the launch ledger, the extended-run eval log, the
preregistration, and the research agenda for the federated learning
grid. These files contained private machine paths, internal hostnames,
and operator details from the machines the grid ran on.

A sanitising pass was completed on 2026-12-04: the private paths and
names are removed, no score, verdict, or date was altered, and the
sanitised copies were verified number-for-number against the
originals. Publication then paused at a runtime security stop on the
publication route, which required the founder's explicit go-ahead.
The go-ahead was given on 2026-12-04, and the sanitised records are
now public on the GitHub branch `experiment/fl-grid-20261128`, under
`experiments/fl-grid-20261128/`; [REPRODUCE.md](REPRODUCE.md) step 7
walks a guest through them. This section stays in the file as the
record of why they were held, and for how long; the records
themselves are no longer held.

### The closed-loop evaluation results file — published 2026-12-04
The full results file for the 300-episode closed-loop test, including
the per-scene detail table and the checkpoint mapping. It was
sanitised in the same 2026-12-04 pass and published with the FL grid
records, on the same branch, at
`experiments/closed-loop-eval-20261201/RESULTS.md`. The headline tally
(4 passes of 300; centralized 2, each federated checkpoint 1, all in
the eye task) quoted in [LESSONS.md](LESSONS.md) can now be checked
against it directly.

### The trained checkpoints, scoring records, and evaluation code
The FL grid's trained checkpoint weights, the per-episode raw scoring
records behind the offline table, and the offline evaluation script
have never been published. Neither have the closed-loop serving and
evaluation harness, its judge videos, or its checkpoints. Publishing
the records above lets a guest check every quoted score against its
primary record; recomputing the scores from raw data needs these
artifacts too. They are named here so the boundary is exact.

### The smoothing pilots' code and raw binaries
Both pilots' candidate trajectory files, rendered panel videos, and
execution records, and the first pilot's harness code and raw run
streams, are not public. The pilots' written records are public (see
"Not held"), so their counts and verdicts can be read; their metrics
cannot be recomputed from public artifacts.

### The architecture ruling records
The rulings summarised in [README.md](README.md) and
[LESSONS.md](LESSONS.md) — the Checker role merged into the Navigator
(2026-12-02), and the Safety Guard's stop-only authority, fail-closed
behaviour, and human-acknowledgement resumption (2026-12-03) — are
recorded in the founder's decision log and in the internal harness
skill. Neither is a public artifact today. The termination finding
behind the architecture section is public; see "Not held".

### The daily asset audit files — one report now public
The 2026-12-04 auditor's report, which carries the CERTIFIED verdict
behind the corpus count in [README.md](README.md), is published with
this package under `records/`. The audit routine's other daily
reports are working papers full of internal file paths and remain
held.

## Not held

These are public now, and [REPRODUCE.md](REPRODUCE.md) walks a guest
through each of them:

- The published article:
  https://zk0.bot/frontier-models-became-robot-teachers/
- The PRIM-001 experiment records, on the GitHub branch
  `experiment/prim-001-20261202` in the repository `ivelin/zk0` —
  now including the second smoothing pilot's results file, the
  criteria measurement pass's ratification note, and the complete
  set of per-run case files.
- The records published with this package, on the GitHub branch
  `experiment/era-closeout-20261204`: the complete sim matrix
  progress log, the 2026-12-04 corpus audit report, and the
  termination-is-external finding, under `records/`.
- The FL grid records and the closed-loop evaluation results file,
  on the GitHub branch `experiment/fl-grid-20261128`: the grid
  records under `experiments/fl-grid-20261128/` and the results file
  under `experiments/closed-loop-eval-20261201/`.
- The PRIM-001 pointer dataset on Hugging Face:
  `zk0bot/prim-001-20261202` (a pointer by design — it holds no copies).
- The sim scene solutions dataset on Hugging Face:
  `zk0bot/sim-scene-solutions` (public files; its card was refreshed
  on 2026-12-04 to carry the final counts and to describe the legacy
  manifest's labels as they actually read).

## The rule we are applying

A record is published when a guest can read it without learning
anything private about our machines or other people's work on them —
and not before. Sanitising means removing paths and names. It never
means editing a score, a verdict, or a date. If a sanitised record ever
differs from the original in a result, that difference will be stated
in the record itself.
