# Held — What Is Not Public, and Why

This package quotes several records that a guest cannot yet read. That
is a defect of the package, and the fix is to name them, not to hide
them. Everything below is held as of 2026-12-04.

## Held records

### The FL grid records
The progress log, the panel-consolidated postmortem, the three panel
legs behind it, and the research agenda for the federated learning
grid. These files contain private machine paths, internal hostnames,
and operator details from the machines the grid ran on. They have no
public branch yet. Publishing them takes a sanitising pass — removing
the private paths without editing the results — and that pass has not
been done. Until it is, the FL scores in [LESSONS.md](LESSONS.md) rest
on records only we can read. We say so wherever they are quoted.

### The closed-loop evaluation results file
The full results file for the 300-episode closed-loop test, including
the per-scene detail table and the checkpoint mapping. The mapping
section names private checkpoint paths. The headline tally (4 passes
of 300; centralized 2, each federated checkpoint 1, all in the eye
task) is quoted in [LESSONS.md](LESSONS.md). The full file is held
until the same sanitising pass is done.

### The second smoothing pilot's results file
The frontier-model smoothing pilot's results. It names the machines it
ran on and refers to other teams' live work on shared machines. Held
until sanitised. The first pilot's results and the founder-eye
postmortem rulings are summarised in [LESSONS.md](LESSONS.md); the
second pilot's per-attempt tables are not public yet.

### The daily asset audit files
The auditor's reports behind the corpus count in [README.md](README.md)
(the 2026-12-04 report carries the CERTIFIED verdict). These reports
are working papers full of internal file paths. The count they certify
is public in this package; the reports themselves are held.

## Public, but stale

### The sim solutions dataset card
The dataset at https://huggingface.co/datasets/zk0bot/sim-scene-solutions
is public, and its files are the public home of the sim solutions. Its
card text is older than the finished work: it presents a 93-scene index
from an earlier stage and does not carry the final matrix count
(100 of 100 at cap) or the corpus count (103 certified packages). The
card needs a rewrite that adds the final counts and points at this
package. Until that rewrite lands, [REPRODUCE.md](REPRODUCE.md) step 2
tells guests exactly what they will and will not find there.

## Not held

For contrast, these are public now, and [REPRODUCE.md](REPRODUCE.md)
walks a guest through each of them:

- The published article:
  https://zk0.bot/frontier-models-became-robot-teachers/
- The PRIM-001 experiment records, on the GitHub branch
  `experiment/prim-001-20261202` in the repository `ivelin/zk0`.
- The PRIM-001 pointer dataset on Hugging Face:
  `zk0bot/prim-001-20261202` (a pointer by design — it holds no copies).
- The sim scene solutions dataset on Hugging Face:
  `zk0bot/sim-scene-solutions` (public files; stale card, above).

## The rule we are applying

A record is published when a guest can read it without learning
anything private about our machines or other people's work on them —
and not before. Sanitising means removing paths and names. It never
means editing a score, a verdict, or a date. If a sanitised record ever
differs from the original in a result, that difference will be stated
in the record itself.
