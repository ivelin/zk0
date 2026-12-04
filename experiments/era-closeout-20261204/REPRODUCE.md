# Reproduce — Check the Public Artifacts Yourself

Every step below uses only public pages and public repositories. You
need a web browser and, for the last steps, `git`. No account on our
systems, and no access to our machines, is needed for any of it.

Read the expectations before you start. Two of them will save you from
misreading what you find: the Hugging Face dataset card is older than
the final corpus count, and the public PRIM-001 records are a pointer
structure by design — one home per record, links everywhere else.

## 1. Read the published article

Open: https://zk0.bot/frontier-models-became-robot-teachers/

What to expect: a first-person account of the judging, solving, and
teaching stages of this work, with a December 3 update covering the
federated grid, the closed-loop test, and the program those results set
in motion. It is the narrative version of this package. The numbers in
[LESSONS.md](LESSONS.md) should agree with the numbers there; where the
article corrects its own earlier version, it flags the correction in
place.

## 2. Inspect the sim scene solutions dataset

Open: https://huggingface.co/datasets/zk0bot/sim-scene-solutions

What to expect on the dataset card, as it stands today:

- A description of the certified solutions for the twin-suite scenes,
  with the original set of 20 solutions and per-task counts.
- A section titled "Complete 93-scene index" describing a file called
  `manifest.jsonl` at the dataset root: 93 rows, one per scene and task
  pair, with per-task totals (block 21, eye 21, tool 12, cable 27,
  ring 12).
- A "Corrections" section. Read it before citing anything. It states
  that rows produced under the earlier, pre-enforcement harness are
  labelled EXECUTED and are not certified under the current protocol,
  and it lists the scenes re-certified under the current protocol,
  which live in the dataset under the `certified/` folder.
- A licence line: CC BY 4.0.

What you will **not** see on that card: the final corpus count of 103
certified packages, or the 100-of-100 matrix count. The card predates
the finished matrix and has not been rewritten to carry those counts.
We state the counts, and the audit behind them, in
[README.md](README.md) and [LESSONS.md](LESSONS.md); the card is listed
in [HELD.md](HELD.md) as a public surface that still needs updating.
Do not take the 93-row index as the current corpus — it is the index of
an earlier stage, kept as history.

To look inside the dataset: use the "Files and versions" tab on the
same page. You should find the folders the card describes — `scenes/`,
`solutions/`, `provenance/`, `controllers/`, `criteria/`, and
`certified/` — and `manifest.jsonl` at the root. Each manifest row
names its scene, its solution file, and a SHA-256 hash, so any file you
download can be checked against the hash in its row.

## 3. Read the PRIM-001 experiment records on GitHub

Open: https://github.com/ivelin/zk0/tree/experiment/prim-001-20261202

What to expect: the repository front page carries a "Start here" table.
One row is labelled "Experiment PRIM-001" and describes the public
records on this branch: the preregistration, the design, the founder
decisions D1–D8, the serving-pin records, and the run records. Follow
that row's link to the records themselves.

Two things to check while you are there:

- Decision D1 sets a provisional target of 80% chained whole-task
  success. It is labelled provisional in the record. Treat it that way.
- The serving-pin records report that the determinism demonstration
  failed: two identical runs diverged, and no verdict was issued from
  those runs. That failure is part of the public record, not a footnote
  we added later.

## 4. Confirm the Hugging Face pointer for PRIM-001

Open: https://huggingface.co/datasets/zk0bot/prim-001-20261202

What to expect: a short card that calls itself an index pointer, not a
record home. It points to the GitHub branch in step 3 as the one
canonical home of the PRIM-001 records, names a pinned commit for them,
and repeats the status from step 3 — decisions D1–D8 complete, the
determinism demonstration failed, no verdict issued yet. If the card
ever carries data files of its own, they will be Hugging Face-native
artifacts (trace datasets, checkpoints) linked from the GitHub branch
in both directions. Until then, there is nothing to download here, and
that is deliberate.

## 5. Clone the repository and switch to the experiment branch

```bash
git clone https://github.com/ivelin/zk0.git
cd zk0
git checkout experiment/prim-001-20261202
```

What to expect: the checkout succeeds on a public repository with no
credentials. The branch holds the PRIM-001 records from step 3. The
repository's own README, on this branch, is the same front page you saw
in the browser, including the "Start here" table.

## 6. What you cannot reproduce from public artifacts — yet

Be clear-eyed about the boundary:

- The FL grid's full records (the progress log, the panel-consolidated
  postmortem, and the research agenda) are not on a public branch yet.
  The scores in [LESSONS.md](LESSONS.md) are quoted from those records.
  A guest cannot re-derive them from public artifacts today.
- The closed-loop evaluation's full per-scene results file is not
  public yet. The headline tally in [LESSONS.md](LESSONS.md) is quoted
  from it.
- The second smoothing pilot's results file is not public yet.

[HELD.md](HELD.md) lists each of these, with the reason it is held.
When a held record is published, this file will gain a step for it.
