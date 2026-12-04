# Reproduce — Check the Public Artifacts Yourself

Every step below uses only public pages and public repositories. You
need a web browser and, for the last steps, `git`. No account on our
systems, and no access to our machines, is needed for any of it.

Read the expectations before you start. Two of them will save you from
misreading what you find: the Hugging Face dataset still carries a
legacy 93-row index from an earlier stage alongside the finished
corpus, and the public PRIM-001 records are a pointer structure by
design — one home per record, links everywhere else.

## 1. Read the published article

Open: https://zk0.bot/frontier-models-became-robot-teachers/

What to expect: a first-person account of the judging, solving, and
teaching stages of this work, with a December 3 update covering the
federated grid, the closed-loop test, and the program those results set
in motion. It is the narrative version of this package.

One warning, because the two texts do not fully agree: the article was
last updated on 2026-12-03, before the extended federated run was cut.
It describes that run as still training and gives its curve only
through round 150; [LESSONS.md](LESSONS.md) records the round-200 cut
and its score. The article's grid table also carries the SC-EXPERT
scope-control cell and omits two cells the close-out table includes
(SC-LORA64 and S2-COMP10), and its telling of the sim count jumps from
93 scenes to 100 without the cap explanation. Where the article and
this package differ, [LESSONS.md](LESSONS.md) and the grid records
govern — the article is the earlier narrative, not the record.

## 2. Inspect the sim scene solutions dataset

Open: https://huggingface.co/datasets/zk0bot/sim-scene-solutions

The dataset card was refreshed on 2026-12-04. What to expect on it now:

- The final counts: the matrix reached 100 of 100 scenes at its cap of
  20 per task on 2026-12-01, and the certified corpus in the
  `corpus-20261201/` folder stands at 103 packages (block 20, eye 20,
  tool 20, ring 21, cable 22), independently audited on 2026-12-04.
- The legacy `manifest.jsonl` at the dataset root, described as what it
  is: an earlier stage's 93-row index, kept as history. Its rows'
  status labels read as they were written — most say "certified
  (register)…", some say "physics-verified…", and only three rows were
  produced under the current enforced protocol. Read the card's
  warning before citing anything: pre-enforcement rows are not
  certifications under the current protocol, whatever their labels say.
- An honest completeness note: 56 of the 103 corpus packages carry all
  eight recorded evidence components; 19 lack a trajectory record
  and 19 lack a replay record — 18 lack both — so those packages
  cannot be replayed from the dataset. The
  card also warns that `corpus-20261201/INDEX.json` points its
  `manifest` and `count_of_record` fields at paths that do not resolve
  inside the dataset — the per-package manifests actually live at
  `tasks/<task>/<family>/<pkg>/package.json`.
- A licence line: CC BY 4.0.

To look inside the dataset: use the "Files and versions" tab on the
same page. You should find `scenes/`, `solutions/`, `provenance/`,
`criteria/`, `certified/`, and `corpus-20261201/` — and `manifest.jsonl`
at the root. There is no `controllers/` folder; an earlier version of
the card claimed one, and the refreshed card corrects that. For the
rows that name a single SHA-256 hash, any file you download can be
checked against the hash in its row (`sha256sum <file>`).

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
canonical home of the PRIM-001 records, links that branch itself
(it names no pinned commit), and repeats the status from step 3 — decisions D1–D8 complete, the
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

## 6. Read the records published with this package

The close-out package itself is a branch of the same repository:

```bash
git checkout experiment/era-closeout-20261204
ls experiments/era-closeout-20261204/records/
```

What to expect in `records/`:

- `MATRIX_PROGRESS_LOG.md` — the complete sim matrix log, running to
  the 100-of-100 completion entries of 2026-12-01. This is the tally
  the corpus count in step 2 rests on. (Paths to our machines are
  replaced with placeholders; no entry's result was altered.)
- `AUDITOR-20261204.md` — the independent auditor's report of
  2026-12-04, which rechecked the corpus count three ways and issued
  the CERTIFIED verdict quoted in [README.md](README.md).
- `TERMINATION_FINDING.md` — the finding behind the architecture
  section: no current driver model emits a "done" signal, so the
  Navigator owns completion.

The PRIM-001 branch (steps 3 and 5) also gained records on 2026-12-04:
the second smoothing pilot's results file, the criteria measurement
pass's ratification note (the founder's 2026-12-03 ruling that set the
8.2-second window and the ~1-second contact boundary the measurement
pass had filed as candidates), and the previously missing per-run case
files for the popos! ladder and determinism runs.

## 7. Read the FL grid and closed-loop records

Open: https://github.com/ivelin/zk0/tree/experiment/fl-grid-20261128

What to expect: the federated grid's own records, published on
2026-12-04 — the preregistration, the progress log, the launch ledger,
the extended-run eval log, the research agenda, the postmortem, and
the three independent panel legs behind the postmortem — under
`experiments/fl-grid-20261128/`. The closed-loop evaluation's full
per-scene results file is on the same branch, at
`experiments/closed-loop-eval-20261201/RESULTS.md`. These are the
primary records behind the FL scores and the closed-loop tally in
[LESSONS.md](LESSONS.md), so every quoted number can now be checked
against its source.

From the clone in step 5:

```bash
git checkout experiment/fl-grid-20261128
ls experiments/fl-grid-20261128/
```

The published copies are sanitised: machine paths, hostnames, and
account details are replaced with placeholders such as `<run-home>/`.
No score, count, date, hash, or verdict was changed — the sanitised
files were verified number-for-number against the originals before
publication, and after publication the branch was verified by a fresh
clone with every file's SHA-256 matching the staged copies.

## 8. What you cannot reproduce from public artifacts — yet

Be clear-eyed about the boundary:

- The FL and closed-loop records are public now (step 7), but the
  trained checkpoints, the per-episode scoring records, and the
  evaluation code remain unpublished, so the scores are checkable
  against their records rather than recomputable from raw data.
  [HELD.md](HELD.md) names each of these.
- The closed-loop tally is checkable against its published results
  file, but an exact re-run is not possible even in principle: the
  record itself shows the serving path was nondeterministic on every
  pinned seat. The harness code, judge videos, and checkpoints behind
  it also remain unpublished.
- The corpus gaps in step 2 stand: 19 of the 103 certified packages
  carry no trajectory or replay record in the dataset, so those
  solutions cannot be replayed from public artifacts, and the
  smoothing pilots' metrics rest on code and binaries that are not
  public. [HELD.md](HELD.md) names these too.

[HELD.md](HELD.md) lists each held item, with the reason it is held.
When a held record is published, this file will gain a step for it.
