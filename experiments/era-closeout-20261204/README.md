# zk0 — Sims + Federated Learning Era: Close-Out Package

This package closes out one stretch of zk0 work: the simulation scene
matrix, the first federated learning (FL) grid run on certified data, the
closed-loop test of the trained checkpoints, and the first attempts to
make certified solutions smoother. It ends on 2026-12-04.

It is a record, not a pitch. The failures are in here at the same size as
the results, because most of what this era produced was lessons.

## Contents

- [LESSONS.md](LESSONS.md) — what we did, what we found, what failed, and
  what we take from it.
- [REPRODUCE.md](REPRODUCE.md) — step-by-step instructions for a guest to
  check the public artifacts with no access to our machines.
- [HELD.md](HELD.md) — what is not public yet, named plainly, and why.
- [RECONCILIATION.md](RECONCILIATION.md) — the two reproducibility
  judges' verdicts reconciled: where they agreed, where their standards
  differed, and what was fixed.
- `records/` — primary records published with this package: the
  complete sim matrix progress log, the 2026-12-04 corpus audit
  report, and the termination-is-external finding.
- The FL grid and closed-loop records — the primary records behind
  this package's federated-learning sections — live on their own
  branch,
  [`experiment/fl-grid-20261128`](https://github.com/ivelin/zk0/tree/experiment/fl-grid-20261128);
  [REPRODUCE.md](REPRODUCE.md) step 7 walks through them.

## The era in one page

**Simulation.** We built a matrix of simulation scenes across five tasks
— block, eye, tool, ring, and cable — and set out to find and certify one
clean solution for each scene. The matrix reached 100 of 100 scenes at
its cap of 20 per task on 2026-12-01. With overflow scenes counted, the
certified corpus stands at 103 packages: block 20, eye 20, tool 20,
ring 21, cable 22. An independent audit on 2026-12-04 rechecked the
counts three ways and certified them.

**Federated learning.** We then trained a shared model two ways on the
same certified data: pooled in one place (centralized), and federated
across five simulated clients, each holding one task's data. On the
offline test (how closely a model's predicted motion matches the recorded
motion; lower is better), centralized scored 19.85. The best federated
run scored 28.86 — about 1.45 times worse. Parity was the target. We
missed it. No federated run matched centralized on any read we took.

**Closed loop.** Offline scores turned out to be a weak guide to doing
the task. We ran the three main checkpoints — centralized and the two
best federated ones — live in simulation, 100 scenes each, 300 episodes,
each scored by two judges. Four episodes passed in total. Centralized
passed 2, each federated checkpoint passed 1, and every pass was in the
eye task. The other four tasks passed zero times under every checkpoint.

**Smoothing.** We tried to make certified solutions smoother: fewer
pauses, fewer reversals, shorter paths. Simple mechanical re-timing
worked on some scenes and broke others. A second
pilot, where a frontier model did the smoothing, solved one scene the
mechanical method could not solve at all — and failed all five of its
cable attempts. Cable smoothing is still unsolved.

**Architecture.** The era also settled how the system is shaped. A
Planner prepares the map, a Navigator reads it and supervises execution,
and a Driver (the trained model) moves the arm. The Navigator owns the
decision that a task is done, because no current driver model says
"done" itself. A Safety Guard sits inside the Navigator: it can only
stop the arm, it fails closed, and after a safety stop a person has to
confirm the scene is clear before anything runs again.

## How to read the numbers

Every score in this package comes from a named record, and the detailed
tables live in those records, not here. Where a record is not public
yet, [HELD.md](HELD.md) says so. Where a number rests on a single run,
we say that too — we learned the hard way that a single run can flip.
