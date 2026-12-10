# Factory Blueprint

## Purpose

The zk0 factory produces certified robot-learning assets for the
SO-101 robot arm. The production line, end to end, is:

real-world episodes → simulation scenes and solutions → trained
models → evaluated, deployable policies.

"Certified" is the factory's defining word. An asset is certified only
when it has passed the quality gate for its kind, judged by the
procedure in [quality-end-to-end.md](procedures/quality-end-to-end.md).
Nothing uncertified is used for training or evaluation, and nothing is
called certified on the strength of the say-so of whoever produced it.

## The six floors

### Floor 1 — Data sourcing

Finds, vets, downloads, and individually certifies real-world
episodes: recordings of a robot arm (or a compatible arm) performing
tasks. Floor 1 never stops: on its input side it keeps sourcing new
data continuously, and on its output side it keeps publishing
certified episodes. Its product is the certified episode.

### Floor 2 — Real-to-sim

Turns certified episodes into simulation assets in MuJoCo: simulation
twins of real scenes, and task-only specification scenes described
from the task rather than copied from a recording. Floor 2 finds
simulation solutions for those scenes, has them panel-judged, runs
the segmentation belt that cuts episodes and solutions into trainable
segments, and maintains the annotated scene and solution library. Its
products are scenes, solutions, and segments, each with its verdict
record attached.

### Floor 3 — Training

Turns certified data into trained models. Floor 3 owns the corpus
snapshots exactly as training consumed them, every training run, and
the run standards: full-state checkpoints, a miniature end-to-end
smoke test of the full path before any long run, and a proven
kill-and-resume drill. Its product is the trained model, with the
record of what data, configuration, and budget produced it.

### Floor 4 — Evaluation

Decides what trained models are actually worth. Floor 4 owns holdout
governance (the held-out data nobody trains on), preregistered
readouts (the scoring plan is written before the numbers are seen),
repetition batteries, and chained end-to-end evaluation — the whole
Planner → Navigator → Driver chain performing a whole task, which is
the only evidence that the parts compose. Its product is the readout:
numbers tied to a preregistration, a corpus snapshot, and a checkpoint.

### Floor 5 — Inference

Runs trained policies in the world. The runtime is a three-part
architecture — Planner, Navigator, Driver — joined by a
confirmation-gated bridge, watched by a Safety Guard, and logged as
decision traces. Floor 5 also owns deployment to nodes. Its product
is a running, traceable policy, not just a model file.

### Floor 6 — Quality and operations

Watches the other five floors. Floor 6 runs routine quality control,
the drift audit (counts, states, rulings, chains, and records checked
at the primary source), the stop-risk watch, and Ōno Circle waste
observation. It also houses the independent Verification Desk, which
owns the seal registry: the record of which claims have been verified,
against exactly which inputs. Its product is trust in everything the
other floors produce.

## Conveyor belts between floors

Work moves floor to floor across conveyor belts, and every boundary
has a quality gate. In brief:

- **Floor 1 → Floor 2:** only individually certified episodes cross,
  with their certification record.
- **Floor 2 → Floor 3:** only panel-judged scenes, solutions, and
  segments cross, with their verdict files.
- **Floor 1 and Floor 2 → Floor 3, combined at the corpus snapshot:**
  training consumes a named, frozen snapshot, never a moving folder.
- **Floor 3 → Floor 4:** a checkpoint crosses with its run record;
  scoring follows the preregistration, not a plan written afterwards.
- **Floor 4 → Floor 5:** only a model with a readout crosses; chained
  end-to-end performance is the evidence that earns deployment.
- **Floor 6 → every floor:** verification verdicts, seals, and drift
  findings flow back to the floor that produced the asset.

The full manual for each boundary — what crosses, in what form, with
what records, and what happens when the gate rejects it — lives in the
`handovers/` section of this playbook.

## The shared fleet and the job guard

The factory runs on a small fleet of shared machines: a shared GPU
training server (DGX Spark class), a desktop workstation, a small
always-on node, and a laptop. These machines are shared with other
teams and other agents; the factory is a tenant, not the owner.

Every job therefore runs under the job guard: a wrapper that applies
resource caps, enforces the shared-machine ceiling, and records the
run in the launch ledger. The safety rules that bind the fleet —
whole-box utilisation across all tenants, memory floors, no boot
services, thermal caution — are stated in
[safety-end-to-end.md](procedures/safety-end-to-end.md). No job runs
outside the guard. A long-lived process is placed by rule
`SESSION-PERSISTENCE`: not on the coordination VM; on a fleet box,
under a persistent account, with reboot-surviving supervision.

## The standing compute backlog and bottleneck-first allocation

Shared machines must not sit idle beside dispatchable work. The
factory keeps a standing compute backlog: a prioritised queue of work
that is ready to run (corpus thickening first, then evaluation
repetitions, then gated items as their gates clear). Floor 6's
routine quality control dispatches from the backlog through the
owning lane coordinator whenever a box is free.

Allocation follows the factory's current bottleneck. The floor that
currently limits the whole line's output gets the compute; the
backlog is re-prioritised as the bottleneck moves. The utilisation
procedure is [utilization-end-to-end.md](procedures/utilization-end-to-end.md).

## The oversight layer

Three oversight mechanisms sit above the floors:

- **Lane coordinators.** Each lane of work has one coordinator.
  Work in a lane is assigned, re-tasked, and reported only through
  its coordinator — never by dispatching around them.
- **Routine quality control (Floor 6).** Continuously checks counts,
  states, and records against the primary source, corrects drift that
  falls inside standing approvals, and escalates what does not.
- **The Verification Desk (Floor 6).** Independently verifies claims,
  pull requests, and results in a separate context from whoever built
  them, and seals verified claims to their exact input set in the
  seal registry.

## Definitions live in procedures

Metrics are defined in standing procedures, not reconstructed from
memory. The binding statement is rule `DEFINITIONS-LIVE-IN-SOPS`:
every metric carries its formula, its counting source, and its period
semantics. A metric missing one of the three is a defect.

## Provenance and decision trace

Rule `PROVENANCE-AND-DECISION-TRACE` is the binding standard. Every
rule or definition entry carries its ruling date, its decider, and
its source. Every metric also carries last-verified. A correction is
a dated note that names the governing source. Record homes — local
records of record, the remote repository home, and Hugging Face for
large artifacts — are stated in that rule.

## Records the factory keeps

The factory runs on its records. If a record does not show it, it did
not happen.

- **Progress logs** — one per workstream, appended as work happens;
  status questions are answered from the log, not from memory.
- **Launch ledger** — every job launched on the fleet, with its guard
  run directory; the first source for utilisation and for proving a
  job actually ran.
- **Entry logs** — the certification record for episodes and segments:
  what was certified, by which panel, on what evidence.
- **Verdict files** — the written verdict behind every judged asset
  and every verification, naming the judges and the evidence.
- **Seal registry** — the Verification Desk's record of sealed claims
  and the exact input set each seal covers.
- **Preregistrations and readouts** — Floor 4's scoring plans and
  results, filed as a pair.
