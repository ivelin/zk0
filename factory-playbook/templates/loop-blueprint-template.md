# Loop Blueprint Template

Copy this skeleton for every recurring loop the factory runs —
every routine, watch, audit, dispatch cycle, or other piece of work
that repeats on a trigger. Replace every placeholder and delete this
heading before filing the blueprint with the loop's own records.
Every section below is required; a loop without one of them is not
ready to run unattended.

---

# <Loop name, in plain self-descriptive words>

## Purpose

What this loop exists to achieve, in one or two sentences, and which
floor or floors it serves. State the outcome, not the activity:
"keep the certified corpus growing" is a purpose; "run the fetcher"
is a step.

## Trigger and cadence

What starts a run of this loop: a schedule (state the interval), an
event (name the event and where it is observed), or a condition
(name the record that shows the condition). State what happens when
a trigger fires while a previous run is still going.

## Inputs

Everything a run reads: records, ledgers, queues, datasets, and rule
scopes (found through the delivery tool). For each input, name the
authoritative source — the primary record, not a summary of it.

## State it persists (and where)

The state a run leaves behind for the next run: progress logs,
watermarks, seen-lists, counters, and markers. For each item, say
where it lives and what a fresh worker should read to reconstruct
where the loop is. State that is not written down does not exist for
the next run.

## Checkpoint and resume procedure

How a run checkpoints its progress so an interrupted run resumes
instead of restarting: what is saved, how often, and how a resumed
run proves it picked up from the checkpoint rather than from the
beginning.

For loops that run long jobs, this section includes the
**kill-and-resume drill** expectation: before the loop's first full
run, and after any change to its checkpointing, a miniature run is
started, killed mid-run, resumed from its checkpoint, and verified to
complete with a continuous record. A loop whose resume path is
unproven does not run at full length.

## Sandbox bounds

What the loop may touch and what it may never touch: which machines,
which directories, which records, which external services. State the
resource caps it runs under (the job guard, the shared-machine
ceiling) and the approvals its actions fall inside. Anything outside
these bounds is not this loop's work.

## Quality gate

How a run's output is checked before it counts: the certification,
panel, verification, or source-check the output must pass, and what
happens to output that fails the gate. The loop never certifies its
own output where the playbook requires independent verification.

## Escalation exits

The conditions under which the loop stops trying and hands over:
what it escalates, to which role (lane coordinator, floor manager,
the founder), through which channel of record, and with what
evidence attached. Include the idle-capacity ladder where it applies:
name the gate, attempt a workaround, then dispatch under standing
approvals. A block reported in more than one cycle without escalation
is a defect in the loop.

## Records it writes

Every record a run produces: the progress log entries, ledger
entries, verdict files, reports, and markers — each with where it is
filed. If a later worker cannot tell from these records what the
loop did, when, and with what result, the records are incomplete.
