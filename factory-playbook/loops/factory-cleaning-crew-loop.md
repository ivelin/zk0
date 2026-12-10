# Factory cleaning crew — weekly sweep for stale requirements, metrics, and labels

## Purpose

Keep the factory's rulebook honest and small: once a week, sweep the
playbook, the SOP registry, the floor definitions and ledgers, the
provenance manifest, the factory cron bodies, and the open work
items for garbage — stale requirements, metrics that can no longer
be justified, undefined labels, and any downstream work those items
cause — and remove or simplify what no longer earns its place. If
this loop stops, dead rules accumulate, workers follow numbers
nobody can justify, and effort is spent serving requirements that
should have been deleted.

Founder ruling, 2026-12-09 20:10–20:11 CT. The crew's doctrine is
the Ōno principle (waste hunt) and the five-step algorithm for
continuous simplification and deletion, in this order: question
every requirement (each with a named owner), delete, simplify,
accelerate, automate — and the standing preference that the best
part is no part, the best process no process.

## Trigger and cadence

Weekly, Fridays at about 15:00 CT (cron
`zk0-factory-cleaning-crew-weekly`; first run Friday 2026-12-11).
One sweep at a time: if a sweep is still running when the next
trigger fires, the new trigger is noted in the sweep log and no
second sweep starts.

## Inputs

- The factory playbook (this tree), including every rule file's
  provenance block.
- The SOP registry at `~/workspace/sop-registry/` (rules and
  markers).
- The floor definitions and ledgers of record (including the Floor 1
  metrics record and the Floor 2 packs ledger).
- The criteria-provenance manifest and its checks.
- The factory cron bodies (the scheduled jobs that run the floors'
  routines).
- The open work items of the factory lanes.

Each input is read at its source. A summary of a record is not the
record.

## State it persists (and where)

- The sweep log: one entry per sweep in the crew's record home
  (named in the first sweep's report; until then, the log travels
  with the sweep report), listing every item examined, its
  disposition, and the evidence.
- The founder decision list: judgment-call deletions accumulate
  here, batched, until the founder rules on the batch; ruled items
  are struck or kept and the list entry is closed with the ruling
  date.
- A per-area checklist marking which areas the current sweep has
  covered, so an interrupted sweep resumes where it stopped.

## Checkpoint and resume procedure

The sweep works area by area and writes the checklist after each
area, so a killed sweep resumes at the next unchecked area rather
than restarting. Struck items are committed (or filed) as they are
struck, each with its log entry, so no completed strike is lost.
Before the loop's first full run, and after any change to this
checkpointing, a miniature sweep over one area is started, killed
mid-area, resumed from the checklist, and verified to complete with
a continuous log. A sweep whose resume path is unproven does not
run at full length.

## Sandbox bounds

The crew edits records, not evidence: it may strike or amend rule
text, metric definitions, cron bodies, and work items inside
standing approvals, and it never edits a lane's primary evidence
files (verdicts, manifests, certification records). It runs under
the job guard and the shared-machine ceiling. Judgment-call
deletions are never struck unilaterally — they wait for the
founder's ruling on the batched list. Nothing in this loop starts
at boot.

## Quality gate

Every strike is logged with the item's provenance trail and the
reason it no longer justifies itself; a strike without that log
entry does not count. Clear garbage (undefined labels, superseded
text still presented as current, metrics whose own provenance
names no measurement and no decision) is struck inside standing
approvals. Anything whose deletion changes what a floor produces
or how a verdict is reached is a judgment call and goes to the
founder list instead. The loop never certifies its own output: the
sweep report is subject to the factory's independent verification
like any other change.

## Escalation exits

- Judgment-call deletions: to the founder, as ONE batched decision
  list per sweep, with the provenance evidence for each item.
- A stale item that other live work depends on: to the owning
  lane's coordinator, through its own channel, with the dependency
  named — never around the coordinator.
- A blocker reported in two consecutive sweeps without a remedy is
  a defect in this loop and escalates under the unblock rule with
  its unblock record attached.

## Records it writes

- The sweep log entry for the cycle (areas covered, items examined,
  items struck with reasons, items kept, items escalated).
- The updated founder decision list.
- The dated correction notes in every record the sweep amends —
  corrections are dated notes naming the governing ruling, never
  silent edits (rule `PROVENANCE-AND-DECISION-TRACE`).
