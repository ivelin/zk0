# Loop Blueprint: Stop-Risk Watch Loop

## Purpose

Catch any danger of factory production stopping — a dead seat beside an unfinished queue, a broken chain, an idle box beside ready work, a blocked judging route with no alternate seated, a memory danger — and alert the founder in the same run, with the remedy already in motion where standing approvals allow it. Silence means healthy: a run with no danger sends no message. Serves every floor.

## Ownership

The main runtime runs this loop; the oversight runtime reviews its records. The executing runtime chooses its own long-running mechanism for the loop, in its own native terms — this blueprint prescribes the routine, its cadence, its inputs and outputs, and its done conditions, never the mechanism.

## Trigger and cadence

- Every hour.
- Runs are short checks; if a run is still going when the next trigger fires, the new run waits — two watches never sample the fleet at once.

## Inputs

- The production lines' own records, re-derived fresh each run (lines finish and new ones start): the segmentation belt's feed and disposition counts and its panel sweeps in flight; the Tier-2 corpus build's recovery groups, attempt waves, panel queues, and entry-log growth; chained waiters and whether they are armed or fired as designed.
- Live fleet state at the source, by read-only probe: processes, sessions, memory available, and load on the factory's shared machines.
- The watch's own state file, so an already-alerted danger is never re-alerted unchanged.

## State it persists (and where)

- The stop-risk state file in the factory goal's working records (`factory-stop-risk-state.md`): every alerted danger with its evidence and status, and one timestamped line per line checked on quiet runs.

## Checkpoint and resume procedure

- Each run is self-contained: it re-derives the line set and re-checks every danger condition from the primary source. A killed run loses nothing; the next hourly run re-checks everything.
- **Kill-and-resume expectation:** resume is proven by the state file — a resumed watch can show which dangers were already alerted and must not alert them twice.

## Sandbox bounds

- Read-only probes of machines and records. The watch certifies nothing, panels nothing itself, changes no founder ruling, and never kills or signals a job.
- The one action it may take: dispatching already-approved, already-queued work through the standing routes — under the job guard, the whole-box ceiling, and the memory floors — when that dispatch is the remedy for a verified danger.

## Quality gate

A danger counts only when verified at the primary source, never from a lane's summary alone. The danger conditions:

1. A named production job's process or seat is dead while its queue still holds unfinished work.
2. A chained waiter is gone without its successor job running.
3. A shared machine sits idle while a named ready queue exists and no run for that queue is live.
4. A judging route is blocked and no alternate route is seated for the queued panel work.
5. Memory available on a shared machine falls below the standing floor, or the coordinating machine's memory is critically low.
6. A lane record claims blocked or stopped, and the claim is either contradicted by the primary source (the correction is the remedy) or confirmed with no workaround in motion.

## Escalation exits

- On danger: message the founder in the zk0 chat in the same run — the line, the danger, the evidence (source, field, timestamp), and the remedy.
- If the remedy is dispatching already-approved queued work, dispatch it in the same run and verify it running by fresh sample before reporting: the alert reports a remedy in motion, not a bare problem.
- If the remedy needs the founder (a ruling, or a capacity wait with no alternate route), the alert states exactly that as the one decision owed.
- When an alerted danger clears, send one short cleared message. Never re-alert the same unchanged danger twice.

## Records it writes

- The stop-risk state file: alerted dangers with evidence and clearance status; one line per line checked on quiet runs.
- Founder alerts and cleared messages in the zk0 chat, only on danger or clearance.

## Gaps and ambiguities

- The production-line list in the routine definition is a state of record, not a fixed list: the definition itself instructs each run to re-derive the current set of lines from their homes.
