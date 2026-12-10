---
id: SESSION-PERSISTENCE
kind: ruling
state: ruled
source: founder-ruling
source_ref: founder ruling, 2026-12-09 13:36 CT (no long-lived sessions on the Muse VM)
scope: [session placement, long-lived processes, fleet supervision]
owner: factory operations lead
implementation: none
operative: No long-lasting session or process runs on the Muse VM; every long-lived process lives on a fleet box under a persistent account with reboot-surviving supervision and a watchdog that relaunches and verifies.
---

# Session persistence

## The rule

Owner of placement: the factory operations lead. Owner of a placed
process: the lane coordinator of the lane that process serves.

1. Do not run a long-lasting session or a long-lasting process on the
   Muse VM. The Muse VM is coordination, relay, and short tasks only.
2. Place every long-lived session or process on a fleet box — DGX,
   popos!, NUC, or Mac — under a persistent account whose supervision
   survives reboot.
3. The runtime's own managed crons and agents are the platform's
   scheduling. They are not placed sessions, and this rule does not
   move them.
4. Supervise a placed process with all three of the following:
   - an ensure script that checks the process is alive and that its
     work has not been abandoned,
   - a durable schedule that survives reboot,
   - init-level supervision that restarts the process on failure.
5. The watchdog stays silent while the process is healthy.
6. On a dead-with-work detection the watchdog relaunches the process,
   verifies the relaunch (the new process is alive and has taken the
   work), and logs the detection, the relaunch, and the verification
   result. A watchdog that only reports the death is defective. The
   log line is the record; a report with no relaunch and no
   verification does not close the event.
7. Cut a process over to a new home only after that home has completed
   one real unit of the process's work end to end. Carry the ledgers
   with the cutover. During cutover, do not leave zero copies of the
   process running, and do not leave two copies running.

Check: a long-lived process has a placement record naming its fleet
box, its account, its ensure script, its schedule, and its supervisor.
The Muse VM's process list shows no placed long-lived factory process.
A dead-with-work event in the log has a matching verification line, or
it is still an open defect.

### Worked example — Floor 1 drain, 2026-12-09

The Floor 1 drain moved off the Muse VM onto the NUC.

1. The supervisor on the NUC is a system service under init with
   restart-on-failure.
2. A watchdog runs beside that service.
3. Cutover happened only after the NUC home completed one bundle end
   to end.
4. The ledgers moved with the drain.
5. The cutover never had zero drains active and never had two drains
   active.

That example is the pattern for the next move. It is not a waiver for
a different process to skip the proof bundle.

## Why

Founder ruling, 2026-12-09 13:36 CT. A long-lived process on the
coordination VM dies with the VM's session and takes its place in the
work with it. Fleet boxes under a persistent account, with supervision
that survives reboot and a watchdog that verifies the relaunch, keep
the work running when the session that started it is gone.

## What it governs, and what it does not

It governs where a long-lived factory process lives and how it is
supervised.

It does not repeal the 2026-11-18 no-boot-services clause in
`../procedures/safety-end-to-end.md`. Ordinary tenant jobs still start
under the job guard and stop when the work is done. Init-level
supervision under this rule is for a named long-lived process with an
owner, an ensure script, a durable schedule, and a watchdog that
relaunches and verifies. An unsupervised boot hook is still forbidden.
When a specific process would satisfy this rule and break the earlier
clause, the later ruling governs that process, and the placement
record states the conflict. The earlier clause stays in the safety
procedure for everything else.

It does not authorize a second copy of a process during cutover, and
it does not authorize turning the watchdog off to silence a failure.

## Evidence and records

Each placed process has a placement record: box, account, ensure
script, schedule, supervisor, and the proof unit completed before
cutover. Watchdog logs hold dead-with-work events with their
verification lines. The factory operations lead can show, for each
long-lived process, that its home is a fleet box and that the Muse VM
is not running it. The Floor 1 drain's NUC placement is the worked
record for 2026-12-09.

## Provenance

- **Ruling date:** 2026-12-09 13:36 CT
- **Decider:** the founder
- **Source:** founder ruling, 2026-12-09 13:36 CT
- **Last verified:** not yet independently verified (entry recorded
  2026-12-09; the builder does not certify this entry)
