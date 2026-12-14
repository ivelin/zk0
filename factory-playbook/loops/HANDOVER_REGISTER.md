# Handover Register — every recurring routine, its owner, and its home

Filed 2026-12-11 (founder commission, zk0 chat). This register is the
handover instrument between the knowledge-work agent's scheduler and
the factory's runtimes. It lists every recurring factory routine, its
cadence, where its instructions live, which runtime owns it after
handover, and where its outputs are recorded.

## Current assignment

- **Main runtime — the Plant Manager** (the role solely responsible
  for the factory's smooth operations; founder naming, 2026-12-11):
  Antigravity, seated 2026-12-11 ~20:43 CT on the NUC under the
  founder's Ultra account. Run home: the plant-manager checkout named
  in the runtime's published seating plan (playbook tree and
  `record/` paths recorded there, not in this playbook). The Plant
  Manager is responsible for optimal factory resource utilization
  across every box — no box idles beside workable queued work (founder
  directive, 2026-12-11 20:50 CT; first utilization order named in
  that seating plan).
- **Oversight runtime**: Grok Build — oversees and advises, and runs
  the daily inspection: a daily walk of the floors from the record,
  reporting actionable insights on improving operations (founder
  instruction, 2026-12-11 20:48 CT; blueprint:
  `loops/daily-inspection-loop.md`).
- **Supervisor**: the founder's knowledge-work agent — edits this
  playbook, supervises both runtimes through the record.

## The commission to the runtimes

Antigravity runs the factory; Grok Build oversees and advises. The
runtimes are to figure out, for each routine in this register, their
most effective long-running form — long resumed sessions, looping
goals, swarms, schedules, routines, or whatever mechanism their tool
does best — and to publish their seating plan and live-loop inventory
to the record. The goal, in the founder's words (2026-12-11 20:08
CT): sustainable, long-term, efficient and effective factory
operations — unblocked and self-driving.

Each runtime has its own terminology and its own commands, so this
register and the loop blueprints name routines, cadences, inputs,
outputs, and done conditions — never another runtime's commands
(Founder instruction, 2026-12-11 20:09 CT). The currently designated
driver — Antigravity — runs the factory in its own optimal
long-running setup, in its own native terms (its looping goals,
teamwork and boost modes, schedules and automations, long resumed
sessions). If the driver assignment switches, the incoming runtime
re-seats every routine in its own native setup, from this record;
nothing in the playbook needs rewriting for the switch, because the
playbook never spoke the outgoing runtime's language.

The knowledge-work agent's scheduled jobs shrink, routine by routine,
to a single oversight check: the main runtime's published record shows
the loop alive and current. A routine is handed over only when the
runtime's own seating of it is verified in the record — never on the
sending side's say-so.

## State key

- **In playbook** — a loop blueprint exists in this folder and the
  routine's substance is in the record.
- **Port filed** — blueprint written from the routine's current
  definition; awaiting independent verification, then runtime seating.
- **Handed over** — the runtime's seating of the routine is verified live
  in the record.
- **Stays mechanical** — pure infrastructure (file sync, mirrors);
  no judgment in the loop; it runs wherever the plumbing runs.
- **Stays supervisor-side** — non-factory supervisor routine (shared-doc
  triage, supervisor comms); not handed over to a factory runtime.
- **Dated item** — one-shot dated obligation rather than a recurring loop.

## The register

| Routine | Cadence | Until now | After handover | State |
|---|---|---|---|---|
| Drift audit (all floors) | hourly | Muse cron `zk0-factory-drift-audit` | Main runtime, drift-audit-loop | In playbook |
| Routine quality control (unblock loop + utilization) | hourly | Muse cron `zk0-routine-qc-6h` | Main runtime, routine-quality-control-loop | In playbook |
| Data sourcing loop | continuous | Floor 1 lanes | Main runtime, data-sourcing-loop | In playbook |
| Corpus build loop | continuous | Floor 1/2 lanes | Main runtime, corpus-build-loop | In playbook |
| Segmentation belt | continuous, on each certified tranche | tier2-loop coordinator | Main runtime, segmentation-belt-loop | In playbook |
| Continuous training loop | continuous | Floor 3 lanes | Main runtime, continuous-training-loop | In playbook |
| Factory work DAG (Ōno circle) | continuous | Ōno circle | Main runtime, factory-work-dag-loop | In playbook |
| Postmortem cycles | end of run / day / week | Muse cron `weekly-postmortem-cycle` + lane SOPs | Main runtime, postmortem-cycles | In playbook |
| Drift panel (independent, 3-family) | every 72 h | Muse cron `zk0-factory-drift-panel` | Oversight runtime convenes; main runtime supplies the packet | In playbook |
| Daily inspection (oversight walk of the floors) | daily | New — founder instruction 2026-12-11 20:48 CT | Oversight runtime, daily-inspection-loop | In playbook |
| Stop-risk watch | hourly | Muse cron `zk0-factory-stop-risk-watch` | Main runtime | In playbook |
| Factory cleaning crew | weekly, Fri | Muse cron `zk0-factory-cleaning-crew-weekly` | Main runtime | In playbook |
| Daily asset sync audit | daily | Muse cron `zk0-daily-asset-sync-audit` | Main runtime | In playbook |
| Embedded journalist | every 2 h | Muse cron `zk0-embedded-journalist` | Main runtime (chronicle is a record artifact) | In playbook |
| Ōno circle daily observation | daily | Muse cron `zk0-ono-circle-daily` | Main runtime, feeds the work DAG loop | In playbook |
| Slicing grid review | weekly, Fri | Muse cron `zk0-slicing-grid-hourly-review` | Main runtime | In playbook |
| Local 3T baseline study | monthly, the 11th | Muse cron `local-3t-baseline-study-monthly` | Main runtime; oversight runtime reviews the scan's recommendations | In playbook |
| agy quota reset check | daily | Muse cron `zk0-agy-reset-daily-check` | Oversight runtime (it watches the main runtime's fuel) | In playbook |
| agy new-model watch | weekly, Mon | Muse cron `agy-new-model-watch` | Oversight runtime | In playbook |
| agy escalation-ladder review | monthly | Muse cron `agy-ladder-monthly-review` | Oversight runtime | In playbook |
| SO-101 data scout | weekly, Mon | Muse cron `zk0-so101-data-scout-weekly` | Main runtime, feeds the data-sourcing loop | In playbook |
| Cos reproducibility check | every 48 h | Muse cron `zk0-cos-reproducibility-check-2day` | Main runtime asks; the check itself is Cos's fleet | In playbook |
| Article publish watch | hourly | Muse cron `zk0-article-publish-watch` | Main runtime | In playbook |
| Bet board weekly assessment | weekly, Wed | Muse cron `zk0-bet-board-weekly-assessment` | Oversight runtime (assessment is an oversight act) | In playbook |
| Branch sync report | daily | Muse cron `zk0-branch-sync-daily` | Main runtime | In playbook |
| Edge-shift capability review | every 3 weeks | Muse cron `zk0-edge-shift-capability-review` | Oversight runtime | In playbook |
| Navigator/Driver assessment | every 72 h | Muse cron `zk0-navigator-driver-assessment-3day` | Oversight runtime | In playbook |
| Physics protocol review | weekly, Mon | Muse cron `zk0-physics-protocol-weekly-review` | Oversight runtime | In playbook |
| sim2real tools panel | monthly | Muse cron `zk0-sim2real-tools-panel-monthly` | Oversight runtime convenes | In playbook |
| sim2real tools scout | weekly, Mon | Muse cron `zk0-sim2real-tools-scout-weekly` | Main runtime | In playbook |
| Sim-stack freshness check | monthly | Muse cron `zk0-stack-freshness-check` | Main runtime | In playbook |
| Twin realism re-audit | monthly | Muse cron `twin-realism-reaudit-monthly` | Oversight runtime | In playbook |
| Gaussian splat re-check | monthly | Muse cron `gsplat-monthly-recheck` | Main runtime | In playbook |
| Progress + public records sync (sims / FL grid) | every 4 h | Muse cron `zk0-hourly-progress-sims-flgrid` | Main runtime | In playbook |
| Factory status board refresh | hourly | Muse cron `factory-floor-dag-hourly-refresh` | Main runtime publishes; the board reads the runtime's record | In playbook |
| Validator research watch | monthly | Muse cron `zk0-validator-research-watch` | Oversight runtime | In playbook |
| Grok trust re-check (one-shot) | 2026-12-23 | Muse cron `grok-trust-recheck-20261223` | Oversight obligation, dated — not a loop | Dated item |
| Drive mirror sync + staleness watch | 10 min / 30 min | Muse crons `drive-sync-runtime-runner`, `drive-sync-staleness-watch` | Plumbing | Stays mechanical |
| Shared-doc watch triage | every 2 h | Muse cron `claude-doc-watch-triage` | Knowledge-work agent (supervisor-side, not factory ops) | Stays supervisor-side |
| #bot-hub check | hourly | Muse cron `slack-bothub-hourly-check` | Knowledge-work agent (supervisor-side comms) | Stays supervisor-side |

## Interrogation and steering — through the record, not the runtime

Founder instruction, 2026-12-11 20:17 CT. Any knowledge-work,
chief-of-staff-class assistant — the founder's own, a peer agent's,
or any contributor's — must be able to interrogate and introspect
factory status at any time from the system of record alone, and to
steer the factory by updating this playbook. Directly touching a
runtime is the rare exception (a crash, a safety stop), never the
routine path. The runtimes are autonomous and long-running; the
record is the control plane.

That places three standing duties on the runtimes:

1. **Publish status to the record.** The main runtime keeps its
   live-loop inventory, seating plan, and per-floor status current in
   the record, so a status question is answered by reading, never by
   probing a live session.
2. **Watch the playbook.** The main runtime re-reads the playbook of
   record on a stated cadence and at the start of every loop cycle;
   an edit to a routine takes effect from that routine's next cycle,
   and the runtime acknowledges each applied edit in its published
   inventory. The oversight runtime verifies that edits were applied
   as written.
3. **Log every direct touch.** When a supervisor does have to touch a
   runtime directly, the touch and its reason are recorded in the
   record the same day, so the exception stays visible and rare.

## What handover requires of the runtimes

1. A published seating plan: for every routine in this register,
   which mechanism runs it (goal, loop, swarm, schedule,
   routine), in which session/worktree, owned by which runtime.
2. A live-loop inventory in the record, updated as seats change, so
   the supervisor's oversight check reads the record, not the runtime.
3. The switchability test: because everything lives in the record,
   the run/oversee assignment between the main and oversight runtimes
   can be swapped at any time; the seating plan names the swap procedure.

## Verification

The ported blueprints were distilled from the routines' current
definitions and are verified against the scheduler's list by a
separate context before any routine changes hands. States in this
register move from "Port filed" to "In playbook" only on that
verification, and to "Handed over" only when the runtime's seating
is live in the record.