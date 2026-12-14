# Loop Blueprints

## What a loop blueprint is

A loop blueprint is the complete, self-contained specification of one recurring factory loop: a piece of work that runs on a trigger or a cadence, indefinitely, without depending on any single agent remembering it. A blueprint is written so that a fresh agent, with no prior context, can pick the loop up cold from the blueprint and its persisted state, run it, kill it, and resume it.

Blueprints are not plans and not reports. A plan describes work to be done once; a report describes work that was done. A blueprint describes work that is always being done, and the records by which its current state can be known at any moment.

## Required sections

Every blueprint in this directory follows the shared template:

- [Loop blueprint template](../templates/loop-blueprint-template.md)

Each blueprint carries **all** of these sections, under these headings:

1. **Purpose** — what the loop exists to keep true, and what goes wrong if it stops.
2. **Trigger and cadence** — what starts a cycle, and how often cycles run.
3. **Inputs** — what the loop reads, and from where, verified at the source.
4. **State it persists (and where)** — the durable state the loop owns, where it lives, and in what form.
5. **Checkpoint and resume procedure** — how progress is checkpointed, and the kill-and-resume expectation: how a killed cycle or run is resumed, and how that was proven.
6. **Sandbox bounds** — the loop's own working directory or worktree, its resource caps under the job guard, and what it must never touch.
7. **Quality gate** — the check that decides whether the loop's output counts, and who or what applies it.
8. **Escalation exits** — the conditions under which the loop hands something to the escalation ladder, and what stays inside the loop.
9. **Records it writes** — every record a cycle produces, so the next cycle, an auditor, or a replacement agent can reconstruct what happened.

A blueprint missing a section is incomplete and does not run. In particular, a blueprint whose checkpoint and resume section is aspirational — written but never drilled — does not run long; see the standing discipline below. Blueprints may also include **Ownership** and **Gaps and ambiguities** sections where relevant.

## The standing loop discipline

These rules bind every loop in this directory, and every loop added later.

### State lives outside any single agent's context

A loop persists its state in its records — ledgers, logs, manifests, and state files in its own working area — never only in the memory or context of the agent currently running it. Agents are replaceable mid-loop; the loop is not interrupted by the replacement. If a fresh agent cannot determine the loop's state from its records alone, the records are defective and fixing them is the loop's first work.

### Every loop can be killed and resumed

Every loop checkpoints as it goes, at a granularity that bounds the work lost to a kill. A loop that runs long — over roughly thirty minutes per cycle or run, the factory's long-run threshold — must **demonstrate** resume before it runs at full length: start a miniature cycle, kill it mid-run, resume from the checkpoint, and verify it completes with a continuous record. A loop that cannot demonstrate resume does not run long. Resume capability is proven, not assumed.

### Loops run sandboxed

Each loop runs in its own worktree or directory, under resource caps enforced by the job guard, within the shared-machine ceiling that binds all tenants. A loop never writes outside its bounds, never overwrites another loop's or lane's records, and never installs anything that starts itself at boot. When a loop needs work done in another lane, it goes through that lane's coordinator — loops do not reach around coordinators either.

### Loops write records a fresh agent can pick up cold

Every cycle writes its records before it ends, including cycles that found nothing and cycles that failed. A silent cycle is indistinguishable from a dead loop, and the factory treats both the same way: as a defect to be found by audit. Records state sources and times for every state-of-world claim they contain, so a later reader can re-verify rather than re-trust.

## The blueprints in this directory

| Blueprint | Loop |
|---|---|
| `article-publish-watch-loop.md` | End-to-end live verification for founder-approved public articles |
| `asset-sync-audit-loop.md` | Daily asset inventory, reproducibility audit, and canonical sync |
| `bet-board-assessment-loop.md` | Weekly evidence verdict on every factory bet on the bet board |
| `branch-sync-report-loop.md` | Daily branch ahead/behind and staleness report against `main` |
| `capacity-reset-check-loop.md` | Daily check of judging-engine pool headroom and capacity resets |
| `cleaning-crew-loop.md` | Weekly audit keeping factory rules, requirements, and metrics honest and lean |
| `continuous-training-loop.md` | Train → evaluate → adjust, indefinitely, upstream first |
| `corpus-build-loop.md` | Corpus entries from segmentation output, plus bench extension |
| `daily-inspection-loop.md` | Daily oversight walk of all six floors from the record |
| `data-sourcing-loop.md` | Floor 1's never-stop sourcing, preparation, and certification loop |
| `drift-audit-loop.md` | Hourly five-class drift audit, plus the 72-hour independent panel |
| `drift-panel-loop.md` | 72-hour independent three-family panel auditing the drift ledger |
| `edge-shift-capability-review-loop.md` | Three-weekly review shifting Navigator/Driver workload toward the edge |
| `embedded-journalist-loop.md` | Two-hourly read-only project chronicle and bet register maintenance |
| `external-reproducibility-check-loop.md` | 48-hour independent external reproducibility verification |
| `factory-board-refresh-loop.md` | Hourly refresh of the founder's factory status board from live records |
| `factory-work-dag-loop.md` | The living work diagram of the whole factory, re-derived hourly |
| `gaussian-splat-recheck-loop.md` | Monthly re-check of whether Gaussian splat simulation remains parked |
| `judging-ladder-review-loop.md` | Monthly review of model assignments across the judging escalation ladder |
| `local-3t-baseline-study-loop.md` | Monthly intelligence-per-joule benchmark for local open 3T models |
| `navigator-driver-assessment-loop.md` | Three-day evidence assessment of Navigator and Driver behavior |
| `new-model-calibration-watch-loop.md` | Weekly blind calibration check for newly available judging models |
| `ono-circle-loop.md` | Daily Ōno Circle observation pass hunting unruled factory waste |
| `physics-protocol-review-loop.md` | Weekly physics certification protocol sweep and independent audit |
| `postmortem-cycles.md` | End-of-run, end-of-day, and end-of-week postmortems |
| `progress-and-records-sync-loop.md` | Four-hourly sync of simulation and federated-learning public records |
| `routine-quality-control-loop.md` | Hourly census, verification, and factory status reporting |
| `segmentation-belt-loop.md` | The segmentation belt, from fed packages to certified segments |
| `sim-stack-freshness-loop.md` | Monthly freshness check on the adopted simulation stack |
| `sim2real-tools-panel-loop.md` | Monthly three-seat blind ranking of sim2real and real2sim tool candidates |
| `sim2real-tools-scout-loop.md` | Weekly public sweep for open-source sim2real and real2sim tooling |
| `slicing-grid-review-loop.md` | Weekly reconciliation and prioritization of the primitive slicing grid |
| `so101-data-scout-loop.md` | Weekly public dataset sweep and admission vetting for SO-101 |
| `stop-risk-watch-loop.md` | Hourly watch for any danger of factory production stopping |
| `twin-realism-reaudit-loop.md` | Monthly re-audit of real-world physics accuracy across certified twins |
| `validator-research-watch-loop.md` | Monthly literature sweep auditing validator and trust assumptions |
