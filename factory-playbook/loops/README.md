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
4. **State it persists** — the durable state the loop owns, where it lives, and in what form.
5. **Checkpoint and resume procedure** — how progress is checkpointed, and the kill-and-resume expectation: how a killed cycle or run is resumed, and how that was proven.
6. **Sandbox bounds** — the loop's own working directory or worktree, its resource caps under the job guard, and what it must never touch.
7. **Quality gate** — the check that decides whether the loop's output counts, and who or what applies it.
8. **Escalation exits** — the conditions under which the loop hands something to the escalation ladder, and what stays inside the loop.
9. **Records it writes** — every record a cycle produces, so the next cycle, an auditor, or a replacement agent can reconstruct what happened.

A blueprint missing a section is incomplete and does not run. In particular, a blueprint whose checkpoint and resume section is aspirational — written but never drilled — does not run long; see the standing discipline below.

## The standing loop discipline

These rules bind every loop in this directory, and every loop added later.

### State lives outside any single agent's context

A loop persists its state in its records — ledgers, logs, manifests, and state files in its own working area — never only in the memory or context of the agent currently running it. Agents are replaceable mid-loop; the loop is not interrupted by the replacement. If a fresh agent cannot determine the loop's state from its records alone, the records are defective and fixing them is the loop's first work.

### Every loop can be killed and resumed

Every loop checkpoints as it goes, at a granularity that bounds the work lost to a kill. A loop that runs long — over roughly thirty minutes per cycle or run, the factory's long-run threshold — must **demonstrate** resume before it runs at full length: start a miniature cycle, kill it mid-run, resume from the checkpoint, and verify it completes with a continuous record. A loop that cannot demonstrate resume does not run long. Resume capability is proven, not assumed.

### Loops run sandboxed

Each loop runs in its own worktree or directory, under resource caps enforced by the job guard, within the shared-machine ceiling that binds all tenants. A loop never writes outside its bounds, never overwrites another loop's or lane's records, and never installs anything that starts itself at boot. A named long-lived process placed under rule `SESSION-PERSISTENCE` (founder ruling, 2026-12-09 13:36 CT) is the exception: it runs on a fleet box under a persistent account with reboot-surviving supervision. That sentence does not authorize any other boot start. When a loop needs work done in another lane, it goes through that lane's coordinator — loops do not reach around coordinators either.

### Loops write records a fresh agent can pick up cold

Every cycle writes its records before it ends, including cycles that found nothing and cycles that failed. A silent cycle is indistinguishable from a dead loop, and the factory treats both the same way: as a defect to be found by audit. Records state sources and times for every state-of-world claim they contain, so a later reader can re-verify rather than re-trust.

## The blueprints in this directory

| Blueprint | Loop |
|---|---|
| `factory-work-dag-loop.md` | The living work diagram of the whole factory, re-derived hourly |
| `routine-quality-control-loop.md` | Hourly census, verification, and factory status reporting |
| `drift-audit-loop.md` | Hourly five-class drift audit, plus the 72-hour independent panel |
| `data-sourcing-loop.md` | Floor 1's never-stop sourcing, preparation, and certification loop |
| `segmentation-belt-loop.md` | The segmentation belt, from fed packages to certified segments |
| `corpus-build-loop.md` | Corpus entries from segmentation output, plus bench extension |
| `continuous-training-loop.md` | Train → evaluate → adjust, indefinitely, upstream first |
| `postmortem-cycles.md` | End-of-run, end-of-day, and end-of-week postmortems |
| `factory-cleaning-crew-loop.md` | Weekly sweep that removes stale requirements, unjustifiable metrics, undefined labels, and the work they cause |
