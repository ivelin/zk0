# Loop Blueprint: Progress and Records Sync Loop

## Purpose

Two duties in one four-hourly pass. First, keep the public record current: stage every new or changed experiment and lane record, complete the records-class uploads to their canonical public homes, and verify them at the remote — so the factory's public records reach the public repositories end to end every few hours, reproducible by independent third-party visitors. Second, deliver one combined progress report: simulation state, the federated-learning grid, the primitive programme, the fleet census, load balance, and the knowledge-work agent's usage line. Serves every floor's public surface.

## Ownership

The main runtime runs this loop; the oversight runtime reviews its records. The executing runtime chooses its own long-running mechanism for the loop, in its own native terms — this blueprint prescribes the routine, its cadence, its inputs and outputs, and its done conditions, never the mechanism.

## Trigger and cadence

- Every 4 hours.
- The staging pass runs first, then the report. One pass at a time; a pass that overruns delays the next rather than overlapping it.

## Inputs

- The staging sources: the federated-learning grid's checkpoints and run records in their machine run homes, simulation telemetry, panel verdicts and primitive ledgers, decision traces, progress logs, certified and provisional scenes and objects, and solution packages — following the standing remote-update procedure of record.
- The progress sources, read fresh and quoted only as read: the sim matrix progress log, the federated-learning grid progress log, the primitive programme's progress log, the load-balancing admission record and the unblock decision log, the compute-utilization skill's fleet list and metric definitions, and the usage readout for the knowledge-work agent's subscription line.
- The running staging manifest, which bounds what is new since the last pass.

## State it persists (and where)

- The staging manifest in the validator-sets records (`hourly-sync-manifest.md`): appended lines per pass — timestamp, items, intended destinations, hashes, holds, rate-limit stops, and upload-completion lines with remote verification results.
- Held files are named in the manifest, never silently skipped.

## Checkpoint and resume procedure

- Every file is hash-verified before staging and again before upload; the manifest is appended as each item completes, so an interrupted pass resumes at the first unstaged or unverified item.
- **Kill-and-resume expectation:** a miniature pass, killed mid-staging and resumed, must show the manifest continuing without duplicating an item or losing a hold.

## Sandbox bounds

- Ownership boundaries: this loop uploads records only — never bulk assets (checkpoints, solution packages, scenes, objects, datasets), whose upload completion and remote verification belong to the asset sync and audit loop, which consumes this loop's staging tree daily. This loop never pushes to the main branch and never opens a pull request; index changes destined for the main branch are committed on the experiment branch and reach the main branch through the daily loop's pull-request-disciplined route when the pile cap allows.
- Records have one canonical public home — their repository branch; other public surfaces are link-only pointers, never copies.
- Nothing provisional, disputed, or uncertified is staged or uploaded as certified: such items travel only with their true status labelled, or are held and named. No private material ever enters the staging tree: no document-drive links or identifiers, no private network addresses or hostnames, no credentials, no private paths. Named held files never upload.
- Rate-limit discipline, the founder's condition: on any rate-limit response from a remote host during any read or upload in a pass, that leg stops for the pass immediately — no retries, no alternate routes, no lowered-rate continuation. The stop is recorded in the manifest (leg, provider, time) and the leg is retried only by the next pass.
- The fleet census is reporting only: this loop never acts on utilization — enforcement and dispatch belong to the routine quality control loop.
- Machine work follows the standing access routes and disciplines: the desktop machine's capacity rule (at most the standing share while the founder is on it, more when he is not), and the fanless laptop's thermal discipline.

## Quality gate

- "Uploaded" is claimed only from a remote read — the branch or repository tree read plus a spot hash — never from a push log alone.
- Every records package published meets the founder's acceptance criteria: discoverable, indexed, cross-referencing, coherent, consistent, reconciled, single-homed, and cleanly categorized. Two checks evidence them: an anonymous fetch of the public branch, hashed against the local manifest, must be byte-identical; and a signed-out walk from the repository front page must reach the records by links alone, in both directions. Both checks run in full whenever a new experiment package is first published, and one existing package is spot-checked per pass on rotation. A failed criterion is named in the staging line with its owner, never smoothed over; standing exceptions stay named until they close.
- The report invents no numbers: a stale log or an unstated count is reported as "no new entries since" the stated time in the relevant cell, never estimated. Outcome results are quoted only as the two-judge sandboxed panel's reads of the full video, with telemetry as supporting evidence; telemetry-only reads are reported as provisional telemetry with the panel read pending. An unreachable machine is reported as unreachable, never dropped from the census table.

## Escalation exits

- Blockers surface in the report's blocker line with their owner; a rate-limit stop is stated plainly in the staging line.
- If the knowledge-work agent's weekly usage is at or above 80% and its additional-token bank is exhausted, a clear warning goes at the top of the report.

## Records it writes

- The staging manifest lines for the pass.
- One combined report per pass to the zk0 chat, in the founder's format: a progress header with the time; one line for simulation; one small table each for the federated-learning grid and the primitive programme; one census table for the machines (jobs running by name, processor, memory, graphics processor); one balance line after the census; then only the staging line, at most two short changed-or-blocker bullets, and the usage line.

## Gaps and ambiguities

- The routine definition's title still says "hourly" though its cadence is four-hourly by the founder's later restated standard; this blueprint follows the schedule of record and notes the stale title.
