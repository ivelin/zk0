# Loop Blueprint: Continuous Training Loop

## Purpose

Run training as a permanent closed loop — **train → evaluate → adjust, indefinitely** — rather than as a sequence of one-off runs. Each round consumes a frozen corpus snapshot, trains under full pre-flight discipline, is scored by Floor 4's preregistered readout, and adjusts — upstream first. The loop's doctrine: a weak result routes effort upstream to data, fidelity, and recipe; only a strong centralised result earns the more expensive federated run.

## Trigger and cadence

- **Cadence:** round-based, not clock-based. A round starts when its inputs are ready: a freeze record to consume, a preregistration filed for its readout, and its pre-flight gates passed. The next round's design is set by the previous round's registered readout.
- **Trigger for the first round of any new configuration:** the full-path smoke test passing, including the kill-and-resume drill (see below).

## Inputs

- A frozen, hash-pinned corpus snapshot with its freeze record, handed over at the Floor 2 → Floor 3 boundary.
- The preregistration for the round: design, arms, budgets, and the readout that will judge it — filed before the round's numbers exist.
- The previous round's registered readout and the sufficiency definition derived from measured variance, where one has been filed at the Floor 4 → Floor 3 boundary.
- The registered design for any comparison the round is part of, for the config-equivalence check.

## State it persists (and where)

- **Run records:** one per run — freeze record cited, configuration, budget accounting, pre-flight results, checkpoint history, and outcome.
- **Checkpoint manifests:** full-state manifests per checkpoint — weights, optimizer, scheduler, random-number-generator state, step and data position — each hash-verified after save.
- **The preregistration:** the standing record of designs and readouts for the loop's rounds, appended per round, never edited after its numbers are seen.

## Checkpoint and resume procedure

- Training runs save **full-state checkpoints** at a cadence that bounds lost work to at most roughly thirty minutes of compute (source: the factory checkpoint standard, adopted 2026-11-18 after a completed run's weights were lost to an unexercised save path), written atomically (temporary write, then rename) and verified after save by hash and reload.
- Evaluations persist per-unit results incrementally, with a manifest, and resume by skipping completed units.
- **Kill-and-resume expectation — proven by drill:** before the loop's first long run (any run expected to exceed roughly thirty minutes, the factory's long-run threshold), a miniature end-to-end run exercises **every** production code path — training, checkpoint save, reload, hashing, record signing, and upload where applicable — and includes a kill-and-resume drill: start the miniature run, kill it mid-run, resume from checkpoint, verify it completes with a continuous record. A run whose resume path is unproven does not launch at full length. The drill result is filed in the run directory as the smoke manifest; no smoke manifest, no long run.

## Sandbox bounds

- Each run executes under the job guard, launched only through the documented guarded launch path, within the shared-machine ceiling that binds all tenants. Runs use the loop's own working directories and worktrees; the shared clone discipline applies — one shared clone per repository, one worktree per lane.
- A run never writes to production data or a live corpus. Anything a run produces is a candidate artifact until its readout; the corpus it consumed stays frozen regardless of the result.
- Federated rounds run the registered client form for their design; a round's shape is changed by a new preregistration, never mid-run.

## Quality gate

Three gates, all before or at scoring:

1. **Config-equivalence gate (pre-flight):** for any comparative round, all important parameters are compared across every arm in advance against the registered design — input features and cameras, preprocessor and its statistics hash, trained-tensor census, data episode lists, optimizer and schedule semantics, and full budget accounting (steps × batch × views = total examples seen). The only permitted differences are the variable under study plus registered waivers. No launch on an unexplained difference.
2. **Centralised-first gate:** no federated arm launches until the centralised arm on the same data has cleared the registered signal bar on the holdout, judged by Floor 4's readout under the sufficiency definition derived from measured variance and ratified before the numbers it judges were seen. A weak centralised result routes the next round upstream; it never justifies launching the federated arm anyway.
3. **Registered readout (scoring):** a round is scored only by its preregistered readout, under the scored-classes rule — headline numbers over the classes the ruling names, other classes reported separately, never averaged in. Checkpoints cross to Floor 4 only with hash-verified full-state manifests; a staged copy that fails verification is restored from the canonical store's pinned copy before scoring.

Adjustment rule between rounds: **adjust upstream first** — data, then fidelity, then recipe — and federate last. An adjustment that skips upstream and reaches for a more expensive arm while the cheap arm's signal is weak violates this loop's gate, however promising it looks.

## Escalation exits

- A pre-flight gate failure: the round does not launch; the difference is resolved or registered as a waiver through Floor 4. Not a founder escalation unless the waiver needs a ruling.
- A checkpoint verification failure on the canonical copy: exits to routine quality control and the end-of-run postmortem process the same cycle — a save path failure is a major-disappointment candidate.
- The centralised-first bar itself — its sufficiency definition — is ratified before the numbers it judges are seen; changing it afterwards is a ruling change and exits to the founder as one decision with the measured variance as evidence.
- A readout and a standing ruling in conflict: founder-domain, one decision, per the escalation manual. Everything else — recipe changes, data adjustments, round sequencing — is inside the loop and inside standing approvals.

## Records it writes

- Run records and checkpoint manifests, per run.
- The smoke manifest for the first long run of each configuration, including the kill-and-resume drill result.
- Pre-flight records: config-equivalence comparison per comparative round, with every difference either explained by the variable under study or covered by a named waiver.
- Round summaries filed to Floor 4 for scoring, and the loop's adjustment note per round: what the readout showed, what was adjusted upstream, and what the next round changes.
