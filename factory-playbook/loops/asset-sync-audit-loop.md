# Loop Blueprint: Asset Sync and Audit Loop

## Purpose

End every day with every factory asset inventoried, reconciled against the canonical record, canonically organized and indexed, independently audited for reproducibility, fully synced with the remote repositories, and published to the public storefront. This loop is the sole owner of corpus reconciliation, provenance completion, bulk-asset upload completion, remote verification, and the storefront publish. Serves every floor; its home floor is Floor 6 (quality and operations).

## Ownership

The main runtime runs this loop; the oversight runtime reviews its records. The executing runtime chooses its own long-running mechanism for the loop, in its own native terms — this blueprint prescribes the routine, its cadence, its inputs and outputs, and its done conditions, never the mechanism.

## Trigger and cadence

- Daily, early morning (America/Chicago).
- One run at a time; the day's run completes before the next day's begins.

## Inputs

- Every asset at its source, enumerated fresh each run — the local corpus tree, lane folders, packages resident on the shared machines, and the document mirror. Nothing counts as inventoried from yesterday's list.
- The canonical corpus index and the matrix and federated-learning logs of record, against which reconciliation runs.
- The staging tree left by the progress and records sync loop, whose bulk-asset uploads this loop completes.
- The remote repositories' own listings and hashes — the authoritative source for every synced or published claim, never a staging report or a lane's self-report.

## State it persists (and where)

- The daily audit report, filed by date in the factory's research records (`daily-asset-audit/`).
- The publish log, appended in the validator-sets records (date, items, destinations, hashes, backlog).
- Provenance completions and gap fixes land in the canonical corpus index and the packages themselves, so the next run reconciles against the corrected record.

## Checkpoint and resume procedure

- The run proceeds in fixed steps — inventory, reconcile, organize, sync, independent audit, publish, report — and each step's results are written to the audit report as the step completes.
- **Kill-and-resume expectation:** a killed run resumes at the first step with no completed entry in the day's audit report; hash verification makes re-running a completed step safe but the report must show which steps were re-run.

## Sandbox bounds

- Sensitive material — credentials, keys, secrets, private personal data — never goes to a remote repository; it is inventoried by name and location only, and the report states the carve-out count without contents.
- No private material in public repositories: no document-drive links or identifiers, no private network addresses or hostnames, no credentials, no private paths.
- Provisional, disputed, or uncertified items are never published as certified — they travel only with their true status labelled, or are held and named.
- This loop does not own: the document mirror's sync mechanics (it verifies presence and state in the mirror only), branch divergence reporting (owned by the branch sync report loop), utilization measurement, records-class uploads (owned by the progress and records sync loop), or the external reproducibility check (owned by the external reproducibility check loop).
- Repository writes are batched under one consolidated approval per run and respect the open-pull-request pile cap: work that would exceed the cap is staged, reported as staged-not-pushed with the pile state, and never forced.
- Provenance is completed only from source records; where no source states a field, the field stays recorded as a gap — never reconstructed.

## Quality gate

- Every certified item must reconcile to a complete package: finder record, both judge filings, outcome file, replay verification, pinned hashes, and the provenance manifest with its mandatory fields (solver model and version, per-leg judge model and version, blind status, judging conditions, environment, hashes).
- After syncing, counts and hashes are verified at the remote; the report states verified numbers only.
- The public surfaces are held to the standing acceptance criteria — discoverable, indexed, cross-referencing, coherent, consistent, reconciled, single-homed, and mutually exclusive and collectively exhaustive in organization — evidenced by anonymous-access reads at the remote plus hash reconciliation against the local manifest.
- An independent auditor in a separate context — never the context that did the sync — verifies the day's reconciliation and samples reproducibility end-to-end from the manifest alone. The auditor certifies the day or flags exact discrepancies; a flag is a headline in the report, never smoothed over.

## Escalation exits

- Gaps the run can fix, it fixes in the same run. Gaps it cannot fix are listed by item with the exact missing piece and its owner.
- A public-surface criterion failing on any surface is a named gap in the report with its owner — including gaps owned by the progress and records sync loop, which are reported with that owner, never silently absorbed.
- If the pull-request cap blocks the code-repository leg of a publish, the data-repository side still publishes, the code delta is staged, and the backlog is reported plainly.

## Records it writes

- The dated audit report: packages complete of total, remote-verified counts, repository states, gaps fixed, gaps remaining (item, missing piece, owner), the auditor's verdict, storefront published or held, and the sensitive carve-out count.
- The appended publish log.
- A compact report to the zk0 chat in the same terms.

## Gaps and ambiguities

- The routine definition names its sibling owners by their former job names; this blueprint refers to them by their loop names, which the handover register maps.
