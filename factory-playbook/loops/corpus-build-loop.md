# Loop Blueprint: Corpus Build Loop

## Purpose

Turn segmentation output into the certified corpus: segments → panels → corpus entries, each entry certified and logged, ready to be frozen into the snapshots Floor 3 trains on. The loop also owns **bench extension**: when the certified-tier supply runs out, the bench is extended to the next tier by this loop consuming the floor's "more work needed" marker — the marker has a named consumer, and this loop is it.

## Trigger and cadence

- **Cadence:** continuous progression with an hourly reconciliation cycle, aligned with the segmentation belt's cycle.
- **Triggers:** certified segments arriving from the belt; a panel verdict returning; and the "more work needed" marker being raised by any floor that finds certified-tier supply exhausted.

## Inputs

- Certified segments from the segmentation belt, with their belt records and verdicts.
- Package manifests for the source packages each segment came from.
- Panel capacity, checked live per pool before a judging batch is scheduled.
- The marker register, read every cycle: this loop's coordinator is the named consumer of the bench-extension marker, and routine quality control is the guarantor of consumption. The same consumption duty covers the preparation chain's "bench empty / more work needed" marker: this loop's coordinator is its named consumer, and routine quality control is the guarantor of its consumption.

## State it persists

- **The entry log:** one entry per corpus entry — the segment it came from, its certification, its package, and its tier. The entry log is the corpus's census; counts of the corpus are computed from it, never quoted from a specification or a previous report.
- **Package manifests:** the manifest of every package represented in the corpus, so any entry traces back to its package and its source episode.
- **Bench state:** the current certified tier being drawn from, the supply remaining at that tier, and the extension state when an extension is in progress.

## Checkpoint and resume procedure

- Entry creation is per segment: a segment becomes an entry in one recorded step, appended to the entry log. Panels are batched, but verdict application is per segment.
- **Kill-and-resume expectation:** a killed cycle resumes from the entry log and the panel queue record — segments with verdicts but no entry get their entry; segments queued but unjudged stay queued. No segment is judged twice for one entry, and no entry exists without its verdict record; the resumption check verifies both directions.
- Bench extension is checkpointed per package drawn from the new tier, so an extension killed mid-way resumes with the next undrawn package, and the partial bench is always a valid, fully certified bench — extension never leaves half-certified material in the pool.

## Sandbox bounds

- Runs in its own working area under the job guard; writes only the entry log, package manifests, bench state, and its cycle records.
- Panel seats run sandboxed and blind, in separate contexts, per the two-judge standard.
- The loop does not freeze snapshots. Freezing is a Floor 2 → Floor 3 handover act with its own record; this loop supplies the certified entries a freeze draws from.

## Quality gate

- **Entry certification:** no segment becomes a corpus entry without a panel verdict to the two-judge standard — two judges from different model families, separate contexts, unanimous — recorded against the segment's exact input set. One judge is never final.
- **Traceability:** every entry traces to its segment, its package manifest, and its source episode's certification record. An entry that cannot be traced does not count in the corpus census and is removed by a logged correction.
- **Episode/segment separation:** counts in every record this loop writes keep episodes and segments visibly separate, with camera-checkable and record-only classes stated per count — never merged into a single unexplained number.

## Escalation exits

- **The marker rule:** the bench-extension marker unconsumed for more than one cycle is a dispatch duty. This loop's coordinator consumes it; routine quality control guarantees consumption and reports the marker's age every cycle until consumed. The founding failure — a marker unconsumed for roughly twenty-one cycles while work was relayed by hand around it (source: Floor 1 postmortem of record, 2026-12-09) — is the case this exit exists to prevent.
- Certified-tier supply exhausted with no next tier available to extend to: exits to Floor 1's sourcing loop as a new sourcing requirement — and only if sourcing cannot proceed inside standing approvals does it reach the founder, as one decision.
- Judge-pool walls: re-route per the authorised fallback routes; only a live-verified wall on all pools gates entry creation, reported as gated with evidence.
- A verdict disagreement between judges: the entry is not created; the segment returns to the panel queue for the escalation route the judging standard prescribes. Disagreement is recorded, never averaged.

## Records it writes

- The entry log, appended per entry.
- Package manifests, per package admitted.
- Bench state records, including every marker consumption: marker raised, marker consumed, tier extended, packages drawn.
- Cycle records: entries created, verdicts applied, segments awaiting verdicts with ages, supply remaining at the current tier, and marker ages.
