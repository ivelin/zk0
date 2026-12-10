# Loop Blueprint: Data Sourcing Loop (Floor 1)

## Purpose

Keep Floor 1 sourcing, always: on its input side, continuously bringing in new real-world episodes from community sources; on its output side, continuously publishing high-quality, individually certified episodes for downstream floors. The floor never stops — bottlenecks on this floor are cleared as they arise, not parked and not merely reported. The founding failures this loop is designed against are a local store filling until the preparation chain stalled, and driver scripts dying silently for roughly nine hours (source: Floor 1 postmortem of record, 2026-12-09) while no liveness check noticed.

## Trigger and cadence

- **Scout sweeps:** weekly — discovery and vetting of candidate sources. The scout records discovered hours as a prospective indicator only; the scout does not download episode data wholesale and does not admit anything into a pool.
- **Fetch and preparation chain:** continuous — per-episode fetch, preparation, and hand-off to certification, episode by episode, whenever scouted sources and capacity are available.
- **Certification closure:** continuous — episodes complete preparation only by passing through individual certification.
- **Tranche-boundary routine:** at every tranche boundary — merge, publish to the canonical dataset collection, verify at the source, then clear local bulk. Local disks are cache; the canonical store is the home for large data. Verification always precedes clearing: a sole copy is never evicted.

## Inputs

- Candidate sources from the scout's intake register, with each candidate's licence, format, and compatibility vetting — including action-space compatibility: data whose action dimensions do not match the target arm does not enter the chain however clean its format looks.
- Per-episode source records: frame records from which duration is computed at the source dataset's stated frame rate.
- Certification capacity: judge pools, checked live at each pool before a closure batch is scheduled.

## State it persists

- **Fetch records:** one per episode — fetched-into-custody event, source, time, and duration from the source frame record. These records are the sole source for the ingested-hours metric.
- **The intake register:** the scout's discovery and vetting record, kept strictly separate from fetch records.
- **The metrics ledger:** ingested hours and certified hours per day and per week, finalised by routine quality control from the fetch and certification records (see the routine quality control blueprint).
- **Per-episode completion records:** for every episode, which chain stages are complete — fetch, preparation, certification, publication — and which is next.
- **Preparation-bundle split:** in a preparation bundle, the bundle's completion record and download record are index — they are never cleared. The bundle's payload and working files are bulk, cleared only after the bundle's published form is verified at the source. Derived frames a bundle produces are publishable output, not bulk: they are published and verified first, and cleared only as part of the verified bundle.
- **The chain heartbeat record:** updated by the running chain at a stated interval, so staleness is measurable.

## Checkpoint and resume procedure

- The chain is resumable **episode by episode**: per-episode completion records mean a killed chain resumes at the first uncompleted episode, and within an episode at its first uncompleted stage. Completed episodes are never re-fetched or re-prepared.
- **Liveness check:** every cycle, the heartbeat record is checked. A chain whose heartbeat is stale is **restarted, not mourned** — the restart is logged, the episodes in flight are recovered from their completion records, and the silent-death interval is reported in the cycle record. Silence from the chain is treated as death until proven otherwise.
- **Kill-and-resume expectation:** before any change to the chain's drivers, a miniature run is killed mid-episode and resumed, and the completion records are shown to produce a continuous, duplicate-free chain. The roughly nine-hour silent death in the founding postmortem is the case this drill exists to prevent recurring undetected.
- Tranche publication is checkpointed per tranche: merge, publish, verify, clear — each step recorded, so a kill between steps resumes at the next step, and clearing never runs before its verification step is recorded complete.

## Sandbox bounds

- The chain runs in its own working area under the job guard, with disk use bounded by the host's fleet allowance: local bulk is cache, and the tranche-boundary routine — not disk pressure — is what clears it. A store approaching its allowance is a signal to run a tranche boundary early, never a reason for the chain to stall.
- **Seating cadence on the laptop preparation chain:** a new seating tranche is seated only when the laptop's fleet store reads at or below 47 GB, and a seating tranche is sized at most half the headroom between the store's current reading and its 50 GB cap. A tranche that does not fit that size waits for the publish → verify → clear drain to make room; it is never seated over the cap.
- Fetch only from sources the scout has vetted and recorded. No source enters the chain on a worker's initiative.
- Certification seats run sandboxed and blind, per the judging standard: judges see the episode material, not the chain's expectations for it.

## Quality gate

- **The certified-data gate, per episode:** no episode is counted certified, published as certified, or handed to any downstream floor without individual certification that it passes its task — multi-frontier-model proof plus human-eyes approval where the certification standard requires it (source: the certified-data gate ruling, 2026-11-23). No exceptions, no batch certification, no certification by dataset reputation.
- **Publication verification:** a tranche is cleared locally only after its published form is re-read and verified at the canonical store.
- **Metric integrity:** ingested hours come only from fetch records; certified hours only from certification records. Any hour that cannot be traced to such a record is not counted.

## Escalation exits

- A full local store, a dead driver, or a stalled preparation stage: cleared in line, same cycle — these are this loop's own bottlenecks, and clearing them is the loop's standing work, not an escalation.
- A judge-pool quota wall: judging re-routes to the authorised fallback judging routes; a wall on one pool is never reported as a judging stop. Only a live-verified wall on **all** pools gates certification, and that is reported as gated with the per-pool evidence.
- A source whose licence or compatibility is genuinely undecided: exits to the founder as one decision only if admission requires a ruling; otherwise the source stays in the register as undecided and the loop works other sources.
- A tranche that fails verification at the canonical store: local bulk is **not** cleared, the failure is a defect, and it exits to routine quality control the same cycle.

## Records it writes

- Fetch records and per-episode completion records, continuously.
- The intake register, per scout sweep, with discovered hours labelled as prospective.
- Tranche records: merge, publish, verify, clear — each step dated, with the verification evidence. Use the tranche record template in `templates/`.
- Where two records of the same boundary disagree — a count in one that does not match the files or entries in another — the difference is reported as-is in the cycle record. Neither figure is quietly adjusted to match the other.
- Cycle records: episodes fetched, prepared, certified, and published; heartbeat checks and any restarts; store occupancy before and after tranche boundaries.
