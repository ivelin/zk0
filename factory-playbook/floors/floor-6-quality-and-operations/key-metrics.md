# Floor 6 — Quality and Operations: Key Metrics

Targets are stated only where a target has been ruled. Audit-internal targets that have not been ruled are marked as skeletons.

## Audit coverage

- **What it is:** Whether every floor and conveyor belt was checked in the cycle.
- **Computation:** Floors and belts checked divided by floors and belts in scope, per cycle.
- **Source:** Drift audit ledger and routine quality control records, produced by this floor.
- **Target:** Every floor checked every cycle. Source: drift audit standing procedure, founder order, 2026-12-05.

## Drift findings by class and age

- **What it is:** Count of drift findings in each of the five classes — counts, states, rulings, chains, records — with the age of each unresolved finding.
- **Computation:** Findings grouped by class from the drift ledger; age measured from first report to clearance or to the current run.
- **Source:** Drift ledger, produced by this floor.
- **Target:** not yet ruled. Skeleton: findings and ages are recorded and re-reported every run until cleared; no numeric target has been ruled.

## Correction rate — in line versus escalated

- **What it is:** The share of drift corrected in line, inside standing approvals, versus the share escalated as a founder decision.
- **Computation:** In-line corrections divided by all cleared findings; escalations reported alongside.
- **Source:** Drift ledger, produced by this floor.
- **Target:** not yet ruled. Skeleton: the split is recorded; no numeric target has been ruled.

## Utilisation readings against the ruled thresholds

- **What it is:** Fleet utilisation, read from launch ledgers and job-guard run directories, compared against the factory thresholds.
- **Computation:** Busy capacity divided by total capacity in the census window, from the launch ledger and job-guard records — never from load samples alone.
- **Source:** Launch ledgers and job-guard run directories across the fleet.
- **Targets:** 80% is the ideal utilisation level and 70% is the critical floor for whole-factory utilisation. Source: factory rule, of record 2026-12-06 to 2026-12-08. Whole-box utilisation across all tenants on a shared machine never exceeds 70%. Source: shared-machine rule, of record 2026-11-18.

## Seal-registry integrity

- **What it is:** Whether any claim is being relied on outside its sealed input set.
- **Computation:** Sampled claims in active use checked against their registry entries and recorded input sets; any claim found outside its set is counted and treated as a new, unverified claim.
- **Source:** Seal registry, kept by the Verification Desk.
- **Target:** No claim relied on outside its sealed input set. Source: claim-sealing ruling, 2026-11-16.

## Floor 1 metrics ledger

- **What it is:** The daily and weekly ledger of data hours ingested from new community sources and certified hours, owned by routine quality control on this floor.
- **Computation:** As defined in Floor 1's own key metrics; this floor keeps the ledger, Floor 1 defines the measures.
- **Source:** Floor 1 fetch and certification records.
- **Target:** See Floor 1's key metrics.
