---
id: FETCH-BY-GRADE-AND-THE-FETCH-LOOP
kind: ruling
state: ruled
source: founder-ruling
source_ref: "Founder ruling, 2026-12-10"
scope: [floor-1-data-sourcing]
owner: Floor 1 lead
implementation: none
operative: "Candidates the intake register grades CONFIRMED-eligible are fetch-approved as a class — approval sits on the grade, not on the source — and a standing fetch loop performs the remaining clearing steps itself: completion census and sampled teleop spot-check inside the loop, deduplication at fetch time, failures quarantined at custody; fetching is custody only and the certified-data gate is untouched."
---

# Fetch by grade, and the fetch loop

## The rule

Fetch approval for Floor 1 intake sits on the **grade**, not on the
individual source (founder ruling, 2026-12-10). Every candidate the
scout's intake register grades CONFIRMED-eligible — the current
clearing queue and every future sweep's CONFIRMED block — is approved
for download into custody as a class. No per-source clearing decision
is needed, and none is taken, for the CONFIRMED block.

The ruling was made on the evidence of the 2026-12-10 floor walk:
ingestion for the week stood at 0.77 hours while roughly 38.5 hours
of already-vetted CONFIRMED candidates waited in the clearing queue.
The bottleneck was plumbing, not judgment — the register's design
left three serial manual steps (census, spot-check, fetch) between a
vetted candidate and custody, each waiting on a lane's batch
attention.

## The fetch loop

A standing fetch loop drains the CONFIRMED queue in register order.
The steps that used to stand upstream of the fetch, as separate
manual passes, run **inside** the loop:

1. **Fetch.** The candidate is downloaded into custody, at the
   revision the register pinned.
2. **Completion census.** The loop measures the dataset from its own
   parquet records — rows, frames, frame rate — and checks the
   measurement against the source's claims. A claim the data does
   not support fails the census.
3. **Deduplication.** The episode-identity fingerprint is computed
   and checked at fetch time, before any train-side counting.
4. **Teleop spot-check.** A sampled, per-source check that the
   recordings are human teleoperation, as the register's criteria
   require. A source clears or escalates as a whole; it is not
   re-litigated episode by episode. Sets the register flagged
   SUSPECT resolve through this spot-check, and a failed spot-check
   excludes the set.

A candidate that fails the census or the spot-check is **quarantined
at custody**: held, reported, and excluded from preparation and
certification until the failure is resolved. It is not deleted, and
the failure is recorded against the source in the register.

Fetched hours are reported daily as fetch events in the floor's
ledger, so intake becomes a measured flow rather than a prospective
figure. The first week of the loop measures the queue's true yield —
the share of CONFIRMED candidates that survive census and
spot-check — and the measured figure replaces the prospective one
for the fetched block.

## Custody is not admission

This ruling changes who approves a download — the grade — not what
enters a pool. Fetching is custody only: fetched-but-uncertified
data is inventory, never training material. The certified-data gate
is untouched: no episode trains or evaluates before its own
certification closes. Local custody follows the floor's cache
discipline (`TRANCHE-BOUNDARY-PUBLISH-AND-CLEAR`): local disks are
cache, the canonical store is the home for large data.

## What did not change

- The named-list (UNCERTAIN) grade remains a per-block founder
  decision. Nothing in this rule fetches a named-list set.
- A source with an unstated licence remains excluded.
- Conversion of older-format (v2.x) datasets remains deferred; those
  sets are not fetched under this rule.
- Certification, and every gate downstream of it, is unchanged.

## The vacancy rule

The 2026-12-10 stall had a second root cause: the lane's coordinator
chair was vacant. The chair had been empty since 2026-12-09 13:52
CT, and a dispatch order filed on the morning of 2026-12-10 sat
unconsumed for roughly six and a half hours because no coordinator
was seated to take it up. The floor's paperwork was correct; nobody
was home to execute it.

So: **a lane whose coordinator chair is vacant is a defect on its
own**, independent of the work queued in it. The remedy is to seat
the coordinator — never to route the lane's work around the vacancy.
Every filed order names its consumer, and uptake of every filed
order is verified; the routine quality-control loop is the guarantor
of record for that verification. A marker or an order with no
consumer is a defect, not a status.

## The sustainability test

The floor is **humming** only when both of these hold, as a trend:

- fetched hours flow daily in the floor's ledger, and
- no preparation bench sits empty beside a non-empty approved queue.

A floor that is staffed and unblocked is in a good *posture*; posture
is not the state. Sustainability is the trend line of fetched hours
and bench occupancy, and it is reported as measured, never as
projected.

## Why

The grade already encodes the vetting that matters at fetch time —
licence stated, contamination axes cleared, format and embodiment
compatible. Re-deciding each source by hand added no judgment; it
added a queue. The remaining steps are mechanical (count what the
parquet says, fingerprint it, sample it for teleoperation), and
mechanical steps belong in a loop, not in a queue for human
attention. Founder judgment stays where it is consequential:
admission of the named-list grade, and certification of every
episode before it trains.

## What it governs, and what it does not

This rule governs fetch approval and fetch-loop operation at Floor 1
intake, the coordinator-vacancy defect, and the floor's
sustainability test. It sits under `DATA-SOURCING-NEVER-STOPS`: the
floor never stops, and this rule removes the approval friction and
the unstaffed chair that stopped it.

It does not admit any data to a training or evaluation pool, and it
does not judge episode quality. It is also distinct from duplicate
quarantine (`DUPLICATE-QUARANTINE-AND-VECTOR-INDEX`): a fetched
duplicate is parked pending resolution of the pair; a census or
spot-check failure is parked pending resolution of the source. Both
holds keep data out of every count and pool, for different reasons.

## Evidence and records

- The ruling is recorded in the intake register (founder ruling,
  2026-12-10), which remains the record of the clearing queue and of
  each source's grade.
- The floor's ledger records fetched hours daily as fetch events.
  Census and spot-check outcomes are recorded per source, and
  failures are recorded against the source in the register.
- The vacancy finding, the re-seating of the coordinator, and the
  uptake of the orders that had waited on the chair are recorded in
  the lane's records for 2026-12-10.
