---
id: DEFINITIONS-LIVE-IN-SOPS
kind: ruling
state: ruled
source: founder-ruling
source_ref: founder ruling, 2026-12-09 11:31 CT (metrics live in documented procedures)
scope: [metric definitions, procedures]
owner: factory operations lead
implementation: none
operative: Every metric named in the playbook is defined in a standing procedure and carries its formula, its counting source, and its period semantics.
---

# Definitions live in procedures

## The rule

Owner: the factory operations lead, for the factory-wide statement.
Each floor's lane coordinator owns the metrics in that floor's
key-metrics file.

1. Use the established, documented, repeatable procedure. Do not
   recompute a metric from memory. The founder's words on 2026-12-09
   11:31 CT: "Memory is lossy and messy. Always use our established,
   documented, repeatable, stable SoPs."
2. Put every metric the playbook names into a standing procedure or
   into that floor's key-metrics file, which is the procedure for the
   metric. A metric that exists only in a chat or a status aside is
   not a metric of record.
3. Give every metric all three of the following, in that procedure:
   - **Formula.** The expression that produces the number, including
     what is excluded from each side.
   - **Counting source.** The named file the number is read from. A
     role-level description ("the ledger") is not a counting source
     until the file is named. Where no filename has been ruled, the
     procedure says so and the metric is flagged. It is not given an
     invented path.
   - **Period semantics.** What window the number covers, and whether
     the window is decided-in-period or cumulative or point-in-time.
4. Treat a metric missing any of the three as a defect. Fix it in the
   procedure, or flag it in the change record that found it, in the
   same turn. Do not publish the number as if the missing field were
   known.

Check: a reader can point from the metric's name to its formula, its
counting-source file, and its period without asking the person who
last reported it. A metric that fails that check is listed as a
defect until the procedure carries the missing field.

## Why

Founder ruling, 2026-12-09 11:31 CT. Reported numbers were being
reconstructed from memory and from whichever file a coordinator had
open. Two reports of the same metric then disagreed, and neither
disagreement could be settled from a procedure. A metric with a
formula, a named counting file, and a stated window can be re-counted
by someone who was not in the room.

## What it governs, and what it does not

It governs every metric the playbook names: floor key metrics, page
tiles, and any rate a procedure tells a worker to report.

It does not invent a counting file for a metric whose file has not
been ruled. Flagging the gap is compliance. It does not set targets.
A target that has not been ruled stays "not yet ruled". It does not
replace rule `PROVENANCE-AND-DECISION-TRACE`, which adds ruling date,
decider, source, and last-verified on the entry. Both apply.

## Evidence and records

Each key-metrics file and each procedure that reports a number carries
the three fields next to the metric. The factory operations lead can
list metrics that still lack a named counting file; that list is the
defect record until each line is fixed. Floor 2's efficiency figure
is the worked case: formula, packs-ledger path, and closure-dated
period are in
`../../floors/floor-2-real-to-sim/key-metrics.md`.

## Provenance

- **Ruling date:** 2026-12-09 11:31 CT
- **Decider:** the founder
- **Source:** founder ruling, 2026-12-09 11:31 CT
- **Last verified:** not yet independently verified (entry recorded
  2026-12-09; the builder does not certify this entry)
