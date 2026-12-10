---
id: PROVENANCE-AND-DECISION-TRACE
kind: ruling
state: ruled
source: founder-ruling
source_ref: founder ruling, 2026-12-09 (provenance block and dated corrections)
scope: [rule entries, metric definitions, corrections, record homes]
owner: factory operations lead
implementation: none
operative: Every rule and definition entry carries its ruling date, decider, and source; every number, requirement, metric, rule, and policy carries provenance to its origin — a measurement or a founder decision — or is marked provisional with a measurement task and an owner; and a correction is a dated note that names the governing source.
---

# Provenance and decision trace

## The rule

Owner: the factory operations lead for the standard. The author of an
entry writes the block. An independent verifier, not the builder,
fills "last verified" with a name and a date once they have checked
the entry.

1. Every rule entry and every definition entry carries a provenance
   block with:
   - **Ruling date.** The date of the decision, with the clock time
     when the ruling has one.
   - **Decider.** The role that decided. People are roles, not names.
   - **Source.** A chat name plus its date, or a record path. A
     founder-ruling citation with its date is the source when that
     citation is the record the entry was taken from. Do not invent a
     chat name the record does not contain.
2. Every metric carries, in addition to the three fields required by
   rule `DEFINITIONS-LIVE-IN-SOPS` (formula, counting source, period
   semantics):
   - **Formula.**
   - **Source of count.** The named file the number is read from.
   - **Last verified.** The date and the role that verified the entry
     against its source. Until an independent verifier has checked it,
     the field reads "not yet independently verified", with the date
     the entry was recorded. The builder of the entry does not certify
     it.
3. A correction is a dated note. The note names the governing source
   (ruling date, decider, and where the ruling is recorded). The
   superseded text stays visible as superseded. Do not correct an
   entry by silent edit.
4. Record homes, each used for what it holds:
   - **Local records of record:** this playbook, and the SOP registry
     at `~/workspace/sop-registry/` (`rules/` and `markers/`).
   - **Remote home:** the zk0 repository. Until the held pull request
     merges, the remote home of this update is the branch
     `docs/factory-playbook-sustainability-20261209`.
   - **Large artifacts:** Hugging Face. Datasets, video, checkpoints,
     and other heavy blobs live there. Local disks are cache (rule
     `LOCAL-DISKS-ARE-CACHE`).

5. Every number, requirement, metric, rule, and policy carries
   provenance to its origin (founder ruling, 2026-12-09 20:08 CT):
   a measurement or a founder decision, cited beside the item, with
   a trail a later reader can re-walk and question at any time. An
   item with no derivation is marked provisional where it stands
   and carries a measurement task with a named owner; work
   continues on the provisional value as a first approximation —
   provenance is never a reason to stop. A number is never filled
   in by invention, and "it has always been there" is not
   provenance: when an item's provenance no longer justifies it,
   the item is removed as stale (the weekly factory cleaning crew,
   `../../loops/factory-cleaning-crew-loop.md`). Tracked
   measurement items under this ruling include: the about-40 dB
   PSNR band and its computation protocol, the twin blind-panel
   test format, the zero-yield breaker's minimum trial count, the
   operability probe's pass criterion, the servo probe's frame
   rate, the utilization averaging window, and the 50 GB laptop
   store cap's derivation. Each is taken one at a time; none is
   settled by this entry.

Check: an entry a worker is about to follow shows ruling date,
decider, and source. A metric also shows formula, counting source,
period, and last-verified. A change to a ruled formula is a dated
note, and the previous governing line is still readable above or
beside it.

### Worked example — record-only correction, 2026-12-09 13:37 CT

Governing source: founder correction, 2026-12-09 13:37 CT. Decider:
the founder. "Record-only" names a simulation-corpus segment
population. It does not name a Floor 1 episode class, and it does not
reduce a certified episode's pack obligation. The note is written in
Floor 2 `key-metrics.md` as a dated correction. As first written, this
example also said the evaluation rule `SCORED-CLASSES` "is unchanged:
it still reports record-only segments on their own line" — that was a
misquote: the rule's own text at the time said "record-only episodes".
In the panel reconciliation of 2026-12-09 the rule's wording was
brought into line with the correction by a dated note in that rule,
not by a silent rewrite, and it now reports record-only segments on
their own line.

### Worked example — efficiency correction, 2026-12-09 13:50 CT

Governing source: founder correction, 2026-12-09 13:50 CT. Decider:
the founder. Floor 2 efficiency is PASS ÷ (PASS + FAIL) at episode
level. The packs figure is the coverage companion. The note names
this ruling as the governing source and flags
`~/workspace/research_notes/floor2-sustainability-20261209/FLOOR2_EFFICIENCY_DEFINITION.md`
for the same correction. The superseded packs-based efficiency
formula is not copied into the playbook as the formula.

## Why

Founder ruling, 2026-12-09. A definition that is edited in place loses
the decision that changed it. The next reader cannot tell which
sentence is in force or what it replaced. Dated notes, a named
decider, and a source path make the trace re-readable. Last-verified
stays empty of a verifier's name until someone other than the builder
has checked the entry.

## What it governs, and what it does not

It governs rule entries, definition entries, metrics, and corrections
in this playbook, and it names the record homes those entries point
at.

It does not make the builder the verifier. It does not move large
blobs into git. It does not replace `DEFINITIONS-LIVE-IN-SOPS`; a
metric still needs its period semantics from that rule. It does not
require a private chat transcript to be pasted into the repo. The
source field cites the chat by name and date, or cites a path.

## Evidence and records

Each rule file carries a Provenance section. Each metric block in a
key-metrics file carries the metric fields in step 2. Corrections
carry a "Dated correction" heading with the governing source. The
factory operations lead can sample an entry and find every required
field without opening a second store, except the named counting file
itself, which is read at its record home.

## Provenance

- **Ruling date:** 2026-12-09
- **Decider:** the founder
- **Source:** founder ruling, 2026-12-09 (provenance and decision-trace
  standard in the factory sustainability rulings). Worked corrections
  cited above: 2026-12-09 13:37 CT and 2026-12-09 13:50 CT.
- **Amendment:** founder ruling, 2026-12-09 20:08 CT — provenance
  extended to every number, requirement, metric, rule, and policy
  (step 5); underived items are provisional with a measurement
  task and an owner, never invented.
- **Last verified:** not yet independently verified (entry recorded
  2026-12-09; the builder does not certify this entry)
