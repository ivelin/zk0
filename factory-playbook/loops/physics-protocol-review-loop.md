# Loop Blueprint: Physics Protocol Review Loop

## Purpose

Keep the physics certification protocol worthy of the certificates it issues: read the protocol end to end each week, sweep for gaps, have the protocol itself audited independently by a then-current frontier model that did not build it, and land the warranted improvements as dated edits. Serves Floor 6 (quality and operations) and every floor whose scenes are certified under the protocol.

## Ownership

The oversight runtime runs this loop. The main runtime's role is to supply inputs on request — the certification records produced since the last review — and to receive the filed record. The executing runtime chooses its own long-running mechanism for the loop, in its own native terms — this blueprint prescribes the routine, its cadence, its inputs and outputs, and its done conditions, never the mechanism.

## Trigger and cadence

- Weekly, on Monday (founder's timezone).
- One review at a time, covering the records produced since the last review; the first run reviews from the protocol library's creation.

## Inputs

- The physics protocol library: its skill file and library home (the library readme, the rig registry, the protocols, references, and entries), and the asset-source admission skill whose gates sit above the measurement layer — cross-references are checked both ways.
- The certification records produced since the last review: library entries, the seal registry, and certification folders in the factory's records.
- The review log in the library home, whose watermark bounds the period.

## State it persists (and where)

- The review log (`REVIEW_LOG.md` in the physics library home): each review appended, with the new watermark.
- Improvements land as dated edits to the protocol skill file, protocol files, and rig registry — additions and corrections with supersession notes, never silent rewrites of history.

## Checkpoint and resume procedure

- The review proceeds in fixed order — read, gap sweep, independent audit, improve, report — and the review log entry is written last with the new watermark.
- **Kill-and-resume expectation:** a killed review leaves the watermark unadvanced, so the next run re-covers the same records; improvements already landed are dated edits and are re-read, not re-applied.

## Sandbox bounds

- Builder is never verifier, throughout: the independent auditor is a fresh-context frontier model that did not build the protocol section under review, briefed with the protocol and the records — never the reviewer's conclusions.
- This loop reviews and improves the protocol only; it starts no object certifications.
- Founder-domain changes are proposed in the report, never applied. Every new numeric constant needs a recorded derivation beside it; no invented thresholds.
- Any compute used runs under the shared-machine rules: the job guard, the whole-box ceiling, and the standing memory floor.

## Quality gate

The gap sweep hunts specifically for: parameters carried as estimated or default with no probe; rigs in use without a known-answer validation on record; reference-corpus entries still marked pending; class protocols still stubbed whose first real import has since arrived; and certification entries attested by fewer than two independent frontier-model auditors, or attested by their builder. Every claimed gap is verified before asserting — read at the source, cited by file and line. The independent auditor answers: does the protocol actually prove what the certificates claim; where can an object certify above its evidence; are the reference corpora honest and current.

## Escalation exits

- Founder-domain proposals exit in the report, as proposals.
- Still-open gaps are carried forward explicitly in every report until they close — never dropped silently.

## Records it writes

- The report to the zk0 chat: what was reviewed, the auditor's identity and verdict, gaps found (with still-open ones carried forward), improvements landed with file paths, and any founder-domain proposals.
- The same, appended to the review log with the new watermark.

## Gaps and ambiguities

- The routine definition names known open items as of its creation (an unvalidated rig, a missing damping probe, a pending reference entry); this blueprint treats those as the sweep's starting examples, to be re-derived at the source on each run rather than assumed still open.
