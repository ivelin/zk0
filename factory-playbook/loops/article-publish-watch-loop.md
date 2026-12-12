# Loop Blueprint: Article Publish Watch Loop

## Purpose

Verify, end to end and at the live addresses, that a founder-approved public article is actually published — completely and correctly — on every channel in its distribution plan, and keep verifying until it is. When every channel is verified live and correct, the loop sends the completion notice and retires itself. Serves the factory's public surface; it is a bounded watch with a built-in end, not a standing loop.

## Ownership

The main runtime runs this loop; the oversight runtime reviews its records. The executing runtime chooses its own long-running mechanism for the loop, in its own native terms — this blueprint prescribes the routine, its cadence, its inputs and outputs, and its done conditions, never the mechanism.

## Trigger and cadence

- Every hour, from the founder's publish approval until the done condition below is met.
- One check at a time; checks are short reads and never overlap.

## Inputs

- The article's publish record in its content home (`frontier-models-teachers-20261127/PUBLISH_RECORD.md` in the business content tree): per-channel status and addresses, and the distribution plan in the same folder naming the channels.
- Each claimed-live channel at its own address — the primary source. A channel counts only as verified from the live page, never from the record's claim.

## State it persists (and where)

- The publish record itself: per-channel status, verified state, and every defect found, recorded as found.
- Corrections of stale blocker wording in the record, made as part of defect recording and noted in the run's log line.

## Checkpoint and resume procedure

- Each check re-verifies every channel from the live addresses, so a killed check loses nothing: the next hourly check re-reads the whole surface.
- **Kill-and-resume expectation:** resume is proven by the publish record — a resumed watch can show which channels were verified, which carried defects, and which were still outstanding, without re-deciding any of them.

## Sandbox bounds

- Defects on channels the factory owns are fixed by the loop and re-verified; defects elsewhere are recorded, not forced.
- Blocker framing of record (founder ruling): distribution posting runs through the external fleet partner — when posting is stuck, the package is prepared and handed to the partner, who has more access. Outstanding channels are package-ready and handed over, awaiting partner-side posting and, where applicable, the founder's exact-text approvals. No report, record, or email from this loop ever states that a channel is blocked on the founder's logged-in browser session, or any variant of it; stale text carrying that reason is corrected in the record when found.
- Forum posting is staggered on founder accounts per the distribution plan; one named forum is gated pending a re-review, as recorded in the plan.

## Quality gate

A channel is verified only end to end at its address: the page loads, the full text is present, the hero image renders, the founding-design-partner call to action, the citation instructions, and the contact route are present at the end, and canonical links are correct.

## Escalation exits

- Past the deadline recorded in the routine definition, with any channel still not live or verified: an alert email to the founder from the factory's own mailbox (copying the founder per standing rule), listing exactly which channels are outstanding and why — every reason framed per the blocker framing of record.
- A channel stuck on the same blocker for three or more consecutive checks is reported once in the zk0 chat, framed the same way.
- While channels are pending and the deadline has not passed, the publish record is updated silently.

## Records it writes

- The publish record: per-channel verification state and defects, with corrections of stale wording noted.
- On completion: the completion email to the founder with the channel-by-channel table (channel, direct link, any issues), completion reports to the zk0 chat and the main chat — and the loop's own retirement, recorded so the watch stops.

## Gaps and ambiguities

- The done condition retires the routine itself; under the runtime handover, retirement means the seated loop is stood down and the retirement is recorded in the publish record and the handover register.
