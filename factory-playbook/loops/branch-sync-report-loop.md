# Loop Blueprint: Branch Sync Report Loop

## Purpose

Give the maintainer daily visibility of how the factory's public code repository's branches stand against its main branch — which are behind, which are ahead, and which have gone quiet — so divergence is surfaced while it is cheap. Report only: this loop never acts on what it finds. Serves the factory's code surface.

## Ownership

The main runtime runs this loop; the oversight runtime reviews its records. The executing runtime chooses its own long-running mechanism for the loop, in its own native terms — this blueprint prescribes the routine, its cadence, its inputs and outputs, and its done conditions, never the mechanism.

## Trigger and cadence

- Daily, mid-morning (America/Chicago).
- One report at a time; the check is a short read and never overlaps itself.

## Inputs

- The remote repository itself, read through a dedicated read-only mirror clone on the shared development machine (created as a plain clone if missing, and never used as a working clone): every remote branch, its ahead and behind counts against the main branch, and its tip's last-commit date.

## State it persists (and where)

- None beyond the report itself: each day's counts are computed fresh from the remote. The mirror clone is a read cache, refreshed each run, and holds no state the next run depends on beyond existing.

## Checkpoint and resume procedure

- The run is a single bounded read: fetch, compute per branch, report. A killed run is simply re-run whole.
- **Kill-and-resume expectation:** because no state persists, resume and restart are the same thing; the report must still name the time its counts were computed, so a re-run is never mistaken for the original.

## Sandbox bounds

- Report only, in the strongest form: never merge, push, rebase, or delete anything, locally or on the remote. Prune, merge, and keep decisions are the maintainer's.
- The mirror clone is read-only in use: it fetches and reads; no work is ever done in it.

## Quality gate

- Counts are computed from the freshly fetched remote state, never from local tracking references or yesterday's report.
- Any branch whose tip has had no commit in over three days, or that is behind the main branch, is flagged with a one-line note.

## Escalation exits

- The report itself is the only output; there is no escalation channel. Staleness and divergence are surfaced in the report for the maintainer to act on or not.

## Records it writes

- One compact report per day to the zk0 chat: a small table (branch, behind main, ahead of main, last commit date) — main first, then the development and staging branches, then the rest by last-commit date — with flags as above. If everything is current, a single line saying so is the whole report.

## Gaps and ambiguities

- The routine definition's schedule entry carries no chat delivery target, yet its procedure directs the report to the zk0 chat; this blueprint follows the procedure and notes the discrepancy.
