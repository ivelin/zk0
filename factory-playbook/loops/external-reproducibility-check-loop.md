# Loop Blueprint: External Reproducibility Check Loop

## Purpose

Prove the factory's evidence corpus reproduces in hands other than its own. Every two days, an external fleet partner — an independent operator outside the factory's own lanes — is asked to re-verify a rotating sample of certified solution packages from their manifests alone, on their own machines, and to report anything that does not reproduce. This is the external counterpart to the asset sync loop's internal audit; the two never substitute for each other. Serves Floor 6 (quality and operations).

## Ownership

The main runtime runs this loop; the oversight runtime reviews its records. The executing runtime chooses its own long-running mechanism for the loop, in its own native terms — this blueprint prescribes the routine, its cadence, its inputs and outputs, and its done conditions, never the mechanism. The check itself is performed by the external partner, on the partner's own systems, under the partner's own direction.

## Trigger and cadence

- Every 48 hours.
- One ask per cycle; the next cycle's ask is sent regardless of whether the previous reply has arrived — replies are harvested at the start of the following cycle.

## Inputs

- The current corpus state: the corpus home's design and build records and its manifest and index; if the corpus build has not landed, the ask is framed on whatever packages are certified in the matrix log of record.
- The partner's reply to the previous cycle's ask, read fresh from the shared channel where the partner answers.
- The record of which task families previous cycles sampled, so the sample rotates and covers a different family than last time where the record shows one.

## State it persists (and where)

- A dated line per cycle in the day's memory log: the ask sent (with its timestamp), the sample requested, and the previous cycle's outcome.
- The partner's own reports live in the shared channel where they are posted; this loop's record cites them, it does not copy them into a second home.

## Checkpoint and resume procedure

- Each cycle is three short steps — read the corpus state, send the ask, harvest the previous reply — and the dated log line is written last, so a killed cycle is visible as an ask with no log line and is re-run whole.
- **Kill-and-resume expectation:** a miniature cycle, killed after the ask is sent, must resume by harvesting and logging, never by sending a duplicate ask.

## Sandbox bounds

- Exactly one message per cycle to the shared channel, sent through the factory's standing channel route, tagged to the partner, sent as the founder and signed by the knowledge-work agent on the founder's behalf — messaging to this partner is always approved.
- The loop edits nothing in the corpus, certifies nothing, and directs no work: it asks, harvests, and surfaces.

## Quality gate

The ask itself specifies the check the partner is to run: take the rotating sample of certified packages; re-verify the hashes; replay each package from its manifest alone — including the recorded solver model and version, judge models and versions, and judging conditions; confirm the certified verdicts reproduce on the partner's end; report any package that does not reproduce, any missing metadata, and any dangling reference.

## Escalation exits

- If the partner reports a discrepancy, it is surfaced in the delivery to the zk0 chat with the specifics, the same cycle it is harvested.
- If the partner confirms clean, that is noted in one line.
- If the ask could not be sent, that is reported plainly.

## Records it writes

- The dated cycle line in the daily memory log.
- A short delivery to the zk0 chat each cycle: the previous cycle's outcome (clean, or the discrepancy with specifics) and that this cycle's ask was sent.

## Gaps and ambiguities

- The routine definition names the partner and the channel by their platform identifiers; this blueprint refers to them by role. The current partner and channel of record are carried in the cycle log lines.
