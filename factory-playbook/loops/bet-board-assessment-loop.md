# Loop Blueprint: Bet Board Assessment Loop

## Purpose

Hold every factory bet on the company bet board accountable to its recorded measures, weekly: for each bet, an honest progress verdict from evidence, and a recommendation — feed it, adjust it, kill it, or hold — for the founder's conscious decision. Process bets are assessed exactly like product bets: a process bet's performance is its logged tallies, not its narrative. Serves the founder's portfolio oversight across all floors.

## Ownership

The oversight runtime runs this loop: the assessment is an oversight act. The main runtime's role is to supply the per-bet evidence inputs on request and to receive the filed assessment record. The executing runtime chooses its own long-running mechanism for the loop, in its own native terms — this blueprint prescribes the routine, its cadence, its inputs and outputs, and its done conditions, never the mechanism.

## Trigger and cadence

- Weekly, on Wednesday (founder's timezone), in the Wednesday review rhythm.
- One assessment at a time, covering every bet on the board.

## Inputs

- The latest board state, read fresh each run through the board's connector procedure — including comments and the provenance listing. Bets recorded in the board's comments are assessed exactly like bets in the board's tables; a bet that lives in the comments is still a bet. Never assess from a stale copy.
- Per-bet evidence since the last assessment: the Navigator and Driver assessment log, the harness case library, the matrix log, the federated-learning grid log, the Ōno circle log (for the observation bet: findings by waste class, fixes applied and verified, escalations, the observer's own cost, and its running tallies), and the journalist's bet register where it applies.

## State it persists (and where)

- The assessment itself is delivered to the zk0 chat; the evidence it rests on stays in the logs of record, cited per claim, so the next week's assessment can diff against this week's verdicts from the delivery record.

## Checkpoint and resume procedure

- Bets are assessed one at a time and each verdict is recorded as it is reached, so an interrupted assessment resumes at the first unassessed bet.
- **Kill-and-resume expectation:** a miniature assessment over two bets, killed and resumed, must show the first bet's verdict standing and the second assessed fresh — never a blended re-assessment.

## Sandbox bounds

- Recommendations are proposals only: this loop never changes board state, and never kills or adjusts a bet itself. Board scoring lands through the founder and the Wednesday review.
- If the board cannot be read, the loop reports that plainly instead of assessing from memory.

## Quality gate

- Progress is scored strictly from recorded evidence, under claims-evidence discipline: every progress claim cites its source; no evidence means "no recorded progress", never an estimate.
- For the observation bet specifically, the assessment quotes its tally line (findings, fixes, escalations, runs) and judges whether the fixes it applied were worth more than the runs cost; if the log cannot support that judgment yet, the verdict is hold, with the missing evidence named.
- The same tally covers contribution flags: findings, belts not seated again on a later cycle, and the observer's logged cost. If the log cannot show the caught work was worth more than that cost, the verdict is hold, and the missing evidence is named. No new number is set here.

## Escalation exits

- The whole deliverable is the escalation: one compact assessment to the zk0 chat, per bet — name, one-line progress verdict, and the recommendation (feed, adjust with exactly what changes, kill with why, or hold with the missing evidence named) — for the founder's conscious decision.

## Records it writes

- The weekly assessment delivered to the zk0 chat.

## Gaps and ambiguities

- The routine definition does not name a durable file home for the assessment beyond its chat delivery; this blueprint records the delivery as the record and flags the absence of a filed copy as a gap for the handover register.
