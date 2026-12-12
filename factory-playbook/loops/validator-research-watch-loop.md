# Loop Blueprint: Validator Research Watch Loop

## Purpose

Keep the factory's validator and trust layer honest against the outside world's evidence: sweep the verifiable-computation and validation-economics literature monthly, compare what it proves against what the factory's design merely assumes, and actively look for evidence against the factory's current design. The founder's standing caution governs: this is cutting-edge science — verify that incentives actually work and were implemented as designed, and never let the project fall into a self-belief trap about selling trust. Serves the factory's trust layer, across floors.

## Ownership

The oversight runtime runs this loop. The main runtime's role is to supply inputs on request — the factory's current design record and the mechanism audit, once it exists — and to receive the filed record. The executing runtime chooses its own long-running mechanism for the loop, in its own native terms — this blueprint prescribes the routine, its cadence, its inputs and outputs, and its done conditions, never the mechanism.

## Trigger and cadence

- Monthly, on the 14th (founder's timezone).
- One sweep at a time, covering developments since the last run.

## Inputs

- The research streams of record: verifiable machine learning (refereed delegation schemes, proof-of-learning literature and its spoofing attacks, succinct-proof and optimistic machine-learning progress, deterministic and reproducible execution); blockchain validation economics (consensus and slashing research, restaking design and any real slashing events or critiques, finality rollouts marked watch-only, oracle and attestation games in production and attacks on them); and mechanism design (published failures or audits of validator and incentive systems, cost-of-corruption against profit-from-corruption analyses for artificial-intelligence services).
- The factory's current design record — the strategy synthesis's validator-quorum sketch and caution directive — and the mechanism audit, once it exists, against which findings are compared.

## State it persists (and where)

- The dated digest, filed by month in the research-watch records home (`zk0-research-watch/` in the research records).

## Checkpoint and resume procedure

- The sweep proceeds stream by stream; each stream's findings are drafted with their sources before the digest is assembled.
- **Kill-and-resume expectation:** a killed sweep resumes at the first stream with no drafted findings; the month's digest is filed once, whole — a partial digest is marked partial in its own first line if it must be filed at all.

## Sandbox bounds

- Read and record only: the watch changes no design, publishes nothing externally, and adopts no mechanism. Design changes are the founder's, informed by the digest.
- Primary sources over summaries, always. Paper claims are distinguished from deployed implementations, and every item states what it proves versus what it merely assumes.

## Quality gate

- Every digest ends with a self-belief check: which of the factory's current trust claims this month's evidence strengthened, which it weakened, and which it left untested.
- The summary reports only findings that would change the validator design, weaken a claim the factory currently makes, or open a new borrowable mechanism — each with its source.

## Escalation exits

- Design-changing findings exit in the short summary to the zk0 chat, with sources, for the founder. If nothing design-changing happened, the summary says exactly that in one line and the digest is filed silently.

## Records it writes

- The monthly digest, ending with the self-belief check.
- The short summary to the zk0 chat, as above.

## Gaps and ambiguities

- None in the routine definition.
