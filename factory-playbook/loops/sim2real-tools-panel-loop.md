# Loop Blueprint: Simulation Tools Panel Loop

## Purpose

Once a month, a three-seat expert panel — one seat per model family, blind to each other — ranks the verified simulation-to-reality and reality-to-simulation tool candidates against the factory's measured gaps, and turns the ranking into one or two concrete probe proposals for the founder to gate. The panel runs no probes and adopts nothing. Serves Floor 2 (real-to-sim).

## Ownership

The oversight runtime convenes and runs this loop. The main runtime's role is to supply inputs on request — the programme charter, the candidate register, and the factory's measured gaps — and to receive the filed record. The executing runtime chooses its own long-running mechanism for the loop, in its own native terms — this blueprint prescribes the routine, its cadence, its inputs and outputs, and its done conditions, never the mechanism.

## Trigger and cadence

- Monthly, on the 1st (founder's timezone).
- One panel cycle at a time; a cycle files as partial rather than waiting for a blocked seat.

## Inputs

- The programme charter, read first and in full each cycle, and the candidate register — both in the programme's research-records home (`sim2real-tools-panel-20261207/`). The panel sits over the register's verified candidates only.
- The factory's measured gaps, as named in the charter (fidelity score, the appearance gap, the delivery-authority limit, the photo-to-twin gap, judging throughput, solver efficiency).
- The standing category of record: photo-to-three-dimensional object generation models, ranked as their own class every cycle against the photo-to-twin gap, read against the founder-commissioned bake-off result on the factory's own data once it lands.

## State it persists (and where)

- The panel cycle file in the programme home, named by year and month.
- Register updates: unverified candidates verified or discarded at their sources during the cycle's preparation, and material changes to previously probed or adopted tools noted (pins re-checked — tool churn is a named failure mode).

## Checkpoint and resume procedure

- Preparation (verify-or-discard) completes and is recorded in the register before seats are briefed; each seat's ranking is filed as it lands.
- **Kill-and-resume expectation:** a killed cycle resumes from the register state and any filed seat rankings; a seat that never reported is recorded as blocked, never reconstructed.

## Sandbox bounds

- Three seats, one per model family, engines named, blind to each other. A blocked seat is recorded in the panel file and never substituted from a seated family; the panel files as partial.
- Open-mindedness is standing doctrine: any technique that closes the gap in either direction stays eligible. A measured result is a dated snapshot at a version, never a permanent exclusion — a technique measured short in an earlier cycle stays eligible, and re-probing it is a legitimate recommendation when the register shows material improvement.
- The panel runs no probes and adopts nothing: probes and adoptions are founder-gated decisions.

## Quality gate

- A candidate never reaches the panel on a post's say-so: unverified candidates are verified or discarded at their sources as part of the cycle's preparation.
- Each seat independently ranks the candidates against the measured gaps and names its top two probe picks, each with the probe it would run: scene of record, metric of record, and the bar — derived from a measurement or a founder decision, never invented.
- The synthesis does not average disagreements: per-seat rankings and disagreements are surfaced as they stand.
- A new entrant in the standing photo-to-object category earns a probe proposal only by naming the measured respect in which it could beat the bake-off winner.

## Escalation exits

- Every cycle reports to the zk0 chat: the ranking headline, any blocked seat, and the probe proposals as the founder's decision items. That report is the escalation; nothing else leaves the loop.

## Records it writes

- The panel cycle file: per-seat rankings, disagreements surfaced, and the resulting one or two probe proposals — each with tool, gap, probe design, and cost shape.
- Register updates from preparation and pin re-checks.

## Gaps and ambiguities

- None in the routine definition.
