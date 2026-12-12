# Loop Blueprint: Edge-Shift Capability Review Loop

## Purpose

Every three weeks, look at how model capability has moved at every tier and recommend how to shift more of the workload toward the edge — Navigator and Driver on board the robot — while the cloud keeps the Planner for a while. Each tier gets a recommendation (shift, hold, or probe-first) tied to recorded evidence; the review changes no assignment itself. Serves the three-tier architecture's standing Navigator and Driver bet.

## Ownership

The oversight runtime runs this loop. The main runtime's role is to supply inputs on request — the architecture decision record, the harness case library, and the current model roster evidence — and to receive the filed record. The executing runtime chooses its own long-running mechanism for the loop, in its own native terms — this blueprint prescribes the routine, its cadence, its inputs and outputs, and its done conditions, never the mechanism.

## Trigger and cadence

- Every three weeks (504 hours).
- One review at a time, covering the period since the last review.

## Inputs

- The decision record for the architecture (the named decisions in the factory's decisions file), the Navigator and Driver section of the solution-finding harness skill, and the assessment log shared with the Navigator and Driver assessment loop.
- The harness case library, and the current model roster evidence — under the model-age rule: only models first released within the last three months, or substantively updated within three months, are candidates.
- Architecture currency, per the founder's ruling of record: the architecture is Planner, Navigator, Driver. There is no separate checker role — the check function lives inside the Navigator as its fast gear (reflexive on-plan and off-track monitoring) alongside its deliberative gear (confirm and replan). Older records naming a checker are read as describing that fast gear.

## State it persists (and where)

- The review, appended to the shared assessment log as its own dated entry, with the watermark updated so the next review starts where this one ended.

## Checkpoint and resume procedure

- The review proceeds tier by tier — Driver, Navigator, Planner and the Navigator's fast gear, harness fit — and each tier's assessment is written before the next begins.
- **Kill-and-resume expectation:** a killed review resumes at the first tier with no entry in the log for this cycle; the watermark advances only when the full review is filed.

## Sandbox bounds

- The review recommends only: it changes no assignment, ruling, or board state. Recommendations go to the founder; the bet is scored in the Wednesday review rhythm by the bet board assessment loop.
- Capability claims require direct measurement. Vendor claims are never evidence.

## Quality gate

The review assesses, from recorded evidence only: (1) Driver tier — can a more capable local model now hold longer or more complex subgoals than the current driver, per the granularity-probe cases; (2) Navigator tier — is any local reasoning model now credible as an on-board, real-time navigator, from cases and probes rather than vendor claims; (3) Planner tier and the Navigator's fast gear — any capability movement that changes the assignments; (4) harness fit — what harness fine-tuning the current models now warrant. Where evidence is missing, the recommendation is the probe that would produce it — never the shift itself.

## Escalation exits

- The report to the zk0 chat is the escalation: a compact report with a recommendation per tier, each tied to its recorded evidence, for the founder's decision.

## Records it writes

- The dated review entry in the shared assessment log, and the updated watermark.
- The compact report to the zk0 chat.

## Gaps and ambiguities

- This loop and the Navigator and Driver assessment loop share one assessment log and watermark home; each loop's entries are named for their own routine so the shared record stays readable.
