---
id: ONE-ASK-PER-JOB
kind: ruling
state: ruled
source: founder-ruling
source_ref: founder ruling, 2026-11-30 (one ask per job — never re-card)
scope: [brief-writing, job-launch]
owner: main agent
implementation: none
operative: A command that needs an approval card is asked once per job; a denial or timeout is a decision, not a retry prompt — stop and report once.
---

# One ask per job — never re-card

A command that needs an approval card is asked **once per job**. A denial
or a timeout is a decision, not a retry prompt: stop and report once.

- Batch file and Drive work runs through the local mirror + rclone or a
  single CLI batch, so the job carries exactly one ask; never split a
  batch into per-file calls.
- Never re-run a carded command hoping for a different answer.
- This rule is the companion of BATCHED-APPROVALS: batching is what makes
  one ask per job possible, and one ask per job is what makes batching
  non-negotiable.
