---
id: BATCHED-APPROVALS
kind: ruling
state: ruled
source: founder-ruling
source_ref: founder ruling, 2026-11-18; brief gate added 2026-11-20
scope: [brief-writing, job-launch]
owner: main agent
implementation: none
operative: Plan the full change set first, then execute it in the fewest possible calls under one consolidated approval for the whole job — GitHub work carries one decision per job.
---

# Batched approvals

Plan the full change set first, then execute it in the fewest possible
calls under one consolidated approval for the whole job — one scripted
batch per step, never one call per file. Multi-file operations (Drive
moves/uploads, repo pushes, board updates) run batched; per-file approval
cards are a failure mode, not a workflow.

- Choose the most efficient sound path from knowledge of the environment:
  bulk or repeated document edits happen in the local mirror tree and sync
  via rclone; the Drive connector is not banned and may be used when it is
  genuinely the efficient option (reads, one-offs, or direct shared-folder
  access if available).
- If a task would surface repeated per-file cards, stop and re-plan it
  before proceeding.
- **Brief gate (2026-11-20):** every job brief states
  `expected approval asks: N`, its batch plan, and that reads are
  restricted to the allowlist, before the job starts.
- **GitHub approvals** consolidate into one decision per job (push + PR
  create, and merge too when the founder approves merging in the same
  brief). Never layer a chat decision card on top of a connector approval
  for a step the brief already covers. Report results once, at the end.
