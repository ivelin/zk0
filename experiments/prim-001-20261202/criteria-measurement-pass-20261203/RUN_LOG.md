# Criteria measurement pass — run log (workstream_progress_log)

Job: derive from the CERTIFIED corpus's existing records — (1) contact-free tail
lengths after release, (2) contact-episode duration distribution (flicker/sustained
boundary), (3) post-completion contact onsets (fail-after-complete window).
Founder commission 2026-12-03 ~13:37 CT. Measurement only: no training, no
solving, no judging. Candidates go to the founder; this job sets NO thresholds.

## Steps
- 2026-12-03 19:37 UTC — job dir created; skills read (workstream_progress_log,
  computer_access); source records read: slicing-pilot INDEX/SELECTION,
  primitive-length measure_v3.py + measure_out.json (103-package census),
  founder-eye EXPERT_2_PHYSICS.md (quantity definitions: tail = last jaw-object
  contact -> stream end; release = start of sustained aperture-opening ending
  the final grasp; post-completion catch = episode onset after release marker;
  flicker boundary must come from measured episode-duration distributions).
- 2026-12-03 ~19:40 UTC — corpus located ON THIS VM:
  /home/hatch/workspace/zk0-corpus-20261201/export (71 packages) + corpus
  increment manifests (32). Spot checks: cable spec19 replay_verification.json
  carries per_phase_census + retreat_contact_tail (exact in-stream tail);
  block R-tier replays carry per-frame frames[] (attached, obj_pos,
  grip_min_m) + grasp_events (grasp_contact_true / release).
- IN PROGRESS — Phase 1: corpus-wide channel survey + per-package inventory.
- 2026-12-03 ~19:52 UTC — PHASE 1 COMPLETE: corpus-wide channel survey (142
  distinct JSON signatures) + per-package inventory (work/inventory.json).
  Denominators: Q1 tails measurable for 33 packages / 17 parent groups
  (ring 20/4, cable 13/13); Q2 episodes at substep res for 19 ring packages
  (4 groups), frame res for 8 cable, phase-bounded for 5 cable; block/eye/tool
  (60 pkgs) carry NO jaw-contact series — tails/episodes/catches underivable
  from existing records (named in PHASE1_INVENTORY.md §5 with the measurement
  that would close it). Method fixed in PHASE1_INVENTORY.md §4 BEFORE
  extraction. -> PHASE1_INVENTORY.md
- IN PROGRESS — Phase 2: extraction per format family.

## 2026-12-03 ~13:56–14:05 CT — Phase 2 extraction, aggregation, report

- Extractor ran over all 103 packages: 57 extracted with evidence, 0 failures. Two defects found and fixed during validation (recorded here because they change reads): (a) gripper-release derivation walked through flat servo plateaus to index 0 — fixed to walk back only while the previous sample is still in transit; (b) cable census phase order is ALPHABETICAL in the dict, not stream order — stream order now from npz `frame_phase` first-appearance where present (spec13/17 carry none → phase-level claims dropped for those two, tails unaffected). A release-marker VALIDATION rule was added (grasp episode must straddle the marker or end within [−0.5, +5] s): ep31 parent + spec03 markers rejected and their onsets left unclassified.
- Validation highlights: ring census tail reads vs lane-recorded tails 17/17 exact; spec19 pacing cross-check 0.2555 s vs recorded ≈0.26 s; ring census channel = any of census cols 1: > 0 (fixed+moving jaw geoms).
- Aggregation per PHASE1 §4 (group representatives; raw + bridged episodes; gap scan with the stated rule; tail percentiles; onset delays). REPORT.md written; summary entry appended to the lane PROGRESS_LOG.md.

**Status: COMPLETE.** Candidates await founder ratification; nothing in this pass sets a threshold.
