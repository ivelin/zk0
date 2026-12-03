# PHASE 1 — INVENTORY + DESIGN (stated before any Phase 2 numbers)

**Job:** criteria measurement pass over the certified corpus (founder commission,
2026-12-03 ~13:37 CT). Quantities: (1) contact-free tail after release,
(2) contact-episode duration distribution → flicker/sustained boundary,
(3) post-completion contact onsets → fail-after-complete window.
This document is the inventory and the derivation method. It was written and
logged before the Phase 2 extraction ran. The pass sets NO thresholds:
Phase 2 reports candidate values with their evidence; the founder ratifies.

## 1. Corpus and frame

- Frame of record: the primitive-length audit's 103 certified packages
  (`primitive-length-20261202/measure_out.json`), reconciled 2026-12-03.
- Records are on this VM: the export corpus
  `/home/hatch/workspace/zk0-corpus-20261201/export/tasks/<family>/<cell>/<item>/`
  (71 packages) plus the 32 increment packages whose manifests live in
  `research_notes/corpus-increment-20261202/manifests/` and whose package dirs
  live in the lane workspaces (ring-solve-20261130, cable-photoreal-20261201, …).
  Hugging Face `zk0bot/sim-scene-solutions` mirrors the same packages
  (103/103 verified 2026-12-03 06:20 CT); the local records are the working copy.
- Everything below is read from files the packages already carry. No replay
  was re-run; no new measurement was taken. Where a quantity is not in the
  record, this pass says so (§5) instead of reconstructing it.

## 2. What a certified package actually carries (evidence-format census)

Per-package scan of every JSON in the package's scope dirs plus every npz
(`work/inventory.json`, produced by `work/inventory.py`). The corpus is
heterogeneous — lanes and waves recorded different things:

| evidence format | where | resolution | packages |
|---|---|---|---|
| Per-substep jaw×object census npz (`census[phase,fix,mov,…]` + meta, or `jaw_any`/`jaw_ring` arrays + own timestep) | ring increment candidate dirs (+ export mirrors) | physics substep (≈1.25 ms) | 19 ring |
| Ring endstate/census summaries (`endstate_disengagement.json`, `census.json`: exact `contact_free_tail_substeps`, `release_onset_*`, per-phase jaw fractions + longest contact-free runs) | ring gates/replay dirs | substep aggregates | +1 ring (20 ring total with recorded tail) |
| Telemetry rows (`jaw_contact_substeps` or `jaw_ring_pairs` per frame, + `grip_q`) | ring candidate dirs | frame (20 Hz), substep counts per frame | 14 ring (subset of the census packages) |
| Cable per-phase census (`per_phase_census`: substeps + `frac_any_jaw_cable` per pair class per author phase; some files add longest-lapse fields) + `retreat_contact_tail` block (exact last-contact substep + contact-free tail substeps for the final phase) | cable export replay dirs | substep counts, phase-localized | 5 cable |
| Cable frame series, two variants: (a) `rows[]` with per-frame `jaw_cable_segs` {seg: substeps}, `grip_q`, segment positions; (b) `jaw_cable_segs_sub` frame map + `substep.<pair>.frames` frame lists + per-frame `grip_q` | cable export replay dirs (`my_replay.json` family) | frame (20 Hz), substep counts per frame in variant (a) | 8 cable |
| Harness replay (`frames[]`: `attached`, `obj_pos`, gripper-to-static distances; `grasp_events`: `grasp_contact_true` / `release` / rarely `jaw_contact_lost_10_frames`) | block/eye/tool (+1 cable) export replay dirs | frame (20 Hz) events + attach state | 24 |
| Gripper channel only (npz `gt`/`traj`/`qpos`/`ctrl`; no contact record of any kind) | all families | frame | 28 |
| No trajectory at all (audit tier `none`) | — | — | 18 (+1 tier X, unverifiable time base) |

Per-package channel checklist (contact series / release marker / jaw aperture /
segment boundaries) is in `work/inventory.json`:
- **Contact series**: substep census 19 · frame series 8 cable + ring telemetry ·
  phase census 5 cable · attach/events only 24 · none beyond gripper 46.
- **Release marker**: recorded `release` event 24 · census `release_onset` 19 ·
  phase label / per-frame `grip_q` 16 · derivable from gripper channel 26 · none 18.
- **Jaw aperture**: per-frame series exists wherever a gripper channel or
  `grip_q` rows exist (84 packages); a *measured* aperture (qpos) trace exists
  only in ring census packages (`qpos.npz`) and cable rows variants; elsewhere
  the channel is the commanded gripper — the distinction Expert 2 flagged.
- **Segment boundaries**: author phase labels in 13 P-tier npz + cable censuses;
  event-derived boundaries elsewhere; none for tier `none`.

## 3. Usable denominators (stated honestly, per family)

103 packages collapse to **56 parent groups** (variants share a parent
trajectory; 54 distinct motion hashes). Ring is the extreme case: 21 packages
= **4 distinct parent trajectories** (rd_spec12, rv06, s1_spec01, ep31).
All Phase 2 distributions are therefore reported at package level AND at
parent-group level (one representative per group — richest evidence wins);
the group level is the honest sample size.

| quantity | measurable packages | parent groups | families covered |
|---|---|---|---|
| Q1 contact-free tail (exact or series-derived) | 33 (ring 20, cable 13) | 17 (ring 4, cable 13) | ring, cable only |
| Q1 tail, phase-bounded only | 0 further (the 5 cable census packages all carry exact tail blocks) | — | — |
| Q2 episodes, substep resolution | 19 packages | 4 groups | ring only |
| Q2 episodes, frame resolution | 8 cable (+ ring telemetry as cross-check) | 8 | cable |
| Q2 episodes, phase-bounded intervals | 5 cable | 5 | cable |
| Q3 post-release onsets (series/census packages with a release marker) | 33 | 17 | ring, cable |
| Q3 re-grasp events only (harness packages) | 24 | ~20 | block, eye, tool, cable×1 |
| Q1–Q3 not measurable from the record | 46 packages (gripper-only 28 + no-trajectory 18) + tier X | — | block/eye/tool bulk |

**Headline gap:** for block, eye and tool — 60 of 103 packages — the certified
record contains NO jaw–object contact series at all. Their replays record
grasp/release *events* and the weld `attached` state, never contact episodes.
Contact-free tails and post-completion catches are therefore **not derivable**
for those families from existing records (§5), no matter the method.

## 4. Derivation method (fixed before extraction)

Definitions follow Expert 2 (founder-eye postmortem, items 5–8):
- **Release marker** = start of the sustained aperture-opening that ends the
  final grasp episode. Source priority: lane-recorded `release_onset`
  (ring census) → recorded `release` grasp-event → `release`-phase start
  (cable census/frame_phase) → gripper-channel derivation (start of the final
  sustained opening on the package's gripper/`grip_q` series).
- **Contact-free tail** = last jaw–object contact instant → end of the judged
  stream, in seconds on the package's own clock. Post-stream settle windows
  are excluded (they are outside the judged stream — the F1 timebase lesson);
  where a file's tail scalar's basis is ambiguous (raw-replay
  `trailing_contact_free_substeps` includes settle), it is not used.
- **Episode** = maximal run of jaw–object contact in the package's best
  series. Computed raw (no gap merging) and with 1-frame (frame series) /
  40-substep (substep series) gap bridging as a sensitivity read — Expert 2
  item 8(d) leaves the merge rule to the convention this pass informs.
- **Post-completion onset** = an episode whose onset is strictly after the
  release marker; delay = onset − release. An episode straddling the marker
  is the final grasp episode, not a catch.

Per-format extraction:
- *Ring census npz*: jaw contact per substep from the meta-declared jaw
  channels (fix+mov, or `jaw_any`/`jaw_ring` arrays in the other two formats);
  substep duration = stream seconds / total substeps on the package's own
  recorded clock; cross-check derived tail vs the lane's recorded
  `contact_free_tail_substeps` and derived release vs `release_onset_*`.
- *Ring telemetry*: contact frame = `jaw_contact_substeps > 0`
  (or `jaw_ring_pairs > 0`); frame dt from the recorded `t` column.
- *Cable frame series*: contact frame = any jaw–cable segment present that
  frame; dt = 0.05 s (20 fps pacing stated in the files); release from the
  per-frame `grip_q` opening rule.
- *Cable phase census*: phases are the localization limit. A phase with
  `frac_any_jaw_cable = 1` is contact throughout; `0` is contact-free;
  in between, contact substeps are counted but onsets/offsets inside the
  phase are unlocalized (longest-lapse fields, where present, bound the
  longest contact-free run for the both-root class only). Phase runs are
  reported as interval-valued episodes (span = upper bound, contact-substep
  total = lower bound) and are NEVER pooled with frame/substep episodes.
  Phase durations use the package's own frame_phase counts where the npz
  carries them, else the census's substeps at the file's stated pacing
  (distilled replays: 100 substeps/frame at 20 fps = 2000 substeps/s —
  verified on spec19: 511 tail substeps = 0.256 s ≈ the recorded ≈0.26 s).
- *Harness packages*: extract release frame + stream length (release-to-end
  span, reported as a span, never as a contact-free tail) and any
  post-release contact-type grasp events (`grasp_contact_true` after a
  release = a recorded re-grasp; `jaw_contact_lost_10_frames` implies an
  unrecorded onset). Attach runs are weld state, not contact episodes,
  and are not pooled as episodes.

Candidate derivation (the reading rule, fixed now):
- **Flicker/sustained candidate**: from the pooled frame+substep episode
  durations (group-representative set), examine the sorted durations and a
  log-binned histogram for structure — a gap (adjacent-duration ratio ≥ 3
  with ≥ 3 episodes on the short side, inside 0.02–5 s) or a visible
  bimodal split. If a gap exists, the candidate is its geometric midpoint.
  If no such structure exists, the report says so and presents the
  distribution and the reference points of record (ring touches 0.48/0.56 s)
  with NO candidate — a cutoff will not be manufactured.
- **Tail candidate**: from the group-representative tail distribution,
  report the full distribution; the candidate is the 10th-percentile tail
  (the value ~90% of measured certified trajectories meet or exceed),
  alongside the share of trajectories with tail = 0. Per-family reads are
  reported separately because cable's physics (F4) may not share ring's.
- **FAC-window candidate**: from post-completion onset delays where catches
  exist: the candidate must cover the observed catches, so it is read as
  the maximum observed onset delay (with the delay distribution and catch
  incidence reported). If the measurable record contains no catches, the
  window is NOT derivable from onsets and the report says what would
  measure it.

## 5. What the records cannot support (and what would)

1. **Block/eye/tool tails, episodes, catches** — no jaw-contact series
   exists in their packages. What would measure it: a contact census
   replay of the certified trajectories (the ring lane's census
   construction — qpos-driven `mj_forward` contact census per substep)
   run over the 35 trajectory-carrying block/eye/tool packages, or
   Expert 2's packaging items 1–6 applied at the next certification.
   That is a new measurement run, outside this pass's "existing records"
   commission.
2. **Cable episodes inside partial phases** — the phase census saturates
   (F3); only the 8 frame-series cable packages localize episodes.
3. **Support vs incidental contact** (Expert 2 item 8b) — needs the
   object's motion response during episodes; object series exist for
   rigid families (obj_pos) and cable segment positions in the rows
   variant, but with no contact series for rigid families there is
   nothing to classify. Not derived.
4. **Aperture as measured (not commanded)** — only ring qpos packages
   carry it; release markers elsewhere rest on commanded channels and
   recorded events.

## 6. Placement and guardrails

All computation is file analysis over records already on this VM (the
coordination box); no DGX/popos! time, no job guard needed (no shared-box
job), no training, no solving, no judging. Scripts and intermediate data:
`work/` in this job directory. Phase 2 output: `REPORT.md` in this job
directory + a summary entry in the lane PROGRESS_LOG.md.
