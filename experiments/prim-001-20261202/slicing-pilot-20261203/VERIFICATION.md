# VERIFICATION — PRIM-001 slicing pilot, independent re-check

**Verifier:** separate-context subagent, 2026-12-03. Builder's docs were treated as claims; every check below was re-derived from the raw package files, the frame file, or my own re-runs. No criteria were invented: gate/count criteria are the package's own (STEP0_SCOPING gate as stated in INDEX.md), and clip alignment is my own pixel measurement (mean absolute difference, MAD, on extracted PNGs — re-encode noise in this package measured ≈0.8–2.1, a different scene moment measured ≥6.5).

**Note on the brief's own numbers:** four frame/time figures in my verification brief did not match the raw record or the package docs (ring "2406–2433", ring long span "380–2511", eye release "starts at 29.2 s", ring seg-4 start "380/20 = 19.0 s"). I checked the raw values instead and report both where they differ (§3c, §5). These are brief discrepancies, not package errors.

---

## 1. Counts — **CONFIRMED**

Recounted from `work/segments_final.json` (gate strings normalised: `KEEP` and `KEEP (transport)` → kept; `EXCLUDE` → excluded; `UNVERIFIABLE` → unverifiable):

| package | total | kept | excluded | unverifiable |
|---|---|---|---|---|
| block.twin.ep411.texvar2 | 4 | 4 | 0 | 0 |
| block.spec.spec03.texvar1 | 3 | 1 | 0 | 2 |
| eye.twin.ep1643.placevar1 | 4 | 2 | 0 | 2 |
| eye.spec.spec00.texvar1 | 5 | 5 | 0 | 0 |
| tool.twin.ep885 | 3 | 2 | 0 | 1 |
| tool.spec.spec06 | 4 | 2 | 0 | 2 |
| ring.twin.ep31.brave3 | 12 | 10 | 2 | 0 |
| ring.spec.s1_spec01.wave3 | 6 | 6 | 0 | 0 |
| cable.spec.spec17.brave3 | 13 | 4 | 0 | 9 |
| cable.spec.spec19 | 13 | 13 | 0 | 0 |
| **all** | **67** | **49** | **2** | **16** |

Per-family recount (block 7 = 5/0/2; eye 9 = 7/0/2; tool 7 = 4/0/3; ring 18 = 16/2/0; cable 26 = 17/0/9) matches INDEX.md's per-pick table and per-family yield table exactly.

## 2. Draw — **CONFIRMED**

Re-ran the documented procedure from scratch in a scratch directory (`random.Random(20261203)`; frame `primitive-length-20261202/measure_out.json`, 103 packages; cells family block→eye→tool→ring→cable, twin before spec, candidates sorted; redraw from the same cell's trajectory-carrying packages on the same stream when the first draw's tier is `none`):

- Re-run `draw.json` is **identical** to the package's `work/draw.json` — all 10 picks, all 4 substitutions (block.twin.ep453→ep411.texvar2, block.spec.spec02→spec03.texvar1, eye.twin.ep1639.texvar1b→ep1643.placevar1, tool.spec.spec08.placevar1→spec06), and the full log.
- Cable: the frame contains 22 cable packages, **all spec, zero twin** — the "no certified cable twin" claim and the flagged second-spec substitute (`cable.spec.spec17.brave3`) reproduce.
- Hashes: all 10 picks' trajectory files exist and their sha256 values match SELECTION.md / draw.json exactly (verified per file).

## 3. Boundary re-derivation from raw files

### 3a. eye.spec.spec00.texvar1 — grasp CONFIRMED; lift-off 259 **DISAGREED (detector artifact)**

Source: `zk0-corpus-20261201/export/tasks/eye/spec/spec00-texvar1/replay/certified_parent_replay.json`, frames keyed by their `frame` field (the frames list contains a duplicated frame-0 entry; keying by list position shifts everything by one — the slicer's frame-keyed mapping is the correct one).

- Grasp: `grasp_events[0] = {frame: 256, type: grasp_contact_true, closedness: 0.7393}`; `attached` is True from frame 256 through 583. **Grasp frame 256 confirmed.**
- Lift detector: pre-grasp z window (frames 0–255) has median 0.10210, min 0.10209, max 0.10211 — a rest band of **2×10⁻⁵ m**. Threshold = 0.10212. z at frame 259 = 0.10233, so the detector does fire at 259 as recorded.
- But the lift is **not real at 259**: at frame 259 the object's `obj_static_contacts` is still `['platform_top']`, and platform contact persists (with one empty frame at 257) through **frame 281**. z rises only 0.00023 m by 259 and plateaus at ≈0.10267 (≈0.6 mm above rest) through ~frame 281; the sustained rise begins at frame 282 (z 0.10275 → 0.10316 at 285 → 0.11005 at 294; max 0.16233 at frame 352).
- **Judgement: the 3-frame "lift" segment (256–259, 0.15 s) is a detector artifact** — a 0.23 mm z jitter crossing a 0.02 mm rest band while the object is still resting on its support. The segment's end-state predicate ("object clear of its support, held in the gripper") is **not held at frame 259**; support contact actually ends at frame 282. The doc's own note flags the tight band; the gate verdict KEEP for seg 2 does not survive this re-derivation. The defensible lift boundary on this record is ≈ frame 282, not 259.

### 3b. block.twin.ep411.texvar2 — release frame 460 **CONFIRMED**

Source: `…/block/twin/ep411-texvar2/replay/certified_parent_replay.json`. `grasp_events` = grasp at 283, release at 460. `attached`: True at frame 459, **False at frame 460** (attached run 283–459). Object z from frame 460 to the record end (frame 500) is a single constant value, **0.04499** — at rest after release, exactly as the gate reason states.

### 3c. ring.twin.ep31.brave3 — flicker episodes **CONFIRMED in substance; brief's frame numbers DISAGREED**

Source: `ring-solve-20261130/grid-popos-wedge-20261201/ep31-brave3-package/candidate/telemetry.json` (6,149 rows; row index = `f` field; dt ≈ 0.020 s) — the raw telemetry, not an npz (traj.npz carries qpos/ctrl only).

- Raw `jaw_ring_pairs > 0` runs reproduce the doc's `contact_runs_raw` **exactly**: [318,342], [361,373], [376,2493], [2497,2500], [2502,2540], [3585,5775].
- First EXCLUDED episode (doc seg 2, **318–342**, not 319–342 as my brief stated; jaw value at row 318 is already 55): jaw contact present on every row; ring z range 0.0159983–0.0160032 (≈5 µm of motion — the ring never moves); `ring_peg_pairs` = 0 on every row (in fact the first nonzero ring-peg row in the whole record is 5777). No lift, no place. A touch, as gated.
- Second EXCLUDED episode (doc seg 7, **2512–2540**, the post-release tail of the [2497,2540] run after the gripper-open crossing at 2512): jaw contact present on every row 2512–2540; `ring_peg_pairs` = 0 throughout; ring z returns to ≈0.01599 by row 2600 (rest height, not on the peg). No lift/place evidence. As gated.
- My brief's second span "2406–2433" is **not an episode at all**: rows 2406–2433 sit inside the long [376,2493] run (jaw pairs 78–79, ring z ≈0.02086, peg 0). Contact is present there, but it is mid-carry, not a flicker episode.
- Long contact span: the raw contiguous run is **376–2493** (zero jaw-zero rows inside it), followed by zero rows 2494–2496 and 2501 separating [2497,2500] and [2502,2540]. The brief's "380–2511" is contact-covered except exactly 4 zero rows (2494, 2495, 2496, 2501) — sustained contact in substance, but it is not one raw run, and the doc's seg-4 span (361–2493, merging [361,373] + [376,2493] across a 2-row gap) is the accurate description.

### 3d. cable.spec.spec19 retreat contact — **CONFIRMED**

Source: `…/cable/spec/spec19/replay/replay_verification.json` (identical values in `replay_verification_legA.json`). `per_phase_census.retreat.frac_any_jaw_cable = 0.959` over 12,600 substeps; `retreat_contact_tail = {retreat_substeps: 12600, contact_substeps: 12089, last_contact_substep: 12088, contact_free_tail_substeps: 511}`. The 'retreat' phase does carry jaw-cable contact for most of its span, exactly as claimed. (LegB's census file carries no `frac_any_jaw_cable` field — null — so the claim rests on the main + LegA censuses, which agree.)

### 3e. tool.twin.ep885 coverage — **CONFIRMED**

Source: `…/tool/twin/ep885/replay/attempt10_replay.json` + `trajectory/candidate_attempt10.npz`. The replay's `frames` list has 759 entries spanning frame **0–757** (max frame field 757); the trajectory `gt` has **990** frames; `grasp_events` contains exactly one event (grasp_contact_true at 285) — **no release event anywhere in the record**. Matches the doc and segments_final.json (`n_replay_frames 759, replay_frame_max 757, release []`). The final ~233 frames are indeed unsliceable from the package. (Minor: the replay's own `n_frames` field says 990 — the trajectory length, not the frame-record length; the package doc's "covers frames 0–757 of 990" is the correct reading.)

### 3f. cable.spec.spec17.brave3 vs spec19 — **CONFIRMED**

Both `trajectory/distilled_traj.npz` files (1,002 frames each):

- `seg_bounds` arrays are **identical** (all 13 phases, all boundaries) and `frame_phase` arrays are identical.
- `gt` trajectories **differ**: channels 0–4 differ at 983–1,002 of 1,002 frames (max abs diffs 34.3 / 54.1 / 45.7 / 31.8 / 80.3); channel 5 (gripper) is identical at every frame — the shared template extends to the gripper channel, a point the package notes do not make.
- Spot-checked boundary frames: 42 (close start) gt17 = [−6.34, −39.91, 60.16, 60.33, −79.49, 67.99] vs gt19 = [6.03, 0.48, 32.66, 85.28, −1.74, 67.99]; 246 (steer start) and 832 (release start) likewise differ in channels 0–4 and agree in channel 5.

## 4. Wording consistency — **DISAGREED (violations found)**

Read from all 10 solution docs' wording + predicate columns (the canonical-language standard is the one INDEX.md itself states: verb + generic referent + observable end-state predicate). The non-cable docs are largely consistent; the violations:

1. **Cable referent breaks the shared canonical form.** All other families use the generic referent "the object" ("lift the object", "release the object", "retreat from the object"). Both cable docs use "the cable" for the same motions ("lift the cable", "release the cable", "retreat from the cable", "move to the cable", "carry the cable to the next clip"). "Cable" is arguably the family's own task referent, but identical motions then carry different canonical wording across families — the opposite of one shared primitive language.
2. **Extra dataset-specific referents in cable columns:** "the clip" / "the clips" / "the peg" appear in wording and predicates ("seat the cable at the clip", "load the cable into the clip", "clear the cable past the peg", "cable resting in the clips", "carry the cable to the next clip"). No other family's columns name task furniture. (No instance names like 'carton' or 'mug' appear in any wording/predicate column — 'carton' appears once, in eye spec00's notes prose only.)
3. **Merged spans worded as pure releases (block, both picks).** Block seg 3 (block.twin.ep411.texvar2) and seg 2 (block.spec.spec03.texvar1) are phase `carry-release` — the doc notes admit the span merges carry + place + release — yet the wording column says simply "release the object", identical to the pure release segments in eye/ring. Different motions, identical wording; the merge is visible only in the phase column and notes. The Tier-G merged spans and ring contact-held spans, by contrast, carry their merge in the wording itself ("grasp, carry and release the object (merged span)").
4. **Ring contact-held wording covers unlike motions.** "Hold the object in the jaws" labels both the EXCLUDED 0.48 s / 0.56 s touch episodes (no lift, no place — §3c) and the KEEP 42.64 s / 43.52 s spans that each contain a full carry + place. Same wording for a touch and for a carry; the wording also understates the long spans' content.
5. **Cable seg 13 wording has no referent:** "hold position (tail)" — verb + "position", no object referent; predicate "no contact; trajectory settled". It also reuses "hold" in a third sense (cf. ring "hold the object in the jaws", tool "hold the object (no release recorded)").
6. **segments_final.json does not contain the docs' cable language.** In `work/segments_final.json`, both cable picks carry the raw author phase names as their `wording` ('close', 'feed', 'establish', 'load-in', 'clear-peg', 'lift', 'steer', 'release', 'retreat', 'tail', …) and **empty `end_state_predicate` fields** — the canonical cable wording/predicates in the docs exist only in the doc-generation layer, not in the segment data the package says the docs were generated from. As data, the cable entries violate the canonical form outright (single-word labels, no predicate).

Non-violations worth recording: within the non-cable families, identical phases get identical wording and predicates across picks (reach-and-grasp, lift, release, retreat, merged Tier-G spans all match verbatim); eye spec00 seg 2's predicate failure is a boundary problem (§3a), not a wording problem.

## 5. Clip spot-checks — **CONFIRMED (all three modes align at their documented starts)**

Method: extracted frame 0 of each clip and source-multiview frames at candidate times with ffmpeg; compared by pixel MAD (my measurement; same-moment pairs ≈0.8–2.1, different moments ≥6.5) and read the eye frame visually.

- **exact — cable.spec.spec19, release seg 11:** clip `clips/cable.spec.spec19/seg11_release.mp4` frame 0 vs source multiview at **41.6 s** (the segment table's release start, frames 832–839 × 0.05 s): **MAD 1.08 — same scene moment.** (My brief's "1237×0.05 = 61.85 s" figure is a substep index, not a video time; the table's 41.6 s is the correct start and it aligns.) Source probe: 1,002 frames at 20 fps = the trajectory length, consistent with the `exact` mapping claim.
- **photoreal+20tail — eye.spec.spec00.texvar1, release seg 4:** the segment table gives release as frames 523–584, **26.15–29.2 s** — 29.2 s is its *end* (and seg 5 retreat's start), not its start as my brief phrased it. Clip `seg04_release.mp4` frame 0 vs source at **26.15 s: MAD 0.87 — aligned**; vs source at 29.2 s: MAD 21.31 (different moment, as expected). Cross-check: `seg05_retreat.mp4` frame 0 vs source at 29.2 s: MAD 0.78 — aligned. Visual read of the 26.15 s source frame: gripper still holding the blue block, lowered into the clear container at the target — the set-down point that starts the release segment; no visible offset.
- **samples20 — ring.twin.ep31.brave3, seg 4 (contact-held):** the doc/manifest start is sample **361** → 361/20 = **18.05 s** (manifest span 18.05–124.7), not 380/20 = 19.0 s as my brief stated. Clip `seg04_contact-held.mp4` frame 0 vs source at **18.05 s: MAD 2.15 — best match** (17.55 s → 8.44; 17.8 s → 7.14; 18.3 s → 6.50; 18.55 s → 8.31; 19.0 s → 11.32). The clip starts at its documented 18.05 s; had it started at 19.0 s it would be ~0.95 s (19 video frames) late — it does not.

No misalignment found in any of the three modes.

---

## Overall verdict

**The package's counts, draw, hashes, and clip mappings are confirmed; two substantive corrections are required** — the eye spec00 lift segment (§3a) and the wording layer (§4). Everything else checked reproduced from the raw records, including the cable retreat-contact finding, the tool ep885 coverage gap, the cable shared-template finding, and both ring flicker exclusions.

### Corrections the package needs

1. **eye.spec.spec00.texvar1 seg 2 (lift, frames 256–259, KEEP): re-boundary or re-gate.** On the raw replay the object remains in `platform_top` contact through frame 281 and z rises only ≈0.6 mm before the sustained rise from frame 282. The 259 lift-off is an artifact of the detector's 2×10⁻⁵ m rest band. The lift segment's end-state predicate is not held at 259; either move the lift boundary to ≈282 or mark seg 2 UNVERIFIABLE/EXCLUDE with the reason stated. (Knock-on: seg 3 carry's start and durations shift accordingly.)
2. **Wording (§4):** (a) decide one referent convention and apply it to cable — generic "the object" like every other family, or a stated family-referent exception in INDEX.md; (b) remove or justify the extra task-furniture referents ("clip", "peg") in cable wording/predicates; (c) word the block carry-release spans as merged in the wording column (as the Tier-G spans already do), not as pure "release the object"; (d) differentiate ring touch episodes from long contact-held carry spans in wording, or state the shared-label convention explicitly; (e) give cable seg 13 ("hold position (tail)") a referent-bearing wording.
3. **segments_final.json cable entries:** populate `wording` and `end_state_predicate` with the canonical language the docs print (currently raw phase names and empty predicates), so the data file and the docs agree.
4. **Minor, optional:** note in the cable comparison that the gripper channel (gt channel 5) is also identical between spec17.brave3 and spec19, not just the phase boundaries (§3f); and in tool.twin.ep885's doc, note the replay file's own `n_frames` field reads 990 while its frame records end at 757 (§3e), to pre-empt a reader's confusion.

### Could-not-check

Nothing in the assigned checks was uncheckable. Two scope notes: the ring telemetry lives in `telemetry.json` (not an npz — traj.npz holds qpos/ctrl only), and the cable retreat claim rests on the main + LegA census files, LegB's census lacking the field (§3d).
