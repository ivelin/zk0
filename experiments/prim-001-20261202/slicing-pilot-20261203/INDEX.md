# PRIM-001 — PRIMITIVE-SLICING PILOT (founder review package)

**Order:** founder, 2026-12-03 ~07:38 CT — pilot the slicing on ~10 certified solutions before expanding to all 103; the founder inspects every sliced solution for smoothness, correctness, and primitive wording.
**Scope:** analysis only. No training, no re-solving, no trajectory editing. Fumbled segments are excluded and listed, never smoothed (arm-realism rule).

## Method in one paragraph
Each picked solution is segmented at contact-event boundaries read from its own telemetry (recorded replay events / recorded phase labels / jaw-contact telemetry / gripper crossings — one primary channel per package, the measure_v3 discipline). A segment is the adopted primitive unit only if it carries one contact-state transition ending in a stable, verifiable state. Labels use the canonical primitive language (verb + generic referent + observable end-state predicate). The segment-quality gate (STEP0_SCOPING) is applied on its three evidence criteria — contact transition occurred, end-state predicate held, single contact attempt. Duration and backtracking are REPORTED against the measured corpus distributions (phase median 2.5 s; per-class medians in each table) — the record asserts no numeric cut for either, so neither is judged here. Full method + criteria provenance: `../STEP0_SCOPING.md` (gate), `../../primitive-length-20261202/SYNTHESIS.md` (unit + distributions).

## The 10 solutions

| family / cell | package | tier | segments | kept | excluded | unverifiable | doc |
|---|---|---|---|---|---|---|---|
| block / twin (subst.) | `block.twin.ep411.texvar2` | R | 4 | 4 | 0 | 0 | [solutions/block.twin.ep411.texvar2.md](solutions/block.twin.ep411.texvar2.md) |
| block / spec (subst.) | `block.spec.spec03.texvar1` | R | 3 | 1 | 0 | 2 | [solutions/block.spec.spec03.texvar1.md](solutions/block.spec.spec03.texvar1.md) |
| eye / twin (subst.) | `eye.twin.ep1643.placevar1` | G | 4 | 2 | 0 | 2 | [solutions/eye.twin.ep1643.placevar1.md](solutions/eye.twin.ep1643.placevar1.md) |
| eye / spec | `eye.spec.spec00.texvar1` | R | 4 | 4 | 0 | 0 | [solutions/eye.spec.spec00.texvar1.md](solutions/eye.spec.spec00.texvar1.md) |
| tool / twin | `tool.twin.ep885` | R | 3 | 2 | 0 | 1 | [solutions/tool.twin.ep885.md](solutions/tool.twin.ep885.md) |
| tool / spec (subst.) | `tool.spec.spec06` | G | 4 | 2 | 0 | 2 | [solutions/tool.spec.spec06.md](solutions/tool.spec.spec06.md) |
| ring / twin | `ring.twin.ep31.brave3` | E | 12 | 10 | 2 | 0 | [solutions/ring.twin.ep31.brave3.md](solutions/ring.twin.ep31.brave3.md) |
| ring / spec | `ring.spec.s1_spec01.wave3` | E | 6 | 6 | 0 | 0 | [solutions/ring.spec.s1_spec01.wave3.md](solutions/ring.spec.s1_spec01.wave3.md) |
| cable / twin (subst.) | `cable.spec.spec17.brave3` | P | 13 | 4 | 0 | 9 | [solutions/cable.spec.spec17.brave3.md](solutions/cable.spec.spec17.brave3.md) |
| cable / spec | `cable.spec.spec19` | P | 13 | 13 | 0 | 0 | [solutions/cable.spec.spec19.md](solutions/cable.spec.spec19.md) |

## Gate yield per family

| family | segments | kept | excluded | unverifiable |
|---|---|---|---|---|
| block | 7 | 5 | 0 | 2 |
| eye | 8 | 6 | 0 | 2 |
| tool | 7 | 4 | 0 | 3 |
| ring | 18 | 16 | 2 | 0 |
| cable | 26 | 17 | 0 | 9 |
| **all** | **66** | **48** | **2** | **16** |

"Kept" includes pure-transport spans (approach/retreat), which the S0-f classification counts as legitimate no-contact atoms, not gate passes of contact primitives. Contact-bearing keeps are the grasp/lift/carry/release/contact spans marked KEEP in each solution doc.

## Findings the founder should see first

1. **Cable has no certified twin.** All 22 certified cable packages are spec; the cable twin slot is a flagged second spec draw. (SELECTION.md)
2. **4 of the 10 first draws carried no trajectory at all** (block ep453, block spec02, eye ep1639.texvar1b, tool spec08.placevar1) — corpus-wide, 19 of 103 certified packages have no trajectory in their package. Slicing can only start where telemetry exists; the expansion plan inherits this gap.
3. **Telemetry richness decides slice quality.** Tier R/P/E picks slice into atoms the gate can judge. The two Tier G picks (eye placevar1, tool spec06) record no object/contact channel in the trajectory, so grasp+carry+release collapse into single merged spans and every contact segment is UNVERIFIABLE — not failed, unjudgeable from the record.
4. **Ring contact flickers.** The jaw-ring channel shows brief contact episodes (0.48 s, 0.56 s) around the grasps of ep31 — sliced as their own spans and gate-excluded as touches. A Tier-2 segmenter needs an explicit contact-episode convention; that is a spec decision, flagged, not invented here.
5. **Cable author phases are not contact-free where their names suggest.** spec19's census records jaw-cable contact through most of its 'retreat' phase. And the two cable picks share a phase segmentation identical to the frame while their joint trajectories differ — the distilled segmentation behaves as a shared template; whether its boundaries fit each trajectory is checkable in the per-phase gripper-event columns.
6. **tool ep885's package is incomplete for slicing:** its replay record covers frames 0–757 of 990 and records no release; the final 34.3 s cannot be sliced or verified from the package.
7. **block spec03's package records events without an object channel** — grasp and release are on record, end-states are not checkable; both contact spans are UNVERIFIABLE-END. Its approach span also runs 55.85 s of the 101.2 s trajectory.

## Clips — what exists and the mapping evidence

- Clips are cut from the lanes' own multiview renders (the combined top/front/wrist strip as rendered). Per-camera files sit beside the photoreal-lane renders and are named in each solution doc. No clip is presented as a camera set it is not.
- **exact** (cable ×2, ring wave3, eye hedge): render frame count equals the trajectory frame count at 20 fps — video seconds are trajectory seconds.
- **photoreal+20tail** (block ep411.texvar2, block spec03.texvar1, eye spec00.texvar1): renders run at 20 fps with exactly +20 frames vs the trajectory and motion present from frame 0 (framemd5 probe) — read as trajectory + a 20-frame tail; cuts are start-aligned. The verifier spot-checked this mode at the eye spec00 release/retreat boundary by pixel comparison — aligned (VERIFICATION.md §5).
- **samples20** (ring ep31): the multiview carries exactly 6149 frames = the telemetry sample count in a 20 fps container (slow-motion render); clips are cut at sample/20 video-seconds.
- **No render located** for tool ep885 and tool spec06 — their solution docs say so plainly; no substitute footage is used.

## Verifier corrections applied (2026-12-03, after VERIFICATION.md)

The separate-context verifier confirmed the counts, the draw, all hashes, and all three clip-mapping modes, and required two substantive corrections — both applied (work/corrections.py; pre-correction data kept as work/segments_final_pre-verification.json):
1. **eye spec00 lift boundary 259 → 282.** The 259 lift-off was a detector artifact (2×10⁻⁵ m z rest band; platform contact persists through frame 281 on the raw replay). The grasp segment now extends to 282 and lift+carry is one merged span — segment counts above are the corrected ones (66 total).
2. **Wording layer.** One referent convention for every family — generic "the object" (cable included); task-furniture referents (clip/peg) removed from cable wording and predicates; block carry-release spans worded as merged; ring touch episodes worded as touches, distinct from the long contact-held spans; the cable tail given a referent-bearing wording; and the canonical language now lives in the segment data itself, not only in these docs.
Full verdicts, including the verifier's disagreements with its own brief's figures, are in VERIFICATION.md.

## Files

- [SELECTION.md](SELECTION.md) — seed, draw, provenance, hashes, substitutions.
- `solutions/<package>.md` — per-solution segment tables, gate reasons, clips, notes.
- `clips/<package>/segNN_*.mp4` — per-segment clips where a render exists.
- [VERIFICATION.md](VERIFICATION.md) — the separate-context verifier's re-check (boundaries + wording), disagreements included.
- `work/` — the draw, slicer, gate and clip scripts + raw/final segment JSON (reproducibility).

