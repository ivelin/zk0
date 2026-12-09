# Conversion root cause — raw data → certified output (founder escalation 2026-12-09 06:50 CT)

Founder's prior: >80% of community episodes actually show task solutions. Measured conversion is far worse. Findings at the primary records (2026-12-09 ~06:55 CT):

## The data is not the problem. The judging layer is.

**Belt (segmentation sweep-3, two-leg reconciliation of record):** 575 paired segment rows → 57 CERTIFIED (both PASS, 10%) · 36 both-FAIL (6%) · **256 both-INDETERMINATE (45%)** · **226 split (39%)** — of the splits, 94 are A-PASS/B-FAIL and 128 A-INDET/B-FAIL. Leg A's first batch alone: 8 PASS / 8 FAIL / **56 INDETERMINATE of 72**. Genuine both-judge task failures are 6% — consistent with the founder's >80% prior. The ~70-point gap between "shows a solution" and "certified" is undecided and split outcomes: INDETERMINATE-heavy judging (evidence access, boundary timing, tail observability) plus splits defaulting to not-certified.

**Tier-2 corpus panel queue:** 93 verdicts → 64 CERTIFIED (69%) · 26 NOT CERTIFIED · 1 split/disputed · 2 indeterminate. Of the 26, read at their own disposition lines:
- SPLIT — NOT CERTIFIED where BOTH legs recorded the task completing (block ep411 W3, block ep453 A1, eye ep1639 A1, eye ep1798 A1/A3, cable spec03 A1, cable spec20/21 A2/A3 class): the splits sit on the terminal-gripper and post-release-tail limbs; the 2026-12-06 reconciliation executed a recorded policy that entries "follow each package's completed Leg B" — i.e. splits defaulted to the FAIL side, and Leg B is the Grok seat carrying the founder's grain-of-salt caveat (audit 2026-12-23). The founder's own tiebreaks on this exact limb (eye spec00 V1, 2026-12-05 14:42 CT; V3) both went CERTIFIED.
- Gate S-0 front-camera splits (tool ep885 A1/A3, ep885.texvar1 A1): both legs agree the task completes on top+wrist; the texvar1 scene's front camera frames an empty dark backdrop — a scene render defect with its remedy already written in the verdicts (camfix re-render; precedent block spec05 texvar1-camfix1). The fix was never executed.
- Never judged on the merits (ring rv06 A3, tool ep885.texvar1 A3): a judge environment's execution-risk check barred processing; panels incomplete. The remedy is proven — tool ep622 A2 went INDETERMINATE → re-seat → CERTIFIED → entry #69 by exactly this route. These two were never re-run.
- Genuine both-leg failures are the small remainder (cable spec09 class: hint ending open-in-place, no retreat — a real solver/scene problem).

**The "lately" collapse is a stoppage on top of the friction:** zero corpus entries since 2026-12-07 (last #67–#69) — corpus-build coordinator chair empty, EXTEND_NEEDED unconsumed 23+ cycles, judge Pool A walled until 2026-12-12. Intake and prep continued; certification output stopped, so the visible conversion ratio fell to ~0 regardless of panel rates.

## Fixes ordered 2026-12-09
1. Re-run the two never-judged packages (ring.spec.rv06__A3, tool.twin.ep885.texvar1__A3) via the processing-permitted re-seat route (ep622 precedent).
2. Camfix re-render of the tool ep885 texvar1 scene front camera (order delivered to the live real-to-sim build seat), then re-panel ep885.texvar1__A1 whole.
3. Belt INDETERMINATE mass (256 both-INDET rows): re-judge with evidence packages that carry the full context the first pass lacked — the lane is to file the INDET-cause breakdown from the sweep-3 verdict files as the first step, so the re-judge fixes the actual evidence gap rather than re-rolling the same dice.
4. FOUNDER DECISION (one): the completion-agreed splits — adjudicate by founder tiebreak (his V1/V3 precedent) or order independent re-panels. The split-default-to-Leg-B reconciliation policy is a certification rule; changing or overriding it is founder-domain.
