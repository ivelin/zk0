# Playbook update plan — 2026-12-09

## Dated entry — 2026-12-09 13:50 CT — founder correction

Governing source: founder correction, 2026-12-09 13:50 CT. This entry
supersedes any packs-based Floor 2 efficiency formula. The packs figure
is a labelled coverage companion. Closure discipline (A7) is part of
the same correction.

Floor 2 efficiency = **PASS ÷ (PASS + FAIL) at the episode level**,
the same logic as Floor 1, over closures dated in the period.

- A certified Floor 1 episode counts only when Floor 2 has fully
  processed it and closed it with a disposition.
- **PASS** = the episode ended with all 20 certified segmented sim
  solution packs (10 twins + 10 specs, including the 8+2 split slots).
- **FAIL** = processing completed under the standard protocol and the
  episode did not end with the full 20.
- Episodes queued, in production, or awaiting panels are excluded from
  both sides. Undecided is not a failure.
- Every certified episode owes 20 packs (10 twins + 10 spec scenes;
  the base twin is #1 of its 10; each certified episode carries at
  least 2 camera views). There is no record-only carve-out.
  "Record-only" names a sim-corpus segment population, not Floor 1
  episodes (founder correction, 2026-12-09 13:37 CT).
- A pack counts only with both a certified end-to-end solution and a
  certified segmented solution (segments individually verified and the
  whole plan verified, independent expert panel).
- **packs ÷ (20 × certified episodes)** is coverage, labelled "share
  of total obligation fulfilled". It is never the efficiency headline.
- The definition file
  `~/workspace/research_notes/floor2-sustainability-20261209/FLOOR2_EFFICIENCY_DEFINITION.md`
  is the canonical home and is flagged for this same correction. The
  counting ledger is `PACKS_LEDGER.md` in that folder. This playbook
  does not copy a superseded packs-based efficiency formula.
- **Closure discipline (A7).** An episode that has entered processing
  must close — PASS, or FAIL with reason class quality rejection /
  infeasible to standard / process failure after the full retry
  protocol — inside the processing window recorded for its batch in
  the packs ledger. Episodes may not sit in "in production"
  indefinitely to protect the rate. The ledger carries
  entered-processing date and disposition date. The routine QC step
  flags any episode past its window without a closure as a defect.
  Undecided episodes never enter the efficiency figure.

Decider: the founder. Last verified: not yet independently verified
(recorded 2026-12-09; the builder does not certify this entry).

The processing-window lines in this entry are amended by the time box
ruling, 2026-12-09 13:55 CT, in the next entry. The text above remains
the record of the 13:50 CT correction.

## Dated entry — 2026-12-09 13:55 CT — founder ruling (time box)

Governing source: founder ruling, 2026-12-09 13:55 CT. This entry
sits alongside the 13:50 CT correction above and amends the closure
discipline stated there (A7). Where the two disagree, this ruling
governs. The 13:50 CT text stays in place as the record of that
correction.

The lines this ruling supersedes in the 13:50 CT closure paragraph:

- The processing window recorded for the batch.
- The ledger field pair, entered-processing date and disposition
  date, as the complete field list.
- A miss of the window left only as a routine-QC defect, with no
  FAIL recorded at the deadline.

**Time box.** Every Data Floor episode input is time-boxed from the
moment Floor 2 starts processing it. It must close PASS within 24
hours of processing start, or it closes FAIL.

- The clock is wall-clock. It does not pause for panel waits,
  capacity, batching, or repairs.
- A FAIL at the deadline carries reason class "time-box expiry",
  unless the episode already closed FAIL earlier under another
  recorded reason class.
- The packs ledger records, for every episode, the processing-start
  timestamp, the deadline (start + 24 hours), and the closure
  timestamp.
- Admission control: the floor starts only as many episodes as it
  can finish inside the box. Unstarted inputs are backlog (the
  coverage companion), never efficiency.
- No pause or extend mechanism exists in the procedure.

The 13:50 CT PASS definition stays operative. The three reason
classes (quality rejection, infeasible to standard, process failure
after the full retry protocol) stay operative for a close inside the
box. Undecided episodes still never enter the efficiency figure. At
the deadline an episode that is not yet PASS is decided: FAIL, reason
class "time-box expiry", unless it already closed FAIL under one of
those three classes. A PASS counts only when the closure timestamp is
at or before the deadline.

Written into Floor 2 `blueprint.md` and `key-metrics.md` under
Closure discipline. The 13:50 CT record in each file stays visible
and is marked superseded where this ruling disagrees. The same
window is restated in Floor 2 `onboarding.md` (parked-in-production
trap) and in `loops/routine-quality-control-loop.md` (closure-window
check). Those restatements keep the 13:50 CT sentence and mark it
superseded by this ruling. The quality-control loop still does not
write the disposition. The coordinator does.

Decider: the founder. Last verified: not yet independently verified
(recorded 2026-12-09; the builder does not certify this entry).

## Branch check

- Branch: `docs/factory-playbook-sustainability-20261209` (matches the
  brief).
- HEAD at start: `fa7517e` "Reconcile UNBLOCK implemented state into
  the playbook". Ahead of `origin/main` by 5 commits. `main` was not
  touched.
- Untracked at start: `PLAYBOOK_UPDATE_BRIEF_20261209.md` only. That
  file is the task brief, not another lane's edits. It is not part of
  the playbook change set and is not committed.
- No push. No pull request.

## Homes chosen

- **B11 definitions live in procedures.** Home:
  `factory-playbook/factory/rules/DEFINITIONS-LIVE-IN-SOPS.md`.
  Binding metric requirements are rules. The factory blueprint gets
  a pointer only, so the statement is findable where workers start,
  without a second copy of the rule.
- **§C provenance and decision-trace standard.** Home:
  `factory-playbook/factory/rules/PROVENANCE-AND-DECISION-TRACE.md`.
  Same reason: a binding standard belongs in a rule file the lint
  checks. The blueprint points at it. Record homes are stated in the
  rule.
- **Provenance block applied to entries added or touched.** Fields:
  ruling date, decider, source. Metrics also carry formula, counting
  source, period semantics, and last-verified. Corrections are dated
  notes naming the governing source.

## Change set

### New files

1. `factory-playbook/floors/floor-2-real-to-sim/rules/TWIN-STANDARD.md`
   (A2). Photorealism supporting signal about 40 dB peak
   signal-to-noise ratio against held-out views only; no held-out
   views means the 40 dB claim is forbidden; certification gate is a
   blind expert panel plus physics validation. State `ruled`,
   implementation `none` (the rule text is the record; no separate
   in-repo carrier exists yet — same pattern as
   `LOCAL-DISKS-ARE-CACHE`).
2. `factory-playbook/floors/floor-2-real-to-sim/rules/TRAIN-EVAL-SPLIT.md`
   (A4). Per episode, twins 8 train + 2 eval and spec scenes 8 train
   + 2 eval. Slots 9–10 preassigned in the packs ledger before
   generation. Replacement inherits the slot. Eval sealed at
   certification. No retroactive reclassification. Contributors
   without physical robots enter through spec-scene training slots.
3. `factory-playbook/floors/floor-2-real-to-sim/rules/BATCH-GROUPING.md`
   (A5). Numbered procedure: group by contributor + task + workbench
   fingerprint verified from the data; shared artifacts once per
   batch; variations from observed deltas; leave-one-out tests;
   sibling trajectories are plan seeds; reuse earns no pack credit;
   per-pack provenance fields. Owner: Floor 2 lane coordinator.
   Named file: the packs ledger.
4. `factory-playbook/factory/rules/SESSION-PERSISTENCE.md` (B7).
   Founder ruling 2026-12-09 13:36 CT. No long-lasting session or
   process on the Muse VM. Fleet boxes (DGX, popos!, NUC, Mac) under
   a persistent account with reboot-surviving supervision. Watchdog
   procedure: ensure script, durable schedule, init-level
   supervision, silent when healthy, relaunch + verify + log on
   dead-with-work. Worked example: Floor 1 drain migration to the
   NUC, 2026-12-09. Boundary with the 2026-11-18 no-boot-services
   clause stated, not a silent repeal.
5. `factory-playbook/factory/procedures/standing-chains-and-markers.md`
   (B9). General pattern. Marker contract fields: producer, consumer,
   max-age/escalation. Registry path
   `~/workspace/sop-registry/markers/`. Worked examples: QC step 2D
   (scene-fix return, tier-2 panel re-panels the package whole) and
   QC step 2E (`UNPROMOTED_CERTIFIED`, coordinator filing the
   reconciliation promotes per belt procedure section 4, QC is
   guarantor). Section 4 is cited as ruled; its steps are not
   invented here because the belt procedure text is not in this
   worktree.
6. `factory-playbook/factory/rules/DEFINITIONS-LIVE-IN-SOPS.md` (B11).
   Founder ruling 2026-12-09 11:31 CT. Every metric carries formula,
   counting source (named file), and period semantics. A metric
   missing one of the three is a defect.
7. `factory-playbook/factory/rules/PROVENANCE-AND-DECISION-TRACE.md`
   (§C). Provenance block, last-verified, dated corrections, record
   homes. Worked example: the record-only correction, 2026-12-09
   13:37 CT.

### Edited files

8. `factory-playbook/floors/floor-2-real-to-sim/key-metrics.md`
   (A1, A3, A6, A7, §C). Headline efficiency, display rule and
   companions, coverage label, packs-ledger maintenance step, closure
   discipline, dated corrections 13:37 CT and 13:50 CT, pointer to
   the definition file flagged for the same correction. Existing
   metrics 1–4 kept. One reporting-rules bullet adds their period
   semantics. Charter metric gets a dated note that the obligation
   is the 20 preassigned slots.
9. `factory-playbook/floors/floor-2-real-to-sim/blueprint.md`
   (A5, A6, A7). Batch-grouping section, packs ledger as the only
   counting source for the efficiency figure, closure procedure.
   Charter section gets the dated obligation note. Formula details
   point at `key-metrics.md` and are restated where the closure
   dispositions must be readable on their own.
10. `factory-playbook/floors/floor-2-real-to-sim/onboarding.md`.
    Read order gains the three new rules. One known trap: an episode
    left in production to protect the rate.
11. `factory-playbook/floors/floor-2-real-to-sim/handover.md`.
    Training delivery is training-slot packs. Eval-slot packs are
    sealed and are not a Floor 3 training delivery.
12. `factory-playbook/factory/rules/LOCAL-DISKS-ARE-CACHE.md` and
    `factory-playbook/floors/floor-1-data-sourcing/rules/TRANCHE-BOUNDARY-PUBLISH-AND-CLEAR.md`
    (B8). See the B8 check below. Name Hugging Face on the publish
    step. Do not rewrite the sequence.
13. `factory-playbook/factory/rules/UNBLOCK.md` and
    `factory-playbook/escalation/unblocking-and-escalation.md`
    (B10). See the B10 check below. Add the stoppage-only sentence
    and the "remedy dispatched with its outcome" element where the
    pair does not already say them.
14. `factory-playbook/loops/routine-quality-control-loop.md`.
    Quality-gate bullets for the Floor 2 closure-window defect and
    for standing steps 2D and 2E, pointing at the new procedure.
    The brief places those steps in the QC routine; the loop
    blueprint is where that routine is specified.
15. `factory-playbook/factory/procedures/safety-end-to-end.md` and
    `factory-playbook/loops/README.md`. Dated boundary note so the
    2026-11-18 no-boot-services clause and the 2026-12-09 session
    rule are both visible. The later ruling is not applied by
    deleting the earlier clause.
16. `factory-playbook/factory/blueprint.md`. Pointers to
    `SESSION-PERSISTENCE`, `DEFINITIONS-LIVE-IN-SOPS`, and
    `PROVENANCE-AND-DECISION-TRACE`. Record homes stay in the
    provenance rule.
17. `factory-playbook/README.md`. Tree map: factory rule count 19 →
    22 after the three new factory rules; name
    `standing-chains-and-markers.md` under `procedures/` (that
    directory is enumerated child-by-child). Floor rule files stay
    under the collective `floors/` line.

### Not edited, on purpose

- `PLAYBOOK_UPDATE_BRIEF_20261209.md` stays untracked.
- Floors 1, 3, 4, 5, and 6 key-metrics files are not rewritten.
  Gaps are flagged under B11.
- `SCORED-CLASSES` is not changed. The record-only correction is
  about the Floor 2 pack obligation. Evaluation scoring of
  record-only segments stays as that rule already states.
- Belt procedure section 4 is not written out. It is not in this
  worktree.

## B8 check — tranche boundary and local disks

Read before editing:

- `LOCAL-DISKS-ARE-CACHE.md` already lists the order merge → publish
  → verify at the source → clear local bulk, states that local copies
  are cache, and states that a sole copy is never evicted
  (verification precedes eviction).
- `TRANCHE-BOUNDARY-PUBLISH-AND-CLEAR.md` already lists the same four
  steps, the sole-copy ban, and "verification precedes eviction,
  always".

Gap: neither file names Hugging Face. They say "canonical remote
store" and "public dataset hub" / "public LeRobot dataset collection".
The ruling text to confirm says publish to Hugging Face and that
Hugging Face is canonical for large blobs.

Disposition: patch the publish step in both files to name Hugging
Face. No other change to the sequence.

## B10 check — unblock and reporting doctrine

Read before editing. Together the two files already state:

- A second report of the same blocker without a remedy attempt or a
  panel record is a named violation (`UNBLOCK.md`, the one-report
  rule).
- Re-reports carry an unblock record: remedy attempted, panel record,
  or lawful escalation (`UNBLOCK.md`).
- Coordinators are never bypassed. Remedies are fix, fire, or replace
  through the coordinator's own channel with a full state handoff
  (`unblocking-and-escalation.md` rung 2, and `UNBLOCK.md` via the
  no-bypass rule).

Gaps:

- Neither file says a stoppage-only report is a defect and never a
  deliverable.
- The unblock record says "remedy attempted" and does not require the
  outcome of a dispatched remedy.

Disposition: patch those two gaps in both files so either document
shows the doctrine. Do not restate the coordinator ladder.

## Page-stat search (A3)

Searched the playbook tree for "segments reaching a verdict" and for
page-tile / efficiency-headline wording. The superseded figure is not
in the tree. Nothing to delete. The new display rule in Floor 2
`key-metrics.md` is the page-tile spec: episode-level efficiency is
the headline; coverage is a labelled companion. Belt-state counts
stay as an operational metric and are not the page headline.

## B11 metric audit — fix or flag

Fixed in this update (formula, counting source, period):

- Floor 2 episode-level efficiency.
- Floor 2 coverage companion and the other page-tile companions.
- Floor 2 closure-window defect (a QC check, not a rate).
- Floor 2 metrics 1–4: period semantics added in the reporting rules
  (cumulative at reporting time for 1, 2, and 4; point-in-time for
  3). Formulas were already in "How it is computed".

Flagged, not rewritten (counting source is described, not a named
file, or the period is missing). Inventing filenames would falsify
the record.

| Metric home | Gap |
|---|---|
| Floor 1 `key-metrics.md` — data hours ingested; certified hours | Formula and period (day, and Monday–Sunday week) are present. Counting source is "per-episode fetch records", "source dataset frame records", and "the corpus entry log", not a named file. The brief's definition directory is `~/workspace/research_notes/floor1-metrics-20261209/` (`UPDATE_PROCEDURE.md`, `MEASUREMENT_SPEC.md`). Those paths are not yet written into the Floor 1 file. |
| Floor 2 metrics 1–4 | Formula present. Period added in this update. Named file still absent: scene library, panel records, and belt state records have no filename in the rulings. Efficiency's named file is the packs ledger only. |
| Floor 3 `key-metrics.md` — runs, checkpoint integrity, smoke coverage, comparison validity, skeleton items | Computation and a source phrase are present. No named file. No period semantics except "per period" on the runs metric, with the window undefined. |
| Floor 4 `key-metrics.md` — readouts, holdout integrity, scored-class separation, repetition counts, chained-run pass rate, skeleton items | Computation and a source phrase are present. No named file. No period semantics. |
| Floor 5 `key-metrics.md` — chained whole-task rate and the operational metrics | Computation present. Source is "run records" / traces, not a named file. No period semantics. The 80% bar cites founder ruling 2026-12-02. |
| Floor 6 `key-metrics.md` — audit coverage, drift findings, correction rate, utilisation, seal integrity, Floor 1 ledger | Computation present. Sources are ledgers named by role ("drift audit ledger", "launch ledgers", "seal registry"), not file paths. Period is "per cycle" for audit coverage and a census window for utilisation; the other metrics do not state a window. |

## Gate results

- Before `2d259ff` (Floor 2 chapter): `check_all.sh` equivalent passed.
  `rule_lint` OK, 37 rule files. `check_links` OK, 17 relative links.
  `check_readme_tree` OK, 29 named paths, 91 files. `brief_lint` 0
  files checked, 0 failures. The tree has no Constraints section, so
  the directory run of `brief_lint` checks nothing and exits 0.
- Before `342b7c6` (factory-wide chapters): `check_all.sh` passed.
  `rule_lint` OK, 39 rule files. `check_links` OK, 19 relative links.
  `check_readme_tree` OK, 30 named paths, 94 files. `brief_lint` 0
  files, 0 failures.
- Before `9cbca4f` (provenance standard) and again on the tree after
  that commit: `check_all.sh` passed. `rule_lint` OK, 40 rule files.
  `check_links` OK, 19 relative links. `check_readme_tree` OK, 30
  named paths, 95 files. `brief_lint` 0 files, 0 failures.
- Final line: `check_all: ALL CHECKS PASS`. Not pushed.

## Commits

- `2d259ff8e3c6005fe9298e185d60c722fd1f8739` Record Floor 2 efficiency, twin, split, and batch rulings
- `342b7c6485c7f641e8a3becbfddfb2800c949474` Record factory session, chain, and unblock rulings
- `9cbca4fa81418f8a337dca67baaf6c901cd57a14` Add the provenance and decision-trace standard
- `3131227941d3c97a183f2ddb91a126f22abe74b3` Record the 2026-12-09 playbook update plan and builder report

No push.

## BUILDER REPORT

Builder only. This report does not certify the change. The
Verification section is left for an independent verifier.

### Files changed

- `factory-playbook/floors/floor-2-real-to-sim/rules/TWIN-STANDARD.md` — new rule: held-out PSNR supporting signal and blind-panel-plus-physics gate.
- `factory-playbook/floors/floor-2-real-to-sim/rules/TRAIN-EVAL-SPLIT.md` — new rule: preassigned 8+2 slots, sealed eval, no retroactive reclassification.
- `factory-playbook/floors/floor-2-real-to-sim/rules/BATCH-GROUPING.md` — new rule: verified workbench batches, observed deltas, no credit for reuse.
- `factory-playbook/floors/floor-2-real-to-sim/key-metrics.md` — episode-level efficiency, display rule, coverage companion, packs-ledger maintenance, closure discipline, dated corrections 13:37 CT and 13:50 CT.
- `factory-playbook/floors/floor-2-real-to-sim/blueprint.md` — obligation note, batch grouping, packs ledger, closure procedure.
- `factory-playbook/floors/floor-2-real-to-sim/onboarding.md` — read order for the three new rules, plus the parked-in-production trap.
- `factory-playbook/floors/floor-2-real-to-sim/handover.md` — training-slot delivery only; eval slots sealed.
- `factory-playbook/factory/rules/SESSION-PERSISTENCE.md` — new rule: Muse VM is short tasks only; fleet-box supervision and the watchdog procedure.
- `factory-playbook/factory/rules/DEFINITIONS-LIVE-IN-SOPS.md` — new rule: formula, counting source, and period on every metric.
- `factory-playbook/factory/rules/PROVENANCE-AND-DECISION-TRACE.md` — new rule: provenance block, dated corrections, record homes.
- `factory-playbook/factory/procedures/standing-chains-and-markers.md` — new procedure: marker contracts, QC steps 2D and 2E.
- `factory-playbook/factory/rules/LOCAL-DISKS-ARE-CACHE.md` — publish step names Hugging Face.
- `factory-playbook/floors/floor-1-data-sourcing/rules/TRANCHE-BOUNDARY-PUBLISH-AND-CLEAR.md` — publish step names Hugging Face.
- `factory-playbook/factory/rules/UNBLOCK.md` — stoppage-only report is a defect; remedy record includes outcome.
- `factory-playbook/escalation/unblocking-and-escalation.md` — same two sentences, so the manual states them too.
- `factory-playbook/loops/routine-quality-control-loop.md` — closure-window defect and steps 2D and 2E.
- `factory-playbook/factory/procedures/safety-end-to-end.md` — dated boundary between no-boot-services and session persistence.
- `factory-playbook/loops/README.md` — same boundary, one sentence.
- `factory-playbook/factory/blueprint.md` — pointers to the session, definitions, and provenance rules.
- `factory-playbook/README.md` — tree map: 22 factory rules; standing-chains procedure named.
- `PLAYBOOK_UPDATE_PLAN_20261209.md` — this plan and this report.

### Commits

- `2d259ff8e3c6005fe9298e185d60c722fd1f8739` Record Floor 2 efficiency, twin, split, and batch rulings
- `342b7c6485c7f641e8a3becbfddfb2800c949474` Record factory session, chain, and unblock rulings
- `9cbca4fa81418f8a337dca67baaf6c901cd57a14` Add the provenance and decision-trace standard
- `3131227941d3c97a183f2ddb91a126f22abe74b3` Record the 2026-12-09 playbook update plan and builder report

### Gate-suite result

`factory-playbook/tools/check_all.sh` on the tree after `9cbca4f`:
ALL CHECKS PASS. `rule_lint` 40 rule files. `brief_lint` 0 files, 0
failures. `check_links` 19 relative links, none broken.
`check_readme_tree` 30 named paths, 95 files accounted for.

### Branch state

- Branch: `docs/factory-playbook-sustainability-20261209`.
- Not `main`. Not pushed. No pull request opened.
- Ahead of `origin/main` by 9 commits at `3131227` (5 pre-existing,
  plus the three content commits, plus the plan-file commit). The
  commit that inserts this hash does not change the playbook.
- Untracked and left untracked: `PLAYBOOK_UPDATE_BRIEF_20261209.md`
  (the task brief). It is not playbook content.

### What could not be written as procedure, and why

- Belt procedure section 4 was not copied into the playbook. The
  ruling says the `UNPROMOTED_CERTIFIED` consumer performs the
  promotion per that section. The section text is not in this
  worktree (the SOP registry is on the Muse VM). Step 2E names the
  consumer, the guarantor, and the check, and points at the
  segmentation belt loop as the published belt manual. It does not
  invent section 4's steps.
- QC steps 2A, 2B, 2C, 2F, and 2G are not in the playbook. The ruling
  named 2D and 2E. `UNBLOCK` already named 2H. The missing letters
  were not filled in.
- Floor 1 and Floors 3–6 metrics, and Floor 2 metrics 1–4, still lack
  a ruled filename for their counting source (and, on Floors 3–6, a
  full period). Those gaps are listed in the B11 table above. No
  filename was invented. Floor 1's definition directory from the
  brief was not written into the Floor 1 file; that edit was not in
  the content list, and the gap is flagged rather than guessed.
- The external definition file
  `~/workspace/research_notes/floor2-sustainability-20261209/FLOOR2_EFFICIENCY_DEFINITION.md`
  was not edited. It is not on this box. The playbook flags it for
  the 13:50 CT correction and does not copy a packs-based efficiency
  formula.
- "Last verified" on every new entry is "not yet independently
  verified". The builder does not certify. No verifier role was
  available in this session to sign the field.
- When PASS + FAIL is 0, the efficiency line is reported unmeasured,
  reason "no closures dated in the period". That edge is the existing
  Floor 2 rule that an unsupported metric is unmeasured and never
  estimated. It is not a separate founder number.
- Coverage is stated as cumulative ("share of total obligation
  fulfilled"). The ruling defines the formula and does not also call
  it a period rate. The period-scoped pack counts are the separate
  companions.

## Amendment build record — time box, 2026-12-09 13:55 CT

Builder only. This record does not certify the change. The
Verification section below is left empty for an independent verifier.

### Content commit

- `44de10a2fdcc3ec2af9271102dfcd684974617dd` Record the Floor 2 time box on episode closure

Files in that commit:

- `factory-playbook/floors/floor-2-real-to-sim/blueprint.md` — time box under Closure discipline; the 13:50 CT record stays and is marked where the ruling supersedes it.
- `factory-playbook/floors/floor-2-real-to-sim/key-metrics.md` — same closure amendment, plus the dated ruling at the top and the added FAIL reason class on the headline metric.
- `factory-playbook/floors/floor-2-real-to-sim/onboarding.md` — parked-in-production trap keeps the batch-window sentence and marks it superseded by the time box.
- `factory-playbook/loops/routine-quality-control-loop.md` — closure-window bullet kept; time box bullet governs the deadline, the ledger fields, and the flag. The loop still does not write the disposition.
- `PLAYBOOK_UPDATE_PLAN_20261209.md` — dated founder ruling entry, 2026-12-09 13:55 CT, alongside the 13:50 CT correction. This build record is not in that commit.

### Gate result

`factory-playbook/tools/check_all.sh` on the tree at `44de10a`:

- `rule_lint` OK, 40 rule files.
- `brief_lint` 0 files, 0 failures.
- `check_links` OK, 19 relative links, none broken.
- `check_readme_tree` OK, 30 named paths, 95 files.
- Final line: `check_all: ALL CHECKS PASS`.

The same suite was run again on the working tree that contains this
section, before the recording commit. Result: `check_all: ALL CHECKS
PASS`, with the same four counts.

### Recording commit

The commit that adds this section records the content hash and the
gate result. It does not change `factory-playbook/`. Its own hash is
not written in this file.

No push. Branch remains
`docs/factory-playbook-sustainability-20261209`. Not `main`.

## Verification

