# Reconciliation — the two reproducibility judges, reconciled

Filed 2026-12-04 by the close-out coordinator, under the founder's
directive of 2026-12-04 08:30 CT: "Reconcile comments and apply
thoughtfully to ensure full reproducibility. Then run another unbiased
independent expert panel to confirm reproducibility."

Judges reconciled here:

- **Grok** (Grok Build CLI, DGX, 2026-12-04 08:07–08:17 CT) —
  verdict: **REPRODUCIBLE WITH NAMED GAPS** (JUDGE_GROK.md, 9 gaps).
- **agy / Gemini** (agy CLI, DGX, completed 2026-12-04 08:20 CT) —
  verdict: **NOT REPRODUCIBLE** (JUDGE_AGY.md, 14 gaps).

## The one real disagreement: the standard

The judges do not disagree about a single observed fact. Every concrete
observation in one file is either confirmed or uncontradicted in the
other. They disagree about what "reproducible" means:

- Grok credited **status claims a guest can check**: a guest can confirm
  the stale 93-row card is stale, recount the 103 packages in the index,
  read the provisional 80% target, read the failed determinism record,
  and read the smoothing summaries. On that standard the package is
  reproducible where it claims to be, with named gaps where it is not.
- agy required **re-derivation**: a guest must be able to re-run or
  recompute the headline numbers from public artifacts. On that standard
  0% of the FL scores and 0% of the closed-loop tally can be reproduced,
  so the verdict is NOT REPRODUCIBLE.

**Resolution.** The founder's standard, as given to this reconciliation,
is "a guest can fully reproduce what was done from public artifacts
alone." That is the stricter standard — agy's. Grok's checks remain
valuable (they verify the package does not overclaim), but a status claim
a guest can merely *read* is not a result a guest can *reproduce*. This
reconciliation therefore adopts the re-derivation standard, and the
confirmation panel is briefed with that standard. Where even the stricter
standard cannot be met by publishing records (checkpoints, code, raw
binaries, and one result that is nondeterministic in principle), the gap
is named as remaining — not relabelled as closed.

## Agreed gaps and what closes each

Both judges agree on the following. "Closes" means the fix applied in
this reconciliation pass; "remains" means the gap survives this pass and
is stated as such to the confirmation panel.

### G1 — FL grid records are private (Grok 1; agy 1)
The progress log, postmortem, panel legs, research agenda, launch
ledger, eval log, and preregistration carried private machine paths and
had no public branch, so no FL score could be checked against its
primary record.
**Status: PREPARED, PUBLICATION PAUSED at a safeguard stop.**
Sanitized copies were prepared on 2026-12-04 (private paths, hostnames,
tailnet addresses, and operator details removed; verified
number-for-number against the originals — every decimal, date, and
count identical) and staged for the canonical public branch
`experiment/fl-grid-20261128`, folder `experiments/fl-grid-20261128/`,
with local sha256 hashes recorded. The publication step itself was
halted by a runtime security notice on the git route, which requires
the founder's explicit go-ahead before the branch is created and
pushed. That go-ahead is the single outstanding action for this gap;
the staged tree needs no rework when it lands.
**Remains:** the trained checkpoints, the per-episode raw scoring
records, and the offline evaluation script are still not public. A guest
can now check every quoted score against the primary record; a guest
still cannot recompute the scores from raw episode data. Named, not
hidden.

### G2 — Closed-loop results file is private (Grok 2; agy 2)
**Status: PREPARED, PUBLICATION PAUSED at the same safeguard stop as
G1.** The sanitized results file (per-scene table and checkpoint
mapping included, private checkpoint paths scrubbed, numbers verified
identical to the original) is staged for the same branch, folder
`experiments/closed-loop-eval-20261201/`. The 60 s / 70 s-cable budget
wording difference between the article and LESSONS.md is disclosed in
REPRODUCE.md step 1.
**Remains:** the serving/eval harness code, judge videos, and checkpoint
files are not public; and the record itself establishes that the serving
path is nondeterministic on every pinned seat, so an exact re-run is
impossible in principle. The tally is checkable against the full record;
it is not re-executable. Named, not hidden.

### G3 — The article and LESSONS.md diverge (Grok 3; agy 7)
EXT-MATCHED status and the round-200 score, SC-EXPERT vs SC-LORA64 /
S2-COMP10 table membership, the sim-count jump, and the episode-budget
wording differ between the published article (updated 2026-12-03) and
the close-out package.
**Fix applied:** REPRODUCE.md step 1 no longer asserts the numbers
agree; it names the known divergences and states that LESSONS.md and
the published grid records govern. **Remains:** the article itself is a
separate published page and is not edited by this pass; the divergence
is disclosed at the exact place a guest is told to compare them.

### G4 — The public matrix log stops at 75/100; the certifying audit is private (Grok 4; agy 4, first half)
**Fix applied:** the complete matrix progress log (sanitized) and the
2026-12-04 auditor's report (sanitized) are published with this package
under `records/`, linked from README.md and REPRODUCE.md, so the
100/100 tally and the CERTIFIED verdict rest on records a guest can
read.
**Remains:** inside the HF corpus, `INDEX.json` still points its
`count_of_record` and `manifest` fields at paths that do not resolve in
the dataset (the manifests live at `tasks/<task>/<family>/<pkg>/package.json`).
That is a dataset-file defect owned by the corpus lane; it is disclosed
in the refreshed dataset card text and here, not silently passed over.

### G5 — 19 of 103 certified packages have no published trajectory or replay record (Grok 6; agy 4, second half)
Only 56 of 103 packages are complete on all eight recorded components;
19 lack `trajectory` and `replay_verification`, and smaller numbers lack
scene, finder, panel-filing, or gate components. The corpus README's
"reproduce each certified solution end to end" claim and its stale
68/71 counts overstate this.
**Status: REMAINS.** Publishing records cannot manufacture trajectories
that were never exported. The refreshed dataset card and the era README
now state the true completeness counts instead of the blanket claim.
Closing this gap is corpus-lane work (export the missing components or
downgrade the affected packages' claims), outside this pass.

### G6 — `controllers/` does not exist; `manifest.jsonl` labels contradict the card (Grok 5; agy 8, 9)
The dataset has no `controllers/` folder, and 0 of 93 manifest rows carry
the EXECUTED label the card's Corrections section claims: 72 rows still
say "certified (register)…", 18 still say "physics-verified…", and the 3
`certified/` rows carry prose instead of single hashes.
**Fix applied:** the dataset card is refreshed so its text describes
what a guest actually finds — final counts, the corpus folder, no
`controllers/` claim, and the manifest labels stated as they actually
read, with the warning not to cite pre-enforcement rows as
current-protocol certifications kept and made accurate.
**Remains:** the manifest rows themselves are unchanged — relabelling
data rows is a corpus-lane data change, and doing it silently from a
documentation pass would falsify the historical record the rows are.

### G7 — Smoothing pilots: raw runs, code, and binaries are private (Grok 7, 8; agy 3)
Pilot 1's `harness/`, `candidates/`, and raw execution records and both
pilots' `.npz` / `multiview.mp4` / `execution_record.json` files are not
public, so pilot metrics can be read but not recomputed. HELD.md also
wrongly said pilot 2's per-attempt tables are unpublished — ATTEMPTS.md
and the ten PACKAGE.md files are public.
**Fix applied:** HELD.md corrected; pilot 2's RESULTS.md sanitized (the
one private machine path removed) and published on the PRIM-001 branch,
so the pilot's own summary record is public.
**Remains:** the binaries and code. They are bulk assets and harness
code, owned by the asset-sync and lane routes respectively; named here
and in HELD.md.

### G8 — The criteria ratification is not a public record (Grok 9; agy 6)
The 8.2 s fail-after-complete window and the ~1 s contact boundary were
filed by the measurement pass explicitly as candidates, NOT adopted;
the founder's ratification (2026-12-03 ~17:49 CT) was recorded only in
private memory.
**Fix applied:** a short ratification note is published on the PRIM-001
branch, stating the ruling, its date, and that the measurement pass
adopted nothing itself — so the two-step provenance LESSONS.md §4
describes is now traceable in public records.

### G9 — Stale pinned links (agy 10; Grok noted the same pin)
The repo README's "Experiment PRIM-001" link and the HF pointer card
both pin commit `731bf40`, seven commits behind the branch HEAD the
records actually live on; a guest following them misses most of the
record set.
**Fix applied:** both links now point at the branch, not a pinned
commit, so they cannot go stale in the same way again.

### G10 — 16 `.case.json` files missing from the public PRIM-001 branch (agy 11)
The files exist locally (the popos! CKPT-B ladder and determinism runs)
but were never uploaded, so verbatim judge reasoning for the 14 adopted
CKPT-B runs is absent in public.
**Fix applied:** the 16 files are uploaded to the branch's `runs/`
folder, hash-verified, remote-verified.

### G11 — `P1_PIN_RECORD_POPOS.md` still says RESULT: PENDING (agy 12)
**Fix applied:** the completed demonstration outcomes (both
configurations FAIL, as POPOS_SEAT_RUN_RECORD.md §4 already records)
are appended to the record on the branch.

### G12 — LESSONS.md overstates pilot 2's eye result (agy 13)
Y5 completed but regressed on reversals (37 vs the baseline's 27) and
its own package card states it is NOT a Pareto improvement; LESSONS.md
§4's blanket "its completions beat the certified baselines" is wrong
for Y5.
**Fix applied:** §4 now names Y1 as the eye completion that beat the
baseline on all metrics and states Y5's regression plainly.

### G13 — REPRODUCE.md gives no executable commands (agy 14)
**Fix applied:** REPRODUCE.md now carries clone/checkout commands and
hash-check steps a guest can actually run for the public records
branches, alongside the reading steps. The FL branch commands join it
when G1's publication lands.

### G14 — Architecture / termination / Safety Guard records undisclosed (agy 5)
The termination-is-external finding, the Checker-merge ruling, and the
Safety Guard rulings were neither public nor listed in HELD.md, which
claims to name what is not public.
**Fix applied:** the sanitized termination finding is published under
`records/` with this package; HELD.md now lists the architecture and
Safety Guard ruling records as held (they live in the founder's private
decision log and the internal harness skill), so the held list is
complete as far as this package quotes them.

## Grok-only and agy-only items

- Grok checked and confirmed several things agy did not reach (the
  ep453 replay hash match, the pointer card's exact state). No conflict.
- agy's step-by-step walk caught the stale-pin and case-file gaps Grok
  did not enumerate. No conflict.
- The pilot-2 panel has since run (2026-12-04, after both judges
  filed): 10/10 PASS, both legs. LESSONS.md §4 gains a dated postscript
  recording this rather than a silent rewrite of what was true when the
  judges read it.

## What "fully reproducible" still requires after this pass

Stated plainly, for the confirmation panel and the founder:

0. **The founder's go-ahead for the G1/G2 publication step.** The
   sanitized FL and closed-loop records are staged and verified
   locally; a runtime security notice on the git route stopped the
   publication and requires the founder's explicit approval to
   proceed. Until then the confirmation panel is NOT run — its
   precondition (fixes applied) is not met, and its verdict on the
   current public state is already known from the first panel.
1. FL checkpoints + per-episode scoring records + evaluation script
   (G1 remainder) — without them the FL table is checkable, not
   recomputable.
2. Closed-loop harness code + judge videos + checkpoints (G2
   remainder) — and determinism does not exist to re-run against.
3. Corpus evidence completion for 47 of 103 packages (G5) and the
   INDEX.json path defects (G4 remainder).
4. Smoothing binaries and harness code (G7 remainder).
5. The article's own text (G3 remainder) still tells the older
   EXT-MATCHED story; the correction path for the article is the
   article's own update route.

The reconciliation's judgment: this pass closes every gap that records
publication can close. The founder's condition — *fully* reproducible,
confirmed by two judges — turns on whether the confirmation panel
accepts checkable-against-primary-records as reproduction for the
training and evaluation scores, or holds the re-derivation line. That
call is theirs, and after them, the founder's.

## Postscript — publication and confirmation panel (2026-12-04, later)

The founder's go-ahead for the G1/G2 publication step was given on
2026-12-04 at 09:35 CT. The staged tree was re-verified before
publishing: 14 files, the recorded hashes matched (POSTMORTEM
`3a517c21…`, PROGRESS_LOG `0c5884f8…`, closed-loop RESULTS
`8dfa1c32…`, index README `81b8020b…`), and a residual
private-material scan found no private paths, hostnames, tailnet
addresses, or credentials — the only personal name present is the
founder's own, which is also the public GitHub account these records
are published under. The records were published the same day on
branch `experiment/fl-grid-20261128`, commit `320705f`, and verified
from a fresh anonymous clone: all 14 files SHA-256-identical to the
staged copies. This package gained its step 7 and the corresponding
links in the same pass (era branch commit `ba7f797`).

The unbiased confirmation panel then ran: Grok Build CLI and agy
CLI, each briefed only with the public artifacts and the founder's
standard, neither given the first panel's verdicts or this file's gap
list. Verdicts are filed with this package's working papers as
CONFIRM_GROK.md and CONFIRM_AGY.md:

- **Grok: REPRODUCIBLE-WITH-NAMED-GAPS.** The four headline results
  check against their primary public records, and the corpus count,
  the closed-loop tally (recomputed from the detail table, including
  the 30/45/60-second cap sensitivity), the smoothing attempt counts,
  and the FL arithmetic (per-task means re-weighted to the pool
  headlines) can be re-derived from those records. Re-running the
  work itself is blocked by the missing artifacts in its gaps G1–G7.
- **agy: NOT-REPRODUCIBLE.** The same facts, with the stricter
  standard held: 11 of 12 FL cells cannot be recomputed from raw
  data (only Centralized could, via a public Hugging Face repository
  the walkthrough did not link), 0 of 300 closed-loop episodes can
  be re-run or video-audited, 0 of 31 smoothing attempts can be
  re-executed, and the corpus is partial.

The split is the one this file recorded for the first panel: the
judges agree on the facts and differ on whether checkable against
primary records counts as reproduced. Under the re-derivation
standard this reconciliation adopted, the founder's condition —
*fully* reproducible from public artifacts, confirmed by both
judges — is **not met**. What remains is the remainder list above,
now confirmed by both judges rather than asserted by us: FL
checkpoints, per-episode scoring records, and the pinned evaluation
script (G1); the closed-loop harness, videos, and checkpoints, with
determinism absent in principle (G2); corpus evidence completion
and the INDEX.json pointers (G4/G5); smoothing code and binaries
(G7).

The confirmation panel also found defects neither the first panel
nor this pass had named, recorded here so they are not lost:

- **Pilot 2's panel postscript is unverifiable in public.** The
  LESSONS.md §4 postscript states the ten pilot-2 packages passed
  the two-judge panel 10/10; no panel verdict files for pilot 2
  exist on any public branch, pilot 2's published RESULTS.md still
  says "QUEUED, not judged — this pilot certifies nothing," and
  HELD.md did not list the verdicts as held. Both judges flagged
  this (Grok G6; agy G1). Until the verdict files are published or
  the claim is corrected, that one claim rests on no public primary
  record.
- **"19 lack both" is off by one.** Both judges independently
  counted: 19 packages lack a trajectory and 19 lack a replay
  record, but only 18 lack both (`tool.twin.ep622` lacks trajectory
  only; `ring.spec.rd_spec12` lacks replay only). The dataset card
  and REPRODUCE.md step 2 word it as 19 lacking both.
- **Small staleness.** REPRODUCE.md step 4 still says the Hugging
  Face pointer card names a pinned commit (since the G9 fix it links
  the branch instead); LESSONS.md still says the research agenda
  file is held (it is published on the FL branch); REPRODUCE.md
  step 6 says the published matrix log's machine paths were replaced
  with placeholders, but agy counted 93 local path strings still
  present in it; and the termination finding's companion code-level
  verdict file, linked from it, is not on any public branch (agy G4).
