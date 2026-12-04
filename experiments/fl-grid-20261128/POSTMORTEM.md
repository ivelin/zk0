# FL-GRID-20261128 — POSTMORTEM (panel-consolidated; grid closed 2026-12-03 23:49 CT)

**REPLACEMENT NOTE (2026-12-04 ~00:2x CT):** This file replaces the single-author compilation
filed earlier on 2026-12-03. Per the founder's correction (2026-12-03 23:53 CT), important
postmortems go through a panel of experts first. This version is consolidated from three
independent legs, each briefed ONLY with the five raw records (PROGRESS_LOG.md,
LAUNCH_LEDGER.md, PREREGISTRATION.md, EXT_EVAL_LOG.md, closed-loop RESULTS.md) — never with
each other's conclusions or with the earlier draft:

- **Leg A — agy CLI (DGX):** `postmortem-panel-20261203/LEG_A_AGY.md` (+ addendum)
- **Leg B — Grok Build CLI (DGX, advisory consultation):** `postmortem-panel-20261203/LEG_B_GROK.md` (+ addendum)
- **Leg C — Muse, fresh separate context:** `postmortem-panel-20261203/LEG_C_MUSE.md` (+ addendum)

Consensus is stated as consensus. **Disagreements between legs are surfaced explicitly in §7
and never averaged away.** Every figure traces to a field in the five records as read by the
legs; items no leg could verify at source are flagged in §9. An earlier, separate panel
(`<workspace>/research_notes/fl-grid-postmortem-panel-20261203/`, 2026-12-03) reconciled
individual claims pre-close; this panel was briefed independently of it.

---

## 1. Outcome vs plan

**Registered question (PREREGISTRATION §1):** under zk0's realistic federation — five clients,
each holding exactly one task's data — can a federated configuration be found that matches or
beats centralized pooled training of the same shared model on the same certified data?

**Panel consensus — no registered verdict is available.** The registration (§7.3) reads a
verdict only from confirmed finalists (top-2 cells × seeds 1000/1001 × judged T2). That
confirmation never ran. Of the four registered verdict words:

- **FL BEATS / FL MATCHES CENTRALIZED — ruled out at screening level.** T1 (offline mean_err
  parity, D-2: within 10% relative of the centralized 88-pool reference 19.85, i.e. ≤ ~21.84)
  was missed by every completed FL cell; the best, S1-K25-QA at **28.86**, is **1.45×** the
  reference. T2 (judged completion, D-3) was **never measured** for any cell — no 88-pool
  centralized T2 reference and no cell T2 score exist in the record.
- **GAP NARROWED / GAP STANDS — formally unevaluable.** Both turn on improvement "beyond the
  seed interval"; the entire grid ran **seed 1000 only**, so no seed interval exists. The point
  comparison is real (28.86 vs Q-A FL r30's 36.40 on the same 88 pool) but is a screening
  finding, not a verdict.

**What the study did produce (consensus):** a trustworthy single-seed *screening* result —
the scored Stage-1 table was independently recomputed 2026-12-02 ~07:05 CT from raw
per-episode records with max abs diff 0.0 — plus a behavioural result (§2) that reframes the
question: on the only behaviour-level test, all three tested checkpoints, centralized included,
fail 296 of 300 scenes.

**Plan completion:** Stage 1 dispositioned 15/15 cells (7 scored, SC-FULLFT void,
SC-LORA64 environment-blocked then completed post-Stage-1, S2-K100-QA-STEP terminal,
5 step cells trimmed at X-7). **Zero completed discriminating cells** came from the arms
meant to explain mechanism: step-shape (Arm 3, 0/6 scored), SCAFFOLD (Arm 4), TIES (Arm 5),
carry-vs-reset (Arm 8), and the gated subtask-conditioning screen never ran. §8's study-level
stop never fired because Stage 3 never started.

**Envelope:** D-8 cap ≈115 DGX-hours (Stages 1–2). Stage 1 closed at **≈85.1 h consumed,
≈29.9 h unspent** (X-7), with ≈18.1 h of Stage-1 fit time yielding zero scored cells
(FULLFT ≈2.8 h + LORA64 attempts ≈3.9 h + S2 segments ≈11.4 h). Envelope discipline itself
worked: the ≈140 h overrun projection was filed 2026-11-28 22:35 CT *before* the overrun,
the founder held the cap, and every trim is on record. Post-Stage-1 draws and the whole-study
total are disputed between legs — see §7 D6 and §9.

## 2. Headline result (as filed)

Offline trajectory-matching, 88-episode held-out pool, plain mean_err (lower is better),
unless noted. Closed-loop: 300 episodes, two-judge panels, 0 splits, FINAL.

| Read | mean_err / result | Notes |
|---|---|---|
| Base (untrained) | 102.35 | Premise-clean reference |
| **Centralized** | **19.85** | T1 reference; closed-loop **2/100** |
| **S1-K25-QA (best FL cell)** | **28.86** | 120 rounds × K=25, 3,000 steps/node, seed 1000; per-task block 27.63 · cable 36.71 · eye 33.05 · ring 25.59 · tool 25.12; closed-loop **1/100** |
| S1-K25-INC | 30.24 | Closed-loop **1/100** |
| S1-K50-QA / S1-K50-INC | 30.91 / 31.63 | 60 rounds |
| S1-K100-INC / S1-K100-QA | 35.51 / 36.40 | QA = artifact read of Q-A r30 (see §7 D4) |
| EXT-MATCHED round 200 | 32.2948 | Mid-schedule read, 5,000/15,000 steps/node; cut (§4c) |
| SC-LORA64 (merged) | 41.53 | 1,000 steps/node; §4e |
| SC-EXPERT (scope control) | 42.54 | 1,000 steps/node; **not** a specialist number (§6) |
| S2-COMP10 | 44.4335 | 250 steps/node probe (C-1) |
| Per-task specialists | 17.02–35.15 | Q-A own-task diagonal, **90-pool**, 489-tensor scope — not like-for-like with pooled 88 reads |
| Closed-loop total | **4 PASS / 300** | Centralized 2 · INC 1 · QA 1 — **every pass in eye**; 0 completions in block/tool/ring/cable by any checkpoint |

**What this licenses (consensus):**
1. A screening-level ordering of the cosine K axis at 5 clients on this dataset/seed/metric:
   more, shorter rounds read better at invariant 3,000 steps/node (QA 36.40 → 30.91 → 28.86;
   INC 35.51 → 31.63 → 30.24) — with Leg B's qualification on the QA K=100 point (§7 D4).
   K=25 is the *boundary* of the searched range, not a located optimum; K<25 was never probed.
2. **Description only — not a finding** *(amended 2026-12-04 under the founder ruling
   recorded in §7 D5 / §12)*. Scoped to this bundle comparison (the QA recipe vs the
   incumbent bundle — dynamic-μ halving + loss-based weighting, registered as a bundle,
   R-1), this dataset, and seed 1000, the pooled reads at K≤50 were QA 28.86 vs INC 30.24
   (K=25) and QA 30.91 vs INC 31.63 (K=50). That pooled QA–INC margin is an eye-only
   effect — INC read better on 3 of 5 tasks (cable, ring, tool; §7 D5) — so it is stated
   here as a description of this bundle comparison on this seed, **not** as a finding
   that either recipe is better in general; and it says nothing about any single
   ingredient (no μ=0 cell, no weighting-only cell, no μ-only cell exists).
3. A negative on budget extension *as configured*: EXT-MATCHED's curve (R50 34.43 · R100
   32.61 · R150 32.63 · R200 32.29) had not approached its parent configuration's converged
   read by round 200. This licenses the cut rationale, **not** a plateau or
   diminishing-returns finding (§4c, §7 D2).
4. A negative on LoRA scope at 1,000 steps/node: 41.53 beats neither the founder's K100 bar
   (35.51/36.40) nor D-6 graduation vs SC-EXPERT (needs ≥10% relative; actual ≈2.4%).
   LoRA stays a baseline only (framing caveat: §7 D3).
5. A behavioural floor statement: offline gaps of the size this grid optimised (19.85 vs
   28.86 vs 30.24) bought no practical completion difference (2 vs 1 vs 1 of 100,
   cap-dependent — at 30 s/45 s virtual caps the tally ties 1–1–1). **A ~9-point offline
   gap bought one extra completion.** The FL checkpoints rarely engage task objects at
   all; the centralized checkpoint grasps/lifts/carries but fails alignment or release —
   different failure modes, similarly near-zero completion.

**What it does not license (consensus):** any registered verdict word; any claim about
federation across operators or privacy (every FL cell is NOT BENCH-EQUIVALENT, §4b); any
hyperparameter optimum (LR peak 1e-4 was **never varied** in any completed cell; μ never
de-bundled; schedule shape, SCAFFOLD, TIES, carry-vs-reset all zero-cell); any specialist
comparison on like terms (different pool, diagonal read, different scope); any completion
claim from mean_err; any cross-seed or cross-dataset generality (single seed, single
dataset, single initialisation throughout).

## 3. Timeline (from the logs, compressed)

- **2026-11-28** — Preregistration signed; grid launches. 22:35 projection ≈140 h vs the
  ≈115 h cap filed; 22:50 founder holds the cap with a pre-agreed trim order.
- **2026-11-29** — Pin-and-Diff audit: the INC arm reconstructs Study 001/Q-A lineage
  semantics, **not** the founder's announced shipped recipe (μ0 0.1 vs 0.01; halving vs
  trend rule; no server eval; no warm restarts) — Legs A/B finding (§7 D9).
- **2026-11-30 → 12-01** — Guard-lifetime deaths at the launcher's 10-h observation limit
  (S1-K50-QA, S1-K50-INC, S1-K25-QA guards; jobs survived reparented); B-3 detach fix
  drill-verified 11-30. S1-K25-INC's guard died ~9 h 58 m after launch *with the fix in
  place* — logged OWED-UNKNOWN, never explained (§5).
- **2026-12-01** — Earlyoom-class actor kills (FULLFT SEG2 08:27; LORA64 14:24) under stale
  earlyoom thresholds (25/22 GiB) sitting *above* the founder's 16 GB guard floor. Founder
  rules re-alignment 14/12 GiB at 09:26, asks Cos 09:27 — **verified applied only
  2026-12-02 ~07:08**. Dual-driver apparatus interference (X-4); coordinator kills the
  wedged third-party LORA64 plumbing probe at 11:08 (72 min, lock held, 0% GPU).
- **2026-12-02 00:23** — S2-K100-QA-STEP SEG1 killed at round 26 (earlyoom class);
  checkpoint_round_25 intact (sha256 `e30709c4…`). Resume segments SEG2/SEG3/SEG5 wedge
  silently; SEG6 launches 06:37 **in breach of FREEZE-20261202** and is stopped by
  main-agent order 06:46:57–06:47:42. Overnight flwr SIGTERMs (02:53, 03:17, 04:43) —
  sender never identified (§5).
- **2026-12-02 ~07:19–08:35** — Founder orders the client-construction audit; launches held.
  Audit (two independent legs): K = local steps, 5 clients, ArmnetBench 239 partitioned by
  task, pooled preprocessor; every FL cell classified NOT BENCH-EQUIVALENT. Founder's
  acceptance ruling ~08:03 (per author-collection) lifts the hold; FL resumes 08:35.
  LAUNCH_LEDGER protocol ordered 11:13 (one launcher of record; armed waiters found and
  disarmed). Socket-path root cause found ~11:31 (§4d). Founder unfreezes S2 11:33.
  ~21:02 re-scoping: future FL moves to the PRIM-001 Tier-2 corpus, per-client statistics
  built in; no new cells on the old corpus beyond the active queue.
- **2026-12-03 ~07:24** — BEST-FL-CONFIG-ONLY training policy (S1-K25-QA's config), with
  SC-LORA64 fresh restart as a named exception (~07:31). Its original grounds sentence
  mislabels SC-EXPERT 42.54 as per-task specialists; corrected, grounds amended with
  founder approval ~18:00 (§6).
- **2026-12-03** — EXT-MATCHED cut: determination filed ~11:42, founder adopts ~12:22
  ("we're not seeing real progress"), stopped 12:24:43 with 215 rounds banked.
  SC-LORA64 fresh restart launches 13:01 after full-path smoke + kill-and-resume drill,
  completes 10/10 at 21:22:13 (guard rc=0). First eval read 104.7330 discarded as an
  adapter-load artifact; merged eval 41.53 (§4e). S2 finish attempts 22:59–23:01 fail on
  two apparatus defects (both fixed in-script); pre-launch verification ~23:15 finds the
  [26,26,25,25,25] optimizer-state mismatch; **founder ruling (c) 23:49 — S2 terminal at
  25/30; grid COMPLETE.**

## 4. The failures, assessed

### (a) The K misread and the client construction — consensus
**K is local optimizer steps per round** (substituted into `local-epochs` by the config
generator): K25 = 25 steps × 120 rounds, K50 = 50 × 60, K100 = 100 × 30, budget invariant
at 3,000 steps/node. **Every cell has exactly 5 clients.** Any reading of K=25/50/100 as a
client count is factually wrong. (Leg A adds: the notation invited the error — K denotes
client count in FL convention, and the config key `local-epochs` parameterised steps.)
Construction, settled by the audit on the real lists: one bench's collection
(`armnet/armnetbench_v01_lerobot_so101`), **239 certified episodes** (block 49 · eye 50 ·
ring 50 · tool 50 · cable 40) partitioned **by task** across 5 simulated clients on one
machine, all 5 fitting every round (fraction-fit 1, serialized); disjointness and
train/eval separation **proven** (pairwise intersections empty; train ∩ eval-90 = ∅,
train ∩ eval-88 = ∅). The act the founder named as premise-breaking — spreading one task
across operators — **did not occur**. The break is the dual: task heterogeneity across
simulated operators on one bench, **plus** a pooled preprocessor whose statistics embed
all five clients' data, computed centrally before round 1 — an independent cross-client
information flow by construction (all legs; Leg C: "not a footnote… an independent
instance"). The only supportable description: *a Flower multi-client simulation over five
task-disjoint partitions of a single centrally collected dataset, exchanging parameters
and scalar metrics per round, with normalisation statistics pooled across all partitions
in advance.* Leg A also notes S1-K100-QA's 36.40 was read on Q-A's union-250 pooled stats
while the K50/K25 cells trained on the rebuilt train-only 239 stats (§7 D4).

### (b) The audit / premise episode and the acceptance ruling — consensus, one record gap
The audit is the study's best-governed episode (independent, read-only, two-legged, filed
before further launches; the premise-clean FL set is *empty* — compliance requires changing
the construction, not selecting cells). The founder's acceptance (2026-12-02 ~08:03 CT,
partition-by-task accepted per author-collection; hold lifted 08:35) is a **resource
decision to continue the queue on a known-defect construction — it does not rehabilitate
the premise**, and the NOT BENCH-EQUIVALENT classification was never withdrawn (the ~21:02
re-scoping the same day retired the corpus for future work). **Record gap (Legs A/B):**
the verbatim text, scope, and conditions of the 08:03 ruling appear nowhere in the five
records — only a nine-word parenthetical in the log — so its exact scope is unverifiable
at source. Leg A additionally records governance whiplash (a 56–68 h EXT-MATCHED launched
on a construction annotated "deprioritized" hours earlier); Leg C records that later
entries read as if the premise question were closed when it was accepted-as-defect.

### (c) EXT-MATCHED's round-200 cut — consensus: sound decision, unsound rule
Facts (§2 table; EXT_EVAL_LOG): scores R50 34.4316 (duplicate reads bit-identical) · R100
32.6089 · R150 32.6312 · R200 **32.2948** (duplicate-confirmed); cross-device control delta
−0.0348 (the desktop vs DGX on S1-K25-QA r120). The founder-adopted three-condition rule
(2026-12-02 ~17:20): continue only if (a) R200 < 25 — **FAIL** (misses by 7.29); (b) beats
28.86 by more than the noise floor — **FAIL** (3.43 worse); (c) 150→200 still improving —
**HOLDS** (−0.34). Determination CUT filed before the stop; founder adopted ~12:22 CT;
stopped cleanly 12:24:43 (215 rounds banked; rounds 201–215 unscored).
**All three legs find the comparison the rule rested on structurally unsound:**
(1) *schedule confound* — R200 is a mid-schedule checkpoint (5,000 of 15,000 steps, cosine
LR still high; Leg A computes ≈76% of peak from the schedule formula — Leg B notes this
figure is a reconciliation sentence, not a filed server-log measurement, and does not adopt
it) compared against a converged end-of-schedule read, with condition (a) demanding it
already be below 25; (2) *wrong-variance margin* — the "noise floor" 0.00 is eval
determinism of one checkpoint on one seat, not training-run variance (the grid is
single-seed, so that variance is unmeasured); (3) *D-1 unevaluable* — the registered
plateau rule (two consecutive 10-round blocks <2% relative) cannot be evaluated on
50-round sampling. **Consensus:** the cut was defensible on opportunity cost (curve
flattening ~0.3/50 rounds against a 3.43 gap, ~400 rounds and the bulk of a 56–68 h
envelope remaining, DGX owed elsewhere, corpus retired that evening) — but it was a
founder judgment on weak evidence, not a measurement, and the record must not present it
as one. The log's own deterministic-checks entry (2026-12-03 ~12:28–12:31 CT) files this
rule as the paradigm case of a check that "measured the wrong thing"; the panel adopts
that filing.

### (d) S2-K100-QA-STEP — consensus: two separate defects, one systemic root
**Defect 1 — the socket-path stall.** SEG1 ran at a plasma-store path of **107 bytes
exactly** (6-digit pid). Every resume segment (SEG2/SEG3 113 bytes; SEG5/SEG6 108 bytes,
7-digit pids on the original tmpdir) crashed inside `ray.init` — `OSError: AF_UNIX path
length cannot exceed 107 bytes` — killing the VCE thread while the ServerApp loaded
checkpoint_round_25, completed round-26 configure_fit, and waited forever. The error sat
at the *head* of `command.out` (~line 212), absent from `server.log` and the tail, and
survived ~9 hours and ≥4 relaunches before a read-only forensics lane found it
(2026-12-02 ~11:31). Fix of record: short `RAY_TMPDIR=<run-home>/rt/s2` (finish
preflight: worst case 81 bytes), a >107-byte preflight refusal, and a head-of-`command.out`
liveness check. Two apparatus defects in the finish script (unquoted `--run-config`,
rc=2 — retro-explaining the SEG5 waiter's 04:01 rc=2; missing `cd` → `pyproject.toml`
not found) were diagnosed and fixed in-script; nothing trained.
**Defect 2 — the optimizer-state mismatch.** Pre-launch verification (~23:15 CT) found
every surviving copy's resume-point states reading **[26, 26, 25, 25, 25]**: clients 0–1
hold un-aggregated round-26 fit states (saved 2026-12-02 00:01–00:22, before the kill)
that **overwrote their only round-25 states in place**. Flag-C requires
`saved_after_round == 25`; no round-25 state for clients 0–1 exists. Dec-2 reconciliations
had verified these files' hash-identity repeatedly but never their round counters.
**Founder ruling (c), 2026-12-03 23:49 CT: terminal at 25/30** — options (a) asymmetric
reset of clients 0–1 and (b) fresh re-run (≈11.2 h) declined. Leg B's precision: the
evidence forced "the filed resume cannot pass Flag-C"; option (c) among three filed
options was a founder decision, and it leaves the step-shape arm with zero scored cells.
**Systemic root (Leg A, endorsed by B/C evidence):** in-place optimizer overwrite before
aggregation broke **three** cells — S2-COMP10 (stale round-1 state abort), SC-LORA64
(round-2 states forcing the fresh restart), and S2-STEP — and every kill-and-resume drill
masked it by snapshotting optimizer state out-of-band, proving the *refusal* gate while
never testing production persistence. "≤1 round lost per kill" was true of checkpoints
and false of optimizer state. Hash-identity is not resume-readiness.

### (e) SC-LORA64 — consensus: artifact correctly discarded; loader lesson is the durable output
Fresh restart (founder exception to best-FL-only) completed 10/10, guard rc=0,
2026-12-03 21:22:13 CT (≈8.34 h; checkpoint_round_10 sha256 `ad6871e75b925bdb…`).
First scoring (plain `SmolVLAPolicy.from_pretrained` on the raw checkpoint) read
**104.7330** over 88/88 episodes — an **artifact**: the checkpoint holds 1,106 tensors
(380 `.base.` + 303 lora_A + 303 lora_B + 120 plain); the plain load reported all 380
adapted weights missing, so the scored policy was mostly fresh-initialised. Verified at
source and discarded before filing. Remedy via the codebase's own path
(`eval/merge_lora64.py`): exact key match (0 missing / 0 unexpected), 303 adapters folded
to 500 dense keys, merged model verified to load clean — **merged score 41.53**
(block 38.55 · cable 49.66 · eye 52.62 · ring 36.60 · tool 33.99). It beats neither bar
(§2, license 4). **The lesson (all legs):** the plain load path *does not fail loudly* —
it produces a plausible-looking number ~2 points from base; only the prior that a trained
cell should not read at base level triggered the check. Every eval load must assert an
exact key census before any episode is scored. Legs A/B add the propagation failure: the
same scope-blind load bug had crashed the LoRA training resume on 2026-12-01
(`expected 1106, got 500`) and was patched in the training path only, never audited
against the eval path; and the pre-run smoke verified the merge in isolation while the
production eval script was copied from COMP10's without the merge step.

## 5. The SIGTERM / kill record — what is established, what is not

Stated strictly per the record; no cause is invented. **One attribution is disputed
between legs — see §7 D1.**

**Attributed at source:**
- *Earlyoom-class actor kills (mechanism class verified by signature + exclusion; the
  killer's own journal is admin-gated and was never read — per-event attribution is
  consistent-but-not-proven, and all legs preserve that limit):* SC-FULLFT SEG2 round 3
  (2026-12-01 08:27:11; MemAvailable 24,699 MB at 08:27:08 vs the live 25 GiB SIGTERM
  line; +30.5 GB transient in ≤15 s at the round transition); SC-LORA64 round 2
  (2026-12-01 14:24:13; caretaker 14:15:34 MemAvailable 27.1 GB and falling, tree ~50 GB
  RSS); S2 SEG1 round 26 (2026-12-02 00:23; caretaker 00:17:34 MemAvailable 27.5 GB, tree
  ~52 GB + a co-tenant's ~11 GB). Root mechanism: live earlyoom thresholds (25/22 GiB)
  sat above the founder's 16 GB guard floor; the ruled 14/12 GiB re-alignment was verified
  on the live process only 2026-12-02 ~07:08 (new pid 1867768). Guard rc=0 masked all
  three aborts.
- *Deliberate, logged terminations:* the coordinator's kill of the wedged LORA64 plumbing
  probe (2026-12-01 11:08); the utilisation guardian's terminations of frozen FULLFT/LORA64
  trees (2026-12-01); the founder-hold stop of S2-COMP10's 07:26 launch (~07:28,
  2026-12-02); the EXT-MATCHED stop (2026-12-03 12:24:43, founder CUT); drill SIGKILLs
  (EXT-SMOKE, LORA64-SMOKE seg1/seg1b).
- *SEG6 (2026-12-02):* **main-agent-ordered** — SIGTERM to flwr pid 1811032 at 06:46:57,
  guard rc=143 06:47:10, SIGTERM 06:47:07 + SIGKILL 06:47:42 to the orphaned
  flower-simulation; the same intervention wave SIGTERMed the SEG2/SEG3/SEG5 husks
  (~03:49, ~04:49). The X-7 timeline and cell-status table phrases calling SEG6
  "sender not identified" are **wrong and superseded** by the log's own 2026-12-02 09:43
  reconciliation. Any summary carrying the "unexplained SEG6" phrasing propagates a
  corrected error.
- *Guard deaths at the 10-h observation limit* (S1-K50-QA, S1-K50-INC, S1-K25-QA guards):
  launcher teardown, jobs unharmed — hangup events, not kills.

**Unexplained — the record establishes the deaths and excludes causes; the sender is not
identified:**
- **The overnight S2 flwr SIGTERMs:** SEG2 rc=143 at 02:53:06 (51m49s after launch),
  SEG3 at 03:17:25 (exactly 24m00s), the 04:19 run at 04:43:39 (23m45s) — each an external
  SIGTERM to `flwr run` alone; the flower-simulation grandchild survived orphaned; the
  guard exited normally. Ruled out at source: the job guard (no trigger lines), earlyoom
  (MemAvailable ~84–109 GB), kernel OOM (that is SIGKILL/137), SSH-bridge teardown
  (JOB_DETACH=1; lifetimes 24–52 min vs ~23 s drops), launch scripts (no kill lines).
  Candidates on record: a Muse-side stall-watch (the coordinator lane relaunched within
  19 s and 10 s of the first two deaths — named the *leading candidate*, **not proven**;
  Leg B explicitly does not adopt "likely" as attribution) or another fleet tool/timer
  outside the <shared-account> view. Cos, 2026-12-02 09:50: no fleet-side cause, auditd off,
  identification **unprovable** from surviving records. Leg A flags an unresolved internal
  contradiction: a later timeline summary's parenthetical "each killed by the coordinator
  after 25–50 min" vs the audits' unproven/unresolved status — no coordinator kill
  account was ever filed. **The sender remains unidentified. That is the whole of what
  the record supports.**
- **S1-K25-INC guard death** (2026-11-30 ~22:24, ~9 h 58 m after launch, B-3 fix in
  place, no exit_code file; final ~4 h unmonitored): logged OWED-UNKNOWN, never closed.
- **SC-FULLFT SEG1's exit** (2026-12-01 07:38, rc=143 while guard-stopped): disputed —
  §7 D1.

**Process observation (consensus):** the freeze breaches, duplicate-ownership launches
(10:22 LORA64; Dec-1 dual-driver interference), and armed unattended waiters
(`seg3_launch_waiter.sh` had fired at 00:23:56) are one recurring defect — multiple lanes
launching on one box with no registry. The LAUNCH_LEDGER protocol (2026-12-02) is the
structural fix.

## 6. The expert panel's verified corrections (this panel, concurring with the record)

1. **SC-EXPERT 42.54 is the federated expert-scope control (155 tensors, 1,000
   steps/node) — not per-task specialists and not evidence that per-task fine-tuning
   overfits.** The specialists' only record is the Q-A own-task diagonal 17.02–35.15
   (90-pool, 489-tensor scope). The 2026-12-03 ~07:24 best-FL-only ruling's original
   grounds sentence carried the mislabel; the correction and grounds amendment were
   executed ~18:00 CT with founder approval. **The ruling stands; its original grounds
   did not.**
2. **The preregistration's two-seed confirmation never ran** — every Stage-1 number is
   single-seed (1000). No verdict word is available (§1).
3. **LR was never varied** — peak 1e-4 in every completed cell. The grid is silent on LR.
4. **Diminishing-returns scope:** the only diminishing-returns statement the record
   supports is the narrow one in §2 license 3 (EXT-MATCHED's curve at 50-round sampling
   on a stretched horizon). The study record's broader phrasing ("diminishing returns on
   continuing training") is **not** supported — schedule-stretch vs true diminishing
   returns cannot be separated from these reads (§7 D2).
5. **Metric-gap caveat:** a ~9-point offline gap (19.85 vs 28.86) bought one extra
   closed-loop completion (2 vs 1 of 100); the QA–INC offline gap (1.38) bought none
   (1 vs 1). Offline mean_err is a screening metric, not a selection metric.
6. **INC ≠ the founder's shipped recipe** (Pin-and-Diff, 2026-11-29): μ0, μ dynamics,
   server eval, LR handling, and weighting all diverge from the announced setup. The grid
   did not test the announced system (Legs A/B; §7 D9).

## 7. Disagreements between legs — surfaced, not averaged

- **D1 — SC-FULLFT SEG1 SIGTERM sender.** Leg A attributes it: an unblock-execution agent
  sent CONT+TERM to the guard-wedged pgid at 2026-12-01 07:38:57, superseding X-1's
  "sender not identified." Legs B and C file the same event as **unidentified** (X-1's
  wording). The consolidation does not resolve this; both readings stand on the record
  as filed by the legs.
- **D2 — "Diminishing returns."** All legs reject the study record's phrase as a finding
  (panel-vs-record disagreement, §6.4). Legs A/C frame the cut as defensible on
  opportunity cost; Leg B frames it as "a documented founder decision on a confounded
  comparison, executed cleanly… not evidence that further training of this configuration
  had failed," without the opportunity-cost endorsement.
- **D3 — LoRA framing.** Leg B: the founder's "baseline only" consequence rests on an
  unmatched-budget bar (1,000-step LoRA vs 3,000-step K100 cells) and is *stronger* than
  the registered description — "screened and not graduated" under D-6 (1.01 better than
  SC-EXPERT, worst task improved, 10% limb unmet) — and must not be quoted without the
  step counts. Legs A/C report both bars failing and the baseline-only consequence
  without B's framing objection.
- **D4 — Cleanliness of the QA K-monotone.** Leg B: the QA three-point monotone mixes
  the K=100 artifact read (Q-A's union-250 preprocessor, which included held-out
  statistics) with two retrains on rebuilt train-only stats, so it is not a matched set.
  Leg A reports the monotone as licensed while noting the stats difference in its §1.3;
  Leg C licenses the monotone under both recipes without the artifact caveat. The INC
  monotone (all trained cells) is undisputed.
- **D5 — QA vs INC at K=25.** Leg A: INC beat QA on 3 of 5 tasks (cable, ring, tool);
  QA's entire pooled margin is eye (−6.12) plus block — pooled crowning is fragile.
  Leg B adds the round-indexed μ confound (INC terminal μ: 0.0125 at K=100 vs
  0.1/2¹² at K=25) and the sign flip across K. Leg C licenses the pooled statement
  ("the bundle did not help at K≤50") without the per-task qualification. All agree the
  closed-loop read ties the two at 1/100.
  **FOUNDER RULING (2026-12-04 ~08:02 CT, voice — "I agree" to the recommended option):**
  the QA-vs-INC pooled margin is stated as **description-only — bundle-scoped,
  seed-1000, not a finding** — on the panel's own record (Leg A: the pooled margin is
  eye-only; INC won 3 of 5 tasks). §2 license 2 was amended to that language on
  2026-12-04; the legs' original filings stand unedited.
- **D6 — Envelope total.** Leg A computes D-8-charged consumption ≈94.8 h including
  post-Stage-1 draws (COMP10 ≈1.33 h + LORA64 restart ≈8.34 h), ≈120 h including
  EXT-MATCHED's ≈25.2 h wall. Leg C: a whole-study total is **not verifiable** from the
  five records (Stage-2 spend never rolled into one total; wall vs fit-time conventions
  differ). Leg B declines to roll a new total and uses the X-7 sum. Unresolved; §1
  quotes only the X-7 Stage-1 figures all legs accept.
- **D7 — Overnight SIGTERM candidate language.** Consensus: sender unidentified. Leg C
  names the coordinator lane's stall-watch the "leading candidate (not proven)"; Leg B
  refuses to adopt even "likely"; Leg A flags the record's internal contradiction (§5).
- **D8 — §7.2 selection procedure (Leg B only).** The tie rule (overlapping per-episode
  intervals → carry both cells, card the founder) has no interval computation in the
  record; carrying only S1-K25-QA into EXT-MATCHED assumes a separation the file does
  not show. Legs A/C do not raise it.
- **D9 — INC arm identity (Legs A/B).** The INC column tested Study 001 lineage
  semantics, not the founder's announced shipped recipe (§6.6). Leg C does not cover it.
- **D10 — SC-EXPERT duplicate spend (Leg A only).** SC-EXPERT completed on the desktop
  2026-12-01 01:27:55 (~3.4 h) and was re-run from scratch on the DGX 66 minutes later
  (3.66 DGX-hours) with no rationale recorded; the desktop checkpoint was never located
  or evaluated. Legs B/C do not raise it.

## 8. Deviations from the preregistration (summary)

Finalist confirmation (§7.3) never ran · T2 never measured · Arms 4/5/8 and the step arm
produced zero scored cells · SC-FULLFT void (X-3) — with an unresolved record conflict:
the 2026-12-01 11:48 §12 ruling superseded it to PAUSED while the close-out table says
VOID (Leg A; action item 13) · five step cells trimmed at X-7 under the held cap ·
EXT-MATCHED substituted for the §3.7 ladder under A-1 and was cut at round 200/600 under
a founder rule that superseded D-1 · S2-COMP10 added under C-1 · SC-LORA64 completed only
as a founder-exception fresh restart · Amendments A–C (external consultations) remained
empty · the premise correction note (2026-12-02) superseded the registration's
"realistic federation" framing mid-study.

## 9. Verification flags

- Whole-study DGX-hour total: **not agreed / not verifiable** from the five records (§7 D6).
- Verbatim text and exact scope of the 2026-12-02 ~08:03 acceptance ruling: **not in the
  records** (nine-word parenthetical only).
- SC-FULLFT SEG1 SIGTERM sender: **disputed between legs** (§7 D1).
- Whether every outward artefact repeating the K misread has been corrected: **not
  verifiable** from the five records (Leg C).
- Stage-1 sub-total discrepancies (FULLFT ~2.6 vs ≈2.8 h; LORA64 ~2.9 vs ≈3.9 h):
  unreconciled in the record (Legs A/B).
- The ~76%-of-peak-LR figure for EXT-MATCHED R200: schedule-formula derivation (Leg A),
  not a filed server-log measurement (Leg B does not adopt it).
- Root cause of the centralized checkpoint's own 2/100 closed-loop failure: **not
  established** by any record (Leg A) — flagged as the primary bottleneck question
  (action item 12).

## 10. Action items (consolidated across legs; owners from the record)

Legs filed 9 (A), 12 (B), and 12 (C) items — consolidated and deduplicated here to **14**.

1. **Optimizer-state banking discipline.** Round-scoped staging writes, atomic commit
   only after aggregation + checkpoint succeed, ≥2 committed rounds retained; drills must
   exercise production persistence (no out-of-band snapshots). *Owner: FL coordinator
   lane; drill verification: Verification Desk / independent gate checker.*
2. **Resume preflight reads round counters.** Every resume precondition files each
   client's `saved_after_round` (and AdamW step) against the expected round, in addition
   to hash-identity. *Owner: launcher of record under LAUNCH_LEDGER; gate checker extends
   its check to fail closed on a mixed vector.*
3. **Plasma-path preflight + liveness in the launch gate.** Worst-case Ray plasma path
   (7-digit pid template) computed pre-launch, refusal >107 bytes, short RAY_TMPDIR
   default; post-launch liveness reads the *head* of `command.out`; all launches route
   through the one parameterized gate script (no hand-transcribed launch scripts).
   *Owner: FL coordinator lane + launcher of record.*
4. **Strict eval-load census assert.** Pre-scoring assert of exact key census (0 missing
   / 0 unexpected); wrapped scopes score only via the training-path merge with its
   key-match verification filed; every smoke runs the *exact production eval script*.
   *Owner: eval lane; smoke gate: independent gate checker.*
5. **Guard rc=0 is not completion.** Completion test = aggregation file + checkpoint +
   non-empty Ray logs, for every cell. *Owner: launcher of record; wrapper behaviour:
   job-guard routine.*
6. **Launch governance.** Ledger-before-launch on all boxes; mechanical FREEZE check in
   the launch path; permanent ban on autonomous waiter/relaunch scripts; dispatchers
   check the ledger for existing owners before creating a lane. *Owner: main agent
   (dispatch) + FL coordinator lane (freeze check); compliance: hourly drift audit.*
7. **Kill-attribution observability.** earlyoom-vs-guard-floor inversion preflight
   (refuse launch if inverted); an <shared-account>-readable kill/earlyoom telemetry path or
   audit trail via the fleet caretaker, so the next rc=143 pattern is attributable at
   the time. The three overnight flwr SIGTERMs and the S1-K25-INC guard death stay on the
   record as **unidentified/open** — not quietly dropped. *Owner: Cos / fleet caretaker
   lane (telemetry, earlyoom unit) + FL coordinator lane (preflight); open-item custody:
   drift audit.*
8. **Stop/selection rule hygiene.** Mid-run comparisons at matched schedule phase (or
   cooldown-tailed reads); margins drawn from the compared quantity's variance; a rule
   firing on a confounded read routes to panel/founder review before execution, per the
   founder's 2026-12-03 deterministic-checks procedure; every stop filing states what
   was compared. *Owner: study coordinator lane; scoring seat files the comparison
   basis.*
9. **Verdict-language discipline.** No registered verdict words without a
   §7.3-equivalent confirmation budgeted from the start; screening reports labelled
   "screening — no verdict available"; §9 reporting separation (screening means,
   closed-loop passes, single-leg judged numbers never share a sentence). *Owner: study
   coordinator / FL logging duty.*
10. **K / label hygiene sweep.** Correct every record and outward artefact reading K as
    a client count or citing 42.54 as a specialist result; the log's stale header
    cell-status table is governed by appended pointers; drift audit checks later
    summaries do not revive superseded rows. *Owner: FL logging duty + hourly drift
    audit.*
11. **Premise-clean Tier-2 construction.** Per-bench collections held by one operator
    each; per-client preprocessor statistics built in from the start (with the
    silent-global-fallback trap closed); the supportable-description sentence (§4a)
    attached to every cell registration. *Owner: Tier-2 data build / PRIM-001 lane.*
12. **Closed-loop selection + baseline diagnosis.** Closed-loop per-family completion
    (with repetition) on the locked holdout is the deciding selection read; offline
    mean_err demoted to screening. Before scaling Tier-2 FL: diagnose why the
    premise-clean centralized checkpoint completes only 2/100, and score the never-tested
    S1-K50-QA closed-loop. *Owner: closed-loop eval lane / two-judge panel; selection
    certification: Verification Desk.*
13. **Memory-transient fixes + FULLFT record reconciliation.** Implement and
    smoke-verify the round-boundary working-set release (F1/F2) before any future
    full-FT/high-footprint run; append the one-line reconciliation of SC-FULLFT's
    PAUSED (§12, 2026-12-01 11:48) vs VOID (X-3 / close-out) dispositions. *Owner: FL
    coordinator lane; smoke gating: fleet utilization guardian.*
14. **Record integrity at close-out.** Verbatim logging of every referenced ruling
    (the 08:03 gap must not recur); final envelope tables reconciled to include all
    post-Stage-1 draws and resolve the FULLFT/LORA64 sub-total discrepancies; pre-launch
    gate verifies every §12 reference (incl. T2) is populated and any "incumbent" arm is
    pin-and-diffed against the shipped substrate; the incumbent server-μ log field
    defect (hygiene D2) verified closed before any incumbent log is quoted. *Owner:
    Verification Desk / gate checker + hourly drift audit + FL coordinator.*

## 11. FL research agenda (open questions)

The founder's five open questions plus Muse's five additions (the latter put to the
founder 2026-12-03 23:56 CT, pending his reaction — labelled as such) were put to each
leg as a supplementary pass (filed as the legs' ADDENDUM files). The consolidated agenda
is the companion file **`RESEARCH_AGENDA.md`** in this folder, which carries, per
question: the panel's consensus on what the closed grid's evidence already says and the
experiment that would settle it. Posture summary: Q1 silent · Q2 silent ·
Q3 silent (instruments on record, no join event) · Q4 partial/indirect · Q5 partial ·
Q6 comparison unrun · Q7 silent on ADMM, bundled-only on averaging · Q8 silent ·
Q9 speaks negatively for the one tested condition, silent elsewhere · Q10 silent
(excluded by standing ruling).

## 12. Founder rulings on this postmortem

- **Decision 2 — QA-vs-INC wording (RULED 2026-12-04 ~08:02 CT, voice).** The founder
  agreed to the recommended option: the QA-vs-INC pooled margin is stated as
  **description-only, bundle-scoped, seed-1000 — not a finding**. Grounds on the panel
  record (§7 D5): the pooled margin is an eye-only effect (eye −6.12 plus block); INC
  read better on 3 of 5 tasks (cable, ring, tool). Wording consequence applied
  2026-12-04: §2 license 2 amended to description-only language; §7 D5 carries the
  ruling note. No leg filing was edited.

---

*Consolidated 2026-12-04 from LEG_A_AGY.md, LEG_B_GROK.md, LEG_C_MUSE.md and their
addenda (postmortem-panel-20261203/). Sources for every figure: the five raw records
named in the header, as read by the legs.*
