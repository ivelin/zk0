---
id: TIERED-JUDGING-STANDARD
kind: outcome-policy
state: ruled
source: founder-ruling
source_ref: founder orders, 2026-12-21 (tiered judging calibration panel reconciled consensus)
scope: [panel-seating, certification, verdicts, split-resolution, dataset-freeze]
owner: quality control lead
implementation: none
operative: For rate-tolerant bulk pools meeting the efficiency trigger (N_rem >= 300 at 2% default, n_eff <= 0.50*N_rem, >= 50 passes saved), Tier 1 runs one pinned full-fidelity frontier judge over 100% of items, Tier 2 runs a blind different-family frontier judge over a seeded stratified sample with independent adjudication and pre-registered alpha-controlled escalation, while eval/safety/provenance-broken/new-line strata stay 100% cross-family dual-judged.
---

# Tiered Judging at Scale

When certifying large, repetitive data pools (for example, robot demonstration datasets or bulk classification manifests), running two independent frontier model families over 100% of items bottlenecks throughput on scarce cross-family judge quota. **Tiered Judging** preserves frontier decision quality while shifting cross-family verification from an exhaustive census to a mathematically bounded, pre-registered audit.

This rule extends [JUDGE-PANEL-STANDARD.md](JUDGE-PANEL-STANDARD.md) for large, rate-tolerant pools. All non-rate-tolerant items, evaluation sets, safety-shaped gates, and census carve-outs remain 100% two-judge cross-family.

## 1. Core Architecture & Tier-0 Prerequisite Gate

1. **Tier 0 — Deterministic Zero-Token Gate (Mandatory Prerequisite):** Before spending any frontier judge pass, run deterministic scripts directly over raw immutable manifests to verify exact row and episode counts, intact full `brief_sha256` hashes (zero null, truncated, or conflicting hashes), media/schema integrity, banned-token scans, and constant-value/boilerplate telemetry checks. Optional lightweight reject-only pre-filters are permitted only if pre-calibrated to `<1.0%` false-reject rate; every survivor still passes Tier 1.
2. **Tier 1 — Primary Judge (100% of Pool):** One pinned **frontier model** evaluating **full-fidelity evidence** (full video, prompt, and vetted telemetry, with explicit frame-over-telemetry precedence). **Never weaken Tier 1** — neither the model class nor the evidence fidelity.
3. **Tier 2 — Cross-Family Audit Judge (Seeded Stratified Sample `n`):** An **independent, different frontier model family** (pinned), strictly **blind** to Tier-1 verdicts and author summaries, grading a reproducible seeded stratified random sample under the exact registered brief.
4. **Independent Adjudication:** Every Tier-1 / Tier-2 disagreement is adjudicated in a **separate context** before being counted as a confirmed Tier-1 defect.

## 2. When to Tier (Trigger Rule & Hard Exclusions)

Do **not** use a flat item-count cutoff such as `>100 items`. At a standard `2%` error bound, a 100-item pool requires auditing `78` items (`78%` of the pool), saving too little work to justify sampling overhead.

Tiered judging is permitted **only when ALL four conditions hold**:

1. **Rate-Tolerance Declared:** The pool's downstream consumer tolerates a bounded residual defect rate `epsilon` (e.g., training pools).
2. **Census Carve-Outs Removed First:** High-risk and non-rate-tolerant strata (§4) are separated for 100% cross-family dual judging *before* applying the trigger to the remaining homogeneous bulk pool `N_rem`.
3. **Economic Efficiency:** Effective Tier-2 sample size `n_eff = max(n_hg(N_rem, epsilon), sum(n_s))` satisfies **`n_eff <= 0.50 * N_rem`** (recommended sweet spot `<= 0.35 * N_rem`) **and** saves at least **50 frontier passes** (`(N_rem - n_eff) >= 50`; or `>= 30` for high-cost multi-camera full episodes).
4. **Downstream Rework Bound:** If retraining and evaluating a poisoned downstream model costs `>10x` full dual judging of `N_rem`, default to 100% dual judging.

| Workload Class | Target 95% UB (`epsilon`) | Minimum Bulk Pool `N_min` | Exact FPC `n` at `N_min` | Recommended Sweet Spot |
|---|---:|---:|---:|---:|
| **Small Pools** | Any | `N < 150` | *Never tier* | Always 100% dual-judged |
| **Coarse Triage / Non-Training Metadata** | `<= 5.0%` | `N >= 150` | `46` (`30.7%`) | `N >= 150` |
| **Intermediate Screening** | `<= 3.0%` | `N >= 250` | `77` (`30.8%`) | `N >= 250` |
| **Standard Training Freeze (Default)** | `<= 2.0%` | `N >= 300` | `117` (`39.0%`) | `N >= 400` (`31.0%`) |
| **High-Value / Published Training Pool** | `<= 1.0%` | `N >= 600` | `235` (`39.2%`) | `N >= 800` (`31.1%`) |

## 3. Finite-Population Sample-Size Table & Stratum Floors

Exact without-replacement hypergeometric minimum sample sizes `n` satisfying `P(X = 0 | N, D = ceil(epsilon * N), n) <= 0.05` (95% one-sided confidence at `0` confirmed defects):

| Bulk Pool `N` | `epsilon <= 5.0%` | `epsilon <= 3.0%` | `epsilon <= 2.0%` (Default) | `epsilon <= 1.0%` | `epsilon <= 0.5%` |
|---:|---:|---:|---:|---:|---:|
| **150** | 46 (30.7%) | *Dual* | *Dual* | *Dual* | *Dual* |
| **250** | 51 (20.4%) | 77 (30.8%) | *Dual* | *Dual* | *Dual* |
| **300** | 54 (18.0%) | 84 (28.0%) | **117** (39.0%) | *Dual* | *Dual* |
| **500** | 56 (11.2%) | 90 (18.0%) | **129** (25.8%) | *Dual* | *Dual* |
| **600** | 56 (9.3%) | 91 (15.2%) | **132** (22.0%) | **235** (39.2%) | *Dual* |
| **1,000** | 57 (5.7%) | 94 (9.4%) | **138** (13.8%) | **258** (25.8%) | **450** (45.0%) |
| **2,500** | 58 (2.3%) | 97 (3.9%) | **144** (5.8%) | **281** (11.2%) | **514** (20.6%) |
| **5,000** | 59 (1.2%) | 98 (2.0%) | **147** (2.9%) | **290** (5.8%) | **564** (11.3%) |
| **10,000** | 59 (0.6%) | 98 (1.0%) | **148** (1.5%) | **294** (2.9%) | **581** (5.8%) |
| **Infinity (Binomial)** | 59 | 99 | **149** | **299** | **598** |

*Monotonic operational ceilings at `epsilon <= 2.0%`: `300-400 -> 125`, `401-600 -> 135`, `601-2,500 -> 145`, `>2,500 -> 150`. Because single-leg frontier recall on subtle incidents is `<100%`, uninflated `n` bounds the **Tier-2-detectable** false-CLEAN rate; multiply `n` by `1.25x` if an operator requires an unqualified true-rate bound at conservative `80%` recall.*

**Per-Stratum Floors:**

- **Claim-Bearing Stratum:** Any stratum that will carry its own quality guarantee requires **`n_s >= 59`** (`5%` UB) or **100% census** (`N_s < 60`).
- **Pooled-Coverage Stratum (tripwire only; never quoted as a stratum certificate):** `N_s <= 25 ->` 100% census (if novel/flagged) or merge (if homogeneous); `26 <= N_s <= 60 -> n_s = 20`; `N_s > 60 -> max(25, proportional)`. Always print each stratum's exact `(N_s, n_s, k_s, 95% UB)` alongside the pooled bound.
- **Rejected-Pool Sanity Check:** Whenever Tier 1 rejects `>5%` of a batch, audit `n_rej = min(30, max(10, ceil(0.05 * N_rej)))` Tier-1 rejects. If `>15%` are adjudicated `CLEAN`, trigger a distribution-collapse review so Tier 1 cannot game low false-CLEAN rates by discarding hard valid items.

## 4. Stratification & Mandatory 100% Cross-Family Census Carve-Outs

Stratify every Tier-2 sample by raw manifest fields: `certification_route x tier1_model_pinned x full_brief_sha256 x source_line x domain/camera_class x target_label`, drawing **at most 1 segment per source episode** in sampled strata.

**Always 100% Cross-Family Dual-Judged (Regardless of Pool Size):**

1. **Evaluation / Holdout / Calibration Gold Sets** (measuring instruments; even 1 bad item in a small class corrupts metrics).
2. **Safety-Shaped & One-Off High-Stakes Verdicts** (physical safety gates, freeze seals, release decisions).
3. **Provenance-Broken Strata** (null, truncated, or conflicting `brief_sha256` — repair mechanically in Tier 0 first; if unrepairable, census-dual or exclude; never sample an untrustworthy frame).
4. **New / Unvalidated Source Lines, Generators, or Policy Cohorts** (first-article qualification lot: first `50` items for minor lines/new policy checkpoints, or `100` items for new generator/embodiment architectures; unlocks tiering only at `0` confirmed defects).
5. **Known-Boilerplate or Previously-Failed Generators** (100% dual until remediated and re-validated clean).
6. **Reauthored / Rescue / Boundary Micro-Strata** (`N_s <= 40`, plus lowest-confidence decile when Tier 1 emits calibrated margins) and **Long-Horizon Whole-Task Episodes** unless separately calibrated.

## 5. Pre-Registered Severity Partition & Alpha-Controlled Escalation Ladder

Register all thresholds and random seeds **before** drawing the sample. Adjudicators tag every confirmed defect as:

- **Class A (`FAIL` / Severe):** Wrong label, failed task/primitive marked `CLEAN`, hallucinated contact, prompt-video contradiction, safety event, or media sync corruption.
- **Class B (`INCIDENT` / Execution Noise):** Valid task/primitive with dirty execution (stumble, double-grasp, recovery bounce).
- **Class C (`PROVENANCE / FRAUD` Override):** Fabricated or boilerplate metadata presented as measurement, forged provenance, or undisclosed brief mismatch.

Naive sequential peeking with unadjusted single-stage plans inflates false-acceptance risk (for example, 3-stage `149 -> 237 -> 315` raises consumer's risk at `2%` to `9.19%`). Use strict two-stage plans holding **`alpha_overall <= 5.0%`**:

- **Compact 2x Plan** (`300 <= N < 1,200`, `epsilon = 2%`): Stage 1 `n_1 = 157 ->` Stage 2 `+157` (`n_tot = 314`, accept iff `k_B <= 1`; `alpha = 4.76%`).
- **High-Yield Production Plan** (`N >= 1,200`, `epsilon = 2%`): Stage 1 `n_1 = 165 ->` Stage 2 `+285` (`n_tot = 450`, accept iff `k_B <= 3`; `alpha = 4.90%`, `98.6%` pass rate at healthy `0.2%` Tier-1 error).

| Level | Pre-Registered Trigger | Automated Action & Authority |
|---|---|---|
| **L0 — PASS** | `0` Class A, `0` Class B, `0` Class C, `0` clusters, raw disagreement `<= 8%`. | Seal pool as `TIERED_CERTIFIED` automatically. |
| **L1 — EXPAND** | Unclustered Class B only (`k_1 = 1` Compact; `k_1 in {1, 2}` High-Yield) **OR** raw disagreement `>8%` (anti-whitewashing alarm + adjudicator check). | Automatically draw non-overlapping Stage-2 sample; fail auto-escalates to L2/L3. |
| **L2 — STRATUM ISOLATION** | `>= 2` defects in one stratum (or `>= 20%` at `n_s >= 10` / `>5%` at `n_s >= 59`), **OR** `1` Class A (`FAIL`), **OR** localized Class C fraud override. | Automatically quarantine & 100% dual re-judge that stratum only (+ sibling hunt for Class A); clean strata proceed if root cause is proven strictly local. |
| **L3 — WHOLE-POOL FALLBACK + STOP-WORK** | `>= 2` Class A (`FAIL`), **OR** `k_1 >= 3` / Stage-2 failure, **OR** defects in `>= 2` distinct strata, **OR** systemic Class C (`>1%` / cross-stratum), **OR** false-reject `>15%`. | **Immediate automated STOP-WORK** (does not wait for executive approval; notify leadership same day). Suspend `(tier1_model, brief_sha256)` pair and route remaining pool to 100% cross-family dual judging. Only an explicit signed risk-waiver decision record may downgrade an already-fired L2/L3 escalation. |

## 6. Earned Adaptation (Rolling-Window Tapering) & Instant Resets

- **Standalone Mega-Batches (`N >= 3,000`):** Never taper (audit cost is already `<5%` of passes).
- **Continuous Production Waves:** Track an SPC p-chart per pinned `(tier1_model_pinned, tier2_model_pinned, brief_sha256, route, generator_sha256)`. After **`>= 3` consecutive clean waves totaling `>= 450` audited rows** (`0` confirmed defects, raw disagreement `<= 5%`, pinned hashes only — no unpinned `*-latest` aliases), homogeneous bulk strata (`N_s > 200`) may taper to **`n_wave = max(60, ceil(0.05 * N_wave))`** per wave, evaluated on **both** the single wave (`k = 0`, UB `<= 4.87%`) and the **3-wave rolling window** (`n_win >= 180, k = 0`, steady-state UB `<= 1.65% <= 2.0%`). **Never taper to 0%.**
- **Instant Reset to Full Auditing (Zero Discretion):** Any `1` confirmed defect in a tapered wave; any model/checkpoint/API/decoding change; any 1-byte `brief_sha256` or vocabulary change; any new source line/generator/camera/policy; Tier-1 reject-rate shift `> +/- 5 pp` (free leading indicator); stratum mix shift `>10 pp` or covariate PSI `>0.20`; raw disagreement `>6%` (`>= 2x` baseline); 30-day calendar TTL; unexplained `>= 10 pp` downstream eval drop; or any factory-wide Class C integrity event that week.

## 7. Why Tier 1 Stays Frontier

Tier 2 is an *auditor*, not a *filter*: increasing sample size `n` does not repair the `N - n` unaudited rows; it merely guarantees detection and triggers L3 full-pool rework. For `>= 80%` first-pass acceptance at `n = 150`, Tier 1's true false-CLEAN rate must stay `<= 0.15%`; once a weaker primary exceeds `~1.5%` false-CLEAN, expected cost exceeds Frontier Tier 1 plus double queue latency. In empirical calibration, a weakened proxy judge produced `~47%` false-PASS contamination (`50%` false-discovery rate among accepted rows) with `0%` recall on subtle incidents.

A cheaper candidate may only replace Frontier Tier 1 after passing: (1) a blind paired screening gate of **`0/150` confirmed false-CLEAN** against full Frontier across all active tasks/cohorts at cost ratio `<= 0.33`, and (2) cumulative **`0/598` confirmed false-CLEAN** (`<= 0.50%` at 95% conf.) before high-volume deployment, operating permanently without tapering. Tier 2 and adjudicators remain frontier without exception.

## 8. Exact Certification Claim Language & Forbidden Claims

Every freeze record and dataset card must emit a machine-generated certification profile directly from raw manifests, stating: exact `N` and distinct episode count, pinned Tier-1 model + exact counts per full `brief_sha256`, 100%-dual census carve-outs, Tier-2 model/seed/strata/`n`, raw vs. adjudicated defects (Class A/B/C), false-reject check, escalations, audit artifact SHA-256, and a per-stratum breakdown table. Any claim missing `seed`, `n`, `strata`, `brief_sha256`, or `audit_sha256` is void.

**Canonical Claim Template:**

> *"Tiered-certified: 100% of [N] items judged CLEAN by frontier Tier-1 `[primary_family/model_pinned]` under brief `[brief_id, full_sha256]`; blind seeded stratified cross-family Tier-2 audit (`seed=[S]`, `n=[n]/[N_sampled]`, `[audit_family/model_pinned]`) found `[k]/[n]` confirmed defects (`[r]` raw disagreements), bounding the pooled Tier-2-detectable false-CLEAN rate at <= [UB]% (95% finite-population hypergeometric; <= [UB_binom]% Clopper-Pearson). Unaudited items carry single-judge certification only; `[N_dual]` census items were 100% cross-family dual-judged."*

**Forbidden Claims (Hard Audit-Gate Lint):**

- Never call a tiered pool **"dual-certified"**, **"two-judge unanimous"**, or **"cross-family verified"**; never call same-family dual judging **"dual-certified"** (label it **"single-family dual (two legs, one model family)"**).
- Never claim **"0% defect rate"**, **"error-free"**, or an unqualified **"true error rate"** (always state exact `k/n`, exact 95% UB, and *"Tier-2-detectable"*).
- Never claim a single brief headline when multiple `brief_sha256` hashes exist in the pool.
- Never extrapolate a pooled bound to any individual stratum with `n_s < 59`.

## Why

At factory scale (thousands of episodes and segments per week), running exhaustive 100% cross-family dual judging starves throughput on scarce secondary judge quota, while uncalibrated shortcuts or silent single-family fallbacks compromise data integrity. Pre-registered, hypergeometric-calibrated tiered judging preserves frontier accuracy, quantifies cross-family risk honestly, and protects eval and high-risk strata with mandatory 100% dual census.
