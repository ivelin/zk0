# zk0 Factory Weekly End-to-End Audit Rotation Calendar (Item 8 — Commission `20261230-1234`)

- **Cadence:** Weekly, rotating across all **7 layers** so every layer receives deep independent review **at least once per month**.
- **Panel composition (binding):** Minimum **3 seats**, cross-family, separate contexts, launched **concurrently** (`panel-nesting` rule). Grok only with a filed verified weekly-usage `<70%` reading (never as operator). Claude seats respect active quota locks.
- **First weekly audit:** Week of **`2027-01-04`** (immediately after Panel `#189` returns and closes its initial gap register).
- **Mandatory automated companion:** `golden_canary_suite.py` (Item 6) runs weekly on schedule **plus** on every loader/training/eval code change. Canary failure = **P0**, dependent work holds.
- **Output:** All findings enter `GAP_REGISTER.md` (Item 7). No gap closes on the fixer's word.

## Monthly 4-Week Rotation (All 7 Layers Covered Every Month)

| Cycle Week | Start Date (First Pass) | Layers Audited End-to-End | Primary Artifacts Sampled | Minimum Checks |
|---|---|---|---|---|
| **Week 1** | `2027-01-04` | **Layer 1** (Data intake & Checks 1–11) + **Layer 2** (Loaders & training scripts) | Active manifests, `audit_training_manifest_curation_gate_20261227.py`, `v5_6_data_loader.py`, `check_single_loader_ast.py`, raw sample episodes | Semantic unit/offset/polarity spot-check beyond hashes; AST scan of ALL active scripts; any mixed-convention surface in ANY action/obs field |
| **Week 2** | `2027-01-11` | **Layer 3** (Eval harness) + **Layer 4** (Statistics & reporting) | Eval scripts, `holdout22_v2`, pooled stats safetensors, `factory-main-checkpoint.json`, last 5 hourly reports | Train/eval loader parity, `cmd[5]` clamping & replay drift, per-class stats table completeness, denominator/staleness honesty |
| **Week 3** | `2027-01-18` | **Layer 5** (Sealing & upstream sync) + **Layer 6** (CI/CD & regression practice) | HF/GH sealed revisions, NUC mirrors, `SHA256SUMS.txt`, git tracking status, `golden_canary_suite.py`, regression suites | Seal lineage spot-check, registry lag, CI run verification on recent changes, fail-first test check for any incident in prior 30 days |
| **Week 4** | `2027-01-25` | **Layer 7** (Process & governance) + **Carry-over P0/P1 re-verification** | SLA ACK timestamps, idle-box census, builder≠verifier log, `GAP_REGISTER.md` | Every `CODE_PASS_OP_OPEN`/`OPEN` P0/P1 row audited; pickup-watch misses & ruling propagation checked; next month's Week 1 kicks off |

## Standing Gate-Keeping Rule
- If any weekly audit discovers a **P0** gap, the owning training/data lane holds immediately until fixed AND independently re-verified into `GAP_REGISTER.md` as `CLOSED_VERIFIED`.
