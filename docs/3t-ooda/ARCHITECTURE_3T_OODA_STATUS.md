# 3-Tier (Planner / Navigator / Driver) × OODA Loop Architecture Status

*Living reference synced with the bench dashboard | Updated: 2026-12-29 17:04 CST | Label: **SO-101 only, TX-101 parity owed***

## 1. Visual Flow Infographic (Top-Down Nested Rally-Car OODA)

![Top-Down Nested 3-Tier Rally-Car OODA Mobile Infographic](https://huggingface.co/datasets/zk0bot/3t-ooda-assets/resolve/main/docs/architecture_3t_ooda_infographic.png)

*Every tier runs its own complete `O → O → D → A` loop at its own rate (`Planner` → Roadmap → `Navigator` → turn-by-turn cues → `Driver` → steering controls). Mobile-portrait `640 px` wide (`2×` supersampled). Regenerate via `python ooda/render_3t_ooda_infographic.py`.*

## 2. Nested 3-Tier × OODA Mapping Table

| Tier & Role | Observe / Orient | Decide / Act | Status |
| :--- | :--- | :--- | :--- |
| **Tier 1 · Planner** (`0.1–1 Hz`, Strategist) | Full cams, joints, memory → build & test `MuJoCo v3` Sim Twin (`0.14 mm`, inventory gate) | Test plans (`Glimmer 1.5` first + `Arasan v27.0 MIT`) → dispatch **Roadmap** | **Twin LIVE** / Glimmer first |
| **Tier 2 · Navigator** (`1–5 Hz`, Co-Driver) | Live cams (`Bump Guard`, `OWLv2+GDINO+SAM 2.1`, **jaw-tip drift detector**) → check reality vs. Roadmap | `Placo` IK + damped `0.85×` XY shift (`DRIFT_ALARM > 35 mm`) → feed **turn-by-turn cues** | **LIVE** (`0.92` IoU, `7.6 px` tip) |
| **Tier 3 · Driver** (`20+ Hz`, Race Driver) | Immediate joints, mA, contact → micro-check (`<50 ms`) + closed-loop Z-servo | Smooth steering (`≤10°/s`) on `STS3215` + report `T1→T2` | **LIVE** (`13 mA`, Z-servo `0.6 mm`) |
| **Safety Guard** (`External`) | Torque, `pan` mA, `42°C`, bystander gate outside all 3 tiers | Hard abort / fold-up park (`Torque_Enable = 0`) | **LIVE** (`1.23°` park err) |

### Real-World Stress-Test Weaknesses Caught & Fixed
1. **Variable gravity droop across pan angles (`28.7 mm` → `10.4 mm`):** Static open-loop droop bias overshot/undershot Z height as `pan` shifted. **Fix:** Added a bounded 6-step **Tier 3 closed-loop encoder Z-servo** (`tools/gate3b_physical_replay.py`), hitting `z_meas = 0.0134 m` (**`0.6 mm`** from `0.014 m` target!).
2. **Soft-close velocity lag (`grip_vel = 300`):** Ramping `46% → 8%` in 1 s outran the physical jaw. **Fix:** Added `100 ms` step settle + `1.2 s` floor hold + jaw-stall contact-knee trigger.
3. **Unconstrained Sim Twin v3 piece classification (`4` black / `6` white kings):** Mask-area heuristics lacked chess-set cardinality rules. **Fix:** Added `reconcile_chess_inventory` in `sim_twin/sim_twin_v3.py` enforcing **`≤ 1K / 1Q / 2B / 2N / 2R / 8P` per color** (`max_pen` dropped `0.199 → 0.140 mm`).
4. **Open-loop camera-to-arm drift at hover:** Added **Tier 2 Navigator live visual-drift detection & accounting** (`--auto-drift-servo`): detects shaded matte-PLA jaw tip (`7.6 px` / `~2 mm` offline), measures live XY drift vs. target (`3.16 mm` live), applies damped `0.85×` shift for `4–35 mm` drift, or escalates to Planner (`> 35 mm`).
5. **Single-view `DINOv2-small` retrieval ceiling (`3/8`–`5/8` Top-1):** Added **v3 hybrid retrieval** (`DINOv2` + `64×64` binary Silhouette IoU + 16-bin width profile + continuous metric bounds) — lifted **noisy `±10%` 2-cam bounds Top-1 to `6/8` (`75%`, `2×` on public-sim-only)**, **`8/8` (`100%`) Top-3**, and **nominal `8/8` (`100%`) Top-1** in `2.2–3.2 ms` CPU!

## 3. Local Planner Selection — **Glimmer 1.5 First (Fail-Fast)**

**Policy update:** Test **`Muse-Glimmer-1.5-30B` FIRST** (`Apache-2.0`, ungated). **If Glimmer 1.5 clears the floor (`>= 95%` JSON tool-call accuracy, `<= 5.0 s`/plan), adopt it immediately and skip benchmarking `Qwen3.6` / `Gemma 4` / `GLM-4.7`.** Only evaluate fallbacks if Glimmer 1.5 misses the floor.

| Order & Model | 8 GB VRAM Recipe | 16 GB VRAM Recipe | Status |
| :--- | :--- | :--- | :--- |
| **1. Glimmer 1.5 30B** | `IQ2_XXS` (~7 GB) | `UD-Q4_K_XL` (~15 GB) | **Test FIRST** (GPU24) |
| **2. Qwen3.6-35B MoE** | `IQ2_XXS` + CPU MoE | `IQ3_XXS` (~14 GB) | Fallback if #1 fails |
| **3. Gemma-4-26B MoE** | `IQ2_XXS` + CPU MoE | `Q4_K_M` (~13 GB) | Fallback if #1 fails |
| **4. GLM-4.7-Flash** | `IQ2_XXS` + CPU MoE | `Q4_K_M` (~14 GB) | `MIT` fallback |

*Context cap `--ctx-size 8192`, KV cache `--cache-type-k q4_0`. Eval harness: `ooda/bench_planner_vram_8g_16g.py` + `reports/chess_ooda_planner_eval_v1.jsonl` (`10/10` `--self-test` PASS).*

## 4. Asset Provenance & Lifecycle Ledger

*Sourced from `assets/index.json` and public PR records. Label: **SO-101 only, TX-101 parity owed**.*

### 4a. Borrowed & Reused (Local · Org · Community)

| Asset / Model | Source | License | Role |
| :--- | :--- | :--- | :--- |
| `so101_arm_v2.xml` | Community + `zk0` | `Apache-2.0` | Base SO-101 MJCF |
| `OWLv2` + `GDINO` + `SAM 2.1` | Community (HF) | `Apache-2.0` | Detect + segment |
| `DINOv2-small` | Community (HF) | `Apache-2.0` | `0.88 ms` lookup |
| `CoACD` / `Placo` / `MuJoCo` | Community | `MIT`/`Apache-2.0` | Hulls, IK, sim |
| Wegiel Royal 30 spec | Vendor + Org | Spec ref | `30 mm` squares |
| Glimmer / Qwen / Gemma / GLM | Community (HF) | `Apache-2.0`/`MIT` | Planner (Glimmer #1) |
| `Arasan v27.0` | Community | `MIT` | Chess move tool |

### 4b. Certified & Indexed (`zk0-asset-index-v1`, `10/10` SHA-256, `49` files)

| Bundle | Tier | License | Views & Notes |
| :--- | :--- | :--- | :--- |
| `so101_follower@2.0.0` | `T1_ESTIMATE` | `Apache-2.0` | `17` files (MJCF+16 STL) |
| `tx101_rc2@1.0.0` | `T1_ESTIMATE` | `Apache-2.0` | `7` files (`tx-101@b5832185`) |
| `wegiel_royal_30_{p,r,n,b,q,k}@2.1` | `T1_ESTIMATE` | `CC-BY-4.0` | `16` STL + `1` local |
| `wegiel_royal_30_board@2.1.0` | `T1_ESTIMATE` | `CC-BY-4.0` | `12 mm` slab |
| `calibration_cube_25mm@1.0.0` | `T1_ESTIMATE` | `CC-BY-4.0` | `25 mm` cube |

*Note: `T2_BENCH_VERIFIED = 0` and `T3_CERTIFIED = 0` until Gate 3b real tactile grasp verification (SO-101) and physical hardware bring-up (TX-101) promote these bundles.*

### 4c. Eliminated as Bad Fit

| Candidate | Reason | Replacement |
| :--- | :--- | :--- |
| `Stockfish` | `GPL-3.0` copyleft | `Arasan v27.0` (`MIT`) |
| `ultralytics` `YOLOv8/v11` | `AGPL-3.0` copyleft | `OWLv2` / `GDINO` |
| `Hunyuan3D v2` / `VGGT` | NC / geo-MAU license | `TripoSR` / `DA3` |
| `CC-BY-NC-SA` stereo line | `CC-BY-NC-SA-4.0` | `MapAnything` Apache |
| `TRELLIS` (core Mac) | CUDA-only extensions | Optional `GPU24` only |
| `cv2.inRange` HSV | Wood bleed `<0.85` IoU | `SAM 2.1` Tiny |
| `Florence-2` (`tf 5.22`) | `forced_bos_token_id` | Caveat logged |
| COCO `RT-DETR` / `RLBench` | Missing/wrong pieces | Wegiel lathe STLs |

### 4d. Created & Shared (Repos & 3T OODA Index)

| Artifact | Where Shared | Status |
| :--- | :--- | :--- |
| `zk0-asset-index-v1` (`10` bundles) | Local + HF `zk0bot` | `8` objects + `2` arms (`16` views) |
| Community Collab Guide | [`plugins/zk0-operator/.../COMMUNITY_ASSET_COLLAB_GUIDE.md`](../../plugins/zk0-operator/skills/zk0-certified-asset-and-privacy-gate/references/COMMUNITY_ASSET_COLLAB_GUIDE.md) | 4-step end-to-end guide |
| Retrieval v4 (16-view+`view_hint`+MV) | Local + HF `zk0bot` | `8/8` hyb noisy, `2/2` MV pass |
| `ZK0-OODA-COMMUNITY-SPEC-V1` Rev 4 | HF `zk0bot` + Drive | Blind-panel PASS |
| Nested 3T OODA mobile map | Local + HF `zk0bot` | `640×1610` PNG |
| `zk0-operator` plugin (3 skills) | Public PR **#182** | `a20894a` (CI green) |
| HF dataset cross-links | Public PR **#183** | `1f2a706` (CI green) |
| Sim Twin v3, `H5`, Gate 3b, eval | Local + HF `zk0bot` | `0` leaks scanned |

*Real `local_only` camera crops and `internal_review/` audits stay strictly local (never uploaded to Hugging Face).*

## 5. Independent Check-Point (`H5_center`) & Retrieval Upgrade Roadmap

### 5a. `H5_center` Legend & Result
- **Lime circle (`○`):** where the closed gripper fingertips **actually appeared** in the real 1080p photo.
- **Pink cross (`+`):** where our camera-to-robot mapping (`H_side` / `H_top`) **predicted** them from joint sensors.
- Target `H5_center = (0.18, -0.14, 0.105)` m (`+108 mm` above board, zero contact): **`side = 0.57 mm`**, **`top = 5.36 mm`** (`droop = 12.64 mm`, `board_diff = 0.02%`, `peak_pan = 13.0 mA`, `park_err = 1.23°`, `Torque_Enable = 0`).

### 5b. Self-Describing Embedding Spec & Cross-View Retrieval **v2 → v3 → v4**

**Canonical `embedding_index_spec` (embedded in `assets/index.json` & every `embeddings/*/manifest.json`):**
- **Model:** `facebook/dinov2-small` (`Apache-2.0`, `384`-d, `float16`, `L2_unit_norm`, `cosine_dot`, ~85 MB RAM, zero CUDA) · Alt: `google/siglip2-base-patch16-224` (`768`-d, opt-in via `--model-id`; **never mix models**).
- **Preprocessing & Gallery:** `224×224` square (`pad_frac=0.10`, neutral-gray `[128,128,128]`, WebP q90, EXIF-stripped); **`16` canonical STL views/piece** (`8` side `25°`, `4` oblique `48°`, `2` top `65°`, `2` fallen `35°`) + `64×64` binary Silhouette IoU + `16`-bin width profile + `view_hint` (`1.0×` match / `0.78×` mismatch).
- **End-to-end CLI & guide:** `python ooda/asset_registry.py --info` · `--verify` · `--reindex-public` · `--reindex-local` → see [`COMMUNITY_ASSET_COLLAB_GUIDE.md`](../../plugins/zk0-operator/skills/zk0-certified-asset-and-privacy-gate/references/COMMUNITY_ASSET_COLLAB_GUIDE.md).

| Mode (8 Held-Out Queries, Zero CUDA) | v2 `DINOv2` | v3 (12v) | v4 (16v + `view_hint`*) |
| :--- | :--- | :--- | :--- |
| **Vis+Shape (`bounds=None`, pub / hyb)** | `3/8` / `5/8` | `3/8` / `6/8` | `3/8` / **`7/8` (`88%`)** |
| **+ Honest `±10%` noisy bounds (pub)** | — | **`6/8`** (`T3 8/8`) | `5/8` (`T3 8/8`) |
| **+ Honest `±10%` noisy bounds (hyb)** | — | `6/8` (`T3 8/8`) | **`8/8` (`100%`, `2.77 ms`)** |
| **+ Verified nominal bounds (pub / hyb)** | `4/8` / `5/8` | `8/8` / `8/8` | **`8/8` / `8/8` (`100%`)** |
| **2-Cam Fusion (`pub_sim`, `±10%` noisy)** | — | — | **`2/2` PASS** (A8 `0.72`, Pen `0.76`) |

*\*Transparent v4 GT audit: visual inspection of raw 1080p crops revealed two pieces previously mislabelled pawns were flat-top rooks (`rook_white_top` next to pen & `rook_dark_side_off` off-board left) and `A8` rook's top box clipped `25 px` off its rim (`[1465,195,1555,325] → [1455,165,1560,290]`). Both original-label (`6/8` hyb noisy, `7/8` T3) and audited-GT (`8/8` hyb noisy) scores are logged in `reports/exploration_retrieval_crossview_v4.json`. Next lever for `pub_sim` (`5/8` noisy): domain-randomized PBR wood sheen & Queen crown-pip textures.*

## 6. Cross-Embodiment Index Consumption & TX-101 RC2 Sim Parity

- **`sim_twin_v3.py` wired to `zk0-asset-index-v1`:** Resolves `so101_follower@2.0.0` directly via `asset_registry.resolve_asset(..., verify_hashes=True)` (zero hardcoded MJCF paths, zero absolute home paths in `chess_bench_twin_v3_live.xml`, `30` bodies, `mjEQ_WELD = 0`, `max_pen = 0.140 mm`).
- **TX-101 RC2 Chess Parity Sweep (`reports/tx101_chess_parity_v1.json`, MuJoCo `3.8.1`, `neq = 1` parallel-jaw only):**
  - Resolved `tx101_rc2@1.0.0` + `wegiel_royal_30_board@2.1.0` + 6 piece bundles (`SHA-256` verified) in **`2.6 ms`**.
  - **Reachability (`board_center = (0.26, 0.0)` m):** **`64/64` squares** w/ outward wrist tilt (`20/64` strict vertical; `mean_err = 0.04 mm`, `max_err = 0.60 mm` at `b5`).
  - **Stock jaw-gap falsifier:** Unmodified RC2 crate jaws close to **`35.7 mm`** (`> 23.6 mm` king base) → **`0.0 mm` pawn lift** (`PASS` falsifier).
  - **`+12 mm` silicone chess-tip pad overlay (`11.8–45.4 mm` gap):** **`6/6` (`100%`) nominal** dynamic lift pass (`67.3–79.5 mm` held above board) and **`24/24` (`100%`) stress sweep** pass (`pawn` & `knight` × `μ ∈ {0.4813, 1.175}` × `±2 mm` × `0.55/0.85 g/cm³`).
  - **Label:** *TX-101 RC2 sim-verified; physical TX-101 hardware parity still owed.*
