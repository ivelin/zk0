# zk0 Familiar-Scene Object Inventory Specification (`zk0-scene-inventory-v1`)

- **Schema:** [`schema/scene_inventory_v1.schema.json`](../schema/scene_inventory_v1.schema.json)
- **Validator:** [`scripts/validate_scene_inventory.py`](../scripts/validate_scene_inventory.py)
- **Worked Example:** [`knowledge/scene_inventory_chess_bench_v1.json`](../knowledge/scene_inventory_chess_bench_v1.json)
- **Governing Panel & Decision Trace:** `judge_panel_v33/FAMILIAR_SCENE_ADAPTER_PANEL_VERDICT_20261231.md` (`4–0` unanimous, superseding `DT-2026-12-31-008`)
- **Purpose:** Single machine-checkable source of truth describing every significant object, fixture, robot, unknown obstacle, and distractor in a **familiar scene** (e.g., `"so101-chess-wegiel30-desk"`, `"kitchen-counter-v1"`, `"electronics-workbench-v1"`), with multi-source provenance, decoupled geometry/physics tiers, hard eval-frame anti-leakage locks, and offline continual per-familiar-scene adapter binding.

---

## 1. Core Architectural Invariants (4-Seat Panel Locked)
1. **One Persistent Inventory & One Lightweight Merged Adapter per Familiar Scene:**
   - The inventory captures *what objects belong in this familiar scene and their intrinsic geometry + physics*, NOT transient frame-by-frame poses (poses live in `scene_state.json`, updated via pose-only sync).
   - One lightweight adapter/checkpoint per familiar scene (`LibreYOLO26m-seg` ~52 MB fp16 + merged `DINOv2-small` LoRA `W+BA` `~4–12 MB`) loads once at scene entry (`<= 0.5 s` swap, **`0 ms` per-frame warm OODA overhead**, **`<= 1.5 GB` perception peak VRAM**).
2. **Decoupled Geometry Tier (`G0..G2`) vs. Physics Tier (`P0..P3`):**
   - Visual adapters refine *visual isolation*, never mass, friction, or inertia.
   - `geom_tier`: `G0_RESIDUAL` (unconfirmed visual obstacle) -> `G1_PROVISIONAL` (candidate mesh) -> `G2_VERIFIED` (eligible for positive synthetic adapter training).
   - `physics_tier`: `P0_UNKNOWN` -> `P1_PRIOR` (vendor/web/KB `[min, max]` interval) -> `P2_OBSERVED` (passive MuJoCo settle verified) -> `P3_PROBED` (real-to-sim contact/grasp replay verified). Visual adapter training does NOT block on `P3_PROBED`; autonomous contact-heavy manipulation DOES.
3. **Mandatory Anti-Poisoning Gates Before Positive Synthetic Training (`G2_VERIFIED`):**
   - `status == "confirmed"` AND `geom_tier == "G2_VERIFIED"` AND `certification_tier in {"T2_VERIFIED", "T3_CERTIFIED"}`,
   - `asset.license_spdx` on the permissive allowlist (`Apache-2.0`, `MIT`, `BSD-*`, `CC-BY-4.0`, `CC0-1.0`) + `stl_headers_scrubbed == true` + pinned `visual_mesh_sha256`,
   - **2-Source Metric Scale Check (`scale_check_2source_passed == true`):** Mesh bbox agrees within **`±5%` (or `±3 mm` floor)** with non-grazing (`theta_c >= 20 deg`) 3D triangulated dimensions AND vendor/KB spec. Disagreement `> 10%` quarantines the object as `status: "conflict_quarantined"` (real metric vision overrides web text).
   - **Geometry & Unoccluded R&C Check:** `origin_convention` + precomputed `mesh_com_xy_by_pose_m` (prevents `12–32 mm` base-origin offset on fallen objects) + unoccluded multi-view **`rc_iou_unoccluded >= 0.65`**.
   - **Bulk-Density Sanity:** `[mass_min_kg, mass_max_kg]` vs mesh volume lies in **`[0.05, 22.0] g/cm³`** (catches `g`/`oz`/`lb` unit errors).
4. **Unconfirmed Residuals (`UNKNOWN_RIGID`):**
   - Never guess an Asset Index mesh into positive training.
   - Live twin: represent as `role: "unknown_rigid"` conservative multi-view visual hull / extruded depth prism (`MoGe-1 r=9` + `theta_c >= 20 deg` views) with **`hull_inflation_mm >= 5.0`** and `[0.3, 3.0] g/cm³` volume-scaled physics intervals.
   - Sim training: render strictly as **`UNLABELED_DISTRACTOR`** negative background.
5. **Zero-Real-Frame Training, Hard SHA-256 Frame Split & Non-Circular S8 Locks:**
   - `adapter_binding.n_real_frames_in_train == 0` (schema const).
   - `frame_split_lock`: `onboarding_frame_sha256s` (symbolic SKU/calibration lookup ONLY; NEVER pixel training) MUST have **empty intersection** with `sealed_eval_frame_sha256s` (read-blocked from training/inventory scripts).
   - `adapter_binding.backbone_family` MUST NOT overlap `adapter_binding.s8_ref_family` (`candidate_backbone_family != s8_ref_family`).
   - Every offline retrain rebuilds from frozen base weights (`rebuild_from_frozen_base: true`) with stratified full-inventory replay (`replay_full_inventory_on_update: true`, `~50%` new/residual, `~50%` previously confirmed `1..N_old`) to guarantee `old_class_recall_drop <= 0.02`.

---

## 2. Object Lifecycle & Stopping Rules
```
G0_RESIDUAL / P0_UNKNOWN   (role=unknown_rigid, +5 mm inflated hull; NOT trained as positive)
        │  multi-view detection + RoboKB / HF / web / vendor spec / OSS KB lookup
        ▼
G1_PROVISIONAL / P1_PRIOR  (candidate mesh + [min,max] physics interval passing 0.05–22 g/cm³)
        │  2-source metric scale check (±5% / ±3 mm; >10% -> conflict_quarantined)
        │  + SPDX allowlist + STL header scrub + R&C IoU >= 0.65
        ▼
G2_VERIFIED / P2_OBSERVED  (eligible_for_adapter_train=true; bumps inventory_revision ->
        │                   queues offline base-rebuild full-replay familiar-scene retrain)
        ▼  real-to-sim physical contact/grasp probe & write-back (twin error <= 3.0 px)
G2_VERIFIED / P3_PROBED    (T3_CERTIFIED; physics_verified_by_replay=true; cleared for contact!)
```

- **Hard Stop — `COMPLETE`:** `100%` of significant task objects at `G2_VERIFIED` (`<= 2%` unexplained significant foreground residual), canonical `bars_clean.md` dual-family blind PASS (`Muse + Grok`, `6/6` traps, decoupled S8), static/passive objects `>= P2_OBSERVED`, manipulated objects at `P3_PROBED`, warm OODA `<= 1.0 s` (`1.5 s` cap), perception peak VRAM `<= 1.5 GB` (`<= 23.0 GB` co-resident).
- **Hard Stop — `PLATEAU`:** If 2 consecutive offline cycles gain `< +0.01` non-grazing IoU AND `< +0.02` recall AND `0` new `G2` promotions, set `adapter_binding.status = "frozen_plateau"`, keep residuals as `UNKNOWN_RIGID` hulls, and escalate to turntable scan / CAD build / physical measurement.


---

## 3. Addendum 2 Extensions (`v1.2`, `DT-2026-12-31-011`) — Knowledge Priors, Cache & Dynamic Task Fidelity Tiers
1. **Orthogonal Task Fidelity Tiers (`task_fidelity_policy`: `F_A_INTERACTION | F_B_COLLISION_ONLY | F_C_BACKGROUND`):**
   - Strictly orthogonal to `geom_tier (G0..G2)`, `physics_tier (P0..P3)`, and `certification_tier (T0..T3)`.
   - Inventory stores `default_tier` and `tier_floor`; runtime computes `fidelity_tier_active = max(task_tier, reach_tier, dynamic_risk_tier)` in `scene_state.json`.
   - **Tier B (`F_B_COLLISION_ONLY`):** Triple geometry (`0 mm` `OpenDiffRast` occlusion mask, `0 mm` `z_down=0` nominal collider, anisotropic `+m_B` keep-out shell `>= 8 mm` well-observed / `15–20 mm` partial / `>= 25 mm` optical hazard or `topple_risk: true`), `no_contact_authorized: true`, never in positive adapter training.
   - **Tier C (`F_C_BACKGROUND`):** Permitted ONLY outside `reach_envelope_guard` (all-link swept `W_reach` over verified hardware stops `+2 deg` dilated by payload/base/calib/flex/floor `>= 50–100 mm`, plus topple-inward, roll-basin, and `bump_guard` anchor exclusions). Validator blocks `F_C_BACKGROUND` if `inside_reach_envelope == true` or `role` is robot/manipulable/container.
2. **Offline-vs-Online 3-Tier Knowledge Lookup Cascade (`knowledge_cache_policy` + `knowledge_lookup_cache`):**
   - `allow_live_network_in_ooda: false` (const). Online OODA (`unshare -rn`) reads ONLY Tier 0 (`scene_inventory.json`, `< 0.1 ms`) and Tier 1 (local read-only Org/RoboKB mirror, `0.5–3 ms`, `$0`). Tier 2 (Org KB sync) and Tier 3 (public vendor/HF/web lookup, symbolic SKU text only, `~$0.03–$0.15`/novel SKU, capped `<= $1.00`/batch) run strictly offline.
3. **Existence-Firewalled Co-Occurrence Priors (`prior_policy` + `co_occurrence_priors[]`):**
   - `max_hop_depth == 1`, acyclic DAG, `evidence_required: true`, `partial_set_allowed: true`, `max_log_odds_boost_nats <= 1.5`, `ood_escape_enabled: true`, `apply_train_prior_debias: true`.
   - Validator enforces `prior_derivation_frame_sha256s` disjoint from `sealed_eval_frame_sha256s`, actual volume-computed density sanity (`mass_kg / bbox_vol_cm3 in [0.005, 22.0] g/cm³`), `synth_dataset_manifest` zero-real-frame cross-check, and direct observation provenance required for every `confirmed` object.
   - **Staging:** `priors_mode` stays **`"OFF"` in `Grid v3.4`**; controlled ON/OFF ablation + 7 new prior-hallucination/tier traps run in **`Grid v3.5`**.
