---
name: zk0-certified-asset-and-privacy-gate
description: Apply zk0-asset-index-v1 4-tier asset certification (T0_UNTRUSTED to T3_CERTIFIED intrinsic certification plus <1s runtime extrinsic pre-flight), intrinsic-vs-extrinsic bump recovery when cameras/boards/bases shift, fail-closed privacy/provenance release scanning (including .xml/.mjcf/.urdf/.obj/.jsonl and binary .stl 80-byte headers), and physical-arm gentleness checks.
---

# zk0 Certified Asset, Bump Recovery, and Privacy Gate

Use this skill whenever packaging simulation assets, recovering a live robot bench after a camera/board/clamp bump, running physical arm hardware, or preparing datasets/PRs for public release.

## 1. `zk0-asset-index-v1` Four-Tier Trust Ladder

Every asset bundle carries a field-level trust vector; its headline tier is **`min(field_tiers)`**. A clean mesh with guessed mass stays `T1_ESTIMATE`.

| Tier | Allowed Use | Minimum Entry Gate |
| --- | --- | --- |
| `T0_UNTRUSTED` | Quarantine only; never drives live motion | External downloads and newly generated meshes |
| `T1_ESTIMATE` | Offline sim rehearsal and planning drafts | Watertight mesh, `<= 64` vert convex hulls, settling gate (`max_pen <= 2.0 mm`, `mjEQ_WELD=0`), SPDX allowlist (`MIT` / `Apache-2.0` / `CC-BY-4.0`), leaf `SHA-256`, privacy scan (`0` leaks) |
| `T2_BENCH_VERIFIED` | Single-arm bench execution with `< 1 s` pre-flight | Caliper/encoder-FK dimensions (`<= 1.0 mm`), scale-weighed mass, coupon-measured friction pairs, `>= 90%` robustness sweep, real contact regression |
| `T3_CERTIFIED` | Intrinsic-model certified (skips re-modeling & re-weighing; **still runs `< 1 s` extrinsic checks**) | `>= 2` independent benches, cross-arm parity resolved or explicitly scoped, signed manifest, zero open `SUPERSEDED` conflicts |

Always tag single-arm evidence explicitly (for example: `"SO-101 only, TX-101 parity owed"`). Never hide unmeasured masses or friction estimates behind a generic "verified" label.

## 2. Intrinsic-vs-Extrinsic Bump Recovery

Real benches get bumped. Cameras shift, boards rotate, clamps slip. Never wipe prior learning when geometry shifts, and never execute blind open-loop moves on stale transforms:

1. **Detect drift in `< 1 s` across three zones:**
   - **Global background** (detects `L1_CAMERA_BUMP` if shift `> 3.5 px`).
   - **Task surface / board relative to camera** (detects `L2_BOARD_BUMP` if relative shift `> 3.5 px`).
   - **Arm base / clamp relative to camera** (detects `L3_BASE_MOVED` if relative shift `> 6.0 px`).
2. **Partition state strictly:**
   - **Preserve 100% of intrinsic state:** certified asset meshes/dimensions/SHA-256 hashes, actuator gentleness SRAM limits, lookup rules, skill posteriors, and vetted perception models.
   - **Invalidate only extrinsic state:** camera homographies (`H_cam`), board/table pose (`H_board`), arm-to-board transform (`T_arm_to_board`), and live object world poses.
3. **Recover autonomously:** block open-loop motion while `recovery_level != L0_NOMINAL`, re-anchor camera homographies and segment live object poses from fresh masks (`SAM 2.1`), and run a gentle 2-point arm-frame re-anchor if `L3_BASE_MOVED`.

## 3. Fail-Closed Release Privacy & Provenance Gate (`privacy_guard-2.0` Pattern)

Run before every public dataset upload, PR, or Hugging Face commit:

- **Fail-closed bystander detection:** if the face/person detector model is missing or fails to load, return **FAIL (`False, -1`)**, never PASS.
- **No filename-only self-skips:** match canonical resolved paths only so a copied file cannot bypass scanning by renaming.
- **Scan structured robotics formats:** inspect `.py`, `.md`, `.json`, `.jsonl`, `.yaml`, `.xml`, `.mjcf`, `.urdf`, `.sdf`, `.obj`, and the **80-byte header** of binary `.stl` files.
- **Block leaks:** API tokens (`hf_`, `ghp_`, `github_pat_`, `AKIA`), emails/phones/addresses, local home paths, private tailnet / RFC 6598 CGNAT IP ranges, and banned non-commercial toolchain strings in provenance metadata.
- **Never commit internal review notes or raw bench photos with bystanders.**

## 4. Physical Arm Gentleness & Drop-Proof Teardown

Safety lives in an **external Safety Guard** (hardware torque, velocity, and thermal limits plus independent software watchdogs), never inside a learned policy alone:

- **Fold-up-before-pan teardown:** when parking from anywhere outside home, lift/fold up at fixed `shoulder_pan` before panning home and cushioning down. Never sweep diagonally across the workspace.
- **Dedicated sideways-push guard:** monitor `shoulder_pan` current independently (trip on sustained moderate load or instant spike) to catch lateral collisions early.
- **Air-close gripper tare (`~0.3 s`):** re-measure empty-close effort before every session so added tape, foam, or pad wear never triggers false contact grasps.
- **Never exceed actuator thermal caps** and always disable torque (`Torque_Enable = 0`) when idle.

## 5. Runnable Registry CLI, `robot_embodiment` Schema & Collaboration Guide

- **Canonical CLI & loader:** `scripts/asset_registry.py` (also re-exported via `ooda/asset_registry.py`). Supports `ZK0_ASSETS_DIR` env override for testing or pointing at any checkout of [`hf:datasets/zk0bot/3t-ooda-assets`](https://huggingface.co/datasets/zk0bot/3t-ooda-assets):
  ```bash
  ZK0_ASSETS_DIR=/path/to/3t-ooda-assets/assets python scripts/asset_registry.py --info
  ZK0_ASSETS_DIR=/path/to/3t-ooda-assets/assets python scripts/asset_registry.py --verify
  HF_HUB_OFFLINE=1 python scripts/asset_registry.py --render-views 16 --reindex-public
  HF_HUB_OFFLINE=1 python scripts/asset_registry.py --reindex-local
  ```
- **Robot embodiment schema:** `references/robot_embodiment_schema.json` documents `category: "robot_embodiment"` bundles (`so101_follower@2.0.0`, `tx101_rc2@1.0.0`).
- **4-step contributor guide:** `references/COMMUNITY_ASSET_COLLAB_GUIDE.md`.

## 6. Sim Twin Diligence & Anti-Omission Gate

Apply these 5 rules whenever designing, updating, or reviewing a simulation twin:

1. **Object Conservation & Cardinality:** Enforce known-set cardinality ceilings (`<= 1K/1Q/2B/2N/2R/8P` per color) **and** publish an explicit `inventory_conservation` count (`visible`, `missing`, `completeness_status`) — never silently omit occluded/merged pieces or hallucinate missing ones.
2. **Finite Support & Drop-Off Geometry:** Model real finite tabletop/support edges and drop floor below, plus visual `SAFE_OFFBOARD` (green) and `DROP_CLIFF` / `NO-PLACE` (red) zones — never substitute an oversized flat plane that hides overhanging drop risks.
3. **Contact-First Detail Budget:** Prioritize contact surfaces (inner jaw pads, moving-vs-fixed jaw offset, piece convex hulls, board overhang) over non-task clutter.
4. **Raw-Crop Visual GT Audit:** Visually inspect zoomed raw-camera crops and contact sheets *before* quoting benchmark scores so clipped rims or mislabelled look-alikes are caught early.
5. **Automated Pre-Push Regression & Out-of-Set Rejection:** Run `ooda/pre_push_eval_gate.py` (asset SHA-256, SPDX hygiene, Sim Twin settling + conservation, retrieval non-regression, out-of-set distractors returning `T0_UNTRUSTED`, occlusion & lighting stress) fail-closed before every upstream push.
