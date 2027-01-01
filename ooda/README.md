# `ooda/` — 3-Tier OODA Loop Code & Tooling

Reusable Python tooling for the `zk0` nested 3-tier (`Planner` / `Navigator` / `Driver`) OODA robotics stack (`SO-101 only, TX-101 parity owed`).

## Repo Split (Clean Separation)
- **Code, CLI, specs & unit tests (here on GitHub):** `zk0bot/zk0` (`ooda/`, `docs/3t-ooda/`, and `plugins/zk0-operator/skills/zk0-certified-asset-and-privacy-gate/`).
- **Public assets, 16-view embeddings & 2×/day live bench status card (Hugging Face):** [`hf:datasets/zk0bot/3t-ooda-assets`](https://huggingface.co/datasets/zk0bot/3t-ooda-assets) (pinned in [`zk0 3T OODA Loop & Asset Index`](https://huggingface.co/collections/zk0bot/zk0-3t-ooda-loop-and-asset-index-6b343e24daaf55866fc4dfd4)).
- **Frozen historical SO-101 & LeRobot v3 archive:** [`hf:datasets/zk0bot/so101-popos-community-v3`](https://huggingface.co/datasets/zk0bot/so101-popos-community-v3).

## Files
- `asset_registry.py` — Thin shim delegating to the plugin CLI/loader at [`plugins/zk0-operator/skills/zk0-certified-asset-and-privacy-gate/scripts/asset_registry.py`](../plugins/zk0-operator/skills/zk0-certified-asset-and-privacy-gate/scripts/asset_registry.py) (zero duplication).
- `ooda_extrinsic_guard.py` — `< 1 s` three-zone ORB+RANSAC bump recovery detector (`L0`–`L3`, fail-closed `FAULT` on probe failure).
- `tool_selection_gate.py` — Thin shim delegating to the plugin `tool_selection_gate.py` (fail-closed SPDX / waiver pre-flight gate).
- `pre_push_eval_gate.py` — Fail-closed offline pre-push integrity, self-test, license-hygiene & Sim Twin eval gate.
- `bench_planner_vram_8g_16g.py` — 8 GB / 16 GB VRAM local planner eval harness (`Glimmer 1.5` first).
- `render_3t_ooda_infographic.py` — Mobile-portrait top-down nested 3T OODA infographic generator.
- `sync_public_bench_status.py` — Privacy- & bystander-gated 2×/day publisher to `hf:datasets/zk0bot/3t-ooda-assets` (stages to `--out-dir`; `--dry-run` writes nothing).

- `first_responder_recovery.py` — Task-agnostic 5-stage freeze-first crash recovery (`FREEZE_IN_PLACE` -> triage -> consensus -> bounded micro-recovery -> human escalation), `ReflexCapabilities` / `ContactFrame` (`SO-101` + `tx101_sim_screening_profile()`), and scene-derived `compute_safe_hover_z()`.
- `spatial_3d_worker.py` — Persistent Apache-2.0 `AF_UNIX` 3D spatial worker (`SAM 2.1` + `Depth-Anything-V2-Small-hf` / `DA3` / `map-anything-apache`), fail-closed `Spatial3DClient` (500 ms timeout, 600 ms staleness, 0.5 deg motion guard), 10 mm `VETO_ONLY` demotion, and `normalize_low_light_linear()`.
- `visual_clearance_gate.py` — Two-scale 1:1 cropping (`K_crop`, 560 px windows), 4 physics self-consistency laws, hybrid 2D-fast-path + doubt-threshold -> 0 deg/s stationary hold + 3D spatial escalation, and fail-closed veto-only VLM parser.
- `view_aware_planner.py` — Zero-new-sensor occlusion handling (`RETRACT_AND_REOBSERVE` look-then-act, `visibility_cost` approach ranking, single-camera-sufficient best-view fusion).
- `charuco_dual_cam_calib.py` — Zero-contact dual-camera ChArUco pinhole `(K, dist, R, t)` calibration and stereo triangulation verifier (`< 1.5 px` RMS, `<= 10 mm` 3D error).

## Quick CLI
```bash
ZK0_ASSETS_DIR=/path/to/3t-ooda-assets/assets python ooda/asset_registry.py --info
ZK0_ASSETS_DIR=/path/to/3t-ooda-assets/assets python ooda/asset_registry.py --verify
```
