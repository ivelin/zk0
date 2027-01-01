# Real-to-Sim Grid v2 (100% Local Open-Source Pipeline)

Local-only, network-off real-to-sim reconstruction harness for 3-camera SO-101 tabletop scenes (`SO-101 only, TX-101 parity owed`).

## Components
- `cells/run_cell.py`: Single-command `--block-network` runner for `V2_C0..V2_C4` and mandatory negative controls (`V2_NEG_A_shifted_1sq`, `V2_NEG_B_shuffled_ids`), using only permissive open-source models (Apache-2.0 / MIT / BSD).
- `cells/scene_builder.py`: Two-tier MuJoCo MJCF exporter (`mjEQ_WELD=0`, Tier-1 obstacle voxels on `contype="4"`, Tier-2 freejoint rigid objects, exact convex-hull depenetration, 500-step undamped settle).
- `cells/piece_fitter_6dof.py`: Multi-view 3-camera 2D->3D fusion and MuJoCo Render-and-Compare 6-DoF fitter.
- `scripts/calibrate_static_3cam.py`: Zero-target-sheet 3-static-camera pinhole calibration (`MapAnything-Apache` + viewpoint-warped `Kornia LoFTR` + groove-masked rectified `sym180` + planar `IPPE`).
- `scripts/bump_guard.py`: Online local camera bump detector (`> 3.0 px` drift -> `STALE` -> online IPPE refit -> held-out verification, fail-closed).
- `scripts/train_rfdetr_wegiel_synth.py`: Synthetic-only MuJoCo dataset generator and Apache-2.0 `RF-DETR-Seg-Small` trainer.
- `scripts/glimmer_ooda_tool.py`: Offline loopback `llama-server` 3T planner (`Muse-Glimmer-1.5-30B-UD-Q4_K_XL`) invoking the winning local Real2Sim cell as a callable tool (`Torque_Enable=0`, zero outbound calls).
- `scripts/run_isolated_judge_panel.py`: Anonymized read-only sandbox builder and cross-family isolated judge orchestrator (C12 compliant).

## Offline Single-Command Example
```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MUJOCO_GL=egl \
  python sim/real2sim_grid_v2/cells/run_cell.py \
  --cell V2_C2_rfdetr_seg_3cam_mapanything_6dof --seed 101 --block-network
```
