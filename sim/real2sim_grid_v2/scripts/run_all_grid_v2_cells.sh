#!/usr/bin/env bash
set -euo pipefail

ROOT="${ZK0_GRID_V2_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PY="${ZK0_GRID_V2_PYTHON:-$ROOT/.venv/bin/python}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MUJOCO_GL=egl
export PYTHONUNBUFFERED=1

CELLS=(
  "V2_C0_classical_3cam_ba"
  "V2_C1_mapanything_3cam_owlv2_sam2"
  "V2_C2_rfdetr_seg_3cam_mapanything_6dof"
  "V2_C3_moge1_kornia_rfdetr_6dof"
  "V2_C4_calibfree_mapanything_rfdetr"
  "V2_NEG_A_shifted_1sq"
  "V2_NEG_B_shuffled_ids"
)

mkdir -p "$ROOT/runs/logs"

for cell in "${CELLS[@]}"; do
  for seed in 101 202; do
    echo ">>> Running $cell (seed=$seed, network hard-blocked)..."
    "$PY" "$ROOT/cells/run_cell.py" --cell "$cell" --seed "$seed" --block-network \
      2>&1 | tee "$ROOT/runs/logs/${cell}_seed_${seed}.log"
  done
done

echo ">>> Computing builder-side metrics (strictly labeled BUILDER-REPORTED, NOT VERIFIED)..."
"$PY" "$ROOT/scripts/compute_builder_metrics.py"
