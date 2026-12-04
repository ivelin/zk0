# FL grid evaluation code (published 2026-12-04)

The offline evaluation code behind the FL grid's 88-episode scoring
table (`experiments/fl-grid-20261128/` on this branch), published under
the founder's ruling of 2026-12-04: publish the reproducibility
artifacts unless an item contains private material.

| File | What it is | sha256 of the original (pre-sanitization) |
|---|---|---|
| `eval_traj.py` | The offline trajectory-scoring script that produced every `summary__*.json` and `eval/<CELL>.json` in the grid records. This is the copy the grid's launch scripts invoke (Stage-1 lineage, `eval-traj-20261122/scripts/eval_traj.py`). | `5ec3da88bef1709f2f7b4b5784b23fb74131c6c343ff210d94409a13e1d965e2` |
| `split88.json` | The 88-episode held-out pool definition (block 18 · eye 20 · ring 20 · tool 20 · cable 10; seed 20261126; episodes 489 and 499 excluded). Byte-identical to the original. | `c261352460c2b3d3de6e3b9f7ad1002eaecfefac37014b36b6b634479d38d433` |
| `merge_lora64.py` | Rebuilds the SC-LORA64 policy with its LoRA adapters and folds them into the dense `merged_round_10` checkpoint that was scored (41.53). | `e5ad68702961a48840fdd8eb99d64a0c53294d31078c70aedae77877cc0e553a` |

## Sanitization (paths only — logic unchanged)

Two hardcoded local machine paths were replaced with placeholders,
following the published records' sanitization pattern:

- `eval_traj.py`: `DS_ROOT` was a local dataset path; it is now
  `"<dataset-root>"`. Set it to your local copy of the public dataset
  `armnet/armnetbench_v01_lerobot_so101` (Hugging Face) before running.
  The script's logic depends on this path pointing at that dataset —
  the placeholder form is the published form, and the value to
  substitute is the dataset root, nothing else.
- `merge_lora64.py`: `FLROOT` was the local FL-grid run root; it is now
  `"<flgrid-run-home>"`. Set it to the root of a local FL-grid run tree
  (the tree containing `repo/` and `configs/SC-LORA64/`).

No score, verdict, date, or logic line was altered. The EXT evaluation
log's `08848553…` hash is the sha256 of the whole `eval-traj-20261122`
tree tar transferred to the desktop scoring seat, not of
`eval_traj.py` alone; the file's own sha256 is `5ec3da88…` above.

## Companion artifacts

The trained checkpoints and the per-episode scoring records these
scripts produced are on Hugging Face:
`zk0bot/fl-grid-20261128-artifacts` (dataset).
