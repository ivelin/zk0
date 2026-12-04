import os, sys, shutil
FLROOT = "<flgrid-run-home>"  # local root of the FL-grid run tree; set to your local copy
sys.path.insert(0, os.path.join(FLROOT, "repo"))
os.chdir(os.path.join(FLROOT, "configs", "SC-LORA64"))
import torch
from safetensors.torch import load_file, save_file
from src.server.server_utils import load_template_dataset_meta
from src.training.model_utils import get_model
from src.training.lora_scope import apply_trainable_scope, merge_lora_

CKPT = os.path.join(FLROOT, "configs/SC-LORA64/outputs/2026-12-03_13-01-59/models/checkpoint_round_10")
OUT = os.path.join(FLROOT, "runs/SC-LORA64/merged_round_10")
meta = load_template_dataset_meta()
policy = get_model(dataset_meta=meta)
apply_trainable_scope(policy, "lora64", screening_seed=1000, lora_rank=64)
sd = load_file(os.path.join(CKPT, "model.safetensors"))
missing, unexpected = policy.load_state_dict(sd, strict=False)
print("load: missing", len(missing), "unexpected", len(unexpected))
assert not missing and not unexpected
n = merge_lora_(policy)
print("merged adapters:", n)
assert n == 303
dense = {k: v.detach().cpu().contiguous() for k, v in policy.state_dict().items()}
print("dense keys:", len(dense))
assert len(dense) == 500
os.makedirs(OUT, exist_ok=True)
for f in os.listdir(CKPT):
    if f != "model.safetensors":
        src = os.path.join(CKPT, f)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(OUT, f))
        elif os.path.isdir(src):
            shutil.copytree(src, os.path.join(OUT, f), dirs_exist_ok=True)
save_file(dense, os.path.join(OUT, "model.safetensors"), metadata={"format": "pt"})
print("saved merged ->", OUT)
