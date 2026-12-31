#!/usr/bin/env python3
"""Self-contained CI regression suite for zk0 factory-v2.2 gates & canonical loader.

Runs on GitHub Actions `ubuntu-latest` with ZERO private dataset dependencies.
Exercises known-truth synthetic episodes + adversarial bypasses for:
  - canonical_v56_loader (R01-R04, R10, R11)
  - audit_manifest_curation_gate_v5 (Checks 1-11, isolated failures)
  - check_single_loader_ast_v2 (alias/import/chained/importlib bans)
  - fence4_learn_and_execute_gate (>30m strict checks)
  - eval_parity_helpers (Chain-500 fence, v1 SHA ban, non-assert m.neq, NaN replay)
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "loaders"))
sys.path.insert(0, str(ROOT / "gates"))

import canonical_v56_loader as L  # noqa: E402
import eval_parity_helpers as E  # noqa: E402

GATE_CLI = ROOT / "gates" / "audit_manifest_curation_gate_v5.py"
AST_CLI = ROOT / "gates" / "check_single_loader_ast_v2.py"
FENCE4_CLI = ROOT / "gates" / "fence4_learn_and_execute_gate.py"
LOADER_PATH = ROOT / "loaders" / "canonical_v56_loader.py"
REGISTRY_PATH = ROOT / "contracts" / "rulings_registry.json"


def _synth_clean_arrays(seed: int = 7, n: int = 60) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    q = np.zeros((n, 6), dtype=np.float32)
    a = np.zeros((n, 6), dtype=np.float32)
    for t in range(n):
        arm4 = rng.uniform(-20.0, 20.0, size=4)
        wr = float(rng.uniform(-30.0, 30.0))
        if t < 20:
            gq, ga = 82.0, 0.0
        elif t < 40:
            frac = (t - 20) / 19.0
            gq, ga = 82.0 - frac * 53.0, frac * 100.0
        else:
            gq, ga = 29.0, 100.0
        q[t] = [*arm4, wr, gq]
        a[t] = [*arm4, wr - 90.0, ga]
    return q, a


def test_r01_real_rgb_inverted_polarity_rejected() -> None:
    q, a = _synth_clean_arrays()
    # Simulate real_rgb: wr lag=0, positive corr(q5, a5)
    a_real = q.copy()
    rep = L.check11_verify_arrays(q, a_real, source_class="real_rgb", approach_slice=(0, 20), hold_slice=(40, 60))
    assert rep["pass"] is False
    assert any("wrist_roll" in e for e in rep["failures"])
    assert any("inverted" in e for e in rep["failures"])


def test_r02_prompt_parity_strict() -> None:
    rows = [{"seg_id": "s1", "prompt": "Approach the red block on the mat cleanly."}]
    assert L.assert_manifest_prompt_parity({"s1": "Approach the red block on the mat cleanly."}, rows)["pass"] is True
    with pytest.raises(ValueError):
        L.assert_manifest_prompt_parity({"s1": "Approach the red block on the mat cleanly.\n"}, rows)
    with pytest.raises(ValueError):
        L.assert_manifest_prompt_parity({"s1": "OLD STALE PROMPT"}, rows)
    with pytest.raises(ValueError):
        L.assert_manifest_prompt_parity({}, [])


def test_r03_subvga_rejected_vga_and_720p_pass() -> None:
    with pytest.raises(ValueError):
        L.preprocess_frame_to_512(np.zeros((240, 320, 3), dtype=np.uint8))
    assert L.preprocess_frame_to_512(np.zeros((480, 640, 3), dtype=np.uint8)).shape == (3, 512, 512)
    assert L.preprocess_frame_to_512(np.zeros((720, 1280, 3), dtype=np.uint8)).shape == (3, 512, 512)


@pytest.mark.parametrize(
    "kw",
    [
        dict(camera1_key="front", camera2_key="cam_overhead", camera3_key=None),
        dict(camera1_key="front", camera2_key="observation.images.cam_top", camera3_key=None),
        dict(camera1_key="front", camera2_key="wrist", camera3_key="cam_side"),
        dict(camera1_key="front", camera2_key="wrist", camera3_key="cam_right"),
        dict(camera1_key="front", camera2_key="", camera3_key=None),
        dict(camera1_key="wrist", camera2_key="wrist", camera3_key=None),
    ],
)
def test_r04_camera_slot_scramble_blocked(kw: dict) -> None:
    with pytest.raises(ValueError):
        L.resolve_camera_slots(**kw)


def test_r10_resample_fixed_step_and_chunk_t_plus_1() -> None:
    arr30 = np.tile(np.arange(31, dtype=np.float32)[:, None], (1, 6))
    assert L.resample_to_20hz(arr30, 30.0).shape == (21, 6)
    with pytest.raises(ValueError):
        L.resample_to_20hz(arr30, float("inf"))
    q, a = _synth_clean_arrays()
    ds = L.CanonicalActionDataset([{"seg_id": "s", "q_arr": q, "a_arr": a}], split="train", chunk_size=10)
    ev = L.CanonicalActionDataset([{"seg_id": "e", "q_arr": q, "a_arr": a}], split="eval", chunk_size=10)
    L.assert_eval_parity(ds, ev)
    assert len(ds) == 1 and ds[0]["seg_id"] == "s"
    _, ch, pad = ds.build_action_chunk(0, 5)
    assert np.allclose(ch[0], a[6]) and pad.shape == (10,)


def test_full_11check_gate_clean_and_fail_closed() -> None:
    q, a = _synth_clean_arrays()
    prompt = "Approach the red wooden block on the mat with your open gripper."
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        rows = [
            {
                "seg_id": f"s{i}", "seal_ref": "seal-v1", "leg0_verdict": "PASS", "leg2_verdict": "PASS",
                "prompt": prompt, "task": "block_stack", "canonical_label": "approach",
                "source_class": "born_sim_410", "native_cam_width": 640, "native_cam_height": 480,
            }
            for i in range(2)
        ]
        mp = d / "m.jsonl"
        mp.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        sp = d / "sp.json"
        sp.write_text(json.dumps({r["seg_id"]: prompt for r in rows}))
        sl = d / "sl.json"
        sl.write_text(json.dumps({"seals": {"seal-v1": {"status": "SEALED"}}}))
        ex = d / "ex.jsonl"
        ex.write_text(json.dumps({"seg_id": "ho_1", "scene_id": "ho_s1"}) + "\n")
        cfg = d / "cfg.json"
        cfg.write_text(json.dumps({"resize_imgs_with_padding": [640, 480], "state_dim": 6, "fps": 20.0, "tokenizer_max_length": 512}))
        inv = d / "inv.json"
        inv.write_text(json.dumps({"model_input_channels": [{"name": "frontcam", "classification": "REAL_COMPATIBLE", "hardware_source": "usb"}]}))
        tbl = L.build_per_source_class_action_state_table(
            {
                "born_sim_410": (q, a, {"approach_slice": (0, 20), "hold_slice": (40, 60)}),
                "EVAL_ONLY::holdout22_v2": (q, a, {"approach_slice": (0, 20), "hold_slice": (40, 60)}),
            },
            manifest_sha256=L.sha256_file(mp),
        )
        st = d / "st.json"
        st.write_text(json.dumps(tbl))
        out = d / "out.json"
        cmd = [
            sys.executable, str(GATE_CLI), "--manifest", str(mp), "--sealed-prompts", str(sp),
            "--seal-ledger-json", str(sl), "--eval-exclude-jsonl", str(ex),
            "--allow-skip-vga",
            "--model-config-json", str(cfg), "--channel-inventory-json", str(inv),
            "--action-stats-json", str(st), "--canonical-loader-path", str(LOADER_PATH),
            "--rulings-registry-json", str(REGISTRY_PATH), "--out-json", str(out),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True)
        rep = json.loads(out.read_text())
        assert p.returncode == 0 and len(rep["checks"]) == 11 and rep["overall_mechanical_pass"] is True

        # Non-object JSON [] fails closed in Check 11
        st.write_text("[]")
        p2 = subprocess.run(cmd, capture_output=True, text=True)
        rep2 = json.loads(out.read_text())
        assert p2.returncode == 2 and rep2["checks"]["11_action_convention_and_dist"]["pass"] is False


def test_ast_v2_bans_aliases_and_chained_imports() -> None:
    bad_snippets = [
        "import run_v55_6k_train\n",
        "from pyarrow import parquet as p\np.read_table('x.parquet')\n",
        "import av as _av\n_av.open('x.mp4')\n",
        "from av import open as av_open\nav_open('x.mp4')\n",
        "import numpy as npy\nnpy.load('x.npy')\n",
        "import pandas as pd\npd.read_parquet('x.parquet')\n",
        "from importlib import import_module\nimport_module('v5_freeze_v2_data')\n",
        "import pyarrow\npyarrow.parquet.read_table('x.parquet')\n",
        "x = d.get(key='gt')\n",
    ]
    with tempfile.TemporaryDirectory() as tmp:
        for i, code in enumerate(bad_snippets):
            fp = Path(tmp) / f"bad_{i}.py"
            fp.write_text(code)
            p = subprocess.run([sys.executable, str(AST_CLI), str(fp)], capture_output=True, text=True)
            assert p.returncode == 2, f"AST missed snippet {i}: {code}"
        p_ok = subprocess.run([sys.executable, str(AST_CLI), str(LOADER_PATH)], capture_output=True, text=True)
        assert p_ok.returncode == 0


def test_fence4_and_eval_helpers_fail_closed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        bp = Path(tmp) / "f4.json"
        bp.write_text(json.dumps({"planned_gpu_minutes": -1}))
        assert subprocess.run([sys.executable, str(FENCE4_CLI), "--spec-json", str(bp)], capture_output=True).returncode == 2
        bp.write_text(json.dumps({"planned_gpu_minutes": 180, "loader_sha256": "abc", "required_sim_source_classes": ["born_sim_410"], "learn_and_execute_evidence": {}}))
        assert subprocess.run([sys.executable, str(FENCE4_CLI), "--spec-json", str(bp)], capture_output=True).returncode == 2

    with pytest.raises(RuntimeError):
        E.require_mujoco_410_and_zero_neq("4.1.0", True, scene_id="s")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        E.clamp_and_log_grip_cmd(np.array([0, 0, 0, 0, 0, float("nan")]))
    with pytest.raises(RuntimeError):
        E.fence_eval_chain_500(["V6-EVAL-CHAIN-500-ep001"], final_seal_eval=True, muse_auth_ref="trust_me_bro")
    with pytest.raises(ValueError):
        E.assert_replay_within_bounds(float("nan"), 0.0, scene_id="s")
    with pytest.raises(ValueError):
        E.assert_replay_within_bounds(-0.1, 0.0, scene_id="s")
    c, cl, raw_g, cl_g = E.clamp_and_log_grip_cmd(np.array([0, 0, 0, 0, 0, 127.0]))
    assert cl is True and raw_g == 127.0 and cl_g == 100.0 and c[5] == 100.0
