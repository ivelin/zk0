"""Tests for F4.2 / V-2: Check 5 & Check 9 probe videos[cam].relpath safely and fail closed."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import av
import numpy as np

GATE = Path(__file__).resolve().parents[1] / "gates" / "audit_manifest_curation_gate_v5.py"
LOADER = Path(__file__).resolve().parents[1] / "loaders" / "canonical_v56_loader.py"
RULINGS = Path(__file__).resolve().parents[1] / "contracts" / "rulings_registry.json"


def _write_mp4(path: Path, width: int, height: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=20)
        stream.width = width
        stream.height = height
        stream.pix_fmt = "yuv420p"
        frame = av.VideoFrame.from_ndarray(np.zeros((height, width, 3), dtype=np.uint8), format="rgb24")
        for pkt in stream.encode(frame):
            container.mux(pkt)
        for pkt in stream.encode():
            container.mux(pkt)


def _run_gate(tmp_path: Path, row: dict, *, media_root: Path | None = None) -> tuple[int, dict]:
    prompt = "Approach the red wooden block on the mat with your open gripper until fingertips straddle it."
    base_row = {
        "seg_id": "s1", "seal_ref": "seal1", "leg0_verdict": "PASS", "leg2_verdict": "PASS",
        "prompt": prompt, "canonical_label": "approach", "task": "block_stack",
        "source_class": "born_sim", "native_cam_width": 640, "native_cam_height": 480,
        "state_dim": 6, "state_hz": 20.0, "action_hz": 20.0, "fps": 20.0,
        "upscaled_from_below_vga": False, "v53_segment_key": "k1",
    }
    base_row.update(row)
    man = tmp_path / "man.jsonl"
    man.write_text(json.dumps(base_row) + "\n", encoding="utf-8")
    sp = tmp_path / "sp.json"
    sp.write_text(json.dumps({"s1": prompt}), encoding="utf-8")
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"resize_imgs_with_padding": [640, 480], "state_dim": 6, "fps": 20.0, "chunk_size": 50, "tokenizer_max_length": 512}), encoding="utf-8")
    inv = tmp_path / "inv.json"
    inv.write_text(json.dumps({"model_input_channels": [{"name": "frontcam", "classification": "REAL_COMPATIBLE", "hardware_source": "usb_cam"}]}), encoding="utf-8")
    astats = tmp_path / "astats.json"
    astats.write_text(json.dumps({"loader_sha256": "0" * 64, "manifest_sha256": "0" * 64, "per_source_class_action_state_table": {}}), encoding="utf-8")
    out = tmp_path / "out.json"
    cmd = [
        sys.executable, str(GATE),
        "--manifest", str(man), "--sealed-prompts", str(sp),
        "--model-config-json", str(cfg), "--channel-inventory-json", str(inv),
        "--action-stats-json", str(astats), "--canonical-loader-path", str(LOADER),
        "--rulings-registry-json", str(RULINGS), "--out-json", str(out),
    ]
    if media_root is not None:
        cmd.extend(["--media-root", str(media_root)])
    p = subprocess.run(cmd, capture_output=True, text=True)
    assert out.is_file(), f"gate failed to write out-json (rc={p.returncode}): {p.stderr}"
    return p.returncode, json.loads(out.read_text(encoding="utf-8"))


def test_check5_and_check9_pass_with_real_vga_mp4_relpath(tmp_path: Path) -> None:
    mroot = tmp_path / "root"
    _write_mp4(mroot / "media/s1/frontcam.mp4", 640, 480)
    rc, rep = _run_gate(tmp_path, {"videos": {"frontcam": {"relpath": "media/s1/frontcam.mp4"}}}, media_root=mroot)
    c5 = rep["checks"]["5_payload_integrity"]
    c9 = rep["checks"]["9_capacity_match"]
    assert c5["pass"] is True
    assert c5["mp4_probed"] == 1
    assert c5["mp4_bad"] == 0
    assert c9["pass"] is True
    assert c9["probed_min_wh"] == [640, 480]
    assert rc == 2  # Checks 1/4/11 intentionally unset in isolated Check 5/9 unit fixture


def test_check5_fails_closed_when_row_lacks_video_paths(tmp_path: Path) -> None:
    rc, rep = _run_gate(tmp_path, {})
    c5 = rep["checks"]["5_payload_integrity"]
    assert rc == 2
    assert c5["pass"] is False
    assert c5["missing_video_paths"] == 1
    assert c5["mp4_probed"] == 0


def test_check5_and_check9_fail_closed_on_sub_vga_mp4(tmp_path: Path) -> None:
    mroot = tmp_path / "root"
    _write_mp4(mroot / "media/s1/frontcam.mp4", 320, 240)
    rc, rep = _run_gate(tmp_path, {"videos": {"frontcam": {"relpath": "media/s1/frontcam.mp4"}}}, media_root=mroot)
    c5 = rep["checks"]["5_payload_integrity"]
    c9 = rep["checks"]["9_capacity_match"]
    assert rc == 2
    assert c5["pass"] is False
    assert c5["mp4_probed"] == 1
    assert c5["mp4_bad"] == 1
    assert c9["pass"] is False
    assert c9["probed_min_wh"] == [320, 240]


def test_check5_fails_closed_on_corrupt_mp4_and_malformed_entry(tmp_path: Path) -> None:
    mroot = tmp_path / "root"
    _write_mp4(mroot / "media/s1/ok.mp4", 640, 480)
    bad = mroot / "media/s1/corrupt.mp4"
    bad.write_bytes(b"not a valid mp4")
    rc, rep = _run_gate(
        tmp_path,
        {"videos": {"frontcam": {"relpath": "media/s1/ok.mp4"}, "wristcam": {"relpath": "media/s1/corrupt.mp4"}, "topcam": {}}},
        media_root=mroot,
    )
    c5 = rep["checks"]["5_payload_integrity"]
    assert rc == 2
    assert c5["pass"] is False
    assert c5["mp4_probed"] == 1
    assert c5["mp4_bad"] == 2


def test_check5_rejects_traversal_absolute_relpath_and_symlink_escape(tmp_path: Path) -> None:
    mroot = tmp_path / "root"
    outside = tmp_path / "outside.mp4"
    _write_mp4(outside, 640, 480)
    sym = mroot / "media/s1/sym_escape.mp4"
    sym.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(outside, sym)
    rc, rep = _run_gate(
        tmp_path,
        {
            "videos": {
                "frontcam": {"relpath": "../outside.mp4"},
                "wristcam": {"relpath": str(outside)},
                "topcam": {"relpath": "media/s1/sym_escape.mp4"},
            }
        },
        media_root=mroot,
    )
    c5 = rep["checks"]["5_payload_integrity"]
    assert rc == 2
    assert c5["pass"] is False
    assert c5["mp4_probed"] == 0
    assert c5["mp4_bad"] == 3
