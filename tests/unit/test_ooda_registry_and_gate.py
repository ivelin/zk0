"""Offline pure-CPU unit tests for zk0-asset-index-v1 registry CLI, schema, gates, and sync."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import pathlib
import subprocess
import sys
import types

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
CANONICAL_REGISTRY = (
    REPO_ROOT
    / "plugins"
    / "zk0-operator"
    / "skills"
    / "zk0-certified-asset-and-privacy-gate"
    / "scripts"
    / "asset_registry.py"
)
SCHEMA_PATH = (
    REPO_ROOT
    / "plugins"
    / "zk0-operator"
    / "skills"
    / "zk0-certified-asset-and-privacy-gate"
    / "references"
    / "robot_embodiment_schema.json"
)
SHIM_REGISTRY = REPO_ROOT / "ooda" / "asset_registry.py"
TOOL_GATE_SHIM = REPO_ROOT / "ooda" / "tool_selection_gate.py"
EXTRINSIC_GUARD = REPO_ROOT / "ooda" / "ooda_extrinsic_guard.py"
SYNC_STATUS = REPO_ROOT / "ooda" / "sync_public_bench_status.py"


def _load_module(name: str, path: pathlib.Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_shim_exports_match_canonical() -> None:
    canon = _load_module("test_canon_asset_reg", CANONICAL_REGISTRY)
    shim = _load_module("test_shim_asset_reg", SHIM_REGISTRY)
    assert shim.DEFAULT_EMBEDDING_INDEX_SPEC == canon.DEFAULT_EMBEDDING_INDEX_SPEC
    assert shim.ALLOWED_SPDX_LICENSES == canon.ALLOWED_SPDX_LICENSES
    assert callable(shim.package_asset)
    assert callable(shim.resolve_asset)
    assert callable(shim.verify_asset_hashes)
    assert callable(shim.main)
    # PROJECT_DIR must resolve to repo root, never inside plugins/.../scripts
    assert "scripts" not in str(canon.PROJECT_DIR)
    assert canon.PROJECT_DIR == REPO_ROOT


def test_license_allowlist_and_embedding_spec() -> None:
    ar = _load_module("test_ar_lic", CANONICAL_REGISTRY)
    for ok_lic in ("MIT", "Apache-2.0", "CC-BY-4.0"):
        ar.check_license_permissive(ok_lic)
    for bad_lic in ("CC-BY-NC-4.0", "AGPL-3.0", "BSD-3-Clause", "", None, ["MIT"]):
        with pytest.raises(ar.AssetRegistryError):
            ar.check_license_permissive(bad_lic)

    spec = ar.DEFAULT_EMBEDDING_INDEX_SPEC
    assert spec["default_model_id"] == "facebook/dinov2-small"
    assert spec["dim"] == 384
    assert spec["dtype"] == "float16"
    assert spec["zero_cuda"] is True


def test_view_hint_and_continuous_bounds() -> None:
    ar = _load_module("test_ar_views", CANONICAL_REGISTRY)
    assert ar._classify_view_tag("stl_dark_side_000") == "side"
    assert ar._classify_view_tag("stl_light_oblique_090") == "oblique"
    assert ar._classify_view_tag("stl_dark_top_045") == "top"
    assert ar._classify_view_tag("stl_light_fallen_210") == "fallen"
    assert ar._classify_view_tag("real_crop_custom") == "unknown"

    assert ar._view_weight("side", "side") == pytest.approx(1.0)
    assert ar._view_weight("unknown", "side") == pytest.approx(1.0)
    assert ar._view_weight("top", "side") == pytest.approx(0.78)

    assert ar._continuous_bounds_score([20.0, 20.0, 36.0], [20.0, 20.0, 36.0]) == pytest.approx(1.0)
    assert ar._continuous_bounds_score([18.0, 18.0, 32.0], [20.0, 20.0, 36.0]) < 1.0


def _make_dummy_asset(
    ar: types.ModuleType,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    asset_id: str = "dummy_arm",
) -> pathlib.Path:
    assets_dir = tmp_path / "assets"
    monkeypatch.setattr(ar, "ASSETS_DIR", assets_dir)
    monkeypatch.setattr(ar, "INDEX_PATH", assets_dir / "index.json")

    dummy_xml = tmp_path / f"{asset_id}.xml"
    dummy_xml.write_text("<mujoco model='dummy'/>\n", encoding="utf-8")
    ar.package_asset(
        asset_id=asset_id,
        version="1.0.0",
        category="robot_embodiment",
        title="Dummy Test Arm",
        trust_tier="T1_ESTIMATE",
        license_spdx="Apache-2.0",
        files_to_copy=[(dummy_xml, "mjcf/dummy_arm.xml", "mujoco_mjcf")],
        intrinsic={
            "dof": 6,
            "joints": ["j1", "j2", "j3", "j4", "j5", "j6"],
            "gripper": {"type": "parallel_jaw", "tcp_site": "tcp"},
        },
        extrinsic_required_runtime=["base_mount_world_xyz_m", "air_close_gripper_tare"],
    )
    return assets_dir


def test_robot_embodiment_roundtrip_and_tamper_detection(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ar = _load_module("test_ar_rt", CANONICAL_REGISTRY)
    assets_dir = _make_dummy_asset(ar, tmp_path, monkeypatch)

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    res = ar.resolve_asset("dummy_arm", min_tier="T1_ESTIMATE")
    meta = res["meta"]
    for req_key in schema["required"]:
        assert req_key in meta, f"Missing schema-required field: {req_key}"
    for intr_key in schema["properties"]["intrinsic"]["required"]:
        assert intr_key in meta["intrinsic"], f"Missing intrinsic field: {intr_key}"

    assert res["trust_tier"] == "T1_ESTIMATE"
    assert res["meta"]["category"] == "robot_embodiment"

    miss = ar.resolve_asset("unknown_mug_not_indexed")
    assert miss["trust_tier"] == "T0_UNTRUSTED"

    pkg_xml = assets_dir / "dummy_arm@1.0.0" / "mjcf" / "dummy_arm.xml"
    pkg_xml.write_text("<mujoco model='tampered'/>\n", encoding="utf-8")
    with pytest.raises(ar.AssetRegistryError):
        ar.verify_asset_hashes("dummy_arm")


def test_asset_registry_denies_missing_sha_traversal_revoked_and_tampered_npy(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ar = _load_module("test_ar_sec", CANONICAL_REGISTRY)
    assets_dir = _make_dummy_asset(ar, tmp_path, monkeypatch)

    # 1. Missing / empty asset_json_sha256 must fail closed
    reg = ar.load_registry()
    orig_sha = reg["assets"]["dummy_arm"]["asset_json_sha256"]
    reg["assets"]["dummy_arm"]["asset_json_sha256"] = ""
    ar.INDEX_PATH.write_text(json.dumps(reg), encoding="utf-8")
    with pytest.raises(ar.AssetRegistryError, match="asset_json_sha256"):
        ar.verify_asset_hashes("dummy_arm")
    del reg["assets"]["dummy_arm"]["asset_json_sha256"]
    ar.INDEX_PATH.write_text(json.dumps(reg), encoding="utf-8")
    with pytest.raises(ar.AssetRegistryError, match="asset_json_sha256"):
        ar.verify_asset_hashes("dummy_arm")
    reg["assets"]["dummy_arm"]["asset_json_sha256"] = orig_sha
    ar.INDEX_PATH.write_text(json.dumps(reg), encoding="utf-8")

    # 2. Path traversal must fail closed on package_asset and verify/resolve
    dummy_xml = tmp_path / "dummy_arm.xml"
    with pytest.raises(ar.AssetRegistryError):
        ar.package_asset(
            asset_id="../escape",
            version="1.0.0",
            category="robot_embodiment",
            title="Bad",
            trust_tier="T1_ESTIMATE",
            license_spdx="Apache-2.0",
            files_to_copy=[(dummy_xml, "a.xml", "mujoco_mjcf")],
            intrinsic={},
            extrinsic_required_runtime=[],
        )
    with pytest.raises(ar.AssetRegistryError):
        ar.package_asset(
            asset_id="safe_arm",
            version="1.0.0",
            category="robot_embodiment",
            title="Bad",
            trust_tier="T1_ESTIMATE",
            license_spdx="Apache-2.0",
            files_to_copy=[(dummy_xml, "../../escape.xml", "mujoco_mjcf")],
            intrinsic={},
            extrinsic_required_runtime=[],
        )
    bad_reg = json.loads(ar.INDEX_PATH.read_text(encoding="utf-8"))
    bad_reg["assets"]["dummy_arm"]["package_dir"] = "../outside"
    ar.INDEX_PATH.write_text(json.dumps(bad_reg), encoding="utf-8")
    with pytest.raises(ar.AssetRegistryError, match="traversal"):
        ar.verify_asset_hashes("dummy_arm")
    bad_reg["assets"]["dummy_arm"]["package_dir"] = "dummy_arm@1.0.0"
    ar.INDEX_PATH.write_text(json.dumps(bad_reg), encoding="utf-8")

    # 3. Revoked flag must fail closed in resolve_asset and verify_asset_hashes
    meta_path = assets_dir / "dummy_arm@1.0.0" / "asset.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["revoked"] = True
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    bad_reg["assets"]["dummy_arm"]["asset_json_sha256"] = hashlib.sha256(meta_path.read_bytes()).hexdigest()
    ar.INDEX_PATH.write_text(json.dumps(bad_reg), encoding="utf-8")
    with pytest.raises(ar.AssetRegistryError, match="REVOKED"):
        ar.verify_asset_hashes("dummy_arm")
    with pytest.raises(ar.AssetRegistryError, match="REVOKED"):
        ar.resolve_asset("dummy_arm")

    # 4. Tampered embedding .npy must fail SHA-256 check before np.load
    import numpy as np

    meta["revoked"] = False
    emb_dir = assets_dir / "dummy_arm@1.0.0" / "embeddings" / "dinov2_vits14_v1"
    emb_dir.mkdir(parents=True, exist_ok=True)
    npy_path = emb_dir / "multiview.fp16.npy"
    np.save(str(npy_path), np.zeros((1, 384), dtype=np.float16))
    meta["retrieval"] = {
        "embeddings": {
            "dinov2_vits14_v1_multiview_fp16": {
                "tensor_path": "embeddings/dinov2_vits14_v1/multiview.fp16.npy",
                "sha256": "0" * 64,
            }
        }
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    bad_reg["assets"]["dummy_arm"]["asset_json_sha256"] = hashlib.sha256(meta_path.read_bytes()).hexdigest()
    ar.INDEX_PATH.write_text(json.dumps(bad_reg), encoding="utf-8")
    monkeypatch.setattr(ar, "_encode_rgb_images", lambda _imgs, model_id="": np.zeros((1, 384), dtype=np.float32))
    monkeypatch.setattr(ar, "_mask_and_crop_square_rgb", lambda _im, _m=None, size=224, pad_frac=0.10: np.zeros((224, 224, 3), dtype=np.uint8))
    np_load_called = False
    orig_np_load = np.load

    def _guard_np_load(*a: object, **kw: object) -> object:
        nonlocal np_load_called
        np_load_called = True
        return orig_np_load(*a, **kw)

    monkeypatch.setattr(np, "load", _guard_np_load)
    with pytest.raises(ar.AssetRegistryError, match="SHA-256 mismatch on embedding tensor"):
        ar.match_asset_from_crop(np.zeros((32, 32, 3), dtype=np.uint8))
    assert not np_load_called, "np.load must never be called before SHA-256 verification!"

    # Also verify missing sha256 on embedding tensor fails closed before np.load
    meta["retrieval"]["embeddings"]["dinov2_vits14_v1_multiview_fp16"]["sha256"] = ""
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    bad_reg["assets"]["dummy_arm"]["asset_json_sha256"] = hashlib.sha256(meta_path.read_bytes()).hexdigest()
    ar.INDEX_PATH.write_text(json.dumps(bad_reg), encoding="utf-8")
    with pytest.raises(ar.AssetRegistryError, match="Missing or empty embedding sha256"):
        ar.match_asset_from_crop(np.zeros((32, 32, 3), dtype=np.uint8))
    assert not np_load_called


def test_tool_selection_gate_shim_enforces_pr182_fixes(tmp_path: pathlib.Path) -> None:
    proc = subprocess.run([sys.executable, str(TOOL_GATE_SHIM), "--self-test"], capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0, f"shim --self-test failed: {proc.stdout}\n{proc.stderr}"
    assert "SELF-TEST: PASS" in proc.stdout

    gate = _load_module("test_tool_gate_shim", TOOL_GATE_SHIM)
    registry = {
        "license_allowlist": ["MIT", "Apache-2.0", "CC-BY-4.0"],
        "disqualified_traps": [
            {"pattern": "ultralytics", "severity": "hard_block", "reason": "AGPL-3.0 copyleft"}
        ],
        "deprecated_heuristics": [
            {
                "id": "naive_hsv_seg",
                "patterns": ["cv2.inRange"],
                "requires_one_of": ["Sam2Model", "SAM2", "TOOL_SELECTION_WAIVER:"],
                "reason": "Use SAM 2.1 or explicit 3-field TOOL_SELECTION_WAIVER",
            }
        ],
    }
    # Inline-comment trap bypass must still be blocked
    bad_agpl = gate.check_script_text("from ultralytics import YOLO  # banned\n", "bad.py", registry)
    assert any(f["rule"] == "disqualified_trap:ultralytics" for f in bad_agpl)

    # Comment-only replacement token must fail closed
    bad_comment_only = gate.check_script_text("# TODO: Sam2Model\nm = cv2.inRange(hsv, lo, hi)\n", "c.py", registry)
    assert any(f["rule"] == "deprecated_heuristic:naive_hsv_seg" for f in bad_comment_only)

    # Empty or incomplete waiver must fail closed
    for bad_w in ("# TOOL_SELECTION_WAIVER:\n", "# TOOL_SELECTION_WAIVER: only_one\n"):
        res = gate.check_script_text(bad_w + "mask = cv2.inRange(hsv, lo, hi)\n", "w_bad.py", registry)
        assert any(f["rule"] == "deprecated_heuristic:naive_hsv_seg" for f in res)

    # Proper 3-field waiver passes
    waived = gate.check_script_text(
        "# TOOL_SELECTION_WAIVER: bench-001, unit test fallback, 2027-02-01\nmask = cv2.inRange(hsv, lo, hi)\n",
        "ok_hsv.py",
        registry,
    )
    assert waived == []

    # Manifest missing/null/empty/non-string license must fail closed
    for bad_payload in ({}, {"license_spdx": None}, {"license_spdx": ""}, {"license_spdx": ["MIT"]}):
        mp = tmp_path / "m.json"
        mp.write_text(json.dumps(bad_payload), encoding="utf-8")
        assert gate.check_manifest(mp, registry)


def test_extrinsic_guard_fails_closed_on_dark_and_missing_frames(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np

    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError:
        class _FakeOrb:
            def detectAndCompute(self, _img: object, _mask: object = None) -> tuple[list[object], None]:
                return [], None

        fake_cv2 = types.SimpleNamespace(
            IMREAD_GRAYSCALE=0,
            imread=lambda path, _flags=0: np.zeros((1080, 1920), dtype=np.uint8) if pathlib.Path(path).is_file() else None,
            ORB_create=lambda _n=1500: _FakeOrb(),
        )
        monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
        cv2 = None

    eg = _load_module("test_ext_guard", EXTRINSIC_GUARD)

    # Missing frame raises FileNotFoundError explicitly
    missing = tmp_path / "nope.png"
    with pytest.raises(FileNotFoundError):
        eg.evaluate_drift(missing, missing, missing, missing)

    # Dark / featureless frames must return FAULT, motion disallowed, human ack required, exit 2
    dark = np.zeros((1080, 1920), dtype=np.uint8)
    paths = [tmp_path / f"{n}.png" for n in ("rs", "cs", "rt", "ct")]
    for p in paths:
        if cv2 is not None:
            assert cv2.imwrite(str(p), dark)
        else:
            p.write_bytes(b"fake_png")
    rep = eg.evaluate_drift(*paths)
    assert rep["recovery_level"] == "FAULT"
    assert rep["blind_open_loop_motion_allowed"] is False
    assert rep["human_ack_required"] is True
    assert rep["failed_probes"]
    rc = eg.main([
        "--ref-side", str(paths[0]),
        "--cur-side", str(paths[1]),
        "--ref-top", str(paths[2]),
        "--cur-top", str(paths[3]),
    ])
    assert rc == 2

    # Probe exception must also fail closed to FAULT
    def _boom(*_a: object, **_kw: object) -> dict[str, object]:
        raise RuntimeError("orb_timeout")

    monkeypatch.setattr(eg, "_zone_shift_orb", _boom)
    rep_exc = eg.evaluate_drift(*paths)
    assert rep_exc["recovery_level"] == "FAULT"
    assert rep_exc["blind_open_loop_motion_allowed"] is False
    assert rep_exc["human_ack_required"] is True


def test_sync_public_bench_status_dry_run_writes_nothing(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sb = _load_module("test_sync_status", SYNC_STATUS)
    fake_pg = types.SimpleNamespace(
        inspect_frames_for_bystanders=lambda _frames, stride=1: (True, 0, []),
        scan_text_for_leaks=lambda _txt, label="": None,
    )
    monkeypatch.setattr(sb, "_import_privacy_guard", lambda: fake_pg)

    src_md = tmp_path / "bench_hourly_update.md"
    src_md.write_text("# Live Status\n\nClean text.\n", encoding="utf-8")
    out_dir = tmp_path / "staging_out"
    readme_before = (REPO_ROOT / "README.md").read_bytes()

    rc = sb.main(["--source", str(src_md), "--artifact-dir", str(tmp_path), "--out-dir", str(out_dir), "--skip-eval", "--dry-run"])
    assert rc == 0
    assert not out_dir.exists()
    assert (REPO_ROOT / "README.md").read_bytes() == readme_before

    # Passing repo root as --out-dir without --dry-run must be refused
    with pytest.raises(ValueError, match="Refusing to use repository root"):
        sb.main(["--source", str(src_md), "--artifact-dir", str(tmp_path), "--out-dir", str(REPO_ROOT), "--skip-eval"])


def test_out_of_set_bounds_rejects_to_t0() -> None:
    ar = _load_module("test_ar_oos", CANONICAL_REGISTRY)
    assert ar._bounds_match([140.0, 12.0, 12.0], [20.0, 20.0, 36.0], tol=0.22) is False
    assert ar._bounds_match([32.0, 8.0, 2.0], [18.0, 18.0, 32.0], tol=0.22) is False
    assert ar._bounds_match([25.0, 25.0, 25.0], [18.0, 18.0, 32.0], tol=0.22) is False
    assert ar._bounds_match([20.5, 19.5, 35.0], [20.0, 20.0, 36.0], tol=0.22) is True


def test_eval_gate_quick_no_write_and_planner_self_test(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. bench_planner_vram_8g_16g.py --self-test must pass in a clean checkout (embedded fallback)
    planner = REPO_ROOT / "ooda" / "bench_planner_vram_8g_16g.py"
    p1 = subprocess.run([sys.executable, str(planner), "--self-test"], capture_output=True, text=True, timeout=15)
    assert p1.returncode == 0, f"planner --self-test failed: {p1.stdout}\n{p1.stderr}"
    assert "PLANNER_HARNESS_SELF_TEST_PASS" in p1.stdout

    # 2. importing ooda.pre_push_eval_gate works cleanly
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    import ooda.pre_push_eval_gate as gate_mod  # noqa: F401

    # 3. pre_push_eval_gate.py --quick --no-write exits 0 and writes NOTHING to disk
    gate_script = REPO_ROOT / "ooda" / "pre_push_eval_gate.py"
    out_json = REPO_ROOT / "reports" / "pre_push_eval_gate_v1.json"
    existed_before = out_json.exists()
    mtime_before = out_json.stat().st_mtime_ns if existed_before else None
    p2 = subprocess.run([sys.executable, str(gate_script), "--quick", "--no-write"], capture_output=True, text=True, timeout=30)
    assert p2.returncode == 0, f"pre_push_eval_gate --quick --no-write failed: {p2.stdout}\n{p2.stderr}"
    assert "PRE_PUSH_EVAL_GATE_PASS" in p2.stdout
    assert out_json.exists() == existed_before
    if existed_before:
        assert out_json.stat().st_mtime_ns == mtime_before

    # 4. sync_public_bench_status.py --dry-run (WITHOUT --skip-eval) writes NOTHING to disk
    sb = _load_module("test_sync_status_eval", SYNC_STATUS)
    fake_pg = types.SimpleNamespace(
        inspect_frames_for_bystanders=lambda _frames, stride=1: (True, 0, []),
        scan_text_for_leaks=lambda _txt, label="": None,
    )
    monkeypatch.setattr(sb, "_import_privacy_guard", lambda: fake_pg)
    src_md = tmp_path / "bench_hourly_update.md"
    src_md.write_text("# Live Status\n\nClean text.\n", encoding="utf-8")
    out_dir = tmp_path / "staging_eval"
    rc = sb.main(["--source", str(src_md), "--artifact-dir", str(tmp_path), "--out-dir", str(out_dir), "--dry-run"])
    assert rc == 0
    assert not out_dir.exists()
    assert out_json.exists() == existed_before

