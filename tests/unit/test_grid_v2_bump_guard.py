"""Unit tests for sim/real2sim_grid_v2/scripts/bump_guard.py fail-closed behavior & Grid v2 hygiene."""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
import types
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
GRID_DIR = REPO_ROOT / "sim" / "real2sim_grid_v2"


def _load_bump_guard_with_stubs(monkeypatch, tmp_path):
    """Load bump_guard.py cleanly even in minimal CI environments without cv2/torch/kornia."""
    # Provide lightweight stubs only if heavy vision deps aren't installed
    cv2_stub = types.ModuleType("cv2")
    cv2_stub.COLOR_BGR2GRAY = 6
    cv2_stub.SOLVEPNP_IPPE = 7
    cv2_stub.SOLVEPNP_ITERATIVE = 0
    cv2_stub.imread = lambda p: np.zeros((16, 16, 3), dtype=np.uint8)
    cv2_stub.cvtColor = lambda im, code: im[:, :, 0]
    cv2_stub.undistort = lambda im, K, dist: im
    cv2_stub.solvePnPGeneric = lambda op, ip, K, dist, flags=0: (1, [np.zeros((3, 1))], [np.array([[0.0], [0.0], [0.5]])], None)
    cv2_stub.solvePnP = lambda op, ip, K, dist, rv, tv, useExtrinsicGuess=True, flags=0: (True, rv, tv)

    kf_stub = types.ModuleType("kornia.feature")

    class _DummyLoFTR:
        def __init__(self, pretrained="outdoor"):
            pass

        def to(self, dev):
            return self

        def eval(self):
            return self

    kf_stub.LoFTR = _DummyLoFTR
    kornia_stub = types.ModuleType("kornia")
    kornia_stub.feature = kf_stub

    torch_stub = types.ModuleType("torch")
    torch_stub.Tensor = type("Tensor", (), {})
    torch_stub.cuda = types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None)
    torch_stub.device = lambda s: s

    c1_stub = types.ModuleType("calibrate_3cam_handeye_and_arm_fork")
    c1_stub.pose_to_mat = lambda rv, tv: np.array(
        [[1, 0, 0, float(tv[0])], [0, -1, 0, float(tv[1])], [0, 0, -1, float(tv[2])], [0, 0, 0, 1]], dtype=np.float64
    )
    c1_stub.project_points = lambda op, T, K, dist: np.zeros((len(op), 2), dtype=np.float64)

    monkeypatch.setitem(sys.modules, "cv2", cv2_stub)
    monkeypatch.setitem(sys.modules, "kornia", kornia_stub)
    monkeypatch.setitem(sys.modules, "kornia.feature", kf_stub)
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    monkeypatch.setitem(sys.modules, "calibrate_3cam_handeye_and_arm_fork", c1_stub)

    spec = importlib.util.spec_from_file_location("bump_guard_under_test", GRID_DIR / "scripts" / "bump_guard.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.BUMP_LOG_PATH = tmp_path / "bump_events.jsonl"
    return mod, cv2_stub


def _write_dummy_calib(tmp_path: Path) -> Path:
    ref = tmp_path / "ref.jpg"
    ref.write_bytes(b"fake")
    # Camera 0.5m above the board looking down along -Z: inv(T)[:3, 3] == [0, 0, +0.5]
    T_above = [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0.5], [0, 0, 0, 1]]
    K = [[1000, 0, 960], [0, 1000, 540], [0, 0, 1]]
    calib = {
        "cameras": {
            ck: {"K": K, "dist": [0, 0, 0, 0, 0], "T_board_to_cam": T_above, "reference_frame": str(ref)}
            for ck in ["top", "side", "low_opp"]
        }
    }
    p = tmp_path / "calib.json"
    p.write_text(json.dumps(calib), encoding="utf-8")
    return p


def test_bump_guard_fails_closed_on_missing_cameras(monkeypatch, tmp_path):
    bg, _ = _load_bump_guard_with_stubs(monkeypatch, tmp_path)
    calib_p = _write_dummy_calib(tmp_path)
    # 0/3 cameras
    rep0 = bg.check_and_absorb_bumps({}, calib_path=calib_p)
    assert rep0["allow_real_motion"] is False
    assert set(rep0["cameras"].keys()) == {"top", "side", "low_opp"}
    assert all(rep0["cameras"][k]["status"] == "STALE_MISSING_CAMERA" for k in ["top", "side", "low_opp"])

    # 1/3 cameras
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    monkeypatch.setattr(
        bg,
        "_measure_camera_drift_and_saddles",
        lambda *a, **kw: {
            "ok": True, "n_loftr_inliers": 500, "loftr_disp_med_px": 0.2,
            "n_live_saddles": 12, "keys": [(0, 0)] * 12,
            "op": np.zeros((12, 3)), "ip": np.zeros((12, 2)),
            "before_rms_px": 1.0, "before_med_px": 0.8,
        },
    )
    rep1 = bg.check_and_absorb_bumps({"top": img}, calib_path=calib_p)
    assert rep1["allow_real_motion"] is False
    assert rep1["cameras"]["top"]["status"] == "OK"
    assert rep1["cameras"]["side"]["status"] == "STALE_MISSING_CAMERA"
    assert rep1["cameras"]["low_opp"]["status"] == "STALE_MISSING_CAMERA"


def test_bump_guard_fails_closed_on_unreadable_ref_frame(monkeypatch, tmp_path):
    bg, cv2_stub = _load_bump_guard_with_stubs(monkeypatch, tmp_path)
    calib_p = _write_dummy_calib(tmp_path)
    cv2_stub.imread = lambda p: None
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    rep = bg.check_and_absorb_bumps({"top": img, "side": img, "low_opp": img}, calib_path=calib_p)
    assert rep["allow_real_motion"] is False
    assert all(rep["cameras"][k]["status"] == "STALE_MISSING_REF_FRAME" for k in ["top", "side", "low_opp"])


def test_bump_guard_triggers_on_before_med_px_and_respects_ok_ref_false(monkeypatch, tmp_path):
    bg, cv2_stub = _load_bump_guard_with_stubs(monkeypatch, tmp_path)
    calib_p = _write_dummy_calib(tmp_path)
    orig_calib_text = calib_p.read_text()
    img = np.zeros((16, 16, 3), dtype=np.uint8)

    # Trigger strictly via before_med_px=3.2 > 3.0 while before_rms_px=2.4 <= 3.0 and loftr=1.5 <= 3.0
    monkeypatch.setattr(
        bg,
        "_measure_camera_drift_and_saddles",
        lambda *a, **kw: {
            "ok": True, "n_loftr_inliers": 500, "loftr_disp_med_px": 1.5,
            "n_live_saddles": 8, "keys": [(i, 0) for i in range(8)],
            "op": np.zeros((8, 3)), "ip": np.zeros((8, 2)),
            "before_rms_px": 2.4, "before_med_px": 3.2,
        },
    )
    # Force solvePnP iterative refinement to return ok_ref=False!
    cv2_stub.solvePnP = lambda *a, **kw: (False, np.zeros((3, 1)), np.zeros((3, 1)))
    rep = bg.check_and_absorb_bumps({"top": img, "side": img, "low_opp": img}, calib_path=calib_p, write_updated_calib=True)
    assert rep["any_bump_detected"] is True
    assert rep["allow_real_motion"] is False
    assert all(rep["cameras"][k]["status"] == "STALE_PNP_REFINE_FAILED_BLOCK" for k in ["top", "side", "low_opp"])
    # Verify failed solvePnP did NOT overwrite calib_path!
    assert calib_p.read_text() == orig_calib_text


def test_bump_guard_no_nan_when_heldout_empty(monkeypatch, tmp_path):
    bg, _ = _load_bump_guard_with_stubs(monkeypatch, tmp_path)
    calib_p = _write_dummy_calib(tmp_path)
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    monkeypatch.setattr(
        bg,
        "_measure_camera_drift_and_saddles",
        lambda *a, **kw: {
            "ok": True, "n_loftr_inliers": 500, "loftr_disp_med_px": 10.0,
            "n_live_saddles": 3, "keys": [(0, 0), (1, 0), (2, 0)],
            "op": np.zeros((3, 3)), "ip": np.zeros((3, 2)),
            "before_rms_px": 12.0, "before_med_px": 11.0,
        },
    )
    rep = bg.check_and_absorb_bumps({"top": img, "side": img, "low_opp": img}, calib_path=calib_p)
    assert rep["allow_real_motion"] is False
    assert all(rep["cameras"][k]["status"] == "STALE_INSUFFICIENT_HELDOUT_BLOCK" for k in ["top", "side", "low_opp"])
    # Confirm JSONL has strictly valid JSON with zero NaN strings
    for line in bg.BUMP_LOG_PATH.read_text().splitlines():
        assert "NaN" not in line
        json.loads(line)


def test_bump_guard_fails_closed_on_nan_drift_and_singular_pose(monkeypatch, tmp_path):
    bg, cv2_stub = _load_bump_guard_with_stubs(monkeypatch, tmp_path)
    calib_p = _write_dummy_calib(tmp_path)
    img = np.zeros((16, 16, 3), dtype=np.uint8)

    # 1. NaN drift metrics MUST fail closed (never allow_real_motion=True!)
    monkeypatch.setattr(
        bg,
        "_measure_camera_drift_and_saddles",
        lambda *a, **kw: {
            "ok": True, "n_loftr_inliers": 500, "loftr_disp_med_px": float("nan"),
            "n_live_saddles": 12, "keys": [(i, 0) for i in range(12)],
            "op": np.zeros((12, 3)), "ip": np.zeros((12, 2)),
            "before_rms_px": float("nan"), "before_med_px": float("nan"),
        },
    )
    rep_nan = bg.check_and_absorb_bumps({"top": img, "side": img, "low_opp": img}, calib_path=calib_p)
    assert rep_nan["allow_real_motion"] is False
    assert all(rep_nan["cameras"][k]["status"] == "STALE_NONFINITE_DRIFT_BLOCK" for k in ["top", "side", "low_opp"])

    # 2. Non-finite rv/tv from solvePnP MUST fail closed
    monkeypatch.setattr(
        bg,
        "_measure_camera_drift_and_saddles",
        lambda *a, **kw: {
            "ok": True, "n_loftr_inliers": 500, "loftr_disp_med_px": 10.0,
            "n_live_saddles": 8, "keys": [(i, 0) for i in range(8)],
            "op": np.zeros((8, 3)), "ip": np.zeros((8, 2)),
            "before_rms_px": 10.0, "before_med_px": 10.0,
        },
    )
    cv2_stub.solvePnP = lambda *a, **kw: (True, np.array([[float("nan")], [0.0], [0.0]]), np.zeros((3, 1)))
    rep_bad_rv = bg.check_and_absorb_bumps({"top": img, "side": img, "low_opp": img}, calib_path=calib_p)
    assert rep_bad_rv["allow_real_motion"] is False
    assert all(rep_bad_rv["cameras"][k]["status"] == "STALE_PNP_REFINE_FAILED_BLOCK" for k in ["top", "side", "low_opp"])

    # 3. Singular T_new (LinAlgError on inv) MUST fail closed cleanly instead of crashing
    cv2_stub.solvePnP = lambda *a, **kw: (True, np.zeros((3, 1)), np.array([[0.0], [0.0], [0.5]]))
    call_count = {"n": 0}
    orig_pose_to_mat = bg.C1.pose_to_mat

    def _pose_with_singular_on_refine(rv, tv):
        call_count["n"] += 1
        # IPPE calls pose_to_mat first, then solvePnP refinement calls it second per camera
        if call_count["n"] % 2 == 0:
            return np.zeros((4, 4), dtype=np.float64)
        return orig_pose_to_mat(rv, tv)

    monkeypatch.setattr(bg.C1, "pose_to_mat", _pose_with_singular_on_refine)
    rep_sing = bg.check_and_absorb_bumps({"top": img, "side": img, "low_opp": img}, calib_path=calib_p)
    assert rep_sing["allow_real_motion"] is False
    assert all(rep_sing["cameras"][k]["status"] == "STALE_SINGULAR_POSE_BLOCK" for k in ["top", "side", "low_opp"])


def test_run_all_grid_v2_shell_syntax_parity_and_so3_chirality():
    # Verify bash -n passes on run_all_grid_v2_cells.sh
    res = subprocess.run(["bash", "-n", str(GRID_DIR / "scripts" / "run_all_grid_v2_cells.sh")], capture_output=True, text=True)
    assert res.returncode == 0, f"bash -n failed: {res.stderr}"

    # Verify verified A1=DARK parity (((f + r) % 2) == 1) is consistent across all 4 consumer modules
    for rel in [
        "cells/scene_builder.py",
        "cells/run_cell.py",
        "scripts/compute_builder_metrics.py",
        "scripts/train_rfdetr_wegiel_synth.py",
    ]:
        txt = (GRID_DIR / rel).read_text(encoding="utf-8")
        assert "((f + r) % 2) == 1" in txt, f"Missing A1=DARK parity in {rel}"
        assert "is_light = ((f + r) % 2) == 0" not in txt
        assert "is_l = ((f + r) % 2) == 0" not in txt

    # Specifically verify train_rfdetr_wegiel_synth.py light_sq_gids uses == 1 and dark_sq_gids uses == 0
    synth_txt = (GRID_DIR / "scripts" / "train_rfdetr_wegiel_synth.py").read_text(encoding="utf-8")
    assert "light_sq_gids" in synth_txt and "((f + r) % 2) == 1]" in synth_txt
    assert "dark_sq_gids" in synth_txt and "((f + r) % 2) == 0]" in synth_txt

    # Verify run_cell.py has NO Y-mirroring R_180x = np.diag([1.0, -1.0, -1.0]) and fails closed on inverted chirality
    rc_txt = (GRID_DIR / "cells" / "run_cell.py").read_text(encoding="utf-8")
    assert "R_180x" not in rc_txt or "refusing to apply Y-mirroring R_180x" in rc_txt
    # Extract and test align_sim3_so3_strict directly without requiring heavy GPU imports
    ns = {"np": np, "math": math}
    start = rc_txt.index("def align_sim3_so3_strict(")
    end = rc_txt.index("def load_bench_views(")
    exec(rc_txt[start:end], ns)
    align_fn = ns["align_sim3_so3_strict"]
    pts_w = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.1, 0.1, 0.05]])
    s, R, t = align_fn(pts_w * 0.5, pts_w, np.array([0.05, 0.05, 0.25]))
    assert abs(s - 2.0) < 1e-6 and abs(np.linalg.det(R) - 1.0) < 1e-6
    with pytest.raises(RuntimeError, match="Chirality/hemisphere check failed"):
        align_fn(pts_w, pts_w, np.array([0.05, 0.05, -0.40]))


def test_bump_guard_undistorts_ultrawide_before_loftr_and_uses_zero_dist_ippe(monkeypatch, tmp_path):
    """Verify ultra-wide radial distortion is removed BEFORE LoFTR/saddles & IPPE runs in dist=0 space."""
    bg, cv2_stub = _load_bump_guard_with_stubs(monkeypatch, tmp_path)
    calib_p = _write_dummy_calib(tmp_path)
    calib = json.loads(calib_p.read_text(encoding="utf-8"))
    # Inject strong ultra-wide radial distortion on low_opp
    calib["cameras"]["low_opp"]["dist"] = [-0.36, 0.14, 0.0, 0.0, 0.0]
    calib_p.write_text(json.dumps(calib), encoding="utf-8")

    # 1. Verify _measure_camera_drift_and_saddles calls cv2.undistort on both ref & live frames
    undist_calls = []
    cv2_stub.undistort = lambda im, K, dist: (undist_calls.append(np.asarray(dist).tolist()), im)[1]
    cv2_stub.perspectiveTransform = lambda pts, H: np.tile(np.array([[[100.0, 100.0]]]), (len(pts), 1, 1))
    bg.C1.run_loftr_homography = lambda matcher, r, l, dev, **kw: (
        np.eye(3), 100, np.zeros((100, 2)), np.zeros((100, 2))
    )
    bg.C1.refine_saddle_sym180 = lambda im, u, v, **kw: (u, v, 0.8, 30.0)
    bg.C1.board_saddle_3d = lambda r, f: np.array([(r - 3.0) * 0.0301, (3.0 - f) * 0.0301, 0.0])
    proj_dists = []
    bg.C1.project_points = lambda op, T, K, dist: (
        proj_dists.append(np.asarray(dist).tolist()), np.full((len(op), 2), 100.0)
    )[1]

    img = np.zeros((16, 16, 3), dtype=np.uint8)
    chk = bg._measure_camera_drift_and_saddles("low_opp", img, img, calib["cameras"]["low_opp"], None, "cpu")
    assert chk["ok"] is True
    assert len(undist_calls) == 2 and undist_calls[0][0] == pytest.approx(-0.36)
    assert proj_dists and all(abs(v) == 0.0 for v in proj_dists[-1])

    # 2. Verify online IPPE refit passes dist=zeros(5) (undistorted space) even when calib has non-zero dist
    ippe_dists = []
    cv2_stub.solvePnPGeneric = lambda op, ip, K, dist, flags=0: (
        ippe_dists.append(np.asarray(dist).tolist()),
        (1, [np.zeros((3, 1))], [np.array([[0.0], [0.0], [0.5]])], None),
    )[1]
    monkeypatch.setattr(
        bg,
        "_measure_camera_drift_and_saddles",
        lambda *a, **kw: {
            "ok": True, "n_loftr_inliers": 500, "loftr_disp_med_px": 15.0,
            "n_live_saddles": 12, "keys": [(i, 0) for i in range(12)],
            "op": np.zeros((12, 3)), "ip": np.full((12, 2), 100.0),
            "before_rms_px": 15.0, "before_med_px": 15.0,
        },
    )
    rep = bg.check_and_absorb_bumps({"top": img, "side": img, "low_opp": img}, calib_path=calib_p)
    assert rep["allow_real_motion"] is True
    assert ippe_dists and all(all(abs(v) == 0.0 for v in d) for d in ippe_dists)
