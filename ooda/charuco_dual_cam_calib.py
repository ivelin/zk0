#!/usr/bin/env python3
"""Zero-Contact Dual-Camera ChArUco Pinhole Calibration & 3D Stereo Triangulation Verifier.

Scope: SO-101 only, TX-101 parity owed.

Prerequisite for unlocking `ooda/spatial_3d_worker.py` from `VETO_ONLY` to `METRIC_CERTIFIED`
(requires pinhole RMS <= 1.5 px, stereo RMS <= 1.5 px, >= 4 train + >= 2 held-out stereo pairs,
rigid-3D Kabsch/Procrustes RMS <= 10.0 mm, max corner error <= 15.0 mm, positive cheirality,
and valid baseline).

Operates strictly at `Torque_Enable = 0` (human moves printed ChArUco sheet across >= 12
poses in front of TOP and SIDE cameras; zero robot motion).

Usage:
  python ooda/charuco_dual_cam_calib.py --generate-board calib/charuco_7x5_a4.png
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import pathlib
from typing import Any

import cv2
import numpy as np

DEFAULT_SQUARES_X = 7
DEFAULT_SQUARES_Y = 5
DEFAULT_SQUARE_LEN_M = 0.030  # 30 mm squares -> 210x150 mm active grid (fits US Letter / A4)
DEFAULT_MARKER_LEN_M = 0.022  # 22 mm ArUco markers
DEFAULT_DICT_ID = cv2.aruco.DICT_4X4_50
MAX_PINHOLE_RMS_PX = 1.5
MAX_TRIANG_ERR_MM = 10.0
MAX_TRIANG_MAX_ERR_MM = 15.0
MIN_STEREO_BASELINE_M = 0.05
MAX_STEREO_BASELINE_M = 5.0
MIN_MULTIPOSE_TRAIN_PAIRS = 4
MIN_MULTIPOSE_HOLDOUT_PAIRS = 2


def build_charuco_board(
    squares_x: int = DEFAULT_SQUARES_X,
    squares_y: int = DEFAULT_SQUARES_Y,
    square_length_m: float = DEFAULT_SQUARE_LEN_M,
    marker_length_m: float = DEFAULT_MARKER_LEN_M,
    dict_id: int = DEFAULT_DICT_ID,
) -> tuple[Any, Any]:
    aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
    board = cv2.aruco.CharucoBoard(
        (int(squares_x), int(squares_y)),
        float(square_length_m),
        float(marker_length_m),
        aruco_dict,
    )
    return board, aruco_dict


def generate_printable_board_png(
    out_path: str | pathlib.Path,
    width_px: int = 2100,
    height_px: int = 1500,
    margin_px: int = 80,
) -> pathlib.Path:
    board, _ = build_charuco_board()
    img = board.generateImage((int(width_px), int(height_px)), marginSize=int(margin_px), borderBits=1)
    p = pathlib.Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p), img)
    return p


def detect_charuco_corners(
    img_bgr_or_gray: np.ndarray,
    board: Any | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if board is None:
        board, _ = build_charuco_board()
    gray = cv2.cvtColor(img_bgr_or_gray, cv2.COLOR_BGR2GRAY) if img_bgr_or_gray.ndim == 3 else img_bgr_or_gray
    detector = cv2.aruco.CharucoDetector(board)
    corners, ids, _, _ = detector.detectBoard(gray)
    if corners is None or ids is None or len(ids) < 6:
        return None, None
    return corners.reshape(-1, 1, 2).astype(np.float32), ids.reshape(-1, 1).astype(np.int32)


def calibrate_single_camera_charuco(
    frames: list[np.ndarray],
    board: Any | None = None,
    min_views: int = 6,
    max_rms_px: float = MAX_PINHOLE_RMS_PX,
) -> dict[str, Any]:
    """Calibrate pinhole `(K, dist)` and per-view `(rvec, tvec)` from static ChArUco frames."""
    if board is None:
        board, _ = build_charuco_board()
    if not frames:
        raise ValueError("No frames supplied for ChArUco calibration")
    h, w = frames[0].shape[:2]

    all_obj: list[np.ndarray] = []
    all_img: list[np.ndarray] = []
    used_indices: list[int] = []
    board_corners_3d = np.asarray(board.getChessboardCorners(), dtype=np.float32)

    for idx, fr in enumerate(frames):
        corners, ids = detect_charuco_corners(fr, board)
        if corners is None or ids is None or len(ids) < 6:
            continue
        obj_pts = board_corners_3d[ids.reshape(-1)]
        all_obj.append(obj_pts)
        all_img.append(corners)
        used_indices.append(idx)

    if len(all_obj) < min_views:
        raise RuntimeError(
            f"ChArUco calibration insufficient valid views: {len(all_obj)} < {min_views}"
        )

    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        all_obj, all_img, (w, h), None, None
    )
    ok = bool(float(rms) <= float(max_rms_px))
    return {
        "ok": ok,
        "rms_px": round(float(rms), 4),
        "max_rms_px": float(max_rms_px),
        "image_size": [int(w), int(h)],
        "views_used": len(all_obj),
        "used_indices": used_indices,
        "K": K.tolist(),
        "dist": dist.reshape(-1).tolist(),
        "rvecs": [r.reshape(-1).tolist() for r in rvecs],
        "tvecs": [t.reshape(-1).tolist() for t in tvecs],
    }


def _triangulate_dlt(Pa: np.ndarray, Pb: np.ndarray, pts_a_2xn: np.ndarray, pts_b_2xn: np.ndarray) -> np.ndarray:
    """Exact Hartley & Zisserman linear DLT triangulation with singularity guard (`|X[3]| < eps`).

    Args:
        Pa, Pb: (3, 4) camera projection matrices.
        pts_a_2xn, pts_b_2xn: (2, N) undistorted pixel coordinates.
    Returns:
        (N, 3) triangulated 3D points (NaN rows where homogeneous denominator is singular).
    """
    n = int(pts_a_2xn.shape[1])
    out = np.full((n, 3), np.nan, dtype=np.float64)
    for k in range(n):
        ua, va = float(pts_a_2xn[0, k]), float(pts_a_2xn[1, k])
        ub, vb = float(pts_b_2xn[0, k]), float(pts_b_2xn[1, k])
        if not all(math.isfinite(v) for v in (ua, va, ub, vb)):
            continue
        A = np.vstack([
            ua * Pa[2] - Pa[0],
            va * Pa[2] - Pa[1],
            ub * Pb[2] - Pb[0],
            vb * Pb[2] - Pb[1],
        ])
        _, s, vt = np.linalg.svd(A)
        if len(s) < 3 or not math.isfinite(float(s[2])) or float(s[2]) < 1e-12:
            continue
        X = vt[-1]
        if not math.isfinite(float(X[3])) or abs(float(X[3])) < 1e-12:
            continue
        out[k] = X[:3] / X[3]
    return out


def _kabsch_rigid_errors_mm(X_src: np.ndarray, X_dst: np.ndarray) -> np.ndarray:
    """Compute exact per-point rigid-3D SE(3) Kabsch/Procrustes alignment residuals (mm, det=+1)."""
    A = np.asarray(X_src, dtype=np.float64).reshape(-1, 3)
    B = np.asarray(X_dst, dtype=np.float64).reshape(-1, 3)
    if len(A) < 3 or len(A) != len(B) or not (np.all(np.isfinite(A)) and np.all(np.isfinite(B))):
        return np.full(max(1, len(A)), np.nan, dtype=np.float64)
    cA = A.mean(axis=0)
    cB = B.mean(axis=0)
    H = (A - cA).T @ (B - cB)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0.0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = cB - R @ cA
    A_aligned = (R @ A.T).T + t
    return np.linalg.norm(A_aligned - B, axis=1) * 1000.0


def calibrate_stereo_extrinsics(
    K_a: np.ndarray,
    dist_a: np.ndarray,
    K_b: np.ndarray,
    dist_b: np.ndarray,
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    board: Any | None = None,
    cam_a_rms_px: float | None = None,
    cam_b_rms_px: float | None = None,
) -> dict[str, Any]:
    """Solve single-pair camera-to-board `(R, t)` on 75% train corners and verify on 25% held-out corners.

    NOTE: Single-pair PnP NEVER unlocks `METRIC_CERTIFIED` (`unlocks_metric_certified=False`);
    use `calibrate_stereo_extrinsics_multipose` with >= 4 train + >= 2 held-out pairs for certification.
    """
    if board is None:
        board, _ = build_charuco_board()
    board_corners_3d = np.asarray(board.getChessboardCorners(), dtype=np.float64)

    ca, ida = detect_charuco_corners(frame_a, board)
    cb, idb = detect_charuco_corners(frame_b, board)
    if ca is None or ida is None or cb is None or idb is None:
        raise RuntimeError("Shared ChArUco pair missing corners in one or both cameras")

    ca2 = ca.reshape(-1, 2)
    cb2 = cb.reshape(-1, 2)
    map_a = {int(i): ca2[k] for k, i in enumerate(ida.reshape(-1))}
    map_b = {int(i): cb2[k] for k, i in enumerate(idb.reshape(-1))}
    common = sorted(set(map_a) & set(map_b))
    if len(common) < 10:
        raise RuntimeError(f"Insufficient co-visible ChArUco corners for train/holdout split: {len(common)} < 10")

    # Stratified 75% train / 25% strictly held-out corner split (eliminates eval-on-train leak!)
    ho_ids = [cid for idx, cid in enumerate(common) if idx % 4 == 3]
    tr_ids = [cid for cid in common if cid not in set(ho_ids)]
    if len(tr_ids) < 6 or len(ho_ids) < 2:
        raise RuntimeError(f"Invalid train/holdout corner split: train={len(tr_ids)}, holdout={len(ho_ids)}")

    # Only train corners (and non-common non-holdout corners) may enter solvePnP
    ho_set = set(ho_ids)
    pnp_ids_a = [cid for cid in sorted(map_a) if cid not in ho_set]
    pnp_ids_b = [cid for cid in sorted(map_b) if cid not in ho_set]
    ok_a, rvec_a, tvec_a = cv2.solvePnP(
        board_corners_3d[pnp_ids_a],
        np.array([map_a[i] for i in pnp_ids_a], dtype=np.float64),
        K_a, dist_a,
    )
    ok_b, rvec_b, tvec_b = cv2.solvePnP(
        board_corners_3d[pnp_ids_b],
        np.array([map_b[i] for i in pnp_ids_b], dtype=np.float64),
        K_b, dist_b,
    )
    if not (ok_a and ok_b):
        raise RuntimeError("solvePnP failed on shared ChArUco pair")

    Ra, _ = cv2.Rodrigues(rvec_a)
    Rb, _ = cv2.Rodrigues(rvec_b)
    ta = tvec_a.reshape(3, 1)
    tb = tvec_b.reshape(3, 1)
    Pa = K_a @ np.hstack([Ra, ta])
    Pb = K_b @ np.hstack([Rb, tb])

    # Baseline check in world coordinates
    Ca_w = (-Ra.T @ ta).reshape(3)
    Cb_w = (-Rb.T @ tb).reshape(3)
    baseline_m = float(np.linalg.norm(Ca_w - Cb_w))

    pts_a = np.array([map_a[i] for i in ho_ids], dtype=np.float64).T
    pts_b = np.array([map_b[i] for i in ho_ids], dtype=np.float64).T
    ua = cv2.undistortPoints(pts_a.T.reshape(-1, 1, 2), K_a, dist_a, P=K_a).reshape(-1, 2).T
    ub = cv2.undistortPoints(pts_b.T.reshape(-1, 1, 2), K_b, dist_b, P=K_b).reshape(-1, 2).T
    X_3d = _triangulate_dlt(Pa, Pb, ua, ub)
    gt_3d = board_corners_3d[ho_ids]

    finite_ok = bool(np.all(np.isfinite(X_3d)))
    if finite_ok:
        Za = (Ra @ X_3d.T + ta)[2, :]
        Zb = (Rb @ X_3d.T + tb)[2, :]
        cheirality_ok = bool(np.all(Za > 0.02) and np.all(Zb > 0.02))
        errs_mm = np.linalg.norm(X_3d - gt_3d, axis=1) * 1000.0
        rms_mm = float(np.sqrt(np.mean(errs_mm ** 2)))
        max_mm = float(np.max(errs_mm))
    else:
        cheirality_ok = False
        rms_mm = float("inf")
        max_mm = float("inf")

    intrinsics_rms_ok = (
        (cam_a_rms_px is None or (math.isfinite(float(cam_a_rms_px)) and float(cam_a_rms_px) <= MAX_PINHOLE_RMS_PX))
        and (cam_b_rms_px is None or (math.isfinite(float(cam_b_rms_px)) and float(cam_b_rms_px) <= MAX_PINHOLE_RMS_PX))
    )
    baseline_ok = MIN_STEREO_BASELINE_M <= baseline_m <= MAX_STEREO_BASELINE_M
    ok = bool(
        finite_ok
        and cheirality_ok
        and baseline_ok
        and intrinsics_rms_ok
        and rms_mm <= MAX_TRIANG_ERR_MM
        and max_mm <= MAX_TRIANG_MAX_ERR_MM
    )

    return {
        "ok": ok,
        "common_corners": len(common),
        "train_corners": len(tr_ids),
        "heldout_corners": len(ho_ids),
        "baseline_m": round(baseline_m, 4),
        "cheirality_ok": cheirality_ok,
        "triangulation_rms_mm": round(rms_mm, 3) if math.isfinite(rms_mm) else None,
        "triangulation_max_mm": round(max_mm, 3) if math.isfinite(max_mm) else None,
        # Single-pair PnP never unlocks METRIC_CERTIFIED; requires multi-pose holdout verification!
        "unlocks_metric_certified": False,
        "certification_note": "single_pair_diagnostic_only; use calibrate_stereo_extrinsics_multipose for METRIC_CERTIFIED",
        "cam_a": {"rvec": rvec_a.reshape(-1).tolist(), "tvec": tvec_a.reshape(-1).tolist()},
        "cam_b": {"rvec": rvec_b.reshape(-1).tolist(), "tvec": tvec_b.reshape(-1).tolist()},
        "calibrated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }


def export_mujoco_camera_attrs(
    K: np.ndarray,
    rvec_world_to_cam: np.ndarray,
    tvec_world_to_cam: np.ndarray,
    img_h: int = 1080,
) -> dict[str, str]:
    """Convert OpenCV pinhole `(K, rvec, tvec)` (world->cam, +X right, +Y down, +Z fwd)
    into exact MuJoCo OpenGL `<camera pos="..." xyaxes="..." fovy="..."/>` attributes."""
    R_wc, _ = cv2.Rodrigues(np.asarray(rvec_world_to_cam, dtype=np.float64).reshape(3, 1))
    t_wc = np.asarray(tvec_world_to_cam, dtype=np.float64).reshape(3, 1)
    # Camera center in world coords: C_w = -R^T * t
    C_w = (-R_wc.T @ t_wc).reshape(3)
    # Camera axes in world coords: OpenCV +X right -> MuJoCo +X; OpenCV -Y up -> MuJoCo +Y
    x_axis = R_wc[0, :]
    y_axis = -R_wc[1, :]
    fy = float(K[1, 1])
    fovy_deg = float(2.0 * np.degrees(np.arctan2(img_h / 2.0, fy)))
    return {
        "pos": f"{C_w[0]:.5f} {C_w[1]:.5f} {C_w[2]:.5f}",
        "xyaxes": (
            f"{x_axis[0]:.6f} {x_axis[1]:.6f} {x_axis[2]:.6f} "
            f"{y_axis[0]:.6f} {y_axis[1]:.6f} {y_axis[2]:.6f}"
        ),
        "fovy": f"{fovy_deg:.3f}",
    }


def calibrate_stereo_extrinsics_multipose(
    K_a: np.ndarray,
    dist_a: np.ndarray,
    K_b: np.ndarray,
    dist_b: np.ndarray,
    shared_pairs: list[tuple[np.ndarray, np.ndarray]],
    board: Any | None = None,
    holdout_count: int = MIN_MULTIPOSE_HOLDOUT_PAIRS,
    min_train_pairs: int = MIN_MULTIPOSE_TRAIN_PAIRS,
    cam_a_rms_px: float | None = None,
    cam_b_rms_px: float | None = None,
) -> dict[str, Any]:
    """Multi-pose `cv2.stereoCalibrate` with strict HELD-OUT rigid-3D Kabsch/Procrustes verification.

    Certification (`unlocks_metric_certified=True`) requires ALL of:
      - `train_pairs >= min_train_pairs` (default 4) and `heldout_pairs >= 2`
      - `stereo_reproj_rms_px <= 1.5 px` (and `cam_a_rms_px` / `cam_b_rms_px <= 1.5 px` when supplied)
      - Positive cheirality in both cameras and physical baseline in `[0.05, 5.0] m`
      - Rigid-3D Kabsch/Procrustes (`det=+1`) RMS `<= 10.0 mm` and `max_mm <= 15.0 mm` on held-out pairs
      - Zero non-finite / singular triangulations and zero rejected outlier corners above tolerance.
    """
    if board is None:
        board, _ = build_charuco_board()
    if len(shared_pairs) < 2:
        raise RuntimeError(f"Multi-pose stereo requires >= 2 shared pairs (got {len(shared_pairs)})")
    board_corners_3d = np.asarray(board.getChessboardCorners(), dtype=np.float32)
    h, w = shared_pairs[0][0].shape[:2]

    obj_list, img_a_list, img_b_list, common_ids_list = [], [], [], []
    for fa, fb in shared_pairs:
        ca, ida = detect_charuco_corners(fa, board)
        cb, idb = detect_charuco_corners(fb, board)
        if ca is None or ida is None or cb is None or idb is None:
            continue
        ma = {int(i): ca[k, 0] for k, i in enumerate(ida.reshape(-1))}
        mb = {int(i): cb[k, 0] for k, i in enumerate(idb.reshape(-1))}
        common = sorted(set(ma) & set(mb))
        if len(common) < 6:
            continue
        obj_list.append(board_corners_3d[common])
        img_a_list.append(np.array([ma[i] for i in common], dtype=np.float32).reshape(-1, 1, 2))
        img_b_list.append(np.array([mb[i] for i in common], dtype=np.float32).reshape(-1, 1, 2))
        common_ids_list.append(common)

    if len(obj_list) < 2:
        raise RuntimeError(f"Insufficient co-visible multi-pose ChArUco pairs: {len(obj_list)} < 2")

    n_hold = min(max(1, int(holdout_count)), len(obj_list) - 1)
    tr_obj, tr_a, tr_b = obj_list[:-n_hold], img_a_list[:-n_hold], img_b_list[:-n_hold]
    ho_obj, ho_a, ho_b = obj_list[-n_hold:], img_a_list[-n_hold:], img_b_list[-n_hold:]

    rms_stereo, _, _, _, _, R_ab, T_ab, _, _ = cv2.stereoCalibrate(
        tr_obj, tr_a, tr_b, K_a, dist_a, K_b, dist_b, (w, h),
        flags=cv2.CALIB_FIX_INTRINSIC,
    )
    baseline_m = float(np.linalg.norm(T_ab))

    # Evaluate 3D triangulation strictly on HELD-OUT stereo pairs via rigid-3D SE(3) Kabsch RMS (det=+1)
    Pa = K_a @ np.hstack([np.eye(3), np.zeros((3, 1))])
    Pb = K_b @ np.hstack([R_ab, T_ab.reshape(3, 1)])
    errs_mm_all: list[float] = []
    cheirality_ok = True
    finite_ok = True
    outlier_count = 0

    for o_pts, pa_pts, pb_pts in zip(ho_obj, ho_a, ho_b):
        ua = cv2.undistortPoints(pa_pts.astype(np.float64), K_a, dist_a, P=K_a).reshape(-1, 2).T
        ub = cv2.undistortPoints(pb_pts.astype(np.float64), K_b, dist_b, P=K_b).reshape(-1, 2).T
        X3 = _triangulate_dlt(Pa, Pb, ua, ub)
        if not np.all(np.isfinite(X3)):
            finite_ok = False
            continue
        Za = X3[:, 2]
        Zb = (R_ab @ X3.T + T_ab.reshape(3, 1))[2, :]
        if not (np.all(Za > 0.02) and np.all(Zb > 0.02)):
            cheirality_ok = False
        pair_errs = _kabsch_rigid_errors_mm(X3, o_pts.astype(np.float64))
        if not np.all(np.isfinite(pair_errs)):
            finite_ok = False
            continue
        outlier_count += int(np.sum(pair_errs > MAX_TRIANG_MAX_ERR_MM))
        errs_mm_all.extend(pair_errs.tolist())

    if errs_mm_all and finite_ok:
        rms_mm = float(np.sqrt(np.mean(np.square(errs_mm_all))))
        max_mm = float(np.max(errs_mm_all))
    else:
        rms_mm = float("inf")
        max_mm = float("inf")

    stereo_rms_ok = math.isfinite(float(rms_stereo)) and float(rms_stereo) <= MAX_PINHOLE_RMS_PX
    intrinsics_rms_ok = (
        (cam_a_rms_px is None or (math.isfinite(float(cam_a_rms_px)) and float(cam_a_rms_px) <= MAX_PINHOLE_RMS_PX))
        and (cam_b_rms_px is None or (math.isfinite(float(cam_b_rms_px)) and float(cam_b_rms_px) <= MAX_PINHOLE_RMS_PX))
    )
    baseline_ok = MIN_STEREO_BASELINE_M <= baseline_m <= MAX_STEREO_BASELINE_M
    sample_count_ok = (len(tr_obj) >= int(min_train_pairs)) and (len(ho_obj) >= MIN_MULTIPOSE_HOLDOUT_PAIRS)

    ok = bool(
        finite_ok
        and cheirality_ok
        and baseline_ok
        and stereo_rms_ok
        and intrinsics_rms_ok
        and outlier_count == 0
        and rms_mm <= MAX_TRIANG_ERR_MM
        and max_mm <= MAX_TRIANG_MAX_ERR_MM
    )
    unlocks = bool(ok and sample_count_ok)
    return {
        "ok": ok,
        "train_pairs": len(tr_obj),
        "heldout_pairs": len(ho_obj),
        "sample_count_ok": sample_count_ok,
        "baseline_m": round(baseline_m, 4),
        "cheirality_ok": cheirality_ok,
        "outlier_corners": outlier_count,
        "stereo_reproj_rms_px": round(float(rms_stereo), 4) if math.isfinite(float(rms_stereo)) else None,
        "heldout_triangulation_rms_mm": round(rms_mm, 3) if math.isfinite(rms_mm) else None,
        "heldout_triangulation_max_mm": round(max_mm, 3) if math.isfinite(max_mm) else None,
        "metric_method": "rigid_se3_kabsch_procrustes_det_pos1",
        "unlocks_metric_certified": unlocks,
        "R_a_to_b": R_ab.tolist(),
        "T_a_to_b": T_ab.reshape(-1).tolist(),
        "calibrated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }


def run_zero_contact_capture_session(
    side_dev: int = 0,
    top_dev: int = 2,
    out_json: pathlib.Path = pathlib.Path("calib/dual_cam_pinhole_charuco_v1.json"),
    target_views: int = 12,
    min_views: int = 6,
    width: int = 1920,
    height: int = 1080,
) -> dict[str, Any]:
    """Interactive zero-contact ChArUco capture session (strictly Torque_Enable=0, no motor bus).

    Pass bench-specific V4L2 camera device indices via `--side-dev` / `--top-dev`.
    Collects >= 12 varied poses including >= 6 co-visible stereo pairs (reserving >= 2 held-out).
    """
    board, _ = build_charuco_board()
    cap_side = cv2.VideoCapture(int(side_dev), cv2.CAP_V4L2)
    cap_top = cv2.VideoCapture(int(top_dev), cv2.CAP_V4L2)
    for cap in (cap_side, cap_top):
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))

    side_frames: list[np.ndarray] = []
    top_frames: list[np.ndarray] = []
    shared_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    try:
        if not (cap_side.isOpened() and cap_top.isOpened()):
            raise RuntimeError(f"Failed to open cameras side=/dev/video{side_dev}, top=/dev/video{top_dev}")
        print(
            f"[ZERO-CONTACT CHARUCO CALIB] Torque_Enable=0 (no motor driver imported). "
            f"SIDE=/dev/video{side_dev}, TOP=/dev/video{top_dev}. "
            f"Collect {target_views} varied static poses of calib/charuco_7x5_a4.png (min {min_views}, >=4 co-visible)."
        )
        for idx in range(int(target_views)):
            resp = input(f"Pose {idx + 1}/{target_views} — place ChArUco sheet & press Enter (or 'q' to finish): ").strip().lower()
            if resp == "q":
                break
            for _ in range(5):
                cap_side.grab()
                cap_top.grab()
            ok_s, fr_s = cap_side.read()
            ok_t, fr_t = cap_top.read()
            if not (ok_s and ok_t):
                print("  WARN: camera frame read failed; retry pose.")
                continue
            cs, ids_s = detect_charuco_corners(fr_s, board)
            ct, ids_t = detect_charuco_corners(fr_t, board)
            n_s = 0 if ids_s is None else len(ids_s)
            n_t = 0 if ids_t is None else len(ids_t)
            print(f"  Detected corners -> SIDE={n_s}, TOP={n_t}")
            if n_s >= 6:
                side_frames.append(fr_s)
            if n_t >= 6:
                top_frames.append(fr_t)
            if n_s >= 6 and n_t >= 6:
                shared_pairs.append((fr_s, fr_t))
    finally:
        cap_side.release()
        cap_top.release()

    if len(side_frames) < min_views or len(top_frames) < min_views or len(shared_pairs) < 2:
        raise RuntimeError(
            f"Insufficient valid ChArUco captures: side={len(side_frames)}, top={len(top_frames)}, "
            f"shared_pairs={len(shared_pairs)} (need >= {min_views} each + >= 2 shared)."
        )

    cal_side = calibrate_single_camera_charuco(side_frames, board=board, min_views=min_views)
    cal_top = calibrate_single_camera_charuco(top_frames, board=board, min_views=min_views)
    Ks, ds = np.asarray(cal_side["K"], dtype=np.float64), np.asarray(cal_side["dist"], dtype=np.float64)
    Kt, dt_v = np.asarray(cal_top["K"], dtype=np.float64), np.asarray(cal_top["dist"], dtype=np.float64)
    stereo_mp = calibrate_stereo_extrinsics_multipose(
        Ks, ds, Kt, dt_v, shared_pairs, board=board,
        holdout_count=max(MIN_MULTIPOSE_HOLDOUT_PAIRS, len(shared_pairs) // 3),
        cam_a_rms_px=cal_side["rms_px"],
        cam_b_rms_px=cal_top["rms_px"],
    )
    payload = {
        "schema": "zk0-dual-cam-charuco-pinhole-v2",
        "zero_contact": True,
        "side_dev": int(side_dev),
        "top_dev": int(top_dev),
        "calibrated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "ok": bool(cal_side["ok"] and cal_top["ok"] and stereo_mp["ok"]),
        "unlocks_metric_certified": bool(cal_side["ok"] and cal_top["ok"] and stereo_mp["unlocks_metric_certified"]),
        "side": cal_side,
        "top": cal_top,
        "stereo_multipose": stereo_mp,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-contact dual-camera ChArUco pinhole calibration.")
    ap.add_argument("--generate-board", type=pathlib.Path, default=None, help="Write printable ChArUco PNG.")
    ap.add_argument("--capture-session", action="store_true", help="Run interactive zero-contact capture (Torque_Enable=0).")
    ap.add_argument("--side-dev", type=int, default=0, help="SIDE camera V4L2 index (default 0).")
    ap.add_argument("--top-dev", type=int, default=2, help="TOP camera V4L2 index (default 2).")
    ap.add_argument("--views", type=int, default=12, help="Target ChArUco poses (default 12).")
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("calib/dual_cam_pinhole_charuco_v1.json"))
    args = ap.parse_args()
    if args.generate_board is not None:
        out = generate_printable_board_png(args.generate_board)
        print(json.dumps({"ok": True, "board_png": str(out)}))
        return 0
    if args.capture_session:
        res = run_zero_contact_capture_session(
            side_dev=args.side_dev, top_dev=args.top_dev, out_json=args.out, target_views=args.views
        )
        print(json.dumps({"ok": res["ok"], "out": str(args.out), "unlocks_metric_certified": res["unlocks_metric_certified"]}))
        return 0 if res["ok"] else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
