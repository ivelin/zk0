#!/usr/bin/env python3
"""
Real-to-Sim Grid v2 — Single-Command, 100% Local-Only, Network-Off Cell Runner.

Role Separation & Compliance:
- ZERO frontier model calls (Claude/Gemini/GPT/Grok) anywhere in any cell.
- 100% commercially usable open-source code + open weights (Apache-2.0 / MIT / BSD / CC-BY).
- Optional `--block-network` hard-disables all outbound sockets BEFORE perception/reconstruction,
  proving offline determinism in `run_provenance.json`.
- Zero meshes rebuilt: reuses exact `wegiel_royal_30_*@2.1.0` STLs and `so101-realistic-wristcam-v2`.

Usage:
  HF_HUB_OFFLINE=1 MUJOCO_GL=egl ${ZK0_GRID_V2_ROOT:-.}/.venv/bin/python \
      ${ZK0_GRID_V2_ROOT:-.}/cells/run_cell.py --cell V2_C2_rfdetr_seg_3cam_mapanything_6dof --seed 101 --block-network
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import socket
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

ROOT = Path(os.environ.get("ZK0_GRID_V2_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "cells"))
sys.path.insert(0, str(ROOT / "scripts"))

import piece_fitter_6dof as PF
import scene_builder as SB

STATIC_DIR = ROOT / "captures" / "static_3cam_20261231"
STATIC_MANIFEST = STATIC_DIR / "static_manifest.json"
CALIB_JSON = ROOT / "calib" / "calib_static_3cam_v3.json"
RFDETR_CKPT = ROOT / "models" / "rfdetr_seg_wegiel_synth" / "checkpoint_best_total.pth"
RFDETR_CKPT_FALLBACK = ROOT / "models" / "rfdetr_seg_wegiel_synth" / "checkpoint_best_ema.pth"
FREEZE_FILE = ROOT / "requirements_freeze.txt"

SQ_M = 0.03010
IMG_W, IMG_H = 1920, 1080


def install_network_blocker() -> None:
    """
    Hard-block all outbound TCP/UDP connections in-process to prove 100% network-off execution,
    and redirect cached torch.hub.load('owner/repo', ...) calls to local cache directories
    so third-party libraries (e.g. uniception / MoGe DINOv2 backbones) never ping GitHub!
    """
    _orig_hub_load = torch.hub.load
    hub_dir = Path(torch.hub.get_dir())

    def _offline_hub_load(repo_or_dir, model, *args, **kwargs):
        if isinstance(repo_or_dir, str) and "/" in repo_or_dir and not Path(repo_or_dir).exists():
            slug = repo_or_dir.split(":")[0].replace("/", "_")
            for cand in [hub_dir / f"{slug}_main", hub_dir / f"{slug}_master", hub_dir / slug]:
                if cand.exists():
                    kwargs["source"] = "local"
                    return _orig_hub_load(str(cand), model, *args, **kwargs)
        return _orig_hub_load(repo_or_dir, model, *args, **kwargs)

    torch.hub.load = _offline_hub_load  # type: ignore[assignment]

    def _blocked(*args, **kwargs):
        raise RuntimeError("NETWORK_BLOCKED_IN_LOCAL_CELL: outbound network calls are forbidden inside Grid v2 cells!")
    _orig_getaddrinfo = socket.getaddrinfo
    def _blocked_getaddrinfo(host, *args, **kwargs):
        if host in ("127.0.0.1", "localhost", "::1", None):
            return _orig_getaddrinfo(host, *args, **kwargs)
        raise RuntimeError(f"NETWORK_BLOCKED_IN_LOCAL_CELL: DNS lookup blocked for {host}")
    socket.socket.connect = _blocked  # type: ignore[assignment]
    socket.socket.connect_ex = _blocked  # type: ignore[assignment]
    socket.socket.sendto = _blocked  # type: ignore[assignment]
    socket.create_connection = _blocked  # type: ignore[assignment]
    socket.getaddrinfo = _blocked_getaddrinfo  # type: ignore[assignment]


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_wrist_cam_pose_fk(calib: dict[str, Any], q_mj_rad: np.ndarray) -> np.ndarray:
    """Compute exact calibrated T_board_to_wristcam from synchronized servo angles via fork v2."""
    import mujoco
    arm_xml = Path(calib["arm_fork_v2_xml"])
    m = mujoco.MjModel.from_xml_path(str(arm_xml))
    d = mujoco.MjData(m)
    dq = np.deg2rad(calib["arm_kinematics"]["joint_zero_offsets_deg"])
    droop = math.radians(float(calib["arm_kinematics"]["gravity_droop_gain_deg"]))
    q_eff = q_mj_rad.copy()
    q_eff[:5] += dq
    if abs(droop) > 0.0:
        q_eff[1] += droop * math.sin(q_eff[1] + 0.5)
    d.qpos[:6] = q_eff
    mujoco.mj_kinematics(m, d)
    gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "gripper")
    T_base2grip = np.eye(4, dtype=np.float64)
    T_base2grip[:3, :3] = d.xmat[gid].reshape(3, 3)
    T_base2grip[:3, 3] = d.xpos[gid]
    T_g2w = np.array(calib["cameras"]["wrist"]["T_gripper_to_wristcam"], dtype=np.float64)
    T_b2base = np.array(calib["arm_kinematics"]["T_board_to_armbase"], dtype=np.float64)
    return T_g2w @ np.linalg.inv(T_base2grip) @ T_b2base


def align_sim3_so3_strict(
    src_ma: np.ndarray,
    dst_w: np.ndarray,
    top_cam_pos_ma: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Proper SO(3) Umeyama Sim(3) alignment (`det(R) == +1`) with fail-closed hemisphere guard.

    Never applies a 180-deg X-axis flip (`diag(1, -1, -1)`) that would mirror board Y coordinates;
    if the properly oriented SO(3) alignment places the TOP camera below the z=0 board plane,
    fails closed by raising RuntimeError.
    """
    src = np.asarray(src_ma, dtype=np.float64).reshape(-1, 3)
    dst = np.asarray(dst_w, dtype=np.float64).reshape(-1, 3)
    if len(src) < 3 or len(src) != len(dst) or not (np.all(np.isfinite(src)) and np.all(np.isfinite(dst))):
        raise RuntimeError("Invalid or non-finite correspondences for SO(3) Sim(3) alignment")
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    X = src - mu_s
    Y = dst - mu_d
    cov = (Y.T @ X) / len(src)
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1.0
    R_align = U @ D @ Vt
    var_s = float(np.mean(np.sum(X ** 2, axis=1)))
    if not math.isfinite(var_s) or var_s <= 1e-12:
        raise RuntimeError(f"Degenerate zero-variance source correspondences: var_s={var_s}")
    scale_align = float(np.sum(S * np.diag(D)) / var_s)
    if not math.isfinite(scale_align) or scale_align <= 0.0:
        raise RuntimeError(f"Degenerate non-positive Sim(3) scale: {scale_align}")
    t_align = mu_d - scale_align * (R_align @ mu_s)
    if float(np.linalg.det(R_align)) <= 0.99:
        raise RuntimeError(f"Improper rotation det={np.linalg.det(R_align)}")
    top_cam_w = scale_align * (R_align @ np.asarray(top_cam_pos_ma, dtype=np.float64).reshape(3)) + t_align
    if not math.isfinite(float(top_cam_w[2])) or float(top_cam_w[2]) <= 0.02:
        raise RuntimeError(
            f"Chirality/hemisphere check failed (fail-closed): TOP camera mapped to z={top_cam_w[2]:.4f}m <= 0.02m "
            f"(refusing to apply Y-mirroring R_180x flip)."
        )
    return scale_align, R_align, t_align


def load_bench_views(calib: dict[str, Any]) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]], list[dict[str, Any]], np.ndarray]:
    """
    Load the 3 synchronized static camera views (TOP, SIDE, LOW_OPP = opposing low oblique table cam)
    and passive Torque_Enable=0 stock SO-101 joint angles from `static_manifest.json`.
    """
    with open(STATIC_MANIFEST) as f:
        s_man = json.load(f)

    q0_deg = np.array(calib["servo_q_static_mj_deg"], dtype=np.float64)
    q0_rad = np.deg2rad(q0_deg)

    view_bgrs: dict[str, np.ndarray] = {}
    cam_params: dict[str, dict[str, Any]] = {}
    for ck in ["top", "side", "low_opp"]:
        view_bgrs[ck] = cv2.imread(str(STATIC_DIR / s_man["frames"][ck]["file"]))
        cam_params[ck] = calib["cameras"][ck]

    return view_bgrs, cam_params, [], q0_rad


# ==============================================================================
# 3D BACKBONES (Apache-2.0 MapAnything, MIT MoGe-1, Classical)
# ==============================================================================

def run_mapanything_3cam_pointcloud(
    view_bgrs: dict[str, np.ndarray],
    cam_params: dict[str, dict[str, Any]],
    device: torch.device,
    calib_free: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """
    Run Apache-2.0 facebook/map-anything-apache locally on TOP + SIDE + 2 WRIST views.
    - When calib_free=False: feeds calibrated intrinsics/poses OR rescales predicted metric pointcloud
      directly to the known 30.10 mm Wegiel board plane via Sim(3) Procrustes.
    - When calib_free=True: passes ZERO pre-baked extrinsics/intrinsics to MapAnything, then aligns
      the predicted 3D board plane to known 30.10 mm square grid via Sim(3) Procrustes!
    Returns (pts_world [N,3], conf [N], est_T_board_to_cam_dict).
    """
    from mapanything.models import MapAnything
    from mapanything.utils.image import preprocess_inputs

    # Select all 3 static cameras: TOP, SIDE, LOW_OPP!
    vnames = [k for k in ["top", "side", "low_opp"] if k in view_bgrs]
    model = MapAnything.from_pretrained("facebook/map-anything-apache", local_files_only=True).to(device).eval()

    # Save temp RGB arrays as PIL for MapAnything preprocess_inputs
    raw_views = []
    for vn in vnames:
        rgb = cv2.cvtColor(view_bgrs[vn], cv2.COLOR_BGR2RGB)
        # Resize cleanly to 518x294 (aspect 16:9, divisible by 14!) for fast, crisp ViT-G inference
        pil_im = Image.fromarray(rgb)
        raw_views.append({"img": pil_im})

    views = preprocess_inputs(raw_views)
    with torch.no_grad():
        preds = model.infer(views, memory_efficient_inference=True, use_amp=True, amp_dtype="bf16")

    # Collect per-view predicted 3D points (in MapAnything's scene frame) & camera poses
    pts_ma_all = []
    conf_all = []
    cam_poses_ma = {}  # c2w in MapAnything frame
    intr_ma = {}
    per_view_pts = {}

    for vn, pr in zip(vnames, preds):
        pts3d = pr["pts3d"][0].detach().float().cpu().numpy()  # (H_m, W_m, 3)
        mask_v = pr["mask"][0, :, :, 0].detach().cpu().numpy() > 0.5
        conf_v = pr["conf"][0].detach().float().cpu().numpy() if "conf" in pr else np.ones(pts3d.shape[:2], dtype=np.float32)
        c2w = pr["camera_poses"][0].detach().float().cpu().numpy()  # (4,4)
        K_m = pr["intrinsics"][0].detach().float().cpu().numpy()  # (3,3)
        cam_poses_ma[vn] = c2w
        intr_ma[vn] = (K_m, pts3d.shape[1], pts3d.shape[0])
        per_view_pts[vn] = (pts3d, mask_v, conf_v)

    # Align MapAnything scene frame -> Board World Frame via strict SO(3) Sim(3) Procrustes:
    # - When calib_free=True: ZERO pre-calibrated cam_params['top'] read! Detect board lattice
    #   directly from raw TOP+SIDE pixels via detect_rotated_top_board_and_orient!
    # - When calib_free=False: use calibrated TOP K/dist/T_board_to_cam.
    pts_top_ma, mask_top_ma, _ = per_view_pts["top"]
    hm, wm = pts_top_ma.shape[:2]
    src_ma, dst_w = [], []
    if calib_free:
        import kornia.feature as KF
        import calibrate_static_3cam as CS3
        matcher_cf = KF.LoFTR(pretrained="outdoor").to(device).eval()
        H_b2top_img, _ = CS3.detect_rotated_top_board_and_orient(view_bgrs["top"], view_bgrs["side"], matcher_cf, device)
        del matcher_cf
        for f in range(7):
            for r in range(7):
                wx, wy = (r - 3.0) * SQ_M, (3.0 - f) * SQ_M
                uv = cv2.perspectiveTransform(np.array([[[wx, wy]]], dtype=np.float64), H_b2top_img).reshape(2)
                um, vm = int(round(uv[0] * wm / IMG_W)), int(round(uv[1] * hm / IMG_H))
                if 2 <= um < wm - 2 and 2 <= vm < hm - 2 and mask_top_ma[vm, um]:
                    p_ma = np.median(pts_top_ma[vm - 1 : vm + 2, um - 1 : um + 2].reshape(-1, 3), axis=0)
                    if np.all(np.isfinite(p_ma)):
                        src_ma.append(p_ma)
                        dst_w.append([wx, wy, 0.0])
    else:
        K_top = np.array(cam_params["top"]["K"], dtype=np.float64)
        d_top = np.array(cam_params["top"]["dist"], dtype=np.float64)
        T_top = np.array(cam_params["top"]["T_board_to_cam"], dtype=np.float64)
        for f in range(7):
            for r in range(7):
                p_w = np.array([(r - 3.0) * SQ_M, (3.0 - f) * SQ_M, 0.0], dtype=np.float64)
                uv = PF.project_3d_to_cam(p_w, T_top, K_top, d_top)[0]
                um, vm = int(round(uv[0] * wm / IMG_W)), int(round(uv[1] * hm / IMG_H))
                if 2 <= um < wm - 2 and 2 <= vm < hm - 2 and mask_top_ma[vm, um]:
                    p_ma = np.median(pts_top_ma[vm - 1 : vm + 2, um - 1 : um + 2].reshape(-1, 3), axis=0)
                    if np.all(np.isfinite(p_ma)):
                        src_ma.append(p_ma)
                        dst_w.append(p_w)

    scale_align, R_align, t_align = align_sim3_so3_strict(
        np.array(src_ma, dtype=np.float64),
        np.array(dst_w, dtype=np.float64),
        cam_poses_ma["top"][:3, 3],
    )


    # Transform all valid MapAnything 3D points into exact Board World Frame (meters)
    for vn in vnames:
        p3, mv, cv_arr = per_view_pts[vn]
        valid = mv & np.all(np.isfinite(p3), axis=-1)
        # Subsample stride 2 for compact fast voxelization (~40k-80k points!)
        p_flat = p3[valid][::2]
        c_flat = cv_arr[valid][::2]
        p_w = (scale_align * (p_flat @ R_align.T)) + t_align[None, :]
        # Normalize conf into [0, 1]
        c_norm = 1.0 / (1.0 + np.exp(-np.clip(c_flat - 1.5, -6, 6)))
        pts_ma_all.append(p_w)
        conf_all.append(c_norm)

    # Compute MapAnything-estimated T_board_to_cam for every view (used by calib-free cell V2_C4!)
    est_cams = {}
    for vn in vnames:
        c2w_ma = cam_poses_ma[vn]
        c2w_w = np.eye(4, dtype=np.float64)
        c2w_w[:3, :3] = R_align @ c2w_ma[:3, :3]
        c2w_w[:3, 3] = scale_align * (R_align @ c2w_ma[:3, 3]) + t_align
        K_m, wm_i, hm_i = intr_ma[vn]
        K_full = K_m.copy().astype(np.float64)
        K_full[0, :] *= IMG_W / wm_i
        K_full[1, :] *= IMG_H / hm_i
        est_cams[vn] = {
            "K": K_full.tolist(),
            "dist": [0.0, 0.0, 0.0, 0.0, 0.0],
            "T_board_to_cam": np.linalg.inv(c2w_w).tolist(),
            "width": IMG_W,
            "height": IMG_H,
        }

    del model, preds
    torch.cuda.empty_cache()
    return np.vstack(pts_ma_all), np.concatenate(conf_all), est_cams


def run_moge1_3cam_pointcloud(
    view_bgrs: dict[str, np.ndarray],
    cam_params: dict[str, dict[str, Any]],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Run MIT Microsoft Ruicheng/moge-vitl (MoGe-1) per-view metric depth/point maps on
    TOP + SIDE + 2 WRIST views, rescale each view's metric point map to the known 30.10 mm
    board depth via median ratio on unoccluded board plane, and fuse in Board World Frame!
    """
    from moge.model.v1 import MoGeModel

    vnames = [k for k in ["top", "side", "low_opp"] if k in view_bgrs]
    model = MoGeModel.from_pretrained("Ruicheng/moge-vitl", local_files_only=True).to(device).eval()

    all_pts = []
    all_conf = []
    for vn in vnames:
        bgr = view_bgrs[vn]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb_s = cv2.resize(rgb, (640, 360), interpolation=cv2.INTER_AREA)
        inp = torch.from_numpy(rgb_s).permute(2, 0, 1).float().to(device) / 255.0
        with torch.no_grad():
            out = model.infer(inp)
        pts_cam = out["points"].detach().float().cpu().numpy()  # (H,W,3) in camera coords (+Z fwd)
        mask_v = out["mask"].detach().cpu().numpy() > 0.5
        hm, wm = pts_cam.shape[:2]

        K = np.array(cam_params[vn]["K"], dtype=np.float64)
        dist = np.array(cam_params[vn]["dist"], dtype=np.float64)
        T_b2c = np.array(cam_params[vn]["T_board_to_cam"], dtype=np.float64)
        T_c2b = np.linalg.inv(T_b2c)

        # Estimate exact per-view metric scale factor against known z=0 board grid!
        ratios = []
        for f in range(7):
            for r in range(7):
                p_w = np.array([(r - 3.0) * SQ_M, (3.0 - f) * SQ_M, 0.0], dtype=np.float64)
                p_c_gt = T_b2c[:3, :3] @ p_w + T_b2c[:3, 3]
                if p_c_gt[2] <= 0.05:
                    continue
                uv = PF.project_3d_to_cam(p_w, T_b2c, K, dist)[0]
                um = int(round(uv[0] * wm / IMG_W))
                vm = int(round(uv[1] * hm / IMG_H))
                if 2 <= um < wm - 2 and 2 <= vm < hm - 2 and mask_v[vm, um]:
                    z_pred = float(pts_cam[vm, um, 2])
                    if z_pred > 0.05 and np.isfinite(z_pred):
                        ratios.append(float(p_c_gt[2] / z_pred))
        scale_v = float(np.median(ratios)) if ratios else 1.0
        pts_c_scaled = pts_cam[mask_v][::4] * scale_v
        pts_w = (pts_c_scaled @ T_c2b[:3, :3].T) + T_c2b[:3, 3][None, :]
        all_pts.append(pts_w)
        all_conf.append(np.full(len(pts_w), 0.78, dtype=np.float64))

    del model
    torch.cuda.empty_cache()
    return np.vstack(all_pts), np.concatenate(all_conf)


# ==============================================================================
# 2D PIECE DETECTORS (Classical, OWLv2+SAM2.1, Synthetic-Trained RF-DETR-Seg)
# ==============================================================================

def detect_pieces_classical(
    view_bgrs: dict[str, np.ndarray],
    cam_params: dict[str, dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """
    Pure classical OpenCV detector (ZERO neural networks!) for V2_C0_classical_3cam_ba:
    1) On TOP and WRIST views, warp board squares to estimate clean light-wood & dark-wood Lab medians;
    2) Segment foreground pieces by Lab color residual + morphological watershed splitting;
    3) Classify light vs dark wood by median L* brightness and upright vs fallen by mask elongation + green felt.
    """
    view_dets: dict[str, list[dict[str, Any]]] = {}
    for vn, bgr in view_bgrs.items():
        if vn in ("side", "low_opp"):
            # On low oblique SIDE / LOW_OPP views, detect pieces inside projected board bounding box above board plane
            K = np.array(cam_params[vn]["K"], dtype=np.float64)
            dist = np.array(cam_params[vn]["dist"], dtype=np.float64)
            T = np.array(cam_params[vn]["T_board_to_cam"], dtype=np.float64)
            corners = np.array([
                [-4.5 * SQ_M, -4.5 * SQ_M, 0.0], [4.5 * SQ_M, -4.5 * SQ_M, 0.0],
                [4.5 * SQ_M, 4.5 * SQ_M, 0.0], [-4.5 * SQ_M, 4.5 * SQ_M, 0.0],
                [-4.5 * SQ_M, -4.5 * SQ_M, 0.08], [4.5 * SQ_M, 4.5 * SQ_M, 0.08],
            ])
            pr = PF.project_3d_to_cam(corners, T, K, dist)
            x0, y0 = max(0, int(pr[:, 0].min()) - 20), max(0, int(pr[:, 1].min()) - 30)
            x1, y1 = min(IMG_W, int(pr[:, 0].max()) + 20), min(IMG_H, int(pr[:, 1].max()) + 15)
            roi = bgr[y0:y1, x0:x1]
            # Classical edge + dark/light wood saliency in SIDE ROI
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1.0), 35, 110)
            closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
            cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            dets = []
            for c in cnts:
                area = cv2.contourArea(c)
                if not (450 <= area <= 18000):
                    continue
                bx, by, bw, bh = cv2.boundingRect(c)
                m = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
                cv2.drawContours(m[y0:y1, x0:x1], [c], -1, 255, -1)
                l_med = float(np.median(gray[by : by + bh, bx : bx + bw]))
                col = "white" if l_med > 105 else "black"
                pose_c = "upright" if bh > bw * 1.15 else "fallen"
                dets.append({
                    "mask": m, "bbox": [x0 + bx, y0 + by, x0 + bx + bw, y0 + by + bh],
                    "color": col, "pose_class": pose_c, "score": 0.55,
                })
            view_dets[vn] = dets
            continue

        # TOP & WRIST: exact per-square board background subtraction!
        K = np.array(cam_params[vn]["K"], dtype=np.float64)
        dist = np.array(cam_params[vn]["dist"], dtype=np.float64)
        T = np.array(cam_params[vn]["T_board_to_cam"], dtype=np.float64)
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

        # Sample light & dark square wood Lab medians across the 64 squares
        light_labs, dark_labs = [], []
        sq_polys = []
        for f in range(8):
            for r in range(8):
                c_w = np.array([
                    [(r - 4.0) * SQ_M, (4.0 - f) * SQ_M, 0.0],
                    [(r - 3.0) * SQ_M, (4.0 - f) * SQ_M, 0.0],
                    [(r - 3.0) * SQ_M, (3.0 - f) * SQ_M, 0.0],
                    [(r - 4.0) * SQ_M, (3.0 - f) * SQ_M, 0.0],
                ])
                uv = PF.project_3d_to_cam(c_w, T, K, dist)
                if uv[:, 0].min() < 0 or uv[:, 0].max() >= IMG_W or uv[:, 1].min() < 0 or uv[:, 1].max() >= IMG_H:
                    continue
                is_light = ((f + r) % 2) == 1  # verified physical Wegiel parity: A1=DARK
                sq_polys.append((uv.astype(np.int32), is_light))
                cx, cy = int(uv[:, 0].mean()), int(uv[:, 1].mean())
                patch = lab[max(0, cy - 8) : min(IMG_H, cy + 9), max(0, cx - 8) : min(IMG_W, cx + 9)]
                if patch.size > 0:
                    med = np.median(patch.reshape(-1, 3), axis=0)
                    (light_labs if is_light else dark_labs).append(med)

        if not light_labs or not dark_labs:
            view_dets[vn] = []
            continue
        med_light = np.median(light_labs, axis=0)
        med_dark = np.median(dark_labs, axis=0)

        # Build expected board background image inside board polygon!
        bg_lab = np.zeros_like(lab)
        board_mask = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
        for poly, is_light in sq_polys:
            cv2.fillConvexPoly(bg_lab, poly, (med_light if is_light else med_dark).tolist())
            cv2.fillConvexPoly(board_mask, poly, 255)
        # Shrink each square slightly to exclude dark burned groove lines from foreground residual
        groove_mask = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
        for poly, _ in sq_polys:
            cv2.polylines(groove_mask, [poly], True, 255, thickness=10)

        # Compute color residual + strong bright/dark/green-felt outlier mask
        diff = np.linalg.norm(lab - bg_lab, axis=2)
        fg = ((diff > 26.0) & (board_mask > 0) & (groove_mask == 0)).astype(np.uint8) * 255
        # Also include green felt bases explicitly!
        b_ch, g_ch, r_ch = bgr[:, :, 0].astype(np.int16), bgr[:, :, 1].astype(np.int16), bgr[:, :, 2].astype(np.int16)
        felt = (((g_ch - r_ch) > 10) & ((g_ch - b_ch) > 4) & (board_mask > 0)).astype(np.uint8) * 255
        fg = cv2.bitwise_or(fg, felt)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))

        # Distance-transform watershed to split touching blobs
        dist_tr = cv2.distanceTransform(fg, cv2.DIST_L2, 5)
        peaks = (dist_tr > max(12.0, 0.38 * float(dist_tr.max()))).astype(np.uint8) * 255
        num_l, markers = cv2.connectedComponents(peaks)
        dets = []
        if num_l > 1:
            markers = markers + 1
            markers[fg == 0] = 0
            ws = cv2.watershed(bgr, markers)
            for lbl in range(2, num_l + 1):
                m = (ws == lbl).astype(np.uint8) * 255
                area = int((m > 0).sum())
                if not (900 <= area <= 35000):
                    continue
                ys, xs = np.where(m > 0)
                x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
                # Color by Lab L*
                l_med = float(np.median(lab[ys, xs, 0]))
                col = "white" if l_med > 98.0 else "black"
                # Pose class by PCA aspect ratio & green felt presence
                pts_2d = np.column_stack([xs, ys]).astype(np.float32)
                evals = np.linalg.eigvalsh(np.cov(pts_2d.T))
                aspect = math.sqrt(max(evals) / max(1.0, min(evals)))
                has_felt = int(np.logical_and(m > 0, felt > 0).sum()) >= 30
                pose_c = "fallen" if (aspect >= 1.55 or has_felt) else "upright"
                dets.append({
                    "mask": m, "bbox": [x0, y0, x1, y1],
                    "color": col, "pose_class": pose_c, "score": 0.65,
                })
        view_dets[vn] = dets
    return view_dets


def detect_pieces_owlv2_sam2(
    view_bgrs: dict[str, np.ndarray],
    cam_params: dict[str, dict[str, Any]],
    device: torch.device,
) -> dict[str, list[dict[str, Any]]]:
    """
    Upgraded C9 lineage (100% Apache-2.0, zero frontier calls!):
    google/owlv2-base-patch16-ensemble for box proposals + facebook/sam2.1-hiera-tiny
    for crisp instance segmentation masks across TOP + SIDE + WRIST!
    """
    from transformers import Owlv2ForObjectDetection, Owlv2Processor, Sam2Model, Sam2Processor

    owl_proc = Owlv2Processor.from_pretrained("google/owlv2-base-patch16-ensemble", local_files_only=True)
    owl_model = Owlv2ForObjectDetection.from_pretrained("google/owlv2-base-patch16-ensemble", local_files_only=True).to(device).eval()
    sam_proc = Sam2Processor.from_pretrained("facebook/sam2.1-hiera-tiny", local_files_only=True)
    sam_model = Sam2Model.from_pretrained("facebook/sam2.1-hiera-tiny", local_files_only=True).to(device).eval()

    texts = [["a light wooden chess piece", "a dark brown wooden chess piece", "a fallen chess piece lying on a chessboard", "a standing chess pawn or king"]]
    view_dets: dict[str, list[dict[str, Any]]] = {}

    for vn, bgr in view_bgrs.items():
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil_im = Image.fromarray(rgb)
        inputs = owl_proc(text=texts, images=pil_im, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = owl_model(**inputs)
        target_sizes = torch.tensor([[IMG_H, IMG_W]], device=device)
        res = owl_proc.post_process_grounded_object_detection(outputs=outputs, target_sizes=target_sizes, threshold=0.14)[0]

        boxes = res["boxes"].cpu().numpy()
        scores = res["scores"].cpu().numpy()
        labels = res["labels"].cpu().numpy()

        # NMS over all piece prompts (IoU 0.45) + filter board/piece box sizes
        keep_idx = []
        order = np.argsort(-scores)
        for i in order:
            x1, y1, x2, y2 = boxes[i]
            bw, bh = x2 - x1, y2 - y1
            if bw < 22 or bh < 22 or bw > 360 or bh > 360:
                continue
            # Check IoU with kept boxes
            dup = False
            for j in keep_idx:
                bx1, by1, bx2, by2 = boxes[j]
                ix1, iy1 = max(x1, bx1), max(y1, by1)
                ix2, iy2 = min(x2, bx2), min(y2, by2)
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                union = bw * bh + (bx2 - bx1) * (by2 - by1) - inter
                if inter / max(1.0, union) > 0.45:
                    dup = True
                    break
            if not dup:
                keep_idx.append(i)
            if len(keep_idx) >= 40:
                break

        dets = []
        if keep_idx:
            sel_boxes = [boxes[i].tolist() for i in keep_idx]
            # Batch-prompt SAM 2.1 with boxes!
            sam_in = sam_proc(images=pil_im, input_boxes=[sel_boxes], return_tensors="pt").to(device)
            with torch.no_grad():
                sam_out = sam_model(**sam_in)
            masks = sam_proc.post_process_masks(sam_out.pred_masks.cpu(), sam_in["original_sizes"])[0]
            # masks shape: (N, 3, H, W); pick highest iou_score mask per box
            iou_sc = sam_out.iou_scores[0].cpu().numpy()  # (N, 3)
            lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
            b_ch, g_ch, r_ch = bgr[:, :, 0].astype(np.int16), bgr[:, :, 1].astype(np.int16), bgr[:, :, 2].astype(np.int16)
            felt_all = ((g_ch - r_ch) > 10) & ((g_ch - b_ch) > 4)

            # Adaptive board-relative Lab L* split (zero hardcoded luminance threshold!)
            l_vals_all = []
            for k_i in range(len(keep_idx)):
                best_m_idx = int(np.argmax(iou_sc[k_i]))
                m_tmp = (masks[k_i, best_m_idx].numpy() > 0.5)
                if m_tmp.sum() >= 120:
                    l_vals_all.append(float(np.median(lab[m_tmp, 0])))
            l_thresh = float(np.clip(np.median(l_vals_all), 72.0, 108.0)) if len(l_vals_all) >= 6 else 92.0

            for k_i, orig_i in enumerate(keep_idx):
                best_m_idx = int(np.argmax(iou_sc[k_i]))
                m = (masks[k_i, best_m_idx].numpy() > 0.5).astype(np.uint8) * 255
                ys, xs = np.where(m > 0)
                if len(xs) < 120:
                    continue
                l_med = float(np.median(lab[ys, xs, 0]))
                col = "white" if l_med > l_thresh else "black"
                # Pose class from mask aspect ratio + green felt + prompt label
                pts_2d = np.column_stack([xs, ys]).astype(np.float32)
                evals = np.linalg.eigvalsh(np.cov(pts_2d.T))
                aspect = math.sqrt(max(evals) / max(1.0, min(evals)))
                has_felt = int(felt_all[ys, xs].sum()) >= 25
                lbl_id = int(labels[orig_i])
                if vn in ("side", "low_opp"):
                    bw_m, bh_m = int(xs.max() - xs.min()), int(ys.max() - ys.min())
                    pose_c = "upright" if bh_m > bw_m * 1.10 else "fallen"
                else:
                    pose_c = "fallen" if (aspect >= 1.50 or has_felt or lbl_id == 2) else "upright"
                dets.append({
                    "mask": m,
                    "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
                    "color": col,
                    "pose_class": pose_c,
                    "score": float(scores[orig_i]),
                })
        view_dets[vn] = dets
        print(f"  [OWLv2+SAM2.1 {vn:10s}] {len(dets)} pieces detected")

    del owl_model, sam_model
    torch.cuda.empty_cache()
    return view_dets


def detect_pieces_rfdetr_seg(
    view_bgrs: dict[str, np.ndarray],
    device: torch.device,
    conf_thresh: float = 0.32,
) -> dict[str, list[dict[str, Any]]]:
    """
    2026 Apache-2.0 Synthetic-Trained RFDETRSegSmall detector:
    Directly predicts exact instance masks + 4 classes:
      0: white_upright, 1: white_fallen, 2: black_upright, 3: black_fallen
    Trained 100% on synthetic MuJoCo Wegiel renders (ZERO real photos used in training!).
    """
    from rfdetr import RFDETRSegSmall

    ckpt = RFDETR_CKPT if RFDETR_CKPT.exists() else RFDETR_CKPT_FALLBACK
    if not ckpt.exists():
        raise FileNotFoundError(f"RF-DETR-Seg synthetic checkpoint missing: {ckpt}")

    model = RFDETRSegSmall(pretrain_weights=str(ckpt), num_classes=4)
    class_map = {
        0: ("white", "upright"),
        1: ("white", "fallen"),
        2: ("black", "upright"),
        3: ("black", "fallen"),
    }

    view_dets: dict[str, list[dict[str, Any]]] = {}
    for vn, bgr in view_bgrs.items():
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil_im = Image.fromarray(rgb)
        preds = model.predict(pil_im, threshold=conf_thresh)
        dets = []
        if preds is not None and len(preds) > 0:
            xyxy = preds.xyxy
            confs = preds.confidence
            cids = preds.class_id
            masks = preds.mask
            for i in range(len(xyxy)):
                cid = int(cids[i])
                if cid not in class_map:
                    continue
                col, pose_c = class_map[cid]
                if masks is not None and i < len(masks):
                    m = (masks[i].astype(np.uint8)) * 255
                    if m.shape != (IMG_H, IMG_W):
                        m = cv2.resize(m, (IMG_W, IMG_H), interpolation=cv2.INTER_NEAREST)
                else:
                    m = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
                    x1, y1, x2, y2 = [int(round(v)) for v in xyxy[i]]
                    m[max(0, y1) : min(IMG_H, y2), max(0, x1) : min(IMG_W, x2)] = 255
                if int((m > 0).sum()) < 80:
                    continue
                dets.append({
                    "mask": m,
                    "bbox": [float(v) for v in xyxy[i]],
                    "color": col,
                    "pose_class": pose_c,
                    "score": float(confs[i]),
                })
        view_dets[vn] = dets
        print(f"  [RF-DETR-Seg {vn:10s}] {len(dets)} pieces detected (W_up={sum(1 for d in dets if d['color']=='white' and d['pose_class']=='upright')}, W_fa={sum(1 for d in dets if d['color']=='white' and d['pose_class']=='fallen')}, B_up={sum(1 for d in dets if d['color']=='black' and d['pose_class']=='upright')}, B_fa={sum(1 for d in dets if d['color']=='black' and d['pose_class']=='fallen')})")

    del model
    torch.cuda.empty_cache()
    return view_dets


# ==============================================================================
# MAIN CELL ORCHESTRATOR
# ==============================================================================

def run_cell(cell_id: str, seed: int, block_network: bool) -> dict[str, Any]:
    t0 = time.time()
    set_all_seeds(seed)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    if block_network:
        install_network_blocker()
        print(f"[{cell_id} seed={seed}] Network hard-blocked in-process (HF_HUB_OFFLINE=1, zero outbound sockets).")

    with open(CALIB_JSON) as f:
        calib = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    view_bgrs, cam_params, heldout_cams, q0_rad = load_bench_views(calib)
    out_dir = ROOT / "runs" / cell_id / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Handle mandatory negative controls directly from V2_C2 seed output!
    if cell_id in ("V2_NEG_A_shifted_1sq", "V2_NEG_B_shuffled_ids"):
        src_json = ROOT / "runs" / "V2_C2_rfdetr_seg_3cam_mapanything_6dof" / f"seed_{seed}" / "scene_state.json"
        if not src_json.exists():
            raise FileNotFoundError(f"Run V2_C2_rfdetr_seg_3cam_mapanything_6dof (seed={seed}) before {cell_id}!")
        with open(src_json) as f:
            base_state = json.load(f)
        pieces = [dict(p) for p in base_state["pieces"]]
        if cell_id == "V2_NEG_A_shifted_1sq":
            # Shift ALL piece X coordinates by +30.10 mm (+1 full square!)
            for p in pieces:
                p["pos_board_m"] = [round(p["pos_board_m"][0] + SQ_M, 5), p["pos_board_m"][1], p["pos_board_m"][2]]
                p["square"] = SB.xy_to_square(p["pos_board_m"][0], p["pos_board_m"][1])
        else:
            # Randomly shuffle piece types, colors, and upright/fallen states across detected positions!
            rng = random.Random(seed + 777)
            with open(SB.STABLE_POSES_JSON) as f:
                stable = json.load(f)["pieces"]
            attrs = [(p["color"], p["piece_type"], p["pose_class"]) for p in pieces]
            rng.shuffle(attrs)
            for idx_p, p in enumerate(pieces):
                col, pt, pc = attrs[idx_p]
                # Flip upright <-> fallen on half to guarantee severe degradation
                if idx_p % 2 == 0:
                    pc = "fallen" if pc == "upright" else "upright"
                st = stable[pt][pc]
                p["color"] = col
                p["piece_type"] = pt
                p["pose_class"] = pc
                z_surf = 0.0 if p.get("on_board", True) else -0.015
                p["pos_board_m"] = [p["pos_board_m"][0], p["pos_board_m"][1], round(z_surf + float(st["z_above_board_m"]), 5)]
                p["quat_wxyz"] = [round(float(q), 6) for q in st["quat_wxyz"]]
        pieces = SB.depenetrate_pieces_2d(pieces)
        tier1_voxels = base_state.get("tier1_voxels", [])
        tier1_stats = base_state.get("tier1_stats", {})
        cam_used = calib
        stack_desc = f"Mandatory negative control derived from V2_C2 ({cell_id})"
    else:
        # Execute the real local open-source cell!
        pts3d_world = None
        conf3d = None
        cam_for_cell = dict(cam_params)
        calib_for_emit = calib

        if cell_id == "V2_C0_classical_3cam_ba":
            stack_desc = "Pure classical OpenCV+SciPy+MuJoCo (0 neural models): per-square Lab residual + watershed + multi-view silhouette RC"
            view_dets = detect_pieces_classical(view_bgrs, cam_for_cell)
            # Classical sparse obstacle cloud from non-board/off-board foreground back-projection
            pts3d_world = np.zeros((0, 3), dtype=np.float64)
            conf3d = np.zeros(0, dtype=np.float64)
            use_dino = False

        elif cell_id == "V2_C1_mapanything_3cam_owlv2_sam2":
            stack_desc = "MapAnything-Apache (3-cam 3D) + OWLv2 (Apache-2.0) + SAM 2.1 Tiny (Apache-2.0) + DINOv2-small + Multi-view MuJoCo 6-DoF RC"
            pts3d_world, conf3d, _ = run_mapanything_3cam_pointcloud(view_bgrs, cam_for_cell, device, calib_free=False)
            view_dets = detect_pieces_owlv2_sam2(view_bgrs, cam_for_cell, device)
            use_dino = True

        elif cell_id == "V2_C2_rfdetr_seg_3cam_mapanything_6dof":
            stack_desc = "MapAnything-Apache (3-cam 3D) + Synthetic-Trained RF-DETR-Seg-Small (Apache-2.0) + DINOv2-small + Multi-view MuJoCo 6-DoF RC"
            pts3d_world, conf3d, _ = run_mapanything_3cam_pointcloud(view_bgrs, cam_for_cell, device, calib_free=False)
            view_dets = detect_pieces_rfdetr_seg(view_bgrs, device, conf_thresh=0.30)
            use_dino = True

        elif cell_id == "V2_C3_moge1_kornia_rfdetr_6dof":
            stack_desc = "MoGe-1 ViT-L (MIT, 3-cam metric depth) + Synthetic-Trained RF-DETR-Seg-Small (Apache-2.0) + DINOv2-small + Multi-view MuJoCo 6-DoF RC"
            pts3d_world, conf3d = run_moge1_3cam_pointcloud(view_bgrs, cam_for_cell, device)
            view_dets = detect_pieces_rfdetr_seg(view_bgrs, device, conf_thresh=0.30)
            use_dino = True

        elif cell_id == "V2_C4_calibfree_mapanything_rfdetr":
            stack_desc = "Calibration-free ablation: MapAnything-Apache self-calibrated extrinsics/intrinsics (Sim3 to 30.10mm board) + RF-DETR-Seg-Small + Multi-view RC"
            pts3d_world, conf3d, est_cams = run_mapanything_3cam_pointcloud(view_bgrs, cam_for_cell, device, calib_free=True)
            # Replace ALL view extrinsics/intrinsics with MapAnything's own self-calibrated estimates!
            cam_for_cell = est_cams
            # Keep only views MapAnything reconstructed
            view_bgrs_cf = {k: view_bgrs[k] for k in est_cams.keys()}
            view_dets = detect_pieces_rfdetr_seg(view_bgrs_cf, device, conf_thresh=0.30)
            use_dino = True
            # Still render comparison using real calib_3cam_v2 cameras so held-out visual comparison is apples-to-apples!
            calib_for_emit = calib
        else:
            raise ValueError(f"Unknown cell_id: {cell_id}")

        # Fuse detections across all 3 cameras -> count pieces dynamically (never assume 32!)
        fused = PF.fuse_multiview_detections(
            view_dets, cam_for_cell, view_bgrs, pts3d_world=pts3d_world,
            cluster_radius_m=0.017, min_single_view_score=0.56,
        )
        print(f"[{cell_id}] Multi-view fused count: {len(fused)} pieces (white={sum(1 for f in fused if f['color']=='white')}, black={sum(1 for f in fused if f['color']=='black')}, fallen={sum(1 for f in fused if f['pose_class']=='fallen')})")

        # Multi-view MuJoCo Render-and-Compare for exact Wegiel type & 6-DoF refinement
        fitter = PF.MultiViewPieceFitter(calib_for_emit, use_dinov2=use_dino, device=str(device))
        pieces = fitter.fit_all_pieces(fused, cam_for_cell)
        pieces = SB.depenetrate_pieces_2d(pieces)

        # Build conservative Tier-1 coarse obstacle voxel layer (masking stock arm!)
        T_ab = np.array(calib["arm_kinematics"]["T_armbase_to_board"], dtype=np.float64)
        arm_bboxes = SB.compute_arm_mask_bboxes_world(Path(calib["stock_arm_xml"]), T_ab, q0_rad, pad_m=0.018)
        tier1_voxels, tier1_stats = SB.build_tier1_obstacle_voxels(pts3d_world, conf3d, arm_bboxes, pieces, voxel_size=0.014)
        cam_used = calib_for_emit

    # Emit two-tier MuJoCo XML + exact MuJoCo convex-hull depenetration + render + 500-step undamped settle!
    xml_path = out_dir / "scene_two_tier.xml"
    SB.emit_two_tier_mujoco_scene(
        xml_path, pieces, cam_used, q0_rad, tier1_voxels, heldout_wrist_cams=None, arm_xml_path=Path(calib["stock_arm_xml"])
    )
    pieces = SB.depenetrate_pieces_mujoco(
        xml_path, pieces, cam_used, q0_rad, tier1_voxels, arm_xml_path=Path(calib["stock_arm_xml"]), max_iters=30, target_pen_mm=0.6
    )
    sim_res = SB.render_and_settle_scene(
        xml_path, q0_rad, cam_used, out_dir / "renders", heldout_wrist_cams=None, settle_steps=500
    )

    wall_s = round(time.time() - t0, 2)
    peak_vram_mb = round(float(torch.cuda.max_memory_allocated() / (1024 * 1024)), 1) if torch.cuda.is_available() else 0.0

    scene_state = {
        "schema": "zk0-grid-v2-scene-state-v1",
        "cell_id": cell_id,
        "seed": seed,
        "parity_label": "SO-101 only, TX-101 parity owed",
        "verification_status": "internal-bench / BENCH-REPORTED, NOT VERIFIED",
        "stack_description": stack_desc,
        "arm_model": "zk0bot/so101-realistic (stock, no wrist payload)",
        "stock_arm_xml": calib["stock_arm_xml"],
        "stock_arm_sha256": calib["stock_arm_sha256"],
        "board_square_pitch_m": SQ_M,
        "meshes_rebuilt": 0,
        "n_pieces_total": len(pieces),
        "n_white": sum(1 for p in pieces if p["color"] == "white"),
        "n_black": sum(1 for p in pieces if p["color"] == "black"),
        "n_upright": sum(1 for p in pieces if p["pose_class"] == "upright"),
        "n_fallen": sum(1 for p in pieces if p["pose_class"] == "fallen"),
        "pieces": pieces,
        "tier1_stats": tier1_stats,
        "tier1_voxels": tier1_voxels,
        "physics_settle_500step": sim_res["physics_stats"],
        "rendered_files": sim_res["rendered_files"],
    }
    with open(out_dir / "scene_state.json", "w") as f:
        json.dump(scene_state, f, indent=2)

    prov = {
        "schema": "zk0-grid-v2-run-provenance-v1",
        "cell_id": cell_id,
        "seed": seed,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "cli_command": " ".join(sys.argv),
        "network_off_verified": bool(block_network),
        "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"),
        "frontier_api_calls": 0,
        "wall_clock_s": wall_s,
        "peak_vram_mb": peak_vram_mb,
        "scene_xml_sha256": SB.sha256_file(xml_path),
        "requirements_freeze_sha256": SB.sha256_file(FREEZE_FILE) if FREEZE_FILE.exists() else None,
        "static_manifest_sha256": SB.sha256_file(STATIC_MANIFEST),
    }
    with open(out_dir / "run_provenance.json", "w") as f:
        json.dump(prov, f, indent=2)

    print(
        f"=== DONE [{cell_id} seed={seed}] pieces={len(pieces)} (W={scene_state['n_white']}, B={scene_state['n_black']}, "
        f"fallen={scene_state['n_fallen']}) | t1_vox={tier1_stats.get('n_voxels',0)} | "
        f"max_pen={sim_res['physics_stats']['max_penetration_settle_mm']}mm, disp={sim_res['physics_stats']['median_settle_disp_mm']}mm | "
        f"time={wall_s}s, VRAM={peak_vram_mb}MB ==="
    )
    return scene_state


def main():
    ap = argparse.ArgumentParser(description="Grid v2 single-command local-only cell runner")
    ap.add_argument("--cell", required=True, help="Cell ID (V2_C0..V2_C4, V2_NEG_A_shifted_1sq, V2_NEG_B_shuffled_ids)")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--block-network", action="store_true", help="Hard-block all outbound sockets in-process")
    args = ap.parse_args()
    run_cell(args.cell, args.seed, args.block_network)


if __name__ == "__main__":
    main()
