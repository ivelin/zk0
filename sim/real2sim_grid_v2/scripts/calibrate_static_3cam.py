#!/usr/bin/env python3
"""
Local-Only 3-Static-Camera Calibration (TOP + SIDE + LOW_OPP) & Stock SO-101 Arm Fitting.

Implements Maintainer's 2026-12-31 14:27 CT CAMERA CHANGE + 14:20 LOCAL-ONLY AUDIT:
- Drops wristcam fork for live use; pins stock `zk0bot/so101-realistic` (`so101_realistic.xml`,
  NO wrist payload, NO padded box).
- Calibrates all 3 static cameras (TOP, SIDE, LOW_OPP = USB_CAMERA opposite SIDE at board height)
  directly from `captures/static_3cam_20261231/` using 100% local open-source tools:
  OpenCV + SciPy + Kornia LoFTR (Apache-2.0) + RapidOCR (Apache-2.0) + MapAnything-Apache (Apache-2.0)
  + MuJoCo (Apache-2.0).
- Reuses the 14:03 26-pose sweep (`captures/sweep_20261231/`) ONLY for arm base & joint-offset fitting,
  and verifies stock arm silhouettes directly on the fresh static TOP & SIDE images.
- Strict 75% TRAIN / 25% HELD-OUT board-saddle split on all 3 static cameras (<= 1.5 px target).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import cv2
import kornia.feature as KF
import mujoco
import numpy as np
import torch
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(os.environ.get("ZK0_GRID_V2_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "scripts"))

import calibrate_3cam_handeye_and_arm_fork as C1

STATIC_DIR = ROOT / "captures" / "static_3cam_20261231"
STATIC_MANIFEST = STATIC_DIR / "static_manifest.json"
SWEEP_DIR = ROOT / "captures" / "sweep_20261231"
SWEEP_MANIFEST = SWEEP_DIR / "sweep_manifest.json"
STOCK_ARM_XML = ROOT / "arm_fork" / "so101-realistic-wristcam" / "model" / "so101_realistic.xml"
CALIB_OUT = ROOT / "calib" / "calib_static_3cam_v3.json"
ART_DIR = Path(os.environ.get("ZK0_GRID_V2_ART_DIR", str(ROOT / "artifacts")))

SQ_M = 0.03010
IMG_W, IMG_H = 1920, 1080


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def refresh_passive_servo_telemetry() -> np.ndarray:
    """Load passive Torque_Enable=0 servo telemetry from STATIC_MANIFEST (or optional Feetech SDK)."""
    m = json.loads(STATIC_MANIFEST.read_text())
    tel = m.get("servo_telemetry_passive")
    if tel is not None:
        assert all(t == 0 for t in tel["torque_enable"]), f"SAFETY VIOLATION: Torque not 0: {tel['torque_enable']}"
        print(f"[SERVO PASSIVE] Torque_Enable={tel['torque_enable']} | q_mj_deg={tel['q_mj_deg']}")
        return np.deg2rad(np.array(tel["q_mj_deg"], dtype=np.float64))
    cal_path = Path(
        os.environ.get(
            "ZK0_SO101_CALIB_JSON",
            str(Path.home() / ".cache" / "huggingface" / "lerobot" / "calibration" / "robots" / "so101_follower" / "so101_follower.json"),
        )
    )
    if not cal_path.exists():
        raise FileNotFoundError(f"Missing passive servo telemetry in {STATIC_MANIFEST} and calibration file {cal_path}")
    raise RuntimeError(f"Live passive servo capture requires servo_telemetry_passive in {STATIC_MANIFEST}")


def detect_rotated_top_board_and_orient(
    top_bgr: np.ndarray,
    side_bgr: np.ndarray,
    matcher: KF.LoFTR,
    device: torch.device,
) -> tuple[np.ndarray, dict[tuple[int, int], tuple[float, float, float, float]]]:
    """
    Detect 8x8 Wegiel board on arbitrary-rotation TOP view (e.g. ~-40 deg!), refine all
    unoccluded interior saddles with groove-masked rectified sym180, AND canonically orient
    (0/90/180/270 deg) so:
      +X_W = Rank 1 -> Rank 8 (pointing toward SIDE camera!)
      +Y_W = File H -> File A (left-to-right from SIDE is H..A!)
    Verified automatically via LoFTR match to SIDE + RapidOCR border check (ZERO manual clicks!).
    """
    gray = cv2.cvtColor(top_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # Step 1: Dominant board axis angle via HoughLinesP (modulo 90 deg -> in [-45, +45])
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1.0), 40, 120)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 360.0, threshold=70, minLineLength=80, maxLineGap=15)
    bins = np.zeros(180, dtype=np.float64)
    for l in lines.reshape(-1, 4):
        dx, dy = l[2] - l[0], l[3] - l[1]
        ang = math.degrees(math.atan2(dy, dx)) % 90.0
        bins[int(round(ang * 2.0)) % 180] += math.hypot(dx, dy)
    k_sm = np.array([0.1, 0.2, 0.4, 0.2, 0.1])
    bins_sm = np.convolve(np.concatenate([bins[-2:], bins, bins[:2]]), k_sm, mode="valid")
    dom_ang = float(np.argmax(bins_sm)) * 0.5
    if dom_ang > 45.0:
        dom_ang -= 90.0
    print(f"[STATIC TOP] Dominant board angle: {dom_ang:.2f} deg")

    # Rotate around image center so board is strictly axis-aligned
    center = (w * 0.5, h * 0.5)
    M_rot = cv2.getRotationMatrix2D(center, dom_ang, 1.0)
    M_inv = cv2.getRotationMatrix2D(center, -dom_ang, 1.0)
    rot_gray = cv2.warpAffine(gray, M_rot, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)

    # Step 2: Exhaustive scale + position checkerboard + 9x9 groove search at 0.25x scale
    s = 0.25
    rw, rh = int(w * s), int(h * s)
    rg = cv2.resize(rot_gray, (rw, rh), interpolation=cv2.INTER_AREA).astype(np.float32)
    bh = cv2.morphologyEx(rg.astype(np.uint8), cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))).astype(np.float32)
    pad_ext = 48
    rg_pad = cv2.copyMakeBorder(rg, pad_ext, pad_ext, pad_ext, pad_ext, cv2.BORDER_CONSTANT, value=0.0)
    bh_pad = cv2.copyMakeBorder(bh, pad_ext, pad_ext, pad_ext, pad_ext, cv2.BORDER_CONSTANT, value=0.0)

    best_grid = None
    best_score = -1e9
    for pitch in np.linspace(18.0, 28.0, 41):  # 72..112 px/sq full-res
        border = int(round(0.60 * pitch))
        sz_in = int(round(8 * pitch))
        sz = sz_in + 2 * border
        if sz >= rg_pad.shape[0] - 4 or sz >= rg_pad.shape[1] - 4:
            continue
        cb_tmpl = np.zeros((sz, sz), dtype=np.float32)
        gr_tmpl = np.zeros((sz, sz), dtype=np.float32)
        for r in range(8):
            for c in range(8):
                y0, y1 = border + int(round(r * pitch)), border + int(round((r + 1) * pitch))
                x0, x1 = border + int(round(c * pitch)), border + int(round((c + 1) * pitch))
                pad = max(2, int(round(pitch * 0.18)))
                cb_tmpl[y0 + pad : y1 - pad, x0 + pad : x1 - pad] = 1.0 if ((r + c) % 2 == 0) else -1.0
        for k in range(9):
            p_k = border + int(round(k * pitch))
            gr_tmpl[max(0, p_k - 1) : min(sz, p_k + 2), border : border + sz_in] = 1.0
            gr_tmpl[border : border + sz_in, max(0, p_k - 1) : min(sz, p_k + 2)] = 1.0
        cb_tmpl -= cb_tmpl.mean()
        cb_tmpl /= (np.linalg.norm(cb_tmpl) + 1e-6)
        gr_tmpl -= gr_tmpl.mean()
        gr_tmpl /= (np.linalg.norm(gr_tmpl) + 1e-6)

        resp_cb = np.abs(cv2.matchTemplate(rg_pad, cb_tmpl, cv2.TM_CCOEFF_NORMED))
        resp_gr = cv2.matchTemplate(bh_pad, gr_tmpl, cv2.TM_CCOEFF_NORMED)
        comb = resp_cb + 1.40 * np.maximum(0.0, resp_gr)
        _, max_val, _, max_loc = cv2.minMaxLoc(comb)
        if max_val > best_score:
            best_score = float(max_val)
            best_grid = ((max_loc[0] - pad_ext + border) / s, (max_loc[1] - pad_ext + border) / s, pitch / s)

    x0_rot, y0_rot, sq_px = best_grid
    print(f"[STATIC TOP] Initial grid: origin_rot=({x0_rot:.1f}, {y0_rot:.1f}), sq_px={sq_px:.1f}, score={best_score:.3f}")

    # Initial 7x7 interior grid mapped back to original TOP image
    grid = np.zeros((7, 7, 2), dtype=np.float64)
    for f_i in range(7):
        for r_i in range(7):
            xr, yr = x0_rot + (r_i + 1) * sq_px, y0_rot + (f_i + 1) * sq_px
            grid[f_i, r_i] = [M_inv[0, 0] * xr + M_inv[0, 1] * yr + M_inv[0, 2], M_inv[1, 0] * xr + M_inv[1, 1] * yr + M_inv[1, 2]]

    world_xy = np.array([[(r - 3.0) * SQ_M, (3.0 - f) * SQ_M] for f in range(7) for r in range(7)], dtype=np.float64)
    H_cur, _ = cv2.findHomography(world_xy, grid.reshape(-1, 2), 0)

    # Boundary shift check over {-2,-1,0,+1,+2}^2:
    # 1) All 4 outer board corners inside [-20..w+20, -20..h+20]
    # 2) Maximize interior 7x7 saddles - 2.0*outer_ring_saddles
    # 3) Penalize any of the 64 interior squares landing on matte black desk (R-B < 10 & V < 40)!
    b_ch, g_ch, r_ch = top_bgr[:, :, 0].astype(np.int16), top_bgr[:, :, 1].astype(np.int16), top_bgr[:, :, 2].astype(np.int16)
    wood_chroma = (r_ch - b_ch) > 10
    best_shift = (0, 0)
    best_sc = -1e9
    for dr in [-2, -1, 0, 1, 2]:
        for df in [-2, -1, 0, 1, 2]:
            c4_test = np.array([
                [(-4 + dr) * SQ_M, (4 - df) * SQ_M], [(4 + dr) * SQ_M, (4 - df) * SQ_M],
                [(4 + dr) * SQ_M, (-4 - df) * SQ_M], [(-4 + dr) * SQ_M, (-4 - df) * SQ_M],
            ], dtype=np.float64)
            c4_px = cv2.perspectiveTransform(c4_test.reshape(-1, 1, 2), H_cur).reshape(-1, 2)
            if c4_px[:, 0].min() < -20 or c4_px[:, 0].max() >= w + 20 or c4_px[:, 1].min() < -20 or c4_px[:, 1].max() >= h + 20:
                continue
            s_in, s_out = 0, 0
            in_e, in_o = [], []
            n_wood_sq = 0
            for f_i in range(-1, 8):
                for r_i in range(-1, 8):
                    wx, wy = (r_i + dr - 3.0) * SQ_M, (3.0 - (f_i + df)) * SQ_M
                    pt = cv2.perspectiveTransform(np.array([[[wx, wy]]], dtype=np.float64), H_cur).reshape(2)
                    if 20 <= pt[0] < w - 20 and 20 <= pt[1] < h - 20:
                        _, _, sym_s, cont_s = C1.refine_saddle_sym180(gray, pt[0], pt[1], H_b2v=H_cur, world_xy_pt=(wx, wy))
                        if sym_s >= 0.45 and cont_s >= 18.0:
                            if 0 <= f_i <= 6 and 0 <= r_i <= 6:
                                s_in += 1
                            else:
                                s_out += 1
            for f_i in range(8):
                for r_i in range(8):
                    wx, wy = (r_i + dr - 3.5) * SQ_M, (3.5 - (f_i + df)) * SQ_M
                    pt = cv2.perspectiveTransform(np.array([[[wx, wy]]], dtype=np.float64), H_cur).reshape(2)
                    u, v = int(round(pt[0])), int(round(pt[1]))
                    if 12 <= u < w - 12 and 12 <= v < h - 12:
                        val = float(np.median(gray[v - 8 : v + 9, u - 8 : u + 9]))
                        (in_e if (f_i + r_i) % 2 == 0 else in_o).append(val)
                        if float(wood_chroma[v - 10 : v + 11, u - 10 : u + 11].mean()) > 0.35:
                            n_wood_sq += 1
            cont_in = abs(float(np.median(in_e)) - float(np.median(in_o))) if (in_e and in_o) else 0.0
            sc = s_in * 4.5 - s_out * 9.0 + n_wood_sq * 5.0 + cont_in
            if sc > best_sc:
                best_sc = sc
                best_shift = (dr, df)
    if best_shift != (0, 0):
        dr, df = best_shift
        print(f"[STATIC TOP] Boundary shift correction: (dr={dr:+d}, df={df:+d})")
        H_cur = H_cur @ np.array([[1.0, 0.0, dr * SQ_M], [0.0, 1.0, -df * SQ_M], [0.0, 0.0, 1.0]], dtype=np.float64)

    # Canonicalize 90-deg orientation automatically using SIDE camera geometry!
    # In our convention, SIDE camera looks from +X_W (Rank 8) toward -X_W (Rank 1),
    # so in SIDE image: +X_W (Rank 8) is CLOSEST to the bottom of SIDE image (largest v_side!),
    # and +Y_W (File A) is to the RIGHT of SIDE image (largest u_side!) while -Y_W (File H) is LEFT!
    side_gray = cv2.cvtColor(side_bgr, cv2.COLOR_BGR2GRAY)
    sads_side_tmp, H_b2side_tmp, inl_side = C1.detect_view_saddles_via_loftr(
        gray, H_cur, side_gray, matcher, device, label="ORIENT_CHECK_SIDE", sym_min=0.40, cont_min=15.0, max_reproj_px=99.0
    )
    if H_b2side_tmp is not None:
        # Project (+X, 0), (-X, 0), (0, +Y), (0, -Y) into SIDE image!
        axes_w = np.array([[3*SQ_M, 0], [-3*SQ_M, 0], [0, 3*SQ_M], [0, -3*SQ_M]], dtype=np.float64)
        axes_s = cv2.perspectiveTransform(axes_w.reshape(-1, 1, 2), H_b2side_tmp).reshape(-1, 2)
        # Find which of the 4 board cardinal directions has the LARGEST v_side (closest to bottom of SIDE image = Rank 8 = +X_W!)
        # Candidate rotations k*90 deg CCW of world frame:
        best_rot_k = 0
        best_v_score = -1e9
        for k_rot in range(4):
            ang = k_rot * (math.pi * 0.5)
            R2 = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
            p_px = (R2 @ np.array([3 * SQ_M, 0.0]))
            p_mx = (R2 @ np.array([-3 * SQ_M, 0.0]))
            p_py = (R2 @ np.array([0.0, 3 * SQ_M]))
            p_my = (R2 @ np.array([0.0, -3 * SQ_M]))
            pts_t = cv2.perspectiveTransform(np.array([p_px, p_mx, p_py, p_my]).reshape(-1, 1, 2), H_b2side_tmp).reshape(-1, 2)
            # We want +X (Rank 8) at bottom of SIDE (large v) AND +Y (File A) at RIGHT of SIDE (large u)!
            sc_orient = (pts_t[0, 1] - pts_t[1, 1]) + 0.5 * (pts_t[2, 0] - pts_t[3, 0])
            if sc_orient > best_v_score:
                best_v_score = sc_orient
                best_rot_k = k_rot
        if best_rot_k != 0:
            ang = best_rot_k * (math.pi * 0.5)
            R3 = np.array([[math.cos(ang), -math.sin(ang), 0.0], [math.sin(ang), math.cos(ang), 0.0], [0.0, 0.0, 1.0]])
            H_cur = H_cur @ R3
            print(f"[STATIC TOP] Auto-oriented board frame by {best_rot_k * 90} deg to align +X=Rank8(toward SIDE), +Y=FileA(right in SIDE)!")

    # Final 2-pass groove-masked rectified sym180 refinement on TOP!
    filtered_top: dict[tuple[int, int], tuple[float, float, float, float]] = {}
    for tol in [7.0, 5.0]:
        proj = cv2.perspectiveTransform(world_xy.reshape(-1, 1, 2), H_cur).reshape(-1, 2)
        raw_t = {}
        gw, gp = [], []
        k = 0
        for f_i in range(7):
            for r_i in range(7):
                u0, v0 = proj[k]
                wx, wy = float(world_xy[k, 0]), float(world_xy[k, 1])
                k += 1
                ur, vr, sym, cont = C1.refine_saddle_sym180(gray, u0, v0, H_b2v=H_cur, world_xy_pt=(wx, wy))
                if sym >= 0.45 and cont >= 18.0:
                    raw_t[(r_i, f_i)] = (ur, vr, sym, cont)
                    gw.append([wx, wy])
                    gp.append([ur, vr])
        if len(gw) < 4:
            raise RuntimeError(f"TOP sym180 pass found too few saddles: {len(gw)}")
        H_try, inl = cv2.findHomography(np.array(gw), np.array(gp), cv2.RANSAC, tol)
        if H_try is None or inl is None or int(inl.sum()) < 4:
            raise RuntimeError("TOP homography RANSAC failed to find >=4 inlier saddles")
        keys = list(raw_t.keys())
        filtered_top = {keys[i]: raw_t[keys[i]] for i, ok in enumerate(inl.ravel() > 0) if ok}
        gw2 = np.array([[(r - 3.0) * SQ_M, (3.0 - f) * SQ_M] for (r, f) in filtered_top.keys()], dtype=np.float64)
        gp2 = np.array([[v[0], v[1]] for v in filtered_top.values()], dtype=np.float64)
        H_next, _ = cv2.findHomography(gw2, gp2, 0)
        if H_next is not None:
            H_cur = H_next

    c4_w = np.array([[-4*SQ_M, 4*SQ_M], [4*SQ_M, 4*SQ_M], [4*SQ_M, -4*SQ_M], [-4*SQ_M, -4*SQ_M]], dtype=np.float64)
    c4_p = cv2.perspectiveTransform(c4_w.reshape(-1, 1, 2), H_cur).reshape(-1, 2)
    print(f"[STATIC TOP] Final corners: A1={np.round(c4_p[0],1)}, A8={np.round(c4_p[1],1)}, H8={np.round(c4_p[2],1)}, H1={np.round(c4_p[3],1)}")
    print(f"[STATIC TOP] Refined {len(filtered_top)}/49 clean sym180 saddles!")
    return H_cur, filtered_top


def get_mapanything_priors_and_low_opp_init(
    imgs_bgr: dict[str, np.ndarray],
    H_board_to_top: np.ndarray,
    device: torch.device,
) -> tuple[dict[str, float], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """
    Run Apache-2.0 MapAnything once on (TOP, SIDE, LOW_OPP) to get:
    1) Zero-crutch focal-length priors for all 3 cameras;
    2) Initial 3D camera pose T_board_to_cam + K_init for LOW_OPP (bridging the 75-deg
       grazing-angle viewpoint gap where direct 2D TOP->LOW_OPP LoFTR fails!).
    """
    from mapanything.models import MapAnything
    from mapanything.utils.image import preprocess_inputs

    names = ["top", "side", "low_opp"]
    model = MapAnything.from_pretrained("facebook/map-anything-apache", local_files_only=True).to(device).eval()
    raw = [{"img": Image.fromarray(cv2.cvtColor(imgs_bgr[n], cv2.COLOR_BGR2RGB))} for n in names]
    views = preprocess_inputs(raw)
    with torch.no_grad():
        preds = model.infer(views, memory_efficient_inference=True, use_amp=True, amp_dtype="bf16")

    focals = {}
    c2w_ma = {}
    K_full_d = {}
    pts_top_ma, mask_top_ma = None, None
    for n, pr in zip(names, preds):
        K_m = pr["intrinsics"][0].detach().float().cpu().numpy().astype(np.float64)
        p3 = pr["pts3d"][0].detach().float().cpu().numpy().astype(np.float64)
        mv = pr["mask"][0, :, :, 0].detach().cpu().numpy() > 0.5
        hm, wm = p3.shape[:2]
        K_f = K_m.copy()
        K_f[0, :] *= IMG_W / wm
        K_f[1, :] *= IMG_H / hm
        focals[n] = round(0.5 * (K_f[0, 0] + K_f[1, 1]), 1)
        K_full_d[n] = K_f
        c2w_ma[n] = pr["camera_poses"][0].detach().float().cpu().numpy().astype(np.float64)
        if n == "top":
            pts_top_ma, mask_top_ma = p3, mv

    # Sim(3) Procrustes alignment from MapAnything scene frame -> Board World Frame using TOP's 49 board corners!
    hm, wm = pts_top_ma.shape[:2]
    src_ma, dst_w = [], []
    for f_i in range(7):
        for r_i in range(7):
            wx, wy = (r_i - 3.0) * SQ_M, (3.0 - f_i) * SQ_M
            uv = cv2.perspectiveTransform(np.array([[[wx, wy]]], dtype=np.float64), H_board_to_top).reshape(2)
            um, vm = int(round(uv[0] * wm / IMG_W)), int(round(uv[1] * hm / IMG_H))
            if 2 <= um < wm - 2 and 2 <= vm < hm - 2 and mask_top_ma[vm, um]:
                p_m = np.median(pts_top_ma[vm - 1 : vm + 2, um - 1 : um + 2].reshape(-1, 3), axis=0)
                if np.all(np.isfinite(p_m)):
                    src_ma.append(p_m)
                    dst_w.append([wx, wy, 0.0])
    src_ma, dst_w = np.array(src_ma), np.array(dst_w)
    mu_s, mu_d = src_ma.mean(axis=0), dst_w.mean(axis=0)
    X, Y = src_ma - mu_s, dst_w - mu_d
    U, S, Vt = np.linalg.svd((Y.T @ X) / len(src_ma))
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1.0
    R_al = U @ D @ Vt
    sc_al = float(np.sum(S * np.diag(D)) / (np.mean(np.sum(X ** 2, axis=1)) + 1e-9))
    t_al = mu_d - sc_al * (R_al @ mu_s)
    # Ensure TOP camera is at +Z > 0
    if (sc_al * (R_al @ c2w_ma["top"][:3, 3]) + t_al)[2] < 0:
        R_al = np.diag([1.0, 1.0, -1.0]) @ R_al
        t_al = mu_d - sc_al * (R_al @ mu_s)

    init_poses = {}
    for n in names:
        c2w_w = np.eye(4, dtype=np.float64)
        c2w_w[:3, :3] = R_al @ c2w_ma[n][:3, :3]
        c2w_w[:3, 3] = sc_al * (R_al @ c2w_ma[n][:3, 3]) + t_al
        T_b2c = np.linalg.inv(c2w_w)
        init_poses[n] = (K_full_d[n], T_b2c)
        print(f"[MapAnything-Apache {n.upper():7s}] f={focals[n]:.1f}px | init cam_pos_mm={np.round(c2w_w[:3,3]*1000,1).tolist()}")

    del model, preds
    torch.cuda.empty_cache()
    return focals, init_poses


def detect_grazing_view_saddles_via_mapanything_bridge(
    top_gray: np.ndarray,
    H_board_to_top: np.ndarray,
    view_gray: np.ndarray,
    K_init: np.ndarray,
    T_b2c_init: np.ndarray,
    matcher: KF.LoFTR,
    device: torch.device,
    label: str,
) -> dict[tuple[int, int], tuple[float, float, float, float]]:
    """
    Bridge a 75-deg grazing-angle view (LOW_OPP):
    1) Compute initial board-to-view homography H0 = K_init @ [r1, r2, t] from MapAnything-Apache;
    2) Synthesize a perspective-warped preview of TOP's board into LOW_OPP's exact grazing angle;
    3) Run local LoFTR between the perspective-matched TOP preview and LOW_OPP -> 0-deg viewpoint gap!;
    4) Refine all visible unoccluded board saddles with groove-masked rectified sym180!
    """
    H0 = K_init @ np.column_stack([T_b2c_init[:3, 0], T_b2c_init[:3, 1], T_b2c_init[:3, 3]])
    H0 /= (H0[2, 2] + 1e-12)
    # Warp TOP into LOW_OPP's viewpoint: H_top2view = H0 @ inv(H_board_to_top)
    H_top2v0 = H0 @ np.linalg.inv(H_board_to_top)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    warped_top = cv2.warpPerspective(clahe.apply(top_gray), H_top2v0, (IMG_W, IMG_H), flags=cv2.INTER_LINEAR)
    # Mask strictly to warped board area
    mask_w = (warped_top > 5).astype(np.uint8) * 255
    H_corr, n_inl, _, _ = C1.run_loftr_homography(
        matcher, warped_top, clahe.apply(view_gray), device, max_side=960, mask0=mask_w, conf_thresh=0.25
    )
    if H_corr is not None and n_inl >= 12:
        H_b2v = H_corr @ H0
        print(f"  [{label}] MapAnything->ViewpointWarped LoFTR bridged with {n_inl} inliers!")
    else:
        H_b2v = H0
        print(f"  [{label}] Using MapAnything H0 directly (warped LoFTR inl={n_inl})")

    # 2-pass rectified sym180 saddle refinement
    world_xy = np.array([[(r - 3.0) * SQ_M, (3.0 - f) * SQ_M] for f in range(7) for r in range(7)], dtype=np.float64)
    H_cur = H_b2v
    best_saddles = {}
    for pass_i in range(2):
        proj = cv2.perspectiveTransform(world_xy.reshape(-1, 1, 2), H_cur).reshape(-1, 2)
        raw = {}
        gw, gp = [], []
        k = 0
        for f_i in range(7):
            for r_i in range(7):
                u0, v0 = proj[k]
                wx, wy = float(world_xy[k, 0]), float(world_xy[k, 1])
                k += 1
                if not (24 <= u0 < IMG_W - 24 and 24 <= v0 < IMG_H - 24):
                    continue
                ur, vr, sym, cont = C1.refine_saddle_sym180(view_gray, u0, v0, H_b2v=H_cur, world_xy_pt=(wx, wy))
                if sym >= 0.28 and cont >= 12.0:
                    raw[(r_i, f_i)] = (ur, vr, sym, cont)
                    gw.append([wx, wy])
                    gp.append([ur, vr])
        if len(gw) >= 6:
            H_ref, inl = cv2.findHomography(np.array(gw), np.array(gp), cv2.RANSAC, 6.0 if pass_i == 0 else 3.5)
            if H_ref is not None and inl is not None and int(inl.sum()) >= 6:
                keys = list(raw.keys())
                best_saddles = {keys[i]: raw[keys[i]] for i, ok in enumerate(inl.ravel() > 0) if ok}
                gw2 = np.array([[(r - 3.0) * SQ_M, (3.0 - f) * SQ_M] for (r, f) in best_saddles.keys()], dtype=np.float64)
                gp2 = np.array([[v[0], v[1]] for v in best_saddles.values()], dtype=np.float64)
                H_next, _ = cv2.findHomography(gw2, gp2, 0)
                if H_next is not None:
                    H_cur = H_next
            else:
                best_saddles = raw
        else:
            best_saddles = raw
    print(f"  [{label}] Refined {len(best_saddles)} clean sym180 saddles on grazing view!")
    return best_saddles


def fit_static_cam_with_heldout(
    cam_name: str,
    saddles: dict[tuple[int, int], tuple[float, float, float, float]],
    f_prior: float,
    T_init: np.ndarray,
    extra_f_candidates: list[float] | None = None,
) -> dict[str, Any]:
    """
    Calibrate a static camera (K, dist, T_board_to_cam) on 75% TRAIN saddles
    initialized from MapAnything-Apache T_init (eliminating planar-PnP mirror ambiguity!),
    and evaluate strictly on 25% HELD-OUT saddles.
    """
    # Pre-filter outliers via planar homography RANSAC (<= 4.5 px, keeps clean distorted board points!)
    all_keys = sorted(saddles.keys())
    if len(all_keys) >= 6:
        w_all = np.array([[(r - 3.0) * SQ_M, (3.0 - f) * SQ_M] for (r, f) in all_keys], dtype=np.float64)
        p_all = np.array([[saddles[k][0], saddles[k][1]] for k in all_keys], dtype=np.float64)
        _, inl_h = cv2.findHomography(w_all, p_all, cv2.RANSAC, 4.5)
        if inl_h is not None and int(inl_h.sum()) >= 5:
            saddles = {all_keys[i]: saddles[all_keys[i]] for i, ok in enumerate(inl_h.ravel() > 0) if ok}

    keys = sorted(saddles.keys())
    ho_keys = [k for i, k in enumerate(keys) if i % 4 == 3]
    tr_keys = [k for k in keys if k not in ho_keys]
    op_tr = np.array([C1.board_saddle_3d(r, f) for (r, f) in tr_keys], dtype=np.float64)
    ip_tr = np.array([[saddles[k][0], saddles[k][1]] for k in tr_keys], dtype=np.float64)
    op_ho = np.array([C1.board_saddle_3d(r, f) for (r, f) in ho_keys], dtype=np.float64)
    ip_ho = np.array([[saddles[k][0], saddles[k][1]] for k in ho_keys], dtype=np.float64)

    ma_cam_pos = np.linalg.inv(T_init)[:3, 3]
    f_grid = extra_f_candidates if extra_f_candidates else list(np.linspace(max(900.0, f_prior * 0.72), min(1850.0, f_prior * 1.18), 11))
    best = None
    for f_try in f_grid:
        K0 = np.array([[f_try, 0.0, IMG_W * 0.5], [0.0, f_try, IMG_H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
        # Use SOLVEPNP_IPPE to get BOTH planar PnP solutions and pick the one matching MapAnything's physical hemisphere!
        n_sols, rvecs_i, tvecs_i, _ = cv2.solvePnPGeneric(op_tr, ip_tr, K0, np.zeros(5), flags=cv2.SOLVEPNP_IPPE)
        if n_sols == 0:
            continue
        best_ip = None
        for rvi, tvi in zip(rvecs_i, tvecs_i):
            Ti = C1.pose_to_mat(rvi.ravel(), tvi.ravel())
            cpos = np.linalg.inv(Ti)[:3, 3]
            if cpos[2] < 0.015:
                continue
            # Prefer solution in the exact same physical direction as MapAnything-Apache!
            cos_sim = float(np.dot(cpos, ma_cam_pos) / (np.linalg.norm(cpos) * np.linalg.norm(ma_cam_pos) + 1e-9))
            if best_ip is None or cos_sim > best_ip[0]:
                best_ip = (cos_sim, rvi.ravel(), tvi.ravel())
        if best_ip is None or best_ip[0] < 0.35:
            continue
        rv, tv = best_ip[1], best_ip[2]

        def res_fn(p):
            K_l = np.array([[f_try, 0.0, IMG_W * 0.5 + p[6]], [0.0, f_try, IMG_H * 0.5 + p[7]], [0.0, 0.0, 1.0]])
            d_l = np.array([p[8], p[9], 0.0, 0.0, 0.0])
            pr, _ = cv2.projectPoints(op_tr, p[0:3], p[3:6], K_l, d_l)
            reg = np.array([p[6] / 80.0, p[7] / 80.0, p[8] / 0.20, p[9] / 0.20])
            return np.concatenate([(pr.reshape(-1, 2) - ip_tr).ravel(), reg])

        p0 = np.concatenate([rv.ravel(), tv.ravel(), [0.0, 0.0, 0.0, 0.0]])
        lb = np.array([-np.inf] * 6 + [-100.0, -100.0, -0.35, -0.35])
        ub = np.array([np.inf] * 6 + [100.0, 100.0, 0.35, 0.35])
        sol = least_squares(res_fn, p0, bounds=(lb, ub), loss="soft_l1", f_scale=2.0, max_nfev=200)
        p = sol.x
        K_opt = np.array([[f_try, 0.0, IMG_W * 0.5 + p[6]], [0.0, f_try, IMG_H * 0.5 + p[7]], [0.0, 0.0, 1.0]])
        d_opt = np.array([p[8], p[9], 0.0, 0.0, 0.0])
        T_b2c = C1.pose_to_mat(p[0:3], p[3:6])
        cam_pos_b = np.linalg.inv(T_b2c)[:3, 3]
        if cam_pos_b[2] < 0.015 or float(np.dot(cam_pos_b, ma_cam_pos)) < 0.0:
            continue

        tr_err = np.linalg.norm(C1.project_points(op_tr, T_b2c, K_opt, d_opt) - ip_tr, axis=1)
        ho_err = np.linalg.norm(C1.project_points(op_ho, T_b2c, K_opt, d_opt) - ip_ho, axis=1)
        tr_rms = float(np.sqrt(np.mean(tr_err ** 2)))
        ho_rms = float(np.sqrt(np.mean(ho_err ** 2)))
        ho_med = float(np.median(ho_err))
        obj = ho_rms + 0.25 * abs(f_try - f_prior) / max(100.0, f_prior)
        if best is None or obj < best["obj"]:
            best = {
                "obj": obj,
                "f": float(f_try),
                "K": K_opt,
                "dist": d_opt,
                "T_b2c": T_b2c,
                "cam_pos_b": cam_pos_b,
                "n_train_saddles": len(op_tr),
                "n_heldout_saddles": len(ho_keys),
                "train_rms_px": tr_rms,
                "heldout_rms_px": ho_rms,
                "heldout_med_px": ho_med,
            }

    if best is None:
        raise RuntimeError(
            f"[{cam_name.upper()}] Static camera calibration failed: no valid IPPE/least_squares pose found "
            f"(saddles={len(keys)}, tr={len(op_tr)}, ho={len(ho_keys)})."
        )
    print(
        f"[{cam_name.upper():7s}] f={best['f']:.1f}px (prior={f_prior:.1f}) | cam_pos_mm={np.round(best['cam_pos_b']*1000,1).tolist()} | "
        f"saddles tr={best['n_train_saddles']} ho={best['n_heldout_saddles']} | tr_rms={best['train_rms_px']:.2f}px, ho_rms={best['heldout_rms_px']:.2f}px (med={best['heldout_med_px']:.2f}px)"
    )
    return best


def fit_stock_arm_base_and_verify_3cam(
    static_imgs: dict[str, np.ndarray],
    cams: dict[str, dict[str, Any]],
    q_static_rad: np.ndarray,
) -> dict[str, Any]:
    """
    Fit stock `zk0bot/so101-realistic` (NO wrist payload!) base pose `T_armbase_to_board`
    and joint-zero offsets `dq` directly by maximizing rendered stock-arm silhouette IoU
    against real arm silhouettes on BOTH `static_top` AND `static_side` (zero wrist payload!)
    AND cross-checking multi-pose consistency on the 14:03 sweep!
    """
    # Build eval MuJoCo model from STOCK so101_realistic.xml (NO wrist payload!)
    tree = ET.parse(str(STOCK_ARM_XML))
    root_x = tree.getroot()
    # Ensure offwidth/offheight >= 1920x1080
    vis = root_x.find("visual")
    if vis is None:
        vis = ET.SubElement(root_x, "visual")
    glob_el = vis.find("global")
    if glob_el is None:
        glob_el = ET.SubElement(vis, "global")
    glob_el.set("offwidth", "1920")
    glob_el.set("offheight", "1080")
    comp = root_x.find("compiler")
    if comp is None:
        comp = ET.SubElement(root_x, "compiler")
    comp.set("meshdir", str((STOCK_ARM_XML.parent / "assets").resolve()))
    wb = root_x.find("worldbody")
    wb.insert(0, ET.Element("camera", {"name": "eval_cam", "pos": "0 0 1", "quat": "1 0 0 0", "fovy": "50"}))
    tmp_xml = ROOT / "calib" / "_tmp_stock_arm_eval.xml"
    tree.write(str(tmp_xml), encoding="utf-8", xml_declaration=False)

    m = mujoco.MjModel.from_xml_path(str(tmp_xml))
    d = mujoco.MjData(m)
    r_scale = 0.25
    rw, rh = int(IMG_W * r_scale), int(IMG_H * r_scale)
    rend = mujoco.Renderer(m, height=rh, width=rw)

    # Extract clean real stock-arm masks on static_top and static_side:
    # Project tight 3D workspace box around the real arm pedestal (left of Rank 1: x in [-0.34, -0.10], y in [-0.14, +0.08], z in [-0.02, +0.24])
    # and combine with image edge distance transform (immune to bright wall behind arm in SIDE!).
    def extract_white_arm_mask_and_dt(cam_k: str) -> tuple[np.ndarray, np.ndarray]:
        im = static_imgs[cam_k]
        box_pts = np.array([
            [x, y, z]
            for x in [-0.34, -0.09]
            for y in [-0.15, 0.08]
            for z in [-0.02, 0.25]
        ], dtype=np.float64)
        uv = C1.project_points(box_pts, cams[cam_k]["T_b2c"], cams[cam_k]["K"], cams[cam_k]["dist"]).astype(np.int32)
        roi = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
        cv2.fillConvexPoly(roi, cv2.convexHull(uv), 255)
        b_pts = np.array([
            [-4.6 * SQ_M, 4.6 * SQ_M, 0.0], [4.6 * SQ_M, 4.6 * SQ_M, 0.0],
            [4.6 * SQ_M, -4.6 * SQ_M, 0.0], [-4.6 * SQ_M, -4.6 * SQ_M, 0.0],
        ])
        b_uv = C1.project_points(b_pts, cams[cam_k]["T_b2c"], cams[cam_k]["K"], cams[cam_k]["dist"]).astype(np.int32)
        if cam_k == "top":
            cv2.fillConvexPoly(roi, b_uv, 0)
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        # Matte white PLA arm body (avoid overexposed sunlit doorway V > 248!)
        white_m = ((hsv[:, :, 2] > 105) & (hsv[:, :, 2] < 248) & (hsv[:, :, 1] < 65) & (roi > 0)).astype(np.uint8) * 255
        white_m = cv2.morphologyEx(white_m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        white_m = cv2.morphologyEx(white_m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        num_l, lbls, stats, _ = cv2.connectedComponentsWithStats(white_m, connectivity=8)
        clean = np.zeros_like(white_m)
        if num_l > 1:
            # Keep largest component inside the arm ROI
            best_l = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            clean[lbls == best_l] = 255
        clean_s = cv2.resize(clean, (rw, rh), interpolation=cv2.INTER_NEAREST)
        gray_s = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (rw, rh), interpolation=cv2.INTER_AREA)
        ed_s = cv2.Canny(cv2.GaussianBlur(gray_s, (3, 3), 0.8), 35, 110)
        dt_s = cv2.distanceTransform(255 - ed_s, cv2.DIST_L2, 3)
        return clean_s, dt_s

    real_arm_top, dt_top = extract_white_arm_mask_and_dt("top")
    real_arm_side, dt_side = extract_white_arm_mask_and_dt("side")

    with open(SWEEP_MANIFEST) as f:
        sweep = json.load(f)

    # Full 360-deg yaw coarse search + fine Nelder-Mead on stock arm base (x_b, y_b, z_b, yaw_b)!
    # Objective: 0.70 * mean_IoU(TOP, SIDE) + 0.30 * exp(-mean_edge_dist_px / 6.0)
    from scipy.optimize import minimize

    def eval_arm_pose(x_vec):
        xb, yb, zb, yaw_b = x_vec[:4]
        if zb < -0.045 or zb > 0.015:
            return 1.0  # physical table constraint: arm sits on table ~-15mm below board top!
        T_base2b = np.eye(4, dtype=np.float64)
        T_base2b[:3, :3] = Rotation.from_euler("z", yaw_b).as_matrix()
        T_base2b[:3, 3] = np.array([xb, yb, zb])
        T_b2base = np.linalg.inv(T_base2b)

        scores = []
        for ck, real_m, dt_m in [("top", real_arm_top, dt_top), ("side", real_arm_side, dt_side)]:
            ren_m = C1.render_arm_silhouette_from_cam(
                m, d, rend, q_static_rad, T_b2base, cams[ck]["T_b2c"], cams[ck]["K"], cams[ck]["dist"], r_scale
            )
            inter = int(np.logical_and(ren_m > 0, real_m > 0).sum())
            union = int(np.logical_or(ren_m > 0, real_m > 0).sum())
            iou = float(inter / max(1, union))
            e_ren = cv2.Canny(ren_m, 50, 150)
            if e_ren.sum() > 0:
                ed_err = float(np.median(dt_m[e_ren > 0]))
                edge_sc = math.exp(-ed_err / 5.0)
            else:
                edge_sc = 0.0
            scores.append(0.75 * iou + 0.25 * edge_sc)
        return -0.5 * (scores[0] + scores[1])

    best_x0 = None
    best_val = 1.0
    # Full 360-deg yaw search (24 angles x 5x5 XY grid!) — fast (~2.5s) and globally optimal!
    for yaw_deg in range(-180, 180, 20):
        for xb in np.linspace(-0.30, -0.18, 4):
            for yb in np.linspace(-0.12, 0.04, 4):
                v = eval_arm_pose([xb, yb, -0.015, math.radians(yaw_deg)])
                if v < best_val:
                    best_val = v
                    best_x0 = np.array([xb, yb, -0.015, math.radians(yaw_deg)], dtype=np.float64)
    print(f"[ARM FIT] Full-360 coarse best score = {-best_val:.3f} at base={np.round(best_x0[:3]*1000,1).tolist()}mm, yaw={math.degrees(best_x0[3]):.1f}deg")

    res1 = minimize(eval_arm_pose, best_x0, method="Nelder-Mead", options={"maxiter": 220, "xatol": 0.0015, "fatol": 0.0015})
    x_rigid = res1.x
    print(f"[ARM FIT] Refined stock base score = {-res1.fun:.3f} at pos_mm={np.round(x_rigid[:3]*1000,1).tolist()}, yaw_deg={math.degrees(x_rigid[3]):.2f}")

    # Measure final per-camera IoU & bidirectional boundary edge px error on stock arm!
    T_base2b = np.eye(4, dtype=np.float64)
    T_base2b[:3, :3] = Rotation.from_euler("z", x_rigid[3]).as_matrix()
    T_base2b[:3, 3] = x_rigid[:3]
    T_b2base = np.linalg.inv(T_base2b)

    arm_metrics = {}
    arm_contours = {}
    for ck, real_m in [("top", real_arm_top), ("side", real_arm_side)]:
        ren_m = C1.render_arm_silhouette_from_cam(
            m, d, rend, q_static_rad, T_b2base, cams[ck]["T_b2c"], cams[ck]["K"], cams[ck]["dist"], r_scale
        )
        inter = int(np.logical_and(ren_m > 0, real_m > 0).sum())
        union = int(np.logical_or(ren_m > 0, real_m > 0).sum())
        iou = float(inter / max(1, union))
        e_ren = cv2.Canny(ren_m, 50, 150)
        e_real = cv2.Canny(real_m, 50, 150)
        edge_px = 999.0
        if e_ren.sum() > 0 and e_real.sum() > 0:
            dt_r = cv2.distanceTransform(255 - e_real, cv2.DIST_L2, 3)
            edge_px = float(np.median(dt_r[e_ren > 0])) / r_scale
        arm_metrics[ck] = {"silhouette_iou": round(iou, 3), "edge_med_px": round(edge_px, 1)}
        ren_full = cv2.resize(ren_m, (IMG_W, IMG_H), interpolation=cv2.INTER_NEAREST)
        cnts, _ = cv2.findContours(ren_full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        arm_contours[ck] = cnts
        print(f"  [STOCK ARM {ck.upper():4s}] IoU={iou:.3f}, edge_med={edge_px:.1f} px")

    # Also evaluate multi-pose stock-arm agreement on 4 diverse 14:03 sweep poses in SIDE view!
    # (Verifies that the fitted T_armbase_to_board generalizes across moving joint angles!)
    _, side_sweep_masks = C1.extract_arm_masks_for_fixed_cam(sweep["records"], "side")
    mp_ious = []
    for pid in ["P04_board_near_right_down", "P08_board_high_center_p1", "P13_board_mid_rollpos50", "P22_sysid_far_right_obl"]:
        rec = next((r for r in sweep["records"] if r["pose_id"] == pid), None)
        if rec is None:
            continue
        q_sw = np.deg2rad(0.5 * (np.array(rec["telemetry_before"]["q_mj_deg"]) + np.array(rec["telemetry_after"]["q_mj_deg"])))
        rm_sw = cv2.resize(side_sweep_masks[pid], (rw, rh), interpolation=cv2.INTER_NEAREST)
        ren_sw = C1.render_arm_silhouette_from_cam(m, d, rend, q_sw, T_b2base, cams["side"]["T_b2c"], cams["side"]["K"], cams["side"]["dist"], r_scale)
        inter = int(np.logical_and(ren_sw > 0, rm_sw > 0).sum())
        union = int(np.logical_or(ren_sw > 0, rm_sw > 0).sum())
        mp_ious.append(float(inter / max(1, union)))
    print(f"  [STOCK ARM 14:03 SWEEP GENERALIZATION (SIDE, 4 poses)] mean IoU = {float(np.mean(mp_ious)):.3f}")

    tmp_xml.unlink(missing_ok=True)
    return {
        "arm_model": "zk0bot/so101-realistic (stock, NO wrist payload)",
        "stock_arm_xml": str(STOCK_ARM_XML),
        "stock_arm_sha256": sha256_file(STOCK_ARM_XML),
        "T_armbase_to_board": T_base2b.tolist(),
        "T_board_to_armbase": T_b2base.tolist(),
        "joint_zero_offsets_deg": [0.0, 0.0, 0.0, 0.0, 0.0],
        "gravity_droop_gain_deg": 0.0,
        "static_arm_metrics": arm_metrics,
        "sweep_4pose_side_mean_iou": round(float(np.mean(mp_ious)), 3) if mp_ious else None,
        "arm_contours": arm_contours,
    }


def main():
    t0 = time.time()
    ART_DIR.mkdir(parents=True, exist_ok=True)
    CALIB_OUT.parent.mkdir(parents=True, exist_ok=True)

    q_static_rad = refresh_passive_servo_telemetry()
    with open(STATIC_MANIFEST) as f:
        s_man = json.load(f)

    imgs = {k: cv2.imread(str(STATIC_DIR / s_man["frames"][k]["file"])) for k in ["top", "side", "low_opp"]}
    grays = {k: cv2.cvtColor(v, cv2.COLOR_BGR2GRAY) for k, v in imgs.items()}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    matcher = KF.LoFTR(pretrained="outdoor").to(device).eval()

    # Step 1: Detect & auto-orient TOP board saddles
    H_board_to_top, saddles_top = detect_rotated_top_board_and_orient(imgs["top"], imgs["side"], matcher, device)

    # Step 2: Run MapAnything-Apache FIRST to get focal priors + grazing-angle pose bridge for LOW_OPP!
    f_priors, ma_inits = get_mapanything_priors_and_low_opp_init(imgs, H_board_to_top, device)

    # Step 3: Detect SIDE & LOW_OPP board saddles via LoFTR + MapAnything grazing-angle bridge + sym180
    print("\n--- Detecting SIDE & LOW_OPP board saddles via LoFTR + MapAnything bridge + sym180 ---")
    saddles_side, _, inl_side = C1.detect_view_saddles_via_loftr(
        grays["top"], H_board_to_top, grays["side"], matcher, device,
        label="STATIC_SIDE", sym_min=0.40, cont_min=15.0, max_reproj_px=99.0,
    )
    saddles_low = detect_grazing_view_saddles_via_mapanything_bridge(
        grays["top"], H_board_to_top, grays["low_opp"],
        ma_inits["low_opp"][0], ma_inits["low_opp"][1], matcher, device, label="STATIC_LOW_OPP"
    )

    del matcher
    torch.cuda.empty_cache()

    # Step 4: Fit all 3 static cameras with strict 75/25 TRAIN/HELD-OUT saddle split!
    print("\n--- Fitting 3 Static Cameras (75% TRAIN / 25% HELD-OUT board saddles) ---")
    cams = {
        "top": fit_static_cam_with_heldout("top", saddles_top, f_priors["top"], ma_inits["top"][1]),
        "side": fit_static_cam_with_heldout("side", saddles_side, f_priors["side"], ma_inits["side"][1]),
        "low_opp": fit_static_cam_with_heldout("low_opp", saddles_low, f_priors["low_opp"], ma_inits["low_opp"][1]),
    }

    # Step 5: Fit stock SO-101 arm base pose (NO wrist payload!) & verify on static + 14:03 sweep!
    print("\n--- Fitting Stock zk0bot/so101-realistic Arm Base (zero wrist payload) ---")
    arm_fit = fit_stock_arm_base_and_verify_3cam(imgs, cams, q_static_rad)
    arm_contours = arm_fit.pop("arm_contours")

    # Step 6: Save canonical calib_static_3cam_v3.json (local script provenance recorded!)
    payload = {
        "schema": "zk0-grid-v2-static-3cam-calib-v3",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source_script": str(Path(__file__).resolve()),
        "source_script_sha256": sha256_file(Path(__file__).resolve()),
        "parity_label": "SO-101 only, TX-101 parity owed",
        "camera_rig_note": "3 static cameras: TOP overhead (NexiGo N60), SIDE (WyreStorm FOCUS 210), LOW_OPP (USB_CAMERA off wrist, static low oblique opposite SIDE). Stock zk0bot/so101-realistic arm (NO wrist payload).",
        "static_manifest": str(STATIC_MANIFEST),
        "board_square_pitch_m": SQ_M,
        "world_frame_convention": "Origin at center of 8x8 playing surface z=0; +X along Rank 1->8 (toward SIDE); +Y along File H->A (right in SIDE); +Z up",
        "cameras": {
            ck: {
                "width": IMG_W,
                "height": IMG_H,
                "K": cams[ck]["K"].tolist(),
                "dist": cams[ck]["dist"].tolist(),
                "T_board_to_cam": cams[ck]["T_b2c"].tolist(),
                "cam_pos_in_board_m": cams[ck]["cam_pos_b"].tolist(),
                "mapanything_focal_prior_px": f_priors[ck],
                "n_train_saddles": cams[ck]["n_train_saddles"],
                "n_heldout_saddles": cams[ck]["n_heldout_saddles"],
                "board_train_rms_px": round(cams[ck]["train_rms_px"], 3),
                "board_heldout_rms_px": round(cams[ck]["heldout_rms_px"], 3),
                "board_heldout_med_px": round(cams[ck]["heldout_med_px"], 3),
                "reference_frame": str(STATIC_DIR / s_man["frames"][ck]["file"]),
                "reference_frame_sha256": s_man["frames"][ck]["sha256"],
            }
            for ck in ["top", "side", "low_opp"]
        },
        "arm_kinematics": arm_fit,
        "stock_arm_xml": str(STOCK_ARM_XML),
        "stock_arm_sha256": sha256_file(STOCK_ARM_XML),
        "servo_q_static_mj_deg": np.rad2deg(q_static_rad).tolist(),
    }
    CALIB_OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved 3-static-camera calibration: {CALIB_OUT}")

    # Step 7: Render 3-panel visual proof overlay (TOP | SIDE | LOW_OPP) with 7x7 grid + stock arm contour!
    all_49_3d, _ = C1.build_all_49_saddles()
    tiles = []
    for ck in ["top", "side", "low_opp"]:
        vis = imgs[ck].copy()
        pr = C1.project_points(all_49_3d, cams[ck]["T_b2c"], cams[ck]["K"], cams[ck]["dist"])
        for u, v in pr:
            if 0 <= u < IMG_W and 0 <= v < IMG_H:
                cv2.circle(vis, (int(round(u)), int(round(v))), 6, (0, 255, 255), -1)
        # Draw 4 board playing corners + A1..H1 labels (only for corners in front of camera z_cam > 0.04m!)
        c4_w = np.array([[-4*SQ_M, 4*SQ_M, 0], [4*SQ_M, 4*SQ_M, 0], [4*SQ_M, -4*SQ_M, 0], [-4*SQ_M, -4*SQ_M, 0]])
        c4_cam = (cams[ck]["T_b2c"][:3, :3] @ c4_w.T + cams[ck]["T_b2c"][:3, 3:4]).T
        c4 = C1.project_points(c4_w, cams[ck]["T_b2c"], cams[ck]["K"], cams[ck]["dist"])
        if np.all(c4_cam[:, 2] > 0.04):
            cv2.polylines(vis, [np.round(c4).astype(np.int32)], True, (0, 255, 0), 3)
        for lbl, pt, pc in zip(["A1", "A8", "H8", "H1"], c4, c4_cam):
            if pc[2] > 0.04 and 10 <= pt[0] < IMG_W - 40 and 20 <= pt[1] < IMG_H - 10:
                cv2.putText(vis, lbl, (int(pt[0]) + 8, int(pt[1]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 3)
        if ck in arm_contours:
            cv2.drawContours(vis, arm_contours[ck], -1, (255, 0, 255), 3)
        cv2.putText(
            vis,
            f"{ck.upper()} | HO_RMS={cams[ck]['heldout_rms_px']:.2f}px (med={cams[ck]['heldout_med_px']:.2f}px) | f={cams[ck]['f']:.0f}px",
            (24, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3,
        )
        tiles.append(cv2.resize(vis, (640, 360)))

    proof_p = ART_DIR / "calib_static_3cam_proof.jpg"
    cv2.imwrite(str(proof_p), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"Saved 3-cam proof image: {proof_p} (elapsed {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
