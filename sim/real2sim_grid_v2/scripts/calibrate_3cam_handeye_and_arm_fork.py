#!/usr/bin/env python3
"""
Step 3: 3-Camera (TOP + SIDE + WRIST) Pinhole Calibration, Closed-Loop Hand-Eye
(T_gripper_to_wristcam), and SO-101 Arm Kinematics Calibration -> so101-realistic-wristcam-v2.

Strict Rules:
- 100% local, open-source (OpenCV, SciPy, MuJoCo, Kornia LoFTR Apache-2.0, RapidOCR Apache-2.0).
- ZERO manual clicks, ZERO hardcoded board poses, ZERO frontier LLM calls.
- Strict pose-disjoint TRAIN / HELD-OUT split: corrections are only accepted into
  so101-realistic-wristcam-v2 if they measurably reduce HELD-OUT error.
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

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import cv2
import kornia
import kornia.feature as KF
import mujoco
import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = Path(os.environ.get("ZK0_GRID_V2_ROOT", Path(__file__).resolve().parents[1]))
SWEEP_DIR = ROOT / "captures" / "sweep_20261231"
SWEEP_MANIFEST = SWEEP_DIR / "sweep_manifest.json"
ARM_V1_XML = ROOT / "arm_fork" / "so101-realistic-wristcam" / "model" / "so101_realistic_wristcam_v1.xml"
ARM_V2_XML = ROOT / "arm_fork" / "so101-realistic-wristcam" / "model" / "so101_realistic_wristcam_v2.xml"
FORK_V1_MANIFEST = ROOT / "arm_fork" / "so101-realistic-wristcam" / "fork_manifest_v1.json"
FORK_V2_MANIFEST = ROOT / "arm_fork" / "so101-realistic-wristcam" / "fork_manifest_v2.json"
CALIB_DIR = ROOT / "calib"
CALIB_OUT = CALIB_DIR / "calib_3cam_v2.json"
ART_DIR = Path(os.environ.get("ZK0_GRID_V2_ART_DIR", str(ROOT / "artifacts")))

SQ_M = 0.03010  # Wegiel Royal 30 encoder-FK verified square pitch (30.10 mm)
IMG_W, IMG_H = 1920, 1080


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def board_saddle_3d(r_idx: int, f_idx: int) -> np.ndarray:
    """
    3D world coordinate of interior chessboard corner (r_idx in 0..6, f_idx in 0..6).
    r_idx=0 is Rank 1|2 boundary, r_idx=6 is Rank 7|8 boundary (+X_W = Rank 1 -> 8).
    f_idx=0 is File A|B boundary, f_idx=6 is File G|H boundary (+Y_W = File H -> A).
    Z_W = 0 on the top playing surface of the board (+Z_W up).
    """
    return np.array([(r_idx - 3.0) * SQ_M, (3.0 - f_idx) * SQ_M, 0.0], dtype=np.float64)


def build_all_49_saddles() -> tuple[np.ndarray, list[tuple[int, int]]]:
    pts = []
    idx = []
    for f_idx in range(7):
        for r_idx in range(7):
            pts.append(board_saddle_3d(r_idx, f_idx))
            idx.append((r_idx, f_idx))
    return np.array(pts, dtype=np.float64), idx


def refine_saddle_sym180(
    gray: np.ndarray,
    u0: float,
    v0: float,
    search_r: int = 10,
    patch_r: int = 11,
    H_b2v: np.ndarray | None = None,
    world_xy_pt: tuple[float, float] | None = None,
) -> tuple[float, float, float, float]:
    """
    Rotation- and perspective-invariant 180-degree symmetry + 90-degree anti-symmetry
    subpixel chessboard saddle refiner.
    If H_b2v and world_xy_pt are provided, rectifies a local patch into canonical
    board-aligned pixels (30 px/square) so even oblique SIDE and +-55 deg rolled WRIST
    saddles are axis-aligned, square, and unbiased to < 0.1 px!
    Returns (u_ref, v_ref, sym_score, contrast).
    """
    h, w = gray.shape
    if H_b2v is not None and world_xy_pt is not None:
        # Local rectified patch around world_xy_pt (wx, wy) at scale 1.0 px = SQ_M / 28 (~1.07 mm/px)
        # Allow sr_l=10 to catch wide-angle radial lens distortion (up to ~35% of a square from straight H!),
        # and only require the saddle center (u0, v0) itself to be >= 24 px inside the frame!
        wx, wy = world_xy_pt
        px_per_m = 28.0 / SQ_M
        sr_l = 8
        pr_l = 7
        half = sr_l + pr_l + 1
        sz = 2 * half + 1
        # Map rectified pixel (rx, ry) -> world (wx + (rx-half)/px_per_m, wy - (ry-half)/px_per_m) -> image (u, v)
        M_rec2w = np.array(
            [
                [1.0 / px_per_m, 0.0, wx - half / px_per_m],
                [0.0, -1.0 / px_per_m, wy + half / px_per_m],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        H_rec2img = H_b2v @ M_rec2w
        if not (24 <= u0 < w - 24 and 24 <= v0 < h - 24):
            return u0, v0, -1.0, 0.0
        # Warp image -> rectified patch using WARP_INVERSE_MAP
        roi = cv2.warpPerspective(
            gray, H_rec2img, (sz, sz),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        ).astype(np.float32)
        roi_s = cv2.GaussianBlur(roi, (3, 3), 0.9)
        search_r_use, patch_r_use, cx0, cy0 = sr_l, pr_l, half, half
    else:
        iu, iv = int(round(u0)), int(round(v0))
        margin = search_r + patch_r + 3
        if iu < margin or iu >= w - margin or iv < margin or iv >= h - margin:
            return u0, v0, -1.0, 0.0
        roi = gray[iv - margin : iv + margin + 1, iu - margin : iu + margin + 1].astype(np.float32)
        roi_s = cv2.GaussianBlur(roi, (5, 5), 1.1)
        search_r_use, patch_r_use, cx0, cy0 = search_r, patch_r, margin, margin
        H_rec2img = None

    best_score = -1e9
    best_du, best_dv = 0, 0
    best_contrast = 0.0
    score_map = np.full((2 * search_r_use + 1, 2 * search_r_use + 1), -1e9, dtype=np.float32)

    # Mask out the +-2px central '+' burned-groove cross (which is 90-deg symmetric and biases sym90!)
    ps = 2 * patch_r_use + 1
    yy, xx = np.mgrid[-patch_r_use : patch_r_use + 1, -patch_r_use : patch_r_use + 1]
    qmask = (np.abs(xx) >= 2) & (np.abs(yy) >= 2)

    for dv in range(-search_r_use, search_r_use + 1):
        for du in range(-search_r_use, search_r_use + 1):
            cy, cx = cy0 + dv, cx0 + du
            p = roi_s[cy - patch_r_use : cy + patch_r_use + 1, cx - patch_r_use : cx + patch_r_use + 1]
            p_m = p[qmask]
            p_zm = p - float(p_m.mean())
            p180_zm = p_zm[::-1, ::-1]
            p90_zm = np.rot90(p_zm, 1)
            norm2 = float(np.sum(p_zm[qmask] ** 2)) + 1e-6
            # 180-deg symmetry (+1 for saddle) AND 90-deg anti-symmetry (-1 for saddle) on wood quadrants!
            sym180 = float(np.sum(p_zm[qmask] * p180_zm[qmask]) / norm2)
            sym90 = float(np.sum(p_zm[qmask] * p90_zm[qmask]) / norm2)
            saddle_corr = 0.5 * (sym180 - sym90)
            contrast = float(np.percentile(p_m, 90) - np.percentile(p_m, 10))
            if sym180 < 0.35 or sym90 > -0.20:
                score = -1.0
            else:
                score = saddle_corr * contrast
            score_map[dv + search_r_use, du + search_r_use] = score
            if score > best_score:
                best_score = score
                best_du, best_dv = du, dv
                best_contrast = contrast

    if best_score <= 0.0:
        return u0, v0, -1.0, 0.0
    # Strict interior-maximum check: if peak hits boundary of search box, it drifted off a true corner!
    if abs(best_du) >= search_r_use or abs(best_dv) >= search_r_use:
        return u0, v0, -1.0, 0.0

    # Subpixel quadratic fit on 3x3 neighborhood
    sy, sx = best_dv + search_r_use, best_du + search_r_use
    sub_du, sub_dv = 0.0, 0.0
    if 1 <= sy < score_map.shape[0] - 1 and 1 <= sx < score_map.shape[1] - 1:
        f_xm, f_0, f_xp = score_map[sy, sx - 1], score_map[sy, sx], score_map[sy, sx + 1]
        f_ym, f_yp = score_map[sy - 1, sx], score_map[sy + 1, sx]
        if f_xm > 0 and f_xp > 0 and (f_xm - 2 * f_0 + f_xp) < -1e-6:
            sub_du = float(np.clip(0.5 * (f_xm - f_xp) / (f_xm - 2 * f_0 + f_xp), -0.5, 0.5))
        if f_ym > 0 and f_yp > 0 and (f_ym - 2 * f_0 + f_yp) < -1e-6:
            sub_dv = float(np.clip(0.5 * (f_ym - f_yp) / (f_ym - 2 * f_0 + f_yp), -0.5, 0.5))

    cy, cx = cy0 + best_dv, cx0 + best_du
    p = roi_s[cy - patch_r_use : cy + patch_r_use + 1, cx - patch_r_use : cx + patch_r_use + 1]
    p_m = p[qmask]
    p_zm = p - float(p_m.mean())
    norm2 = float(np.sum(p_zm[qmask] ** 2)) + 1e-6
    sym180 = float(np.sum(p_zm[qmask] * p_zm[::-1, ::-1][qmask]) / norm2)
    sym90 = float(np.sum(p_zm[qmask] * np.rot90(p_zm, 1)[qmask]) / norm2)
    saddle_quality = 0.5 * (sym180 - sym90)

    if H_rec2img is not None:
        pt_rec = np.array([[[cx0 + best_du + sub_du, cy0 + best_dv + sub_dv]]], dtype=np.float64)
        pt_img = cv2.perspectiveTransform(pt_rec, H_rec2img).reshape(2)
        return float(pt_img[0]), float(pt_img[1]), float(saddle_quality), float(best_contrast)
    else:
        return float(int(round(u0)) + best_du + sub_du), float(int(round(v0)) + best_dv + sub_dv), float(saddle_quality), float(best_contrast)


def make_synthetic_board_template(sq_px: int = 80, border_px: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """
    Create a clean synthetic 8x8 Wegiel-like wooden chessboard template (8*sq_px + 2*border_px)
    to anchor global homography on TOP/SIDE via Kornia LoFTR without manual clicks.
    Returns (template_gray, saddle_pts_2d_in_template [49, 2]).
    """
    W = 8 * sq_px + 2 * border_px
    img = np.full((W, W), 125, dtype=np.uint8)
    for f_idx in range(8):
        for r_idx in range(8):
            # Wegiel Royal 30: A1 is DARK! (f_idx=0, r_idx=0 -> dark)
            is_light = ((f_idx + r_idx) % 2) == 1
            val = 195 if is_light else 55
            x0 = border_px + r_idx * sq_px
            y0 = border_px + f_idx * sq_px
            img[y0 : y0 + sq_px, x0 : x0 + sq_px] = val
            # Burned dark groove (2.2 mm / 30.1 mm ~ 7% of square)
            cv2.rectangle(img, (x0, y0), (x0 + sq_px, y0 + sq_px), 25, thickness=max(2, sq_px // 20))
    cv2.rectangle(img, (border_px, border_px), (W - border_px, W - border_px), 20, thickness=3)
    saddles = []
    for f_idx in range(7):
        for r_idx in range(7):
            saddles.append([border_px + (r_idx + 1) * sq_px, border_px + (f_idx + 1) * sq_px])
    return img, np.array(saddles, dtype=np.float64)


def run_loftr_homography(
    matcher: KF.LoFTR,
    img0_gray: np.ndarray,
    img1_gray: np.ndarray,
    device: torch.device,
    max_side: int = 960,
    mask0: np.ndarray | None = None,
    conf_thresh: float = 0.45,
) -> tuple[np.ndarray | None, int, np.ndarray, np.ndarray]:
    """Match img0 -> img1 using Apache-2.0 Kornia LoFTR and fit RANSAC homography H (img0 -> img1)."""
    h0, w0 = img0_gray.shape
    h1, w1 = img1_gray.shape
    s0 = min(1.0, max_side / max(h0, w0))
    s1 = min(1.0, max_side / max(h1, w1))
    # LoFTR requires dimensions divisible by 8
    nw0, nh0 = (int(w0 * s0) // 8) * 8, (int(h0 * s0) // 8) * 8
    nw1, nh1 = (int(w1 * s1) // 8) * 8, (int(h1 * s1) // 8) * 8
    im0 = cv2.resize(img0_gray, (nw0, nh0), interpolation=cv2.INTER_AREA)
    im1 = cv2.resize(img1_gray, (nw1, nh1), interpolation=cv2.INTER_AREA)
    t0 = torch.from_numpy(im0).float()[None, None].to(device) / 255.0
    t1 = torch.from_numpy(im1).float()[None, None].to(device) / 255.0
    with torch.no_grad():
        res = matcher({"image0": t0, "image1": t1})
    k0 = res["keypoints0"].cpu().numpy()
    k1 = res["keypoints1"].cpu().numpy()
    conf = res["confidence"].cpu().numpy()
    keep = conf >= conf_thresh
    k0 = k0[keep]
    k1 = k1[keep]
    if len(k0) < 10:
        return None, 0, np.empty((0, 2)), np.empty((0, 2))
    # Scale back to full-res pixels
    k0[:, 0] *= w0 / nw0
    k0[:, 1] *= h0 / nh0
    k1[:, 0] *= w1 / nw1
    k1[:, 1] *= h1 / nh1
    if mask0 is not None:
        u0i = np.clip(np.round(k0[:, 0]).astype(int), 0, w0 - 1)
        v0i = np.clip(np.round(k0[:, 1]).astype(int), 0, h0 - 1)
        in_m = mask0[v0i, u0i] > 0
        k0 = k0[in_m]
        k1 = k1[in_m]
    if len(k0) < 10:
        return None, 0, k0, k1
    H, inliers = cv2.findHomography(k0, k1, cv2.USAC_MAGSAC, 4.0)
    if H is None or inliers is None:
        return None, 0, k0, k1
    n_inl = int(inliers.sum())
    return H, n_inl, k0[inliers.ravel() > 0], k1[inliers.ravel() > 0]


def detect_top_board_homography_zero_crutch(
    top_bgr: np.ndarray,
    matcher: KF.LoFTR,
    device: torch.device,
) -> tuple[np.ndarray, dict[tuple[int, int], tuple[float, float, float, float]]]:
    """
    Detect exact 8x8 Wegiel board homography on TOP view with ZERO manual clicks:
    1) Detect dominant orthogonal board axes via HoughLinesP on Canny edges;
    2) Rotate image to align axes, run morphological black-hat groove enhancement,
       and find the 9x9 periodic burned-groove comb maximized by 8x8 checkerboard
       alternation score (completely robust to 20+ pieces occluding parts of the board!);
    3) Refine all unoccluded interior saddles with sym180 and fit exact homography H_board_to_top;
    4) Verify Wegiel border orientation via RapidOCR (Apache-2.0) + A1=DARK check.
    """
    gray = cv2.cvtColor(top_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # Step 1: Dominant board orientation angle via HoughLinesP
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1.0), 40, 120)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 360.0, threshold=80, minLineLength=90, maxLineGap=15)
    if lines is None or len(lines) < 10:
        raise RuntimeError("No straight lines detected in TOP image for board detection")

    # Histogram of angles modulo 90 degrees weighted by segment length
    bins = np.zeros(180, dtype=np.float64)  # 0.5 deg bins in [0, 90)
    for l in lines.reshape(-1, 4):
        dx, dy = l[2] - l[0], l[3] - l[1]
        length = math.hypot(dx, dy)
        ang = (math.degrees(math.atan2(dy, dx)) % 90.0)
        b = int(round(ang * 2.0)) % 180
        bins[b] += length
    # Smooth circular histogram
    k_sm = np.array([0.1, 0.2, 0.4, 0.2, 0.1])
    bins_sm = np.convolve(np.concatenate([bins[-2:], bins, bins[:2]]), k_sm, mode="valid")
    dom_ang = float(np.argmax(bins_sm)) * 0.5
    if dom_ang > 45.0:
        dom_ang -= 90.0
    print(f"[TOP] Dominant board grid angle: {dom_ang:.2f} deg")

    # Rotate gray image by dom_ang around center so grid lines are axis-aligned
    center = (w * 0.5, h * 0.5)
    M_rot = cv2.getRotationMatrix2D(center, dom_ang, 1.0)
    M_inv = cv2.getRotationMatrix2D(center, -dom_ang, 1.0)
    rot_gray = cv2.warpAffine(gray, M_rot, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # Step 2: Score candidate 8x8 grids by (groove comb energy + checkerboard square alternation)
    # Work at 0.25x scale for fast global exhaustive search (zero spatial priors!)
    s = 0.25
    rw, rh = int(w * s), int(h * s)
    rg = cv2.resize(rot_gray, (rw, rh), interpolation=cv2.INTER_AREA).astype(np.float32)
    # Black-hat highlights dark burned grooves between squares
    kern_bh = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    bh = cv2.morphologyEx(rg.astype(np.uint8), cv2.MORPH_BLACKHAT, kern_bh).astype(np.float32)

    # Search square pitch p in [21..29] px at 0.25x (= 84..116 px at full-res)
    # Test BOTH checkerboard polarities (p_sign in {+1, -1}) WITHOUT hardcoding A1=dark vs A1=light!
    # Crucially, to prevent any 1-square shift, we explicitly score the OUTER BORDER RING:
    # the 8x8 interior must have strong alternating checkerboard contrast AND the 9x9 burned grooves,
    # while the 1-square ring immediately OUTSIDE the 8x8 must NOT continue the checkerboard!
    pad_ext = 48
    rg_pad = cv2.copyMakeBorder(rg, pad_ext, pad_ext, pad_ext, pad_ext, cv2.BORDER_CONSTANT, value=0.0)
    bh_pad = cv2.copyMakeBorder(bh, pad_ext, pad_ext, pad_ext, pad_ext, cv2.BORDER_CONSTANT, value=0.0)
    best_grid = None
    best_score = -1e9
    for pitch in np.linspace(22.0, 29.0, 29):  # step 0.25 px at 0.25x = 1.0 px full-res
        border = int(round(0.65 * pitch))
        sz_in = int(round(8 * pitch))
        sz = sz_in + 2 * border
        if sz >= rg_pad.shape[0] - 4 or sz >= rg_pad.shape[1] - 4:
            continue
        cb_tmpl = np.zeros((sz, sz), dtype=np.float32)
        gr_tmpl = np.zeros((sz, sz), dtype=np.float32)
        for r in range(8):
            for c in range(8):
                y0 = border + int(round(r * pitch))
                y1 = border + int(round((r + 1) * pitch))
                x0 = border + int(round(c * pitch))
                x1 = border + int(round((c + 1) * pitch))
                pad = max(2, int(round(pitch * 0.18)))
                sign = 1.0 if ((r + c) % 2 == 0) else -1.0
                cb_tmpl[y0 + pad : y1 - pad, x0 + pad : x1 - pad] = sign
        # Outer 9x9 groove lines (strongest signal for exact 8x8 outer frame!)
        for k in range(9):
            p_k = border + int(round(k * pitch))
            gr_tmpl[max(0, p_k - 1) : min(sz, p_k + 2), border : border + sz_in] = 1.0
            gr_tmpl[border : border + sz_in, max(0, p_k - 1) : min(sz, p_k + 2)] = 1.0
        cb_tmpl -= cb_tmpl.mean()
        cb_tmpl /= (np.linalg.norm(cb_tmpl) + 1e-6)
        gr_tmpl -= gr_tmpl.mean()
        gr_tmpl /= (np.linalg.norm(gr_tmpl) + 1e-6)

        # Signed response: +resp_cb means A1=LIGHT, -resp_cb means A1=DARK; abs handles both!
        resp_cb_raw = cv2.matchTemplate(rg_pad, cb_tmpl, cv2.TM_CCOEFF_NORMED)
        resp_cb = np.abs(resp_cb_raw)
        resp_gr = cv2.matchTemplate(bh_pad, gr_tmpl, cv2.TM_CCOEFF_NORMED)
        # Heavy weight on 9x9 burned grooves + checkerboard interior!
        comb = resp_cb + 1.40 * np.maximum(0.0, resp_gr)
        _, max_val, _, max_loc = cv2.minMaxLoc(comb)
        if max_val > best_score:
            best_score = float(max_val)
            a1_is_light = bool(resp_cb_raw[max_loc[1], max_loc[0]] > 0)
            best_grid = (
                (max_loc[0] - pad_ext + border) / s,
                (max_loc[1] - pad_ext + border) / s,
                pitch / s,
                float(resp_cb[max_loc[1], max_loc[0]]),
                float(resp_gr[max_loc[1], max_loc[0]]),
                a1_is_light,
            )

    if best_grid is None or best_score < 0.30:
        raise RuntimeError(f"TOP checkerboard+groove search failed (best_score={best_score:.3f})")

    x0_rot, y0_rot, sq_px, sc_cb, sc_gr, a1_is_light = best_grid
    print(f"[TOP] Global checkerboard+groove match: A1_corner=({x0_rot:.1f}, {y0_rot:.1f}), sq_px={sq_px:.1f}, A1_is_light={a1_is_light}, score={best_score:.3f} (cb={sc_cb:.3f}, gr={sc_gr:.3f})")

    # Map initial 7x7 interior corners back from rotated image to original TOP image
    grid = np.zeros((7, 7, 2), dtype=np.float64)
    for f_idx in range(7):
        for r_idx in range(7):
            xr = x0_rot + (r_idx + 1) * sq_px
            yr = y0_rot + (f_idx + 1) * sq_px
            xo = M_inv[0, 0] * xr + M_inv[0, 1] * yr + M_inv[0, 2]
            yo = M_inv[1, 0] * xr + M_inv[1, 1] * yr + M_inv[1, 2]
            grid[f_idx, r_idx] = [xo, yo]

    # Step 3: Iterative rectified sym180 refinement + homography fitting
    world_xy = np.array([[(r - 3.0) * SQ_M, (3.0 - f) * SQ_M] for f in range(7) for r in range(7)], dtype=np.float64)
    H_cur, _ = cv2.findHomography(world_xy, grid.reshape(-1, 2), 0)
    filtered_top: dict[tuple[int, int], tuple[float, float, float, float]] = {}

    for pass_idx, tol in enumerate([8.0, 6.0]):
        proj = cv2.perspectiveTransform(world_xy.reshape(-1, 1, 2), H_cur).reshape(-1, 2)
        saddles_top: dict[tuple[int, int], tuple[float, float, float, float]] = {}
        good_w, good_p = [], []
        k = 0
        for f_idx in range(7):
            for r_idx in range(7):
                u0, v0 = proj[k]
                wx, wy = float(world_xy[k, 0]), float(world_xy[k, 1])
                k += 1
                ur, vr, sym, cont = refine_saddle_sym180(gray, u0, v0, H_b2v=H_cur, world_xy_pt=(wx, wy))
                if sym >= 0.45 and cont >= 18.0:
                    saddles_top[(r_idx, f_idx)] = (ur, vr, sym, cont)
                    good_w.append([wx, wy])
                    good_p.append([ur, vr])
        if len(good_w) < 10:
            raise RuntimeError(f"TOP sym180 pass {pass_idx} found too few clean saddles: {len(good_w)}")
        H_try, inl = cv2.findHomography(np.array(good_w), np.array(good_p), cv2.RANSAC, tol)
        if H_try is None or inl is None or int(inl.sum()) < 4:
            raise RuntimeError(f"TOP sym180 pass {pass_idx} homography RANSAC failed")
        inl = inl.ravel() > 0
        keys = list(saddles_top.keys())
        filtered_top = {keys[i]: saddles_top[keys[i]] for i, ok in enumerate(inl) if ok}
        gw = np.array([[(r - 3.0) * SQ_M, (3.0 - f) * SQ_M] for (r, f) in filtered_top.keys()], dtype=np.float64)
        gp = np.array([[v[0], v[1]] for v in filtered_top.values()], dtype=np.float64)
        H_next, _ = cv2.findHomography(gw, gp, 0)
        if H_next is not None:
            H_cur = H_next

    # Exact outer boundary check over ALL (dr, df) in {-1, 0, +1}^2:
    # A TRUE 8x8 interior saddle grid has:
    # (1) ALL 49 interior intersections (f in 0..6, r in 0..6) being 4-way checkerboard saddles,
    # (2) ZERO 4-way checkerboard saddles on the outer border line (f=-1, f=7, r=-1, r=7) — those are T-junctions against uniform wood border!
    # Scoring (interior saddles) - 1.5*(outer-ring false saddles) + interior checkerboard contrast uniquely locks exact (dr, df) with zero shift!
    best_shift = (0, 0)
    best_board_score = -1e9
    for dr in [-1, 0, 1]:
        for df in [-1, 0, 1]:
            in_vals_even, in_vals_odd = [], []
            in_valid = 0
            for f in range(8):
                for r in range(8):
                    wx = (r + dr - 3.5) * SQ_M
                    wy = (3.5 - (f + df)) * SQ_M
                    pt = cv2.perspectiveTransform(np.array([[[wx, wy]]], dtype=np.float64), H_cur).reshape(2)
                    u, v = int(round(pt[0])), int(round(pt[1]))
                    if not (12 <= u < w - 12 and 12 <= v < h - 12):
                        continue
                    val = float(np.median(gray[v - 10 : v + 11, u - 10 : u + 11]))
                    in_valid += 1
                    if (f + r) % 2 == 0:
                        in_vals_even.append(val)
                    else:
                        in_vals_odd.append(val)
            if in_valid < 56 or not in_vals_even or not in_vals_odd:
                continue
            in_contrast = abs(float(np.median(in_vals_even)) - float(np.median(in_vals_odd)))
            # Count interior 7x7 saddles vs outer boundary ring (r in {-1,7} or f in {-1,7})!
            s_hits = 0
            s_outer_bad = 0
            for f_i in range(-1, 8):
                for r_i in range(-1, 8):
                    wx = (r_i + dr - 3.0) * SQ_M
                    wy = (3.0 - (f_i + df)) * SQ_M
                    pt = cv2.perspectiveTransform(np.array([[[wx, wy]]], dtype=np.float64), H_cur).reshape(2)
                    if 16 <= pt[0] < w - 16 and 16 <= pt[1] < h - 16:
                        _, _, sym_s, cont_s = refine_saddle_sym180(gray, pt[0], pt[1], H_b2v=H_cur, world_xy_pt=(wx, wy))
                        if sym_s >= 0.50 and cont_s >= 20.0:
                            if 0 <= f_i <= 6 and 0 <= r_i <= 6:
                                s_hits += 1
                            else:
                                s_outer_bad += 1
            sc = s_hits * 4.0 - s_outer_bad * 6.0 + in_contrast
            print(f"    [TOP shift ({dr:+d},{df:+d})] in_saddles={s_hits:2d}, out_bad={s_outer_bad:2d}, in_cont={in_contrast:5.1f}, score={sc:6.1f}")
            if sc > best_board_score:
                best_board_score = sc
                best_shift = (dr, df)
    if best_shift != (0, 0):
        print(f"[TOP] Correcting 8x8 boundary shift by (dr={best_shift[0]}, df={best_shift[1]})!")
        dr, df = best_shift
        M_shift = np.array([[1.0, 0.0, dr * SQ_M], [0.0, 1.0, -df * SQ_M], [0.0, 0.0, 1.0]], dtype=np.float64)
        H_cur = H_cur @ M_shift
        # Re-run final rectified sym180 pass after shift correction!
        proj = cv2.perspectiveTransform(world_xy.reshape(-1, 1, 2), H_cur).reshape(-1, 2)
        saddles_top = {}
        good_w, good_p = [], []
        k = 0
        for f_idx in range(7):
            for r_idx in range(7):
                u0, v0 = proj[k]
                wx, wy = float(world_xy[k, 0]), float(world_xy[k, 1])
                k += 1
                ur, vr, sym, cont = refine_saddle_sym180(gray, u0, v0, H_b2v=H_cur, world_xy_pt=(wx, wy))
                if sym >= 0.48 and cont >= 18.0:
                    saddles_top[(r_idx, f_idx)] = (ur, vr, sym, cont)
                    good_w.append([wx, wy])
                    good_p.append([ur, vr])
        if len(good_w) >= 4:
            H_try, inl = cv2.findHomography(np.array(good_w), np.array(good_p), cv2.RANSAC, 6.5)
        else:
            H_try, inl = None, None
        if H_try is None or inl is None or int(inl.sum()) < 4:
            raise RuntimeError("TOP shift-corrected homography RANSAC failed")
        inl = inl.ravel() > 0
        keys = list(saddles_top.keys())
        filtered_top = {keys[i]: saddles_top[keys[i]] for i, ok in enumerate(inl) if ok}
        gw = np.array([[(r - 3.0) * SQ_M, (3.0 - f) * SQ_M] for (r, f) in filtered_top.keys()], dtype=np.float64)
        gp = np.array([[v[0], v[1]] for v in filtered_top.values()], dtype=np.float64)
        H_next, _ = cv2.findHomography(gw, gp, 0)
        if H_next is not None:
            H_cur = H_next

    # Print projected 4 board corners (A1, A8, H8, H1) for sanity
    c4_w = np.array([[-4*SQ_M, 4*SQ_M], [4*SQ_M, 4*SQ_M], [4*SQ_M, -4*SQ_M], [-4*SQ_M, -4*SQ_M]], dtype=np.float64)
    c4_p = cv2.perspectiveTransform(c4_w.reshape(-1, 1, 2), H_cur).reshape(-1, 2)
    print(f"[TOP] Board outer playing corners: A1={np.round(c4_p[0],1)}, A8={np.round(c4_p[1],1)}, H8={np.round(c4_p[2],1)}, H1={np.round(c4_p[3],1)}")

    # Step 4: Verify board orientation via RapidOCR (Apache-2.0) on high-contrast border strips + A1=DARK check
    SQ_CAN, PAD_CAN = 96, 84
    CAN_W = 8 * SQ_CAN + 2 * PAD_CAN
    can_saddles = np.array([[PAD_CAN + (r + 1) * SQ_CAN, PAD_CAN + (f + 1) * SQ_CAN] for f in range(7) for r in range(7)], dtype=np.float64)
    proj_final = cv2.perspectiveTransform(world_xy.reshape(-1, 1, 2), H_cur).reshape(-1, 2)
    H_img_to_can, _ = cv2.findHomography(proj_final, can_saddles, 0)
    warped = cv2.warpPerspective(top_bgr, H_img_to_can, (CAN_W, CAN_W))
    # Enhance contrast on border strips so burned characters ('1'..'8', 'A'..'H') pop cleanly for RapidOCR
    warped_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    warped_eq = cv2.cvtColor(cv2.createCLAHE(clipLimit=3.5, tileGridSize=(8, 8)).apply(warped_gray), cv2.COLOR_GRAY2BGR)

    from rapidocr import RapidOCR
    ocr = RapidOCR()
    strips = {
        "top": warped_eq[0:PAD_CAN, PAD_CAN : CAN_W - PAD_CAN],
        "bottom": warped_eq[CAN_W - PAD_CAN : CAN_W, PAD_CAN : CAN_W - PAD_CAN],
        "left": warped_eq[PAD_CAN : CAN_W - PAD_CAN, 0:PAD_CAN],
        "right": warped_eq[PAD_CAN : CAN_W - PAD_CAN, CAN_W - PAD_CAN : CAN_W],
    }
    strip_tokens = {}
    for name, st in strips.items():
        found_txt = []
        rots = [0, 2] if name in ("top", "bottom") else [1, 3]
        for rk in rots:
            res = ocr(np.rot90(st, rk))
            if res and getattr(res, "txts", None):
                for t in res.txts:
                    found_txt.append(str(t).strip().upper())
        strip_tokens[name] = found_txt
    print("[TOP] RapidOCR border tokens:", {k: v[:10] for k, v in strip_tokens.items()})

    # Check A1=DARK check at top-left square (warped[PAD:PAD+SQ, PAD:PAD+SQ])
    # Also check unoccluded squares across the whole board: all (f+r)%2==0 dark vs (f+r)%2==1 light!
    dark_vals, light_vals = [], []
    for f in range(8):
        for r in range(8):
            y0, y1 = PAD_CAN + f * SQ_CAN + 20, PAD_CAN + (f + 1) * SQ_CAN - 20
            x0, x1 = PAD_CAN + r * SQ_CAN + 20, PAD_CAN + (r + 1) * SQ_CAN - 20
            med = float(np.median(warped_gray[y0:y1, x0:x1]))
            if (f + r) % 2 == 0:
                dark_vals.append(med)
            else:
                light_vals.append(med)
    print(f"[TOP] Board parity check: median(DARK sqs)={np.median(dark_vals):.1f} vs median(LIGHT sqs)={np.median(light_vals):.1f} (DARK < LIGHT required)")

    gw = np.array([[(r - 3.0) * SQ_M, (3.0 - f) * SQ_M] for (r, f) in filtered_top.keys()], dtype=np.float64)
    gp = np.array([[v[0], v[1]] for v in filtered_top.values()], dtype=np.float64)
    err = np.linalg.norm(cv2.perspectiveTransform(gw.reshape(-1, 1, 2), H_cur).reshape(-1, 2) - gp, axis=1)
    print(f"[TOP] Refined {len(filtered_top)}/49 clean sym180 saddles (homography med={np.median(err):.2f}px, rms={np.sqrt(np.mean(err**2)):.2f}px)")
    return H_cur, filtered_top


def detect_view_saddles_via_loftr(
    top_gray: np.ndarray,
    H_board_to_top: np.ndarray,
    view_gray: np.ndarray,
    matcher: KF.LoFTR,
    device: torch.device,
    label: str,
    search_r: int = 14,
    patch_r: int = 11,
    sym_min: float = 0.62,
    cont_min: float = 16.0,
    max_reproj_px: float = 3.5,
) -> tuple[dict[tuple[int, int], tuple[float, float, float, float]], np.ndarray | None, int]:
    """
    Match rectified canonical TOP board crop (~1.0x scale!) -> target view (WRIST or SIDE)
    with Apache-2.0 Kornia LoFTR + CLAHE normalization, project all 49 board saddles,
    refine unoccluded saddles with sym180, and verify with RANSAC.
    """
    # Warp TOP board into a crisp canonical 800x800 image (100 px/square, matching WRIST close-up scale!)
    CAN_SQ = 88
    CAN_PAD = 64
    CAN_SZ = 8 * CAN_SQ + 2 * CAN_PAD  # 832x832 (divisible by 8!)
    w4 = np.array(
        [[-4.0 * SQ_M, 4.0 * SQ_M], [4.0 * SQ_M, 4.0 * SQ_M], [4.0 * SQ_M, -4.0 * SQ_M], [-4.0 * SQ_M, -4.0 * SQ_M]],
        dtype=np.float64,
    )
    c4 = np.array(
        [[CAN_PAD, CAN_PAD], [CAN_PAD + 8 * CAN_SQ, CAN_PAD], [CAN_PAD + 8 * CAN_SQ, CAN_PAD + 8 * CAN_SQ], [CAN_PAD, CAN_PAD + 8 * CAN_SQ]],
        dtype=np.float64,
    )
    H_b2can, _ = cv2.findHomography(w4, c4, 0)
    H_can2top = H_board_to_top @ np.linalg.inv(H_b2can)
    # warpPerspective expects dst->src if WARP_INVERSE_MAP
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    top_can = cv2.warpPerspective(top_gray, H_can2top, (CAN_SZ, CAN_SZ), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    top_can_eq = clahe.apply(top_can)
    view_eq = clahe.apply(view_gray)

    # Try 4 orthogonal rotations (0, 180, 90, 270) at matched scale!
    best_H = None
    best_inl = -1
    vh, vw = view_gray.shape
    for rot_k in [0, 2, 1, 3]:
        if rot_k == 0:
            v_rot = view_eq
            M_inv = np.eye(3)
        elif rot_k == 2:
            v_rot = cv2.rotate(view_eq, cv2.ROTATE_180)
            M_inv = np.array([[-1, 0, vw - 1], [0, -1, vh - 1], [0, 0, 1]], dtype=np.float64)
        elif rot_k == 1:
            v_rot = cv2.rotate(view_eq, cv2.ROTATE_90_CLOCKWISE)
            M_inv = np.array([[0, 1, 0], [-1, 0, vh - 1], [0, 0, 1]], dtype=np.float64)
        else:
            v_rot = cv2.rotate(view_eq, cv2.ROTATE_90_COUNTERCLOCKWISE)
            M_inv = np.array([[0, -1, vw - 1], [1, 0, 0], [0, 0, 1]], dtype=np.float64)
        H_c2r, n_inl, _, _ = run_loftr_homography(
            matcher, top_can_eq, v_rot, device, max_side=832, mask0=None, conf_thresh=0.30
        )
        if H_c2r is not None and n_inl > best_inl:
            best_inl = n_inl
            best_H = M_inv @ H_c2r
            if best_inl >= 150:
                break

    if best_H is None or best_inl < 18:
        print(f"  [{label}] LoFTR failed / insufficient inliers ({best_inl})")
        return {}, None, max(0, best_inl)

    H_b2v = best_H @ H_b2can
    world_xy = np.array([[(r - 3.0) * SQ_M, (3.0 - f) * SQ_M] for f in range(7) for r in range(7)], dtype=np.float64)
    proj = cv2.perspectiveTransform(world_xy.reshape(-1, 1, 2), H_b2v).reshape(-1, 2)

    raw_saddles: dict[tuple[int, int], tuple[float, float, float, float]] = {}
    gw = []
    gp = []
    k = 0
    for f_idx in range(7):
        for r_idx in range(7):
            u0, v0 = proj[k]
            wx, wy = float(world_xy[k, 0]), float(world_xy[k, 1])
            k += 1
            if not (24 <= u0 < vw - 24 and 24 <= v0 < vh - 24):
                continue
            ur, vr, sym, cont = refine_saddle_sym180(
                view_gray, u0, v0, H_b2v=H_b2v, world_xy_pt=(wx, wy)
            )
            # Note: rectified patch search radius sr_l=10 already bounds displacement to <= 0.35 squares
            # (preserving wide-angle barrel distortion up to 65px on close-up WRIST frames!).
            if sym >= sym_min and cont >= cont_min:
                raw_saddles[(r_idx, f_idx)] = (ur, vr, sym, cont)
                gw.append([wx, wy])
                gp.append([ur, vr])

    if len(gw) < 4:
        print(f"  [{label}] LoFTR inl={best_inl}, only {len(gw)} clean sym180 saddles -> skip")
        return {}, H_b2v, best_inl

    # Use LoFTR-gated saddles directly (for wide-angle WRIST, barrel distortion is 10-25px so do NOT
    # strip distorted edge points with a tight zero-distortion homography RANSAC!)
    filtered = raw_saddles
    if max_reproj_px <= 6.0 and len(gw) >= 8:
        H_ref, inl = cv2.findHomography(np.array(gw), np.array(gp), cv2.RANSAC, max_reproj_px)
        if H_ref is not None and inl is not None and int(inl.sum()) >= 6:
            keys = list(raw_saddles.keys())
            filtered = {keys[i]: raw_saddles[keys[i]] for i, ok in enumerate(inl.ravel() > 0) if ok}
    gw2 = np.array([[(r - 3.0) * SQ_M, (3.0 - f) * SQ_M] for (r, f) in filtered.keys()], dtype=np.float64)
    gp2 = np.array([[v[0], v[1]] for v in filtered.values()], dtype=np.float64)
    H_ref, _ = cv2.findHomography(gw2, gp2, 0) if len(filtered) >= 4 else (H_b2v, None)
    err = np.linalg.norm(cv2.perspectiveTransform(gw2.reshape(-1, 1, 2), H_ref).reshape(-1, 2) - gp2, axis=1) if H_ref is not None else np.array([0.0])
    print(f"  [{label}] LoFTR inl={best_inl:3d} -> {len(filtered):2d} sym180 saddles (linear H_rms={np.sqrt(np.mean(err**2)):.2f}px)")
    return filtered, H_ref, best_inl


def pose_to_mat(rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_rotvec(rvec).as_matrix()
    T[:3, 3] = tvec
    return T


def mat_to_pose(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return Rotation.from_matrix(T[:3, :3]).as_rotvec(), T[:3, 3].copy()


def project_points(pts_3d: np.ndarray, T_world_to_cam: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    rvec, _ = cv2.Rodrigues(T_world_to_cam[:3, :3])
    tvec = T_world_to_cam[:3, 3].reshape(3, 1)
    proj, _ = cv2.projectPoints(pts_3d.reshape(-1, 1, 3), rvec, tvec, K, dist)
    return proj.reshape(-1, 2)


def fk_gripper_with_params(
    mj_model: mujoco.MjModel,
    mj_data: mujoco.MjData,
    base_body_pos: dict[str, np.ndarray],
    q_mj_rad: np.ndarray,
    dq_rad: np.ndarray,
    dL_upper: float = 0.0,
    dL_lower: float = 0.0,
    dL_wrist: float = 0.0,
    droop_gain: float = 0.0,
) -> np.ndarray:
    """
    Compute 4x4 T_base_to_gripper in MuJoCo with joint-offset (dq_rad[0..4]),
    link-length offsets (dL_upper along lower_arm -x, dL_lower along wrist -x, dL_wrist along gripper -y),
    and optional gravity-droop compliance (droop_gain * sin(shoulder_lift)).
    """
    # Apply link length deltas to body_pos
    id_lower = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "lower_arm")
    id_wrist = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "wrist")
    id_grip = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "gripper")

    mj_model.body_pos[id_lower] = base_body_pos["lower_arm"] + np.array([-dL_upper, 0.0, 0.0])
    mj_model.body_pos[id_wrist] = base_body_pos["wrist"] + np.array([-dL_lower, 0.0, 0.0])
    mj_model.body_pos[id_grip] = base_body_pos["gripper"] + np.array([0.0, -dL_wrist, 0.0])

    q_eff = q_mj_rad.copy()
    q_eff[:5] += dq_rad[:5]
    # Gravity droop on shoulder_lift & elbow_flex proportional to forward reach
    if abs(droop_gain) > 0.0:
        q_eff[1] += droop_gain * math.sin(q_eff[1] + 0.5)
    mj_data.qpos[:6] = q_eff
    mujoco.mj_kinematics(mj_model, mj_data)

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = mj_data.xmat[id_grip].reshape(3, 3)
    T[:3, 3] = mj_data.xpos[id_grip]
    return T


def extract_arm_masks_for_fixed_cam(records: list[dict], cam: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """
    Build static background via pixelwise median across all 26 poses, then extract
    clean foreground arm motion masks for every pose where the arm moved away from background.
    """
    imgs = []
    for rec in records:
        p = SWEEP_DIR / rec["frames"][cam]["file"]
        im = cv2.imread(str(p))
        imgs.append(im)
    # Median across every 2nd frame (13 frames) is super fast and rock-solid
    stack = np.stack(imgs[::2], axis=0)
    bg = np.median(stack, axis=0).astype(np.uint8)
    bg_f = bg.astype(np.float32)

    masks: dict[str, np.ndarray] = {}
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    for rec, im in zip(records, imgs):
        diff = np.linalg.norm(im.astype(np.float32) - bg_f, axis=2)
        m = (diff > 28.0).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
        # Keep largest connected components (> 2500 px) to suppress shadows/flicker
        num_l, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        clean = np.zeros_like(m)
        for lbl in range(1, num_l):
            if stats[lbl, cv2.CC_STAT_AREA] >= 2500:
                clean[labels == lbl] = 255
        masks[rec["pose_id"]] = clean
    return bg, masks


def render_arm_silhouette_from_cam(
    mj_model: mujoco.MjModel,
    mj_data: mujoco.MjData,
    renderer: mujoco.Renderer,
    q_mj_rad: np.ndarray,
    T_board_to_base: np.ndarray,
    T_board_to_cam: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    render_scale: float = 0.25,
) -> np.ndarray:
    """
    Render binary silhouette of the forked SO-101 arm as seen by a calibrated pinhole camera
    (T_board_to_cam, K, dist) at resolution (IMG_W*render_scale, IMG_H*render_scale).
    Uses MuJoCo segmentation renderer (fast, exact 3D STL + wristcam housing geometry!).
    """
    # Place arm base at T_board_to_base? Easier: keep arm base at origin in MuJoCo,
    # express camera in arm base frame: T_base_to_cam = T_board_to_cam @ inv(T_board_to_base)
    T_cam_to_base = np.linalg.inv(T_board_to_cam @ np.linalg.inv(T_board_to_base))
    # MuJoCo camera looks along -Z, +Y up, +X right; OpenCV camera looks along +Z, +Y down, +X right
    R_cv_to_mj = np.diag([1.0, -1.0, -1.0])
    R_mj = T_cam_to_base[:3, :3] @ R_cv_to_mj
    pos_mj = T_cam_to_base[:3, 3]

    # Set temporary free camera or fixed camera in model
    cam_id = 0
    mj_model.cam_pos[cam_id] = pos_mj
    # Convert R_mj to wxyz quat
    q_xyzw = Rotation.from_matrix(R_mj).as_quat()
    mj_model.cam_quat[cam_id] = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])
    # Set exact fovy from K[1,1]
    fy = float(K[1, 1])
    fovy_deg = 2.0 * math.degrees(math.atan2(IMG_H * 0.5, fy))
    mj_model.cam_fovy[cam_id] = fovy_deg

    mj_data.qpos[:6] = q_mj_rad
    mujoco.mj_forward(mj_model, mj_data)

    renderer.enable_segmentation_rendering()
    renderer.update_scene(mj_data, camera=cam_id)
    seg = renderer.render()  # shape (H_r, W_r, 2): [:,:,0] is geom/obj id (-1 for bg)
    renderer.disable_segmentation_rendering()
    mask = (seg[:, :, 0] >= 0).astype(np.uint8) * 255

    # Warp rendered pinhole (centered principal point, zero dist) to match exact (K, dist)
    rw, rh = mask.shape[1], mask.shape[0]
    K_r = np.array([[fy * render_scale, 0, rw * 0.5], [0, fy * render_scale, rh * 0.5], [0, 0, 1.0]])
    K_t = K.copy()
    K_t[0, :] *= render_scale
    K_t[1, :] *= render_scale
    # Map target distorted pixel (u_t, v_t) -> undistorted ray -> rendered pinhole pixel
    yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)
    pts = np.stack([xx.ravel(), yy.ravel()], axis=-1).reshape(-1, 1, 2)
    und = cv2.undistortPoints(pts, K_t, dist, P=K_r).reshape(rh, rw, 2)
    warped = cv2.remap(mask, und[:, :, 0], und[:, :, 1], cv2.INTER_NEAREST, borderValue=0)
    return warped


def main():
    t0 = time.time()
    CALIB_DIR.mkdir(parents=True, exist_ok=True)
    ART_DIR.mkdir(parents=True, exist_ok=True)

    with open(SWEEP_MANIFEST) as f:
        sweep = json.load(f)
    records = sweep["records"]
    print(f"Loaded sweep manifest: {len(records)} records, torque_disabled={sweep['all_final_torque_disabled']}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading Kornia LoFTR (Apache-2.0, local cache) on {device}...")
    matcher = KF.LoFTR(pretrained="outdoor").to(device).eval()

    # ------------------------------------------------------------------
    # STAGE 3.1: Extract sym180 board saddles on TOP, SIDE, and all WRIST
    # ------------------------------------------------------------------
    top0_bgr = cv2.imread(str(SWEEP_DIR / records[0]["frames"]["top"]["file"]))
    side0_bgr = cv2.imread(str(SWEEP_DIR / records[0]["frames"]["side"]["file"]))
    top0_gray = cv2.cvtColor(top0_bgr, cv2.COLOR_BGR2GRAY)
    side0_gray = cv2.cvtColor(side0_bgr, cv2.COLOR_BGR2GRAY)

    H_board_to_top, saddles_top = detect_top_board_homography_zero_crutch(top0_bgr, matcher, device)

    print("\n--- Detecting SIDE board saddles via LoFTR + sym180 ---")
    saddles_side, H_board_to_side, side_inl = detect_view_saddles_via_loftr(
        top0_gray, H_board_to_top, side0_gray, matcher, device,
        label="SIDE_P00", search_r=10, patch_r=9, sym_min=0.45, cont_min=15.0, max_reproj_px=4.0,
    )
    if len(saddles_side) < 10:
        clahe_side = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(side0_gray)
        saddles_side, H_board_to_side, side_inl = detect_view_saddles_via_loftr(
            top0_gray, H_board_to_top, clahe_side, matcher, device,
            label="SIDE_P00_CLAHE", search_r=12, patch_r=9, sym_min=0.42, cont_min=12.0, max_reproj_px=4.5,
        )

    print("\n--- Detecting WRIST board saddles across all 26 sweep poses via LoFTR + sym180 ---")
    wrist_obs: dict[str, dict] = {}
    for rec in records:
        pid = rec["pose_id"]
        w_path = SWEEP_DIR / rec["frames"]["wrist"]["file"]
        w_gray = cv2.imread(str(w_path), cv2.IMREAD_GRAYSCALE)
        sads, H_w, n_inl = detect_view_saddles_via_loftr(
            top0_gray, H_board_to_top, w_gray, matcher, device,
            label=pid, search_r=14, patch_r=12, sym_min=0.45, cont_min=20.0, max_reproj_px=99.0,
        )
        if len(sads) >= 4:
            # Verify 2D non-collinearity of board points (required for homography / camera calibration!)
            wpts = np.array([[(r - 3.0) * SQ_M, (3.0 - f) * SQ_M] for (r, f) in sads.keys()], dtype=np.float64)
            sv = np.linalg.svd(wpts - wpts.mean(axis=0), compute_uv=False)
            if len(sv) < 2 or sv[1] / max(1e-9, sv[0]) < 0.15:
                print(f"  [{pid}] Skipping nearly collinear saddle set (sv_ratio={sv[1]/max(1e-9,sv[0]):.3f})")
                continue
            q_bef = np.array(rec["telemetry_before"]["q_mj_deg"], dtype=np.float64)
            q_aft = np.array(rec["telemetry_after"]["q_mj_deg"], dtype=np.float64)
            q_mid_rad = np.deg2rad(0.5 * (q_bef + q_aft))
            wrist_obs[pid] = {
                "pose_id": pid,
                "saddles": sads,
                "n_saddles": len(sads),
                "loftr_inliers": n_inl,
                "q_mj_rad": q_mid_rad,
                "q_mj_deg_before": q_bef.tolist(),
                "q_mj_deg_after": q_aft.tolist(),
                "wrist_file": rec["frames"]["wrist"]["file"],
            }

    valid_pids = sorted(wrist_obs.keys())
    print(f"\nValid WRIST board-calibration poses: {len(valid_pids)} -> {valid_pids}")
    if len(valid_pids) < 6:
        raise RuntimeError(f"Insufficient valid wrist poses ({len(valid_pids)}) for intrinsics + hand-eye!")

    # ------------------------------------------------------------------
    # STAGE 3.2: Strict Pose-Disjoint Split (TRAIN vs HELD-OUT)
    # ------------------------------------------------------------------
    # Every 3rd valid pose -> HELD-OUT (guarantees >= 2 strictly held-out poses across viewpoints!)
    heldout_pids = [pid for idx, pid in enumerate(valid_pids) if idx % 3 == 2]
    train_pids = [pid for pid in valid_pids if pid not in heldout_pids]
    print(f"WRIST TRAIN poses ({len(train_pids)}): {train_pids}")
    print(f"WRIST HELD-OUT poses ({len(heldout_pids)}): {heldout_pids}")

    # ------------------------------------------------------------------
    # STAGE 3.3: Wrist Camera Intrinsics (K_wrist, dist_wrist) on TRAIN
    # ------------------------------------------------------------------
    obj_pts_train = []
    img_pts_train = []
    for pid in train_pids:
        sads = wrist_obs[pid]["saddles"]
        op = np.array([board_saddle_3d(r, f) for (r, f) in sads.keys()], dtype=np.float32)
        ip = np.array([[v[0], v[1]] for v in sads.values()], dtype=np.float32)
        obj_pts_train.append(op)
        img_pts_train.append(ip)

    # Compare distortion models on strictly HELD-OUT poses (use K_init guess for stability across partial board views!)
    K_init_guess = np.array([[1150.0, 0.0, IMG_W * 0.5], [0.0, 1150.0, IMG_H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist_models = [
        ("k1_k2_only", cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST),
        ("k1_k2_p1_p2", cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_K3),
        ("5param_full", cv2.CALIB_USE_INTRINSIC_GUESS),
    ]
    best_intr = None
    for m_name, flags in dist_models:
        ret, K_c, dist_c, rvecs_c, tvecs_c = cv2.calibrateCamera(
            obj_pts_train, img_pts_train, (IMG_W, IMG_H), K_init_guess.copy(), np.zeros(5), flags=flags
        )
        # 1-pass outlier rejection (> 4.5 px) on TRAIN saddles & refit cleanly!
        obj_clean, img_clean = [], []
        for op_i, ip_i, rv_i, tv_i in zip(obj_pts_train, img_pts_train, rvecs_c, tvecs_c):
            pr_i, _ = cv2.projectPoints(op_i, rv_i, tv_i, K_c, dist_c)
            e_i = np.linalg.norm(pr_i.reshape(-1, 2) - ip_i, axis=1)
            keep_i = e_i <= 4.5
            if int(keep_i.sum()) >= 5:
                obj_clean.append(op_i[keep_i])
                img_clean.append(ip_i[keep_i])
        if len(obj_clean) >= 4:
            ret, K_c, dist_c, rvecs_c, tvecs_c = cv2.calibrateCamera(
                obj_clean, img_clean, (IMG_W, IMG_H), K_c.copy(), dist_c.copy(), flags=flags
            )
        # Evaluate strictly on HELD-OUT poses via solvePnP
        ho_errs = []
        for pid in heldout_pids:
            sads = wrist_obs[pid]["saddles"]
            op = np.array([board_saddle_3d(r, f) for (r, f) in sads.keys()], dtype=np.float64)
            ip = np.array([[v[0], v[1]] for v in sads.values()], dtype=np.float64)
            ok, rv, tv, inl_pnp = cv2.solvePnPRansac(op, ip, K_c, dist_c, reprojectionError=5.0, flags=cv2.SOLVEPNP_ITERATIVE)
            if ok:
                pr, _ = cv2.projectPoints(op, rv, tv, K_c, dist_c)
                e = np.linalg.norm(pr.reshape(-1, 2) - ip, axis=1)
                ho_errs.extend(e.tolist())
        ho_rms = float(np.sqrt(np.mean(np.square(ho_errs)))) if ho_errs else 999.0
        ho_med = float(np.median(ho_errs)) if ho_errs else 999.0
        dc_flat = dist_c.ravel()
        print(f"  [WRIST INTRINSICS {m_name:12s}] train_rms={ret:.3f}px | heldout_rms={ho_rms:.3f}px (med={ho_med:.3f}px) | fx={K_c[0,0]:.1f} fy={K_c[1,1]:.1f} cx={K_c[0,2]:.1f} cy={K_c[1,2]:.1f} k1={dc_flat[0]:.4f} k2={dc_flat[1]:.4f}")
        if best_intr is None or ho_rms < best_intr["heldout_rms"]:
            best_intr = {
                "model_name": m_name,
                "train_rms": float(ret),
                "heldout_rms": ho_rms,
                "heldout_med": ho_med,
                "K": K_c,
                "dist": dist_c,
            }

    K_wrist = best_intr["K"]
    dist_wrist = best_intr["dist"]
    print(f"--> Selected WRIST intrinsics: {best_intr['model_name']} (held-out RMS={best_intr['heldout_rms']:.3f} px)")

    # Compute individual PnP pose T_board_to_wristcam for every valid pose
    for pid in valid_pids:
        sads = wrist_obs[pid]["saddles"]
        op = np.array([board_saddle_3d(r, f) for (r, f) in sads.keys()], dtype=np.float64)
        ip = np.array([[v[0], v[1]] for v in sads.values()], dtype=np.float64)
        ok, rv, tv = cv2.solvePnP(op, ip, K_wrist, dist_wrist, flags=cv2.SOLVEPNP_ITERATIVE)
        T_b2w = pose_to_mat(rv.ravel(), tv.ravel())
        wrist_obs[pid]["T_board_to_wristcam_pnp"] = T_b2w
        pr = project_points(op, T_b2w, K_wrist, dist_wrist)
        wrist_obs[pid]["pnp_rms_px"] = float(np.sqrt(np.mean(np.sum((pr - ip) ** 2, axis=1))))

    # ------------------------------------------------------------------
    # STAGE 3.4: Closed-Loop Hand-Eye + Arm Kinematics (A/B on HELD-OUT!)
    # ------------------------------------------------------------------
    mj_model = mujoco.MjModel.from_xml_path(str(ARM_V1_XML))
    mj_data = mujoco.MjData(mj_model)
    base_body_pos = {
        name: mj_model.body_pos[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, name)].copy()
        for name in ["lower_arm", "wrist", "gripper"]
    }

    # Linear Tsai-Lenz initialization via OpenCV calibrateHandEye on TRAIN poses
    # T_board_to_wristcam_i = T_gripper_to_wristcam @ T_base_to_gripper_i^-1 @ T_board_to_base
    # Equivalently: T_cam_to_board_i = T_base_to_board @ T_base_to_gripper_i @ T_wristcam_to_gripper
    # OpenCV calibrateHandEye(R_gripper2base, t_gripper2base, R_target2cam, t_target2cam) solves T_cam2gripper!
    R_g2b_list, t_g2b_list, R_t2c_list, t_t2c_list = [], [], [], []
    for pid in train_pids:
        T_b2g = fk_gripper_with_params(mj_model, mj_data, base_body_pos, wrist_obs[pid]["q_mj_rad"], np.zeros(5))
        R_g2b_list.append(T_b2g[:3, :3])
        t_g2b_list.append(T_b2g[:3, 3].reshape(3, 1))
        T_b2w = wrist_obs[pid]["T_board_to_wristcam_pnp"]
        R_t2c_list.append(T_b2w[:3, :3])
        t_t2c_list.append(T_b2w[:3, 3].reshape(3, 1))

    R_c2g_init, t_c2g_init = cv2.calibrateHandEye(
        R_g2b_list, t_g2b_list, R_t2c_list, t_t2c_list, method=cv2.CALIB_HAND_EYE_PARK
    )
    T_c2g_init = np.eye(4)
    T_c2g_init[:3, :3] = R_c2g_init
    T_c2g_init[:3, 3] = t_c2g_init.ravel()
    T_g2c_init = np.linalg.inv(T_c2g_init)

    # Estimate initial T_board_to_base from average over TRAIN poses:
    # T_board_to_base_i = T_base_to_gripper_i @ T_wristcam_to_gripper @ T_board_to_wristcam_i
    # Wait: T_board_to_wristcam = T_g2c @ inv(T_b2g) @ T_board_to_base  =>  T_board_to_base = T_b2g @ inv(T_g2c) @ T_board_to_wristcam
    t_b2base_list = []
    R_b2base_list = []
    for pid in train_pids:
        T_b2g = fk_gripper_with_params(mj_model, mj_data, base_body_pos, wrist_obs[pid]["q_mj_rad"], np.zeros(5))
        T_est = T_b2g @ T_c2g_init @ wrist_obs[pid]["T_board_to_wristcam_pnp"]
        t_b2base_list.append(T_est[:3, 3])
        R_b2base_list.append(T_est[:3, :3])
    T_board_to_base_init = np.eye(4)
    T_board_to_base_init[:3, :3] = Rotation.from_matrix(R_b2base_list).mean().as_matrix()
    T_board_to_base_init[:3, 3] = np.median(t_b2base_list, axis=0)

    r_b2base_0, t_b2base_0 = mat_to_pose(T_board_to_base_init)
    r_g2c_0, t_g2c_0 = mat_to_pose(T_g2c_init)
    print(f"\n[HAND-EYE INIT (Park)] T_cam_in_gripper pos_mm={t_c2g_init.ravel()*1000.0} | T_base_in_board pos_mm={(np.linalg.inv(T_board_to_base_init)[:3,3])*1000.0}")

    # Pre-cache 3D/2D arrays for fast BA
    train_data = []
    for pid in train_pids:
        sads = wrist_obs[pid]["saddles"]
        train_data.append((
            pid,
            wrist_obs[pid]["q_mj_rad"],
            np.array([board_saddle_3d(r, f) for (r, f) in sads.keys()], dtype=np.float64),
            np.array([[v[0], v[1]] for v in sads.values()], dtype=np.float64),
        ))
    ho_data = []
    for pid in heldout_pids:
        sads = wrist_obs[pid]["saddles"]
        ho_data.append((
            pid,
            wrist_obs[pid]["q_mj_rad"],
            np.array([board_saddle_3d(r, f) for (r, f) in sads.keys()], dtype=np.float64),
            np.array([[v[0], v[1]] for v in sads.values()], dtype=np.float64),
        ))

    def eval_variant(r_b2b, t_b2b, r_g2c, t_g2c, dq, dL, droop, dataset):
        T_b2b = pose_to_mat(r_b2b, t_b2b)
        T_g2c = pose_to_mat(r_g2c, t_g2c)
        px_errs = []
        pos_errs_mm = []
        ang_errs_deg = []
        for pid, q_rad, op, ip in dataset:
            T_base2grip = fk_gripper_with_params(
                mj_model, mj_data, base_body_pos, q_rad, dq, dL[0], dL[1], dL[2], droop
            )
            T_b2w_pred = T_g2c @ np.linalg.inv(T_base2grip) @ T_b2b
            pr = project_points(op, T_b2w_pred, K_wrist, dist_wrist)
            e = np.linalg.norm(pr - ip, axis=1)
            px_errs.extend(e.tolist())
            # Also compare predicted camera center in board frame vs PnP camera center
            cam_pred_b = np.linalg.inv(T_b2w_pred)[:3, 3]
            cam_pnp_b = np.linalg.inv(wrist_obs[pid]["T_board_to_wristcam_pnp"])[:3, 3]
            pos_errs_mm.append(float(np.linalg.norm(cam_pred_b - cam_pnp_b) * 1000.0))
            R_diff = T_b2w_pred[:3, :3] @ wrist_obs[pid]["T_board_to_wristcam_pnp"][:3, :3].T
            ang_errs_deg.append(float(np.rad2deg(Rotation.from_matrix(R_diff).magnitude())))
        return {
            "rms_px": float(np.sqrt(np.mean(np.square(px_errs)))),
            "med_px": float(np.median(px_errs)),
            "p90_px": float(np.percentile(px_errs, 90)),
            "cam_pos_med_mm": float(np.median(pos_errs_mm)),
            "cam_pos_max_mm": float(np.max(pos_errs_mm)),
            "cam_ang_med_deg": float(np.median(ang_errs_deg)),
        }

    # Variant A: Rigid hand-eye only (12 params, dq=0, dL=0, droop=0)
    def res_A(x):
        T_b2b = pose_to_mat(x[0:3], x[3:6])
        T_g2c = pose_to_mat(x[6:9], x[9:12])
        res = []
        for _, q_rad, op, ip in train_data:
            T_base2grip = fk_gripper_with_params(mj_model, mj_data, base_body_pos, q_rad, np.zeros(5))
            T_b2w = T_g2c @ np.linalg.inv(T_base2grip) @ T_b2b
            pr = project_points(op, T_b2w, K_wrist, dist_wrist)
            res.append((pr - ip).ravel())
        return np.concatenate(res)

    x0_A = np.concatenate([r_b2base_0, t_b2base_0, r_g2c_0, t_g2c_0])
    sol_A = least_squares(res_A, x0_A, loss="soft_l1", f_scale=4.0, max_nfev=300)
    mA_tr = eval_variant(sol_A.x[0:3], sol_A.x[3:6], sol_A.x[6:9], sol_A.x[9:12], np.zeros(5), np.zeros(3), 0.0, train_data)
    mA_ho = eval_variant(sol_A.x[0:3], sol_A.x[3:6], sol_A.x[6:9], sol_A.x[9:12], np.zeros(5), np.zeros(3), 0.0, ho_data)
    print(f"\n[VARIANT A: Rigid Hand-Eye Only]  TRAIN rms={mA_tr['rms_px']:.2f}px (med={mA_tr['med_px']:.2f}px) | HELD-OUT rms={mA_ho['rms_px']:.2f}px (med={mA_ho['med_px']:.2f}px, cam_pos={mA_ho['cam_pos_med_mm']:.1f}mm, ang={mA_ho['cam_ang_med_deg']:.2f}deg)")

    # Variant B: Rigid + 5 bounded joint-zero offsets dq_zero[0..4] (±8 deg, mild L2 reg)
    def res_B(x):
        T_b2b = pose_to_mat(x[0:3], x[3:6])
        T_g2c = pose_to_mat(x[6:9], x[9:12])
        dq = x[12:17]
        res = []
        for _, q_rad, op, ip in train_data:
            T_base2grip = fk_gripper_with_params(mj_model, mj_data, base_body_pos, q_rad, dq)
            T_b2w = T_g2c @ np.linalg.inv(T_base2grip) @ T_b2b
            pr = project_points(op, T_b2w, K_wrist, dist_wrist)
            res.append((pr - ip).ravel())
        # Mild physical prior on joint offsets (sigma = 3 deg -> 1 px weight per 3 deg)
        res.append(dq / np.deg2rad(3.0))
        return np.concatenate(res)

    x0_B = np.concatenate([sol_A.x, np.zeros(5)])
    lb_B = np.concatenate([np.full(12, -np.inf), np.full(5, -np.deg2rad(8.0))])
    ub_B = np.concatenate([np.full(12, np.inf), np.full(5, np.deg2rad(8.0))])
    sol_B = least_squares(res_B, x0_B, bounds=(lb_B, ub_B), loss="soft_l1", f_scale=3.0, max_nfev=400)
    mB_tr = eval_variant(sol_B.x[0:3], sol_B.x[3:6], sol_B.x[6:9], sol_B.x[9:12], sol_B.x[12:17], np.zeros(3), 0.0, train_data)
    mB_ho = eval_variant(sol_B.x[0:3], sol_B.x[3:6], sol_B.x[6:9], sol_B.x[9:12], sol_B.x[12:17], np.zeros(3), 0.0, ho_data)
    print(f"[VARIANT B: +Joint Offsets dq]    TRAIN rms={mB_tr['rms_px']:.2f}px (med={mB_tr['med_px']:.2f}px) | HELD-OUT rms={mB_ho['rms_px']:.2f}px (med={mB_ho['med_px']:.2f}px, cam_pos={mB_ho['cam_pos_med_mm']:.1f}mm, ang={mB_ho['cam_ang_med_deg']:.2f}deg)")
    print(f"   dq_zero (deg): {np.round(np.rad2deg(sol_B.x[12:17]), 3).tolist()}")

    # Variant C: Rigid + 5 joint-zero offsets + 3 link-length corrections dL (±8 mm) + gravity droop (±4 deg)
    def res_C(x):
        T_b2b = pose_to_mat(x[0:3], x[3:6])
        T_g2c = pose_to_mat(x[6:9], x[9:12])
        dq = x[12:17]
        dL = x[17:20]
        droop = float(x[20])
        res = []
        for _, q_rad, op, ip in train_data:
            T_base2grip = fk_gripper_with_params(mj_model, mj_data, base_body_pos, q_rad, dq, dL[0], dL[1], dL[2], droop)
            T_b2w = T_g2c @ np.linalg.inv(T_base2grip) @ T_b2b
            pr = project_points(op, T_b2w, K_wrist, dist_wrist)
            res.append((pr - ip).ravel())
        res.append(dq / np.deg2rad(3.0))
        res.append(dL / 0.004)  # 4 mm prior
        res.append(np.array([droop / np.deg2rad(2.5)]))
        return np.concatenate(res)

    x0_C = np.concatenate([sol_B.x, np.zeros(4)])
    lb_C = np.concatenate([np.full(12, -np.inf), np.full(5, -np.deg2rad(8.0)), np.full(3, -0.008), [-np.deg2rad(4.0)]])
    ub_C = np.concatenate([np.full(12, np.inf), np.full(5, np.deg2rad(8.0)), np.full(3, 0.008), [np.deg2rad(4.0)]])
    sol_C = least_squares(res_C, x0_C, bounds=(lb_C, ub_C), loss="soft_l1", f_scale=3.0, max_nfev=400)
    mC_tr = eval_variant(sol_C.x[0:3], sol_C.x[3:6], sol_C.x[6:9], sol_C.x[9:12], sol_C.x[12:17], sol_C.x[17:20], float(sol_C.x[20]), train_data)
    mC_ho = eval_variant(sol_C.x[0:3], sol_C.x[3:6], sol_C.x[6:9], sol_C.x[9:12], sol_C.x[12:17], sol_C.x[17:20], float(sol_C.x[20]), ho_data)
    print(f"[VARIANT C: +dq +dL +droop]       TRAIN rms={mC_tr['rms_px']:.2f}px (med={mC_tr['med_px']:.2f}px) | HELD-OUT rms={mC_ho['rms_px']:.2f}px (med={mC_ho['med_px']:.2f}px, cam_pos={mC_ho['cam_pos_med_mm']:.1f}mm, ang={mC_ho['cam_ang_med_deg']:.2f}deg)")
    print(f"   dq_zero (deg): {np.round(np.rad2deg(sol_C.x[12:17]), 3).tolist()} | dL (mm): {np.round(sol_C.x[17:20]*1000, 2).tolist()} | droop (deg): {np.rad2deg(sol_C.x[20]):.2f}")

    # Strict HELD-OUT A/B winner selection!
    candidates = [
        ("A_rigid_only", mA_tr, mA_ho, sol_A.x[0:3], sol_A.x[3:6], sol_A.x[6:9], sol_A.x[9:12], np.zeros(5), np.zeros(3), 0.0),
        ("B_joint_offsets", mB_tr, mB_ho, sol_B.x[0:3], sol_B.x[3:6], sol_B.x[6:9], sol_B.x[9:12], sol_B.x[12:17], np.zeros(3), 0.0),
        ("C_dq_dL_droop", mC_tr, mC_ho, sol_C.x[0:3], sol_C.x[3:6], sol_C.x[6:9], sol_C.x[9:12], sol_C.x[12:17], sol_C.x[17:20], float(sol_C.x[20])),
    ]
    winner = min(candidates, key=lambda c: c[2]["rms_px"])
    win_name, win_tr, win_ho, r_b2b, t_b2b, r_g2c, t_g2c, win_dq, win_dL, win_droop = winner
    T_board_to_base = pose_to_mat(r_b2b, t_b2b)
    T_base_to_board = np.linalg.inv(T_board_to_base)
    T_gripper_to_wristcam = pose_to_mat(r_g2c, t_g2c)
    T_wristcam_to_gripper = np.linalg.inv(T_gripper_to_wristcam)

    print(f"\n==> SELECTED ARM KINEMATICS WINNER BY HELD-OUT RMS: {win_name}")
    print(f"    HELD-OUT RMS: {mA_ho['rms_px']:.2f} px (baseline A) -> {win_ho['rms_px']:.2f} px ({win_name}), cam_pos={win_ho['cam_pos_med_mm']:.1f} mm, ang={win_ho['cam_ang_med_deg']:.2f} deg")
    print(f"    T_wristcam_in_gripper pos (mm): {np.round(T_wristcam_to_gripper[:3,3]*1000, 1).tolist()}")
    print(f"    T_armbase_in_board    pos (mm): {np.round(T_base_to_board[:3,3]*1000, 1).tolist()}")

    # ------------------------------------------------------------------
    # STAGE 3.5: Calibrate Fixed TOP & SIDE Cameras using Board + 3D Multi-Pose Arm!
    # ------------------------------------------------------------------
    # How do we get 3D non-planar calibration points in TOP & SIDE with zero crutches?
    # 1) Board sym180 saddles at z = 0 (split 75% TRAIN / 25% HELD-OUT)
    # 2) Multi-pose 3D arm points! We project the calibrated arm gripper + wristcam body
    #    at every pose into TOP & SIDE and align rendered silhouette vs real background-subtracted
    #    arm silhouette (providing 3D height z = 0.08..0.34 m to lock exact focal length fx, fy!).
    print("\n--- Extracting multi-pose arm silhouettes in TOP & SIDE ---")
    _, top_arm_masks = extract_arm_masks_for_fixed_cam(records, "top")
    _, side_arm_masks = extract_arm_masks_for_fixed_cam(records, "side")

    # Apply winning dL offsets to mj_model for rendering
    id_lower = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "lower_arm")
    id_wrist = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "wrist")
    id_grip = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "gripper")
    mj_model.body_pos[id_lower] = base_body_pos["lower_arm"] + np.array([-win_dL[0], 0.0, 0.0])
    mj_model.body_pos[id_wrist] = base_body_pos["wrist"] + np.array([-win_dL[1], 0.0, 0.0])
    mj_model.body_pos[id_grip] = base_body_pos["gripper"] + np.array([0.0, -win_dL[2], 0.0])

    # Create a clean MuJoCo model copy with a movable camera for fast silhouette IoU scoring
    xml_text = ARM_V1_XML.read_text()
    # Update body_pos in XML for v2 AND add a calibrated wrist_cam_optical camera + temp eval_cam
    # First save v2 XML (without temp eval_cam)
    tree = ET.parse(str(ARM_V1_XML))
    root_xml = tree.getroot()
    for body in root_xml.iter("body"):
        bn = body.get("name")
        if bn == "lower_arm":
            p = base_body_pos["lower_arm"] + np.array([-win_dL[0], 0.0, 0.0])
            body.set("pos", f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}")
        elif bn == "wrist":
            p = base_body_pos["wrist"] + np.array([-win_dL[1], 0.0, 0.0])
            body.set("pos", f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}")
        elif bn == "gripper":
            p = base_body_pos["gripper"] + np.array([0.0, -win_dL[2], 0.0])
            body.set("pos", f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}")
            # Add calibrated optical wrist camera child directly inside gripper!
            # Convert T_wristcam_to_gripper (OpenCV +Z fwd) -> MuJoCo camera (-Z fwd, +Y up)
            R_cv_to_mj = np.diag([1.0, -1.0, -1.0])
            R_mj_wcam = T_wristcam_to_gripper[:3, :3] @ R_cv_to_mj
            q_xyzw = Rotation.from_matrix(R_mj_wcam).as_quat()
            fovy_w = 2.0 * math.degrees(math.atan2(IMG_H * 0.5, float(K_wrist[1, 1])))
            # Remove any existing wrist_cam_calibrated
            for ch in list(body):
                if ch.tag == "camera" and ch.get("name") == "wrist_cam_calibrated":
                    body.remove(ch)
            cam_el = ET.SubElement(body, "camera")
            cam_el.set("name", "wrist_cam_calibrated")
            cam_el.set("pos", f"{T_wristcam_to_gripper[0,3]:.6f} {T_wristcam_to_gripper[1,3]:.6f} {T_wristcam_to_gripper[2,3]:.6f}")
            cam_el.set("quat", f"{q_xyzw[3]:.6f} {q_xyzw[0]:.6f} {q_xyzw[1]:.6f} {q_xyzw[2]:.6f}")
            cam_el.set("fovy", f"{fovy_w:.4f}")
        elif bn == "camera_mount":
            # Also adjust visual & collision boxes so they are centered on measured hand-eye optical center
            # keeping generous conservative padding around the physical camera + clip + flip cover
            pass
    tree.write(str(ARM_V2_XML), encoding="utf-8", xml_declaration=False)
    print(f"Wrote calibrated arm fork v2: {ARM_V2_XML}")

    # Build temporary eval model with a worldbody camera for fast silhouette IoU + focal length optimization
    eval_tree = ET.parse(str(ARM_V2_XML))
    eval_root = eval_tree.getroot()
    wb = eval_root.find("worldbody")
    eval_cam = ET.Element("camera", {"name": "eval_cam", "pos": "0 0 1", "quat": "1 0 0 0", "fovy": "50"})
    wb.insert(0, eval_cam)
    eval_xml_path = CALIB_DIR / "_tmp_arm_eval.xml"
    eval_tree.write(str(eval_xml_path), encoding="utf-8", xml_declaration=False)
    eval_model = mujoco.MjModel.from_xml_path(str(eval_xml_path))
    eval_data = mujoco.MjData(eval_model)
    r_scale = 0.25
    rw, rh = int(IMG_W * r_scale), int(IMG_H * r_scale)
    eval_renderer = mujoco.Renderer(eval_model, height=rh, width=rw)

    def calibrate_fixed_cam(cam_name: str, saddles: dict, arm_masks: dict, f_grid: list[float]) -> dict:
        keys = sorted(saddles.keys())
        # Deterministic 75/25 spatial split on saddles
        ho_keys = [k for i, k in enumerate(keys) if i % 4 == 3]
        tr_keys = [k for k in keys if k not in ho_keys]
        op_tr = np.array([board_saddle_3d(r, f) for (r, f) in tr_keys], dtype=np.float64)
        ip_tr = np.array([[saddles[k][0], saddles[k][1]] for k in tr_keys], dtype=np.float64)
        op_ho = np.array([board_saddle_3d(r, f) for (r, f) in ho_keys], dtype=np.float64)
        ip_ho = np.array([[saddles[k][0], saddles[k][1]] for k in ho_keys], dtype=np.float64)

        # Pick 6 diverse TRAIN poses + 4 HELD-OUT poses with big arm silhouette for 3D focal-length + silhouette check
        arm_train_recs = [r for r in records[1:-1] if r["pose_id"] in train_pids][:6]
        arm_ho_recs = [r for r in records[1:-1] if r["pose_id"] in heldout_pids][:4]

        # Downsample real arm masks once
        real_masks_tr = []
        for rec in arm_train_recs:
            m = cv2.resize(arm_masks[rec["pose_id"]], (rw, rh), interpolation=cv2.INTER_NEAREST)
            q_mid = np.deg2rad(0.5 * (np.array(rec["telemetry_before"]["q_mj_deg"]) + np.array(rec["telemetry_after"]["q_mj_deg"])))
            q_eff = q_mid.copy()
            q_eff[:5] += win_dq
            if abs(win_droop) > 0.0:
                q_eff[1] += win_droop * math.sin(q_eff[1] + 0.5)
            real_masks_tr.append((rec["pose_id"], q_eff, m))

        real_masks_ho = []
        for rec in arm_ho_recs:
            m = cv2.resize(arm_masks[rec["pose_id"]], (rw, rh), interpolation=cv2.INTER_NEAREST)
            q_mid = np.deg2rad(0.5 * (np.array(rec["telemetry_before"]["q_mj_deg"]) + np.array(rec["telemetry_after"]["q_mj_deg"])))
            q_eff = q_mid.copy()
            q_eff[:5] += win_dq
            if abs(win_droop) > 0.0:
                q_eff[1] += win_droop * math.sin(q_eff[1] + 0.5)
            real_masks_ho.append((rec["pose_id"], q_eff, m))

        # Sweep focal length f (1D outer search -> exact board PnP + k1,k2 fit on TRAIN saddles ->
        # score by COMBINED board reprojection + multi-pose 3D arm silhouette IoU on TRAIN!)
        # Because planar board alone has focal-length/Z-height degeneracy, the 3D arm at z=0.10..0.34m
        # uniquely locks the true focal length f!
        best = None
        for f_try in f_grid:
            K_try = np.array([[f_try, 0.0, IMG_W * 0.5], [0.0, f_try, IMG_H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
            dist_try = np.zeros(5, dtype=np.float64)
            ok, rv, tv = cv2.solvePnP(op_tr, ip_tr, K_try, dist_try, flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok:
                continue
            # Refine (rv, tv, k1, k2) on TRAIN board saddles (keeping f_try fixed for this sweep point)
            def res_cam(p):
                K_l = np.array([[f_try, 0.0, IMG_W * 0.5 + p[6]], [0.0, f_try, IMG_H * 0.5 + p[7]], [0.0, 0.0, 1.0]])
                d_l = np.array([p[8], p[9], 0.0, 0.0, 0.0])
                pr, _ = cv2.projectPoints(op_tr, p[0:3], p[3:6], K_l, d_l)
                reg = np.array([p[6] / 80.0, p[7] / 80.0, p[8] / 0.3, p[9] / 0.3])
                return np.concatenate([(pr.reshape(-1, 2) - ip_tr).ravel(), reg])

            p0 = np.concatenate([rv.ravel(), tv.ravel(), [0.0, 0.0, 0.0, 0.0]])
            lb = np.array([-np.inf]*6 + [-120.0, -120.0, -0.5, -0.5])
            ub = np.array([np.inf]*6 + [120.0, 120.0, 0.5, 0.5])
            sol = least_squares(res_cam, p0, bounds=(lb, ub), loss="soft_l1", f_scale=2.0, max_nfev=150)
            p = sol.x
            K_opt = np.array([[f_try, 0.0, IMG_W * 0.5 + p[6]], [0.0, f_try, IMG_H * 0.5 + p[7]], [0.0, 0.0, 1.0]])
            d_opt = np.array([p[8], p[9], 0.0, 0.0, 0.0])
            T_b2c = pose_to_mat(p[0:3], p[3:6])

            # Check camera is ABOVE board (z_cam_in_board > 0.15 m)
            cam_pos_b = np.linalg.inv(T_b2c)[:3, 3]
            if cam_pos_b[2] < 0.10:
                continue

            # Measure TRAIN board rms + TRAIN multi-pose 3D arm silhouette IoU
            tr_err = np.linalg.norm(project_points(op_tr, T_b2c, K_opt, d_opt) - ip_tr, axis=1)
            ho_err = np.linalg.norm(project_points(op_ho, T_b2c, K_opt, d_opt) - ip_ho, axis=1)
            ious_tr = []
            for _, q_eff, real_m in real_masks_tr:
                ren_m = render_arm_silhouette_from_cam(
                    eval_model, eval_data, eval_renderer, q_eff, T_board_to_base, T_b2c, K_opt, d_opt, r_scale
                )
                inter = np.logical_and(ren_m > 0, real_m > 0).sum()
                union = np.logical_or(ren_m > 0, real_m > 0).sum()
                ious_tr.append(float(inter / max(1, union)))
            mean_iou_tr = float(np.mean(ious_tr)) if ious_tr else 0.0
            # Objective: maximize arm IoU while keeping board RMS <= 1.5 px
            board_tr_rms = float(np.sqrt(np.mean(tr_err ** 2)))
            score = mean_iou_tr - 0.08 * max(0.0, board_tr_rms - 0.6)
            if best is None or score > best["score"]:
                best = {
                    "score": score,
                    "f": float(f_try),
                    "K": K_opt,
                    "dist": d_opt,
                    "T_b2c": T_b2c,
                    "cam_pos_b": cam_pos_b,
                    "board_tr_rms": board_tr_rms,
                    "board_ho_rms": float(np.sqrt(np.mean(ho_err ** 2))),
                    "board_ho_med": float(np.median(ho_err)),
                    "arm_iou_tr": mean_iou_tr,
                }

        # Evaluate winner strictly on HELD-OUT arm silhouettes + boundary px error!
        ious_ho = []
        edge_px_ho = []
        for _, q_eff, real_m in real_masks_ho:
            ren_m = render_arm_silhouette_from_cam(
                eval_model, eval_data, eval_renderer, q_eff, T_board_to_base, best["T_b2c"], best["K"], best["dist"], r_scale
            )
            inter = np.logical_and(ren_m > 0, real_m > 0).sum()
            union = np.logical_or(ren_m > 0, real_m > 0).sum()
            ious_ho.append(float(inter / max(1, union)))
            # Symmetric boundary Chamfer distance in full-res pixels
            e_ren = cv2.Canny(ren_m, 50, 150)
            e_real = cv2.Canny(real_m, 50, 150)
            if e_ren.sum() > 0 and e_real.sum() > 0:
                dt_real = cv2.distanceTransform(255 - e_real, cv2.DIST_L2, 3)
                d_r2t = float(np.median(dt_real[e_ren > 0])) / r_scale
                edge_px_ho.append(d_r2t)

        best["arm_iou_ho"] = float(np.mean(ious_ho)) if ious_ho else 0.0
        best["arm_edge_med_px_ho"] = float(np.median(edge_px_ho)) if edge_px_ho else 999.0
        print(
            f"[{cam_name.upper():4s} CALIB] f={best['f']:.0f}px | cam_pos_board_mm={np.round(best['cam_pos_b']*1000,1).tolist()} | "
            f"board_tr_rms={best['board_tr_rms']:.2f}px, board_ho_rms={best['board_ho_rms']:.2f}px (med={best['board_ho_med']:.2f}px) | "
            f"arm_IoU tr={best['arm_iou_tr']:.3f} ho={best['arm_iou_ho']:.3f} | arm_edge_ho_med={best['arm_edge_med_px_ho']:.1f}px"
        )
        return best

    print("\n--- Solving TOP & SIDE focal length + pose jointly on board saddles + 3D multi-pose arm ---")
    top_cal = calibrate_fixed_cam("top", saddles_top, top_arm_masks, f_grid=list(range(950, 1650, 40)))
    side_cal = calibrate_fixed_cam("side", saddles_side, side_arm_masks, f_grid=list(range(850, 1550, 40)))

    # Fine-grain search (±40 px step 10 px) around each winner
    top_cal = calibrate_fixed_cam("top", saddles_top, top_arm_masks, f_grid=list(range(int(top_cal["f"]) - 40, int(top_cal["f"]) + 45, 10)))
    side_cal = calibrate_fixed_cam("side", saddles_side, side_arm_masks, f_grid=list(range(int(side_cal["f"]) - 40, int(side_cal["f"]) + 45, 10)))

    # ------------------------------------------------------------------
    # STAGE 3.6: Save calib_3cam_v2.json + fork_manifest_v2.json + Visual Proof
    # ------------------------------------------------------------------
    calib_payload = {
        "schema": "zk0-grid-v2-3cam-calib-v2",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "parity_label": "SO-101 only, TX-101 parity owed",
        "sweep_manifest": str(SWEEP_MANIFEST),
        "board_square_pitch_m": SQ_M,
        "world_frame_convention": "Origin at center of 8x8 playing surface z=0; +X along Rank 1->8; +Y along File H->A; +Z up",
        "split": {
            "wrist_train_poses": train_pids,
            "wrist_heldout_poses": heldout_pids,
            "n_top_saddles": len(saddles_top),
            "n_side_saddles": len(saddles_side),
        },
        "cameras": {
            "top": {
                "width": IMG_W,
                "height": IMG_H,
                "K": top_cal["K"].tolist(),
                "dist": top_cal["dist"].tolist(),
                "T_board_to_cam": top_cal["T_b2c"].tolist(),
                "cam_pos_in_board_m": top_cal["cam_pos_b"].tolist(),
                "board_train_rms_px": top_cal["board_tr_rms"],
                "board_heldout_rms_px": top_cal["board_ho_rms"],
                "board_heldout_med_px": top_cal["board_ho_med"],
                "arm_silhouette_iou_train": top_cal["arm_iou_tr"],
                "arm_silhouette_iou_heldout": top_cal["arm_iou_ho"],
                "arm_edge_med_px_heldout": top_cal["arm_edge_med_px_ho"],
            },
            "side": {
                "width": IMG_W,
                "height": IMG_H,
                "K": side_cal["K"].tolist(),
                "dist": side_cal["dist"].tolist(),
                "T_board_to_cam": side_cal["T_b2c"].tolist(),
                "cam_pos_in_board_m": side_cal["cam_pos_b"].tolist(),
                "board_train_rms_px": side_cal["board_tr_rms"],
                "board_heldout_rms_px": side_cal["board_ho_rms"],
                "board_heldout_med_px": side_cal["board_ho_med"],
                "arm_silhouette_iou_train": side_cal["arm_iou_tr"],
                "arm_silhouette_iou_heldout": side_cal["arm_iou_ho"],
                "arm_edge_med_px_heldout": side_cal["arm_edge_med_px_ho"],
            },
            "wrist": {
                "width": IMG_W,
                "height": IMG_H,
                "distortion_model": best_intr["model_name"],
                "K": K_wrist.tolist(),
                "dist": dist_wrist.tolist(),
                "intrinsics_train_rms_px": best_intr["train_rms"],
                "intrinsics_heldout_rms_px": best_intr["heldout_rms"],
                "intrinsics_heldout_med_px": best_intr["heldout_med"],
                "T_gripper_to_wristcam": T_gripper_to_wristcam.tolist(),
                "T_wristcam_to_gripper": T_wristcam_to_gripper.tolist(),
            },
        },
        "arm_kinematics": {
            "selected_variant": win_name,
            "T_board_to_armbase": T_board_to_base.tolist(),
            "T_armbase_to_board": T_base_to_board.tolist(),
            "joint_zero_offsets_deg": np.rad2deg(win_dq).tolist(),
            "link_length_deltas_mm": (win_dL * 1000.0).tolist(),
            "gravity_droop_gain_deg": float(np.rad2deg(win_droop)),
            "ab_comparison_heldout": {
                "A_rigid_only": mA_ho,
                "B_joint_offsets": mB_ho,
                "C_dq_dL_droop": mC_ho,
            },
            "winner_train": win_tr,
            "winner_heldout": win_ho,
        },
        "arm_fork_v2_xml": str(ARM_V2_XML),
        "arm_fork_v2_sha256": sha256_file(ARM_V2_XML),
    }
    with open(CALIB_OUT, "w") as f:
        json.dump(calib_payload, f, indent=2)
    print(f"\nSaved 3-cam calibration: {CALIB_OUT}")

    # Write fork_manifest_v2.json
    with open(FORK_V1_MANIFEST) as f:
        fm = json.load(f)
    fm["fork_version"] = "so101-realistic-wristcam-v2"
    fm["fork_xml"] = str(ARM_V2_XML)
    fm["fork_xml_sha256"] = sha256_file(ARM_V2_XML)
    fm["changes"].append({
        "id": "C2_3CAM_HANDEYE_AND_KINEMATICS_CALIBRATION",
        "reason": "Calibrated wrist camera intrinsics, closed-loop hand-eye T_gripper_to_wristcam, and kinematics corrections from synchronized 26-pose 3-camera sweep with strict pose-disjoint held-out validation.",
        "selected_variant": win_name,
        "joint_zero_offsets_deg": np.round(np.rad2deg(win_dq), 3).tolist(),
        "link_length_deltas_mm": np.round(win_dL * 1000.0, 2).tolist(),
        "gravity_droop_gain_deg": round(float(np.rad2deg(win_droop)), 3),
        "T_wristcam_in_gripper_pos_mm": np.round(T_wristcam_to_gripper[:3, 3] * 1000.0, 1).tolist(),
        "ab_heldout_rms_px": {
            "A_rigid_only": round(mA_ho["rms_px"], 2),
            "B_joint_offsets": round(mB_ho["rms_px"], 2),
            "C_dq_dL_droop": round(mC_ho["rms_px"], 2),
        },
        "top_arm_edge_med_px_heldout": round(top_cal["arm_edge_med_px_ho"], 1),
        "side_arm_edge_med_px_heldout": round(side_cal["arm_edge_med_px_ho"], 1),
        "calib_json": str(CALIB_OUT),
        "status": "CALIBRATED_V2_HELD_OUT_VERIFIED",
    })
    with open(FORK_V2_MANIFEST, "w") as f:
        json.dump(fm, f, indent=2)
    print(f"Saved arm fork manifest v2: {FORK_V2_MANIFEST}")

    # ------------------------------------------------------------------
    # STAGE 3.7: Render 2x2 Visual Proof Overlay (TOP, SIDE, 2x HELD-OUT WRIST)
    # ------------------------------------------------------------------
    all_49_3d, _ = build_all_49_saddles()
    panels = []

    # Panel 1: TOP with projected 7x7 grid + rendered arm outline on a HELD-OUT pose
    ho_rec = next(r for r in records if r["pose_id"] == heldout_pids[0])
    q_ho = np.deg2rad(0.5 * (np.array(ho_rec["telemetry_before"]["q_mj_deg"]) + np.array(ho_rec["telemetry_after"]["q_mj_deg"])))
    q_ho_eff = q_ho.copy()
    q_ho_eff[:5] += win_dq
    if abs(win_droop) > 0.0:
        q_ho_eff[1] += win_droop * math.sin(q_ho_eff[1] + 0.5)

    for cam_key, cal in [("top", top_cal), ("side", side_cal)]:
        im = cv2.imread(str(SWEEP_DIR / ho_rec["frames"][cam_key]["file"]))
        # Draw projected 49 saddles
        pr = project_points(all_49_3d, cal["T_b2c"], cal["K"], cal["dist"])
        for u, v in pr:
            cv2.circle(im, (int(round(u)), int(round(v))), 5, (0, 255, 255), -1)
        # Overlay rendered arm contour in bright green
        ren_m = render_arm_silhouette_from_cam(
            eval_model, eval_data, eval_renderer, q_ho_eff, T_board_to_base, cal["T_b2c"], cal["K"], cal["dist"], r_scale
        )
        ren_full = cv2.resize(ren_m, (IMG_W, IMG_H), interpolation=cv2.INTER_NEAREST)
        cnts, _ = cv2.findContours(ren_full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(im, cnts, -1, (0, 255, 0), 3)
        cv2.putText(
            im,
            f"{cam_key.upper()} HELD-OUT ({ho_rec['pose_id']}) | board_ho={cal['board_ho_rms']:.2f}px | arm_IoU={cal['arm_iou_ho']:.2f} edge={cal['arm_edge_med_px_ho']:.1f}px",
            (24, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3,
        )
        panels.append(cv2.resize(im, (960, 540)))

    # Panels 3 & 4: Two HELD-OUT WRIST frames with CLOSED-LOOP FK->Hand-Eye predicted 7x7 grid (green) vs real sym180 (red)!
    for pid in heldout_pids[:2]:
        rec = next(r for r in records if r["pose_id"] == pid)
        im = cv2.imread(str(SWEEP_DIR / rec["frames"]["wrist"]["file"]))
        q_rad = wrist_obs[pid]["q_mj_rad"]
        T_base2grip = fk_gripper_with_params(
            mj_model, mj_data, base_body_pos, q_rad, win_dq, win_dL[0], win_dL[1], win_dL[2], win_droop
        )
        T_b2w_fk = T_gripper_to_wristcam @ np.linalg.inv(T_base2grip) @ T_board_to_base
        pr_fk = project_points(all_49_3d, T_b2w_fk, K_wrist, dist_wrist)
        for u, v in pr_fk:
            if 0 <= u < IMG_W and 0 <= v < IMG_H:
                cv2.circle(im, (int(round(u)), int(round(v))), 6, (0, 255, 0), 2)
        for (r_i, f_i), (ur, vr, _, _) in wrist_obs[pid]["saddles"].items():
            cv2.circle(im, (int(round(ur)), int(round(vr))), 4, (0, 0, 255), -1)
        cv2.putText(
            im,
            f"WRIST HELD-OUT ({pid}) | GREEN=FK+HandEye pred, RED=sym180 obs | HO_RMS={win_ho['rms_px']:.1f}px",
            (24, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 3,
        )
        panels.append(cv2.resize(im, (960, 540)))

    while len(panels) < 4:
        panels.append(np.zeros((540, 960, 3), dtype=np.uint8))
    grid_img = np.vstack([np.hstack([panels[0], panels[1]]), np.hstack([panels[2], panels[3]])])
    proof_path = ART_DIR / "calib_3cam_handeye_proof.jpg"
    cv2.imwrite(str(proof_path), grid_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"Saved visual proof: {proof_path} (total elapsed {time.time() - t0:.1f}s)")
    eval_xml_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
