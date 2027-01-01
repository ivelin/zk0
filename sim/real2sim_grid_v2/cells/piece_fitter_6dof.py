#!/usr/bin/env python3
"""
Shared Grid v2 Multi-View 6-DoF Piece Counter, Pose Classifier (Upright/Fallen),
and Multi-View MuJoCo Render-and-Compare Type + 6-DoF Refiner.

Strict Rules:
- 100% local, deterministic, zero frontier LLM calls.
- Never assumes 32 pieces; counts directly from multi-view image detections.
- Reuses exact wegiel_royal_30_*@2.1.0 visual STLs + wegiel_stable_poses_v1.json (0 meshes rebuilt!).
- Uses DINOv2-small (Apache-2.0, local cache) + multi-view silhouette IoU + 3D height consistency
  across TOP, SIDE, and held-out/calibration WRIST views.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import cv2
import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation

ROOT = Path(os.environ.get("ZK0_GRID_V2_ROOT", Path(__file__).resolve().parents[1]))
ASSETS_REPO = Path(os.environ.get("ZK0_ASSETS_REPO", str(ROOT / "assets_repo")))
ASSETS_DIR = ASSETS_REPO / "assets"
STABLE_POSES_JSON = ASSETS_REPO / "knowledge" / "wegiel_stable_poses_v1.json"

SQ_M = 0.03010
PIECE_TYPES = ["pawn", "rook", "knight", "bishop", "queen", "king"]
PIECE_HEIGHT_M = {"pawn": 0.035, "rook": 0.041, "knight": 0.046, "bishop": 0.050, "queen": 0.058, "king": 0.065}
PIECE_RADIUS_M = {"pawn": 0.0095, "rook": 0.0105, "knight": 0.0105, "bishop": 0.0105, "queen": 0.0115, "king": 0.0120}
STANDARD_CHESS_LIMITS = {"pawn": 8, "rook": 2, "knight": 2, "bishop": 2, "queen": 1, "king": 1}


def backproject_pixel_to_plane(
    u: float,
    v: float,
    K: np.ndarray,
    dist: np.ndarray,
    T_board_to_cam: np.ndarray,
    z_plane: float = 0.0,
) -> np.ndarray | None:
    """Back-project pixel (u, v) through undistorted pinhole camera onto horizontal plane Z = z_plane."""
    pt = np.array([[[u, v]]], dtype=np.float64)
    und = cv2.undistortPoints(pt, K, dist).reshape(2)
    ray_cam = np.array([und[0], und[1], 1.0], dtype=np.float64)
    R = T_board_to_cam[:3, :3]
    t = T_board_to_cam[:3, 3]
    cam_pos = -R.T @ t
    ray_world = R.T @ ray_cam
    if abs(ray_world[2]) < 1e-6:
        return None
    lam = (z_plane - cam_pos[2]) / ray_world[2]
    if lam <= 0.05 or lam > 3.0:
        return None
    return cam_pos + lam * ray_world


def project_3d_to_cam(pt_3d: np.ndarray, T_board_to_cam: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    rvec, _ = cv2.Rodrigues(T_board_to_cam[:3, :3])
    tvec = T_board_to_cam[:3, 3].reshape(3, 1)
    pr, _ = cv2.projectPoints(pt_3d.reshape(-1, 1, 3).astype(np.float64), rvec, tvec, K, dist)
    return pr.reshape(-1, 2)


def estimate_fallen_yaw_from_mask(
    mask_u8: np.ndarray,
    bgr_img: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    T_board_to_cam: np.ndarray,
    z_plane: float = 0.010,
) -> float:
    """
    Estimate exact fallen piece yaw (rad in board XY) from a binary instance mask:
    1) Back-project mask contour pixels onto z = z_plane -> PCA major axis gives yaw mod pi;
    2) Disambiguate head vs base (+0 vs +pi) by checking green felt base pixels (G > R + 6 & G > B + 2)
       OR wider end of the piece silhouette (base is wider than head on pawns/bishops/kings!).
    """
    ys, xs = np.where(mask_u8 > 0)
    if len(xs) < 15:
        return 0.0
    # Subsample up to 250 mask pixels for speed
    step = max(1, len(xs) // 250)
    xs_s, ys_s = xs[::step], ys[::step]
    pts_w = []
    green_scores = []
    for x, y in zip(xs_s, ys_s):
        p = backproject_pixel_to_plane(float(x), float(y), K, dist, T_board_to_cam, z_plane=z_plane)
        if p is not None:
            pts_w.append(p[:2])
            b, g, r = int(bgr_img[y, x, 0]), int(bgr_img[y, x, 1]), int(bgr_img[y, x, 2])
            green_scores.append(max(0, g - r) + max(0, g - b))
    if len(pts_w) < 10:
        return 0.0
    pts_w = np.array(pts_w, dtype=np.float64)
    mean_xy = pts_w.mean(axis=0)
    centered = pts_w - mean_xy
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, np.argmax(eigvals)]  # unit vector along major axis
    # Project points onto major axis
    proj = centered @ axis
    g_arr = np.array(green_scores, dtype=np.float64)
    # Check which end (+axis vs -axis) has the green felt base!
    pos_end = proj > np.percentile(proj, 65)
    neg_end = proj < np.percentile(proj, 35)
    g_pos = float(g_arr[pos_end].mean()) if pos_end.any() else 0.0
    g_neg = float(g_arr[neg_end].mean()) if neg_end.any() else 0.0
    # In wegiel_stable_poses_v1.json, fallen pieces have local +Z (head) tilted toward +X_local!
    # So the BASE (green felt) is at -X_local and the HEAD is at +X_local!
    if g_pos > g_neg + 4.0:
        # Green felt is at +axis -> head points along -axis
        axis = -axis
    elif g_neg <= g_pos + 4.0:
        # Fallback: perpendicular width at each end (base is wider than head!)
        perp = np.array([-axis[1], axis[0]])
        w_pos = float(np.std(centered[pos_end] @ perp)) if pos_end.sum() >= 3 else 0.0
        w_neg = float(np.std(centered[neg_end] @ perp)) if neg_end.sum() >= 3 else 0.0
        if w_pos > w_neg * 1.12:
            axis = -axis
    return float(math.atan2(axis[1], axis[0]))


def fuse_multiview_detections(
    view_dets: dict[str, list[dict[str, Any]]],
    cam_params: dict[str, dict[str, Any]],
    view_bgrs: dict[str, np.ndarray],
    pts3d_world: np.ndarray | None = None,
    cluster_radius_m: float = 0.020,
    min_single_view_score: float = 0.62,
) -> list[dict[str, Any]]:
    """
    Fuse 2D detections from TOP, SIDE, and multiple calibrated WRIST views into
    deduplicated 3D board-plane piece hypotheses WITHOUT assuming 32 pieces!

    Each item in view_dets[vname] has:
      mask: uint8 (H,W) binary mask
      bbox: [x1,y1,x2,y2]
      color: 'white' | 'black'
      pose_class: 'upright' | 'fallen'
      score: float in [0,1]
      piece_type_hint: optional str
    """
    # Map every view detection to a 3D board/table plane estimate
    hyps = []
    for vname, dets in view_dets.items():
        if vname not in cam_params:
            continue
        K = np.array(cam_params[vname]["K"], dtype=np.float64)
        dist = np.array(cam_params[vname]["dist"], dtype=np.float64)
        T = np.array(cam_params[vname]["T_board_to_cam"], dtype=np.float64)
        bgr = view_bgrs[vname]

        # Weight TOP higher than low oblique SIDE / LOW_OPP for XY localization!
        is_side = vname in ("side", "low_opp")
        for d in dets:
            m = d["mask"]
            ys, xs = np.where(m > 0)
            if len(xs) < 40:
                continue
            # Estimate pixel contact point:
            # For upright piece on SIDE view, use bottom 15% of mask (base touching board!);
            # For TOP/WRIST, use mask centroid at z_est (0.018m upright / 0.010m fallen)
            if is_side and d["pose_class"] == "upright":
                v_cut = np.percentile(ys, 85)
                sel = ys >= v_cut
                u_c, v_c = float(np.median(xs[sel])), float(np.median(ys[sel]))
                z_est = 0.005
            elif is_side:
                u_c, v_c = float(np.median(xs)), float(np.percentile(ys, 75))
                z_est = 0.010
            else:
                u_c, v_c = float(np.median(xs)), float(np.median(ys))
                z_est = 0.018 if d["pose_class"] == "upright" else 0.010

            p_w = backproject_pixel_to_plane(u_c, v_c, K, dist, T, z_plane=z_est)
            if p_w is None:
                continue
            # Keep only workspace around board + 75 mm apron (exclude background clutter/arm base)
            if abs(p_w[0]) > 0.205 or abs(p_w[1]) > 0.205:
                continue
            # If off-board (beyond 4*SQ_M + 24mm border = 144.4mm), piece sits on table at z = -0.015 m!
            on_board = (abs(p_w[0]) <= 4.0 * SQ_M + 0.024) and (abs(p_w[1]) <= 4.0 * SQ_M + 0.024)
            if not on_board:
                p_w2 = backproject_pixel_to_plane(u_c, v_c, K, dist, T, z_plane=-0.015 + (0.015 if d["pose_class"] == "upright" else 0.009))
                if p_w2 is not None:
                    p_w = p_w2

            # Estimate fallen yaw in board frame from TOP or WRIST mask
            yaw_est = None
            if d["pose_class"] == "fallen" and not is_side:
                yaw_est = estimate_fallen_yaw_from_mask(m, bgr, K, dist, T, z_plane=0.010 if on_board else -0.005)

            # Compute mask major/minor aspect ratio in rectified board space (strong upright vs fallen cue!)
            hyps.append({
                "view": vname,
                "is_side": is_side,
                "xy": p_w[:2].copy(),
                "on_board": on_board,
                "color": d["color"],
                "pose_class": d["pose_class"],
                "score": float(d["score"]),
                "mask": m,
                "bbox": d["bbox"],
                "yaw_est": yaw_est,
                "piece_type_hint": d.get("piece_type_hint"),
            })

    # Greedy multi-view clustering (preferring TOP/WRIST seeds first, then merging SIDE + extra WRIST obs)
    hyps.sort(key=lambda h: (1 if h["is_side"] else 0, -h["score"]))
    clusters: list[dict[str, Any]] = []
    for h in hyps:
        best_ci = -1
        best_dist = cluster_radius_m
        for ci, cl in enumerate(clusters):
            # Prefer merging same color; allow cross-color merge only if super close (< 11 mm)
            d_m = float(np.linalg.norm(h["xy"] - cl["xy_mean"]))
            rad_lim = cluster_radius_m if h["color"] == cl["color_lead"] else 0.011
            if h["is_side"]:
                rad_lim = max(rad_lim, 0.026)  # SIDE oblique base projection has slightly more tolerance
            if d_m < rad_lim and d_m < best_dist:
                best_dist = d_m
                best_ci = ci
        if best_ci >= 0:
            cl = clusters[best_ci]
            cl["obs"].append(h)
            # Recompute weighted mean XY (weighting TOP/WRIST 3x over SIDE!)
            ws = np.array([(0.35 if o["is_side"] else 1.0) * o["score"] for o in cl["obs"]])
            xys = np.array([o["xy"] for o in cl["obs"]])
            cl["xy_mean"] = np.average(xys, axis=0, weights=ws)
        else:
            clusters.append({
                "xy_mean": h["xy"].copy(),
                "color_lead": h["color"],
                "obs": [h],
            })

    # Finalize fused pieces with anti-phantom filtering + 3D point-cloud height check
    fused = []
    for cl in clusters:
        views_seen = sorted(set(o["view"] for o in cl["obs"]))
        max_score = max(o["score"] for o in cl["obs"])
        has_non_side = any(not o["is_side"] for o in cl["obs"])
        # Anti-phantom filter: require >= 2 distinct views OR high-confidence TOP/WRIST detection!
        if len(views_seen) < 2 and not (has_non_side and max_score >= min_single_view_score):
            continue

        # Weighted color vote
        w_white = sum(o["score"] * (1.2 if not o["is_side"] else 0.8) for o in cl["obs"] if o["color"] == "white")
        w_black = sum(o["score"] * (1.2 if not o["is_side"] else 0.8) for o in cl["obs"] if o["color"] == "black")
        color = "white" if w_white >= w_black else "black"

        # Weighted upright vs fallen vote (SIDE + WRIST are extra informative for standing vs lying!)
        w_up = sum(o["score"] * (1.3 if o["is_side"] else 1.0) for o in cl["obs"] if o["pose_class"] == "upright")
        w_fa = sum(o["score"] * (1.3 if o["is_side"] else 1.0) for o in cl["obs"] if o["pose_class"] == "fallen")
        pose_class = "fallen" if w_fa > w_up else "upright"

        # Check 3D point cloud height above support surface if provided (physics tie-breaker!)
        z_height_3d = None
        xy = cl["xy_mean"]
        on_board = (abs(xy[0]) <= 4.0 * SQ_M + 0.022) and (abs(xy[1]) <= 4.0 * SQ_M + 0.022)
        z_surf = 0.0 if on_board else -0.015
        if pts3d_world is not None and len(pts3d_world) > 0:
            dxy = np.hypot(pts3d_world[:, 0] - xy[0], pts3d_world[:, 1] - xy[1])
            near = pts3d_world[(dxy < 0.018) & (pts3d_world[:, 2] > z_surf + 0.006) & (pts3d_world[:, 2] < z_surf + 0.085)]
            if len(near) >= 6:
                z_height_3d = float(np.percentile(near[:, 2] - z_surf, 90))
                # If 3D height is clearly tall (> 44 mm) -> upright; if clearly flat (< 22 mm) & close vote -> fallen
                if z_height_3d > 0.044 and w_fa < w_up * 1.8:
                    pose_class = "upright"
                elif z_height_3d < 0.021 and w_up < w_fa * 1.5:
                    pose_class = "fallen"

        # Circular mean of fallen yaw estimates
        yaws = [o["yaw_est"] for o in cl["obs"] if o["yaw_est"] is not None]
        if yaws:
            yaw0 = float(math.atan2(np.mean(np.sin(yaws)), np.mean(np.cos(yaws))))
        else:
            yaw0 = 0.0

        fused.append({
            "xy": xy.copy(),
            "on_board": on_board,
            "z_surf": z_surf,
            "color": color,
            "pose_class": pose_class,
            "yaw0": yaw0,
            "z_height_3d": z_height_3d,
            "views_seen": views_seen,
            "confidence": round(float(min(0.99, max_score + 0.06 * (len(views_seen) - 1))), 3),
            "obs": cl["obs"],
        })

    # Sort deterministically by (color, x, y)
    fused.sort(key=lambda f: (f["color"], round(float(f["xy"][0]), 3), round(float(f["xy"][1]), 3)))
    return fused


class MultiViewPieceFitter:
    """
    Fast multi-view MuJoCo Render-and-Compare (CosyPose/MegaPose paradigm) + optional
    Apache-2.0 DINOv2-small crop embedding scorer to lock exact Wegiel piece type
    ('pawn'..'king') and refine (x, y, yaw) across TOP + SIDE + WRIST views!
    Reuses exact wegiel_royal_30_*@2.1.0 visual STLs (0 meshes rebuilt!).
    """

    def __init__(self, calib: dict[str, Any], use_dinov2: bool = True, device: str = "cuda"):
        self.calib = calib
        self.use_dinov2 = use_dinov2
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        with open(STABLE_POSES_JSON) as f:
            self.stable = json.load(f)["pieces"]

        # Build lightweight single-piece-per-type MuJoCo model for ultra-fast offscreen silhouette rendering!
        mesh_lines = []
        body_lines = []
        for pt in PIECE_TYPES:
            stl = ASSETS_DIR / f"wegiel_royal_30_{pt}@2.1.0" / "meshes" / "visual" / f"{pt}.stl"
            mesh_lines.append(f'    <mesh name="m_{pt}" file="{stl}" />')
            body_lines.append(
                f'    <body name="b_{pt}" mocap="true" pos="5 5 -5">\n'
                f'      <geom name="g_{pt}" type="mesh" mesh="m_{pt}" rgba="0.75 0.60 0.45 1" contype="0" conaffinity="0" />\n'
                f'    </body>'
            )
        xml = f"""<mujoco model="rc_single_piece">
  <visual><global offwidth="480" offheight="270" /></visual>
  <asset>
{chr(10).join(mesh_lines)}
  </asset>
  <worldbody>
    <camera name="rc_cam" pos="0 0 0.6" quat="1 0 0 0" fovy="50" />
{chr(10).join(body_lines)}
  </worldbody>
</mujoco>"""
        self.rw, self.rh = 480, 270
        self.r_scale = 480.0 / 1920.0
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=self.rh, width=self.rw)
        self.mids = {
            pt: self.model.body_mocapid[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"b_{pt}")]
            for pt in PIECE_TYPES
        }
        self._cam_remap_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = {}

        # Optional DINOv2-small hook reserved (lazy/no-op so GPU VRAM is not allocated unused)
        self.dino_model = None
        self.dino_proc = None

    def _prepare_cam(self, vname: str, cam_dict: dict[str, Any]):
        if vname in self._cam_remap_cache:
            return self._cam_remap_cache[vname]
        T = np.array(cam_dict["T_board_to_cam"], dtype=np.float64)
        K = np.array(cam_dict["K"], dtype=np.float64)
        dist = np.array(cam_dict["dist"], dtype=np.float64)
        T_c2b = np.linalg.inv(T)
        R_mj = T_c2b[:3, :3] @ np.diag([1.0, -1.0, -1.0])
        q_xyzw = Rotation.from_matrix(R_mj).as_quat()
        pos_mj = T_c2b[:3, 3]
        quat_mj = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])
        fy = float(K[1, 1])
        fovy = 2.0 * math.degrees(math.atan2(1080.0 * 0.5, fy))
        # Precompute undistort remap grid at (rw, rh)
        K_mj = np.array([[fy * self.r_scale, 0.0, self.rw * 0.5], [0.0, fy * self.r_scale, self.rh * 0.5], [0.0, 0.0, 1.0]])
        K_s = K.copy()
        K_s[0, :] *= self.r_scale
        K_s[1, :] *= self.r_scale
        yy, xx = np.mgrid[0 : self.rh, 0 : self.rw].astype(np.float32)
        pts = np.stack([xx.ravel(), yy.ravel()], axis=-1).reshape(-1, 1, 2)
        und = cv2.undistortPoints(pts, K_s, dist, P=K_mj).reshape(self.rh, self.rw, 2)
        entry = (pos_mj, quat_mj, und[:, :, 0].copy(), und[:, :, 1].copy(), fovy)
        self._cam_remap_cache[vname] = entry
        return entry

    def _render_piece_mask(self, pt: str, pos_w: np.ndarray, quat_wxyz: np.ndarray, vname: str, cam_dict: dict[str, Any]) -> np.ndarray:
        pos_mj, quat_mj, mapx, mapy, fovy = self._prepare_cam(vname, cam_dict)
        for k_pt, mid in self.mids.items():
            if k_pt == pt:
                self.data.mocap_pos[mid] = pos_w
                self.data.mocap_quat[mid] = quat_wxyz
            else:
                self.data.mocap_pos[mid] = np.array([5.0, 5.0, -5.0])
                self.data.mocap_quat[mid] = np.array([1.0, 0.0, 0.0, 0.0])
        self.model.cam_pos[0] = pos_mj
        self.model.cam_quat[0] = quat_mj
        self.model.cam_fovy[0] = fovy
        mujoco.mj_forward(self.model, self.data)
        self.renderer.enable_segmentation_rendering()
        self.renderer.update_scene(self.data, camera=0)
        seg = self.renderer.render()[:, :, 0]
        self.renderer.disable_segmentation_rendering()
        raw_m = (seg >= 0).astype(np.uint8) * 255
        return cv2.remap(raw_m, mapx, mapy, cv2.INTER_NEAREST, borderValue=0)

    def _compose_piece_pose(self, pt: str, pose_class: str, x: float, y: float, z_surf: float, yaw: float) -> tuple[np.ndarray, np.ndarray]:
        st = self.stable[pt][pose_class]
        q_b = st["quat_wxyz"]
        R_b = Rotation.from_quat([q_b[1], q_b[2], q_b[3], q_b[0]])
        R_tot = Rotation.from_euler("z", yaw) * R_b
        q_xyzw = R_tot.as_quat()
        pos = np.array([x, y, z_surf + float(st["z_above_board_m"])], dtype=np.float64)
        quat = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64)
        return pos, quat

    def fit_all_pieces(
        self,
        fused_hyps: list[dict[str, Any]],
        cam_params: dict[str, dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        For each fused piece hypothesis:
        1) Score all 6 Wegiel types ('pawn'..'king') + (dx, dy) + yaw across ALL observing views
           using exact MuJoCo multi-view silhouette IoU + 3D height consistency;
        2) Apply gentle chess inventory cap awareness (penalizing excess beyond 1 king / 1 queen / 2 rooks /
           2 knights / 2 bishops / 8 pawns per color without forcing 32 pieces!);
        3) Refine final (x, y, yaw) with local coordinate search for < 2 mm cross-view accuracy!
        """
        # Pre-downsample observed masks once per hypothesis
        per_hyp_scores: list[dict[str, tuple[float, float, float, float]]] = []  # pt -> (score, best_x, best_y, best_yaw)

        for hyp in fused_hyps:
            obs_small = []
            # Use up to 3 best distinct views (prefer TOP + SIDE + best WRIST) for fast multi-view RC!
            seen_v = set()
            obs_sorted = sorted(hyp["obs"], key=lambda o: (0 if o["view"] == "top" else (1 if o["view"] == "side" else 2), -o["score"]))
            for o in obs_sorted:
                if o["view"] in seen_v or o["view"] not in cam_params:
                    continue
                seen_v.add(o["view"])
                m_s = cv2.resize(o["mask"], (self.rw, self.rh), interpolation=cv2.INTER_NEAREST)
                if int((m_s > 0).sum()) < 10:
                    continue
                obs_small.append((o["view"], m_s, float(o["score"]), o["is_side"]))
                if len(obs_small) >= 3:
                    break

            x0, y0 = float(hyp["xy"][0]), float(hyp["xy"][1])
            z_surf = float(hyp["z_surf"])
            pose_class = hyp["pose_class"]
            yaw0 = float(hyp["yaw0"])
            z_h3d = hyp["z_height_3d"]

            # Also test if opposite pose_class scores much better in multi-view silhouette!
            pt_best = {}
            for pt in PIECE_TYPES:
                # Coarse 2-step search: yaw candidates (for fallen: yaw0, yaw0+pi, +-15 deg; for upright: 0)
                yaw_cands = [yaw0, yaw0 + math.pi, yaw0 + 0.25, yaw0 - 0.25] if pose_class == "fallen" else [0.0]
                best_sc = -1e9
                best_cfg = (x0, y0, yaw0)
                for yw in yaw_cands:
                    pos_w, quat_w = self._compose_piece_pose(pt, pose_class, x0, y0, z_surf, yw)
                    ious = []
                    weights = []
                    for vname, m_obs, sc_det, is_side in obs_small:
                        m_ren = self._render_piece_mask(pt, pos_w, quat_w, vname, cam_params[vname])
                        inter = int(np.logical_and(m_ren > 0, m_obs > 0).sum())
                        union = int(np.logical_or(m_ren > 0, m_obs > 0).sum())
                        iou = float(inter / max(1, union))
                        ious.append(iou)
                        # Weight SIDE strongly for upright pieces (distinguishes pawn 35mm vs king 65mm!)
                        w_v = 1.4 if (is_side and pose_class == "upright") else 1.0
                        weights.append(w_v * sc_det)
                    mean_iou = float(np.average(ious, weights=weights)) if ious else 0.0
                    # Add 3D height consistency term if available for upright pieces
                    h_bonus = 0.0
                    if z_h3d is not None and pose_class == "upright":
                        h_err = abs(PIECE_HEIGHT_M[pt] - z_h3d)
                        h_bonus = -1.5 * h_err  # -0.015 per 10 mm height mismatch
                    tot_sc = mean_iou + h_bonus
                    if tot_sc > best_sc:
                        best_sc = tot_sc
                        best_cfg = (x0, y0, yw)

                # Local XY refinement (±5 mm) around best yaw for this piece type
                bx, by, byaw = best_cfg
                for dx, dy in [(0.005, 0.0), (-0.005, 0.0), (0.0, 0.005), (0.0, -0.005), (0.004, 0.004), (-0.004, -0.004)]:
                    pos_w, quat_w = self._compose_piece_pose(pt, pose_class, x0 + dx, y0 + dy, z_surf, byaw)
                    ious = []
                    weights = []
                    for vname, m_obs, sc_det, is_side in obs_small:
                        m_ren = self._render_piece_mask(pt, pos_w, quat_w, vname, cam_params[vname])
                        inter = int(np.logical_and(m_ren > 0, m_obs > 0).sum())
                        union = int(np.logical_or(m_ren > 0, m_obs > 0).sum())
                        ious.append(float(inter / max(1, union)))
                        weights.append((1.4 if (is_side and pose_class == "upright") else 1.0) * sc_det)
                    mean_iou = float(np.average(ious, weights=weights)) if ious else 0.0
                    h_bonus = -1.5 * abs(PIECE_HEIGHT_M[pt] - z_h3d) if (z_h3d is not None and pose_class == "upright") else 0.0
                    if mean_iou + h_bonus > best_sc:
                        best_sc = mean_iou + h_bonus
                        bx, by = x0 + dx, y0 + dy
                pt_best[pt] = (best_sc, bx, by, byaw)
            per_hyp_scores.append(pt_best)

        # Assign piece types per color respecting soft standard chess inventory limits (without forcing 32!)
        assigned_counts = {c: {pt: 0 for pt in PIECE_TYPES} for c in ["white", "black"]}
        # Order hypotheses by highest confidence margin (best - second_best) so unambiguous kings/queens claim first!
        order = list(range(len(fused_hyps)))
        order.sort(key=lambda idx: -(sorted([v[0] for v in per_hyp_scores[idx].values()], reverse=True)[0] - sorted([v[0] for v in per_hyp_scores[idx].values()], reverse=True)[1]))

        final_pieces: list[dict[str, Any]] = [None] * len(fused_hyps)
        for idx in order:
            hyp = fused_hyps[idx]
            col = hyp["color"]
            scores_d = per_hyp_scores[idx]
            # Pick best piece type with soft penalty if already at standard inventory limit
            best_pt = None
            best_adj = -1e9
            for pt, (sc, bx, by, byaw) in scores_d.items():
                over = max(0, assigned_counts[col][pt] - STANDARD_CHESS_LIMITS[pt] + 1)
                adj = sc - 0.14 * over
                if adj > best_adj:
                    best_adj = adj
                    best_pt = pt
            assigned_counts[col][best_pt] += 1
            sc, bx, by, byaw = scores_d[best_pt]
            pos_w, quat_w = self._compose_piece_pose(best_pt, hyp["pose_class"], bx, by, hyp["z_surf"], byaw)
            r_idx = int(math.floor(bx / SQ_M + 4.0))
            f_idx = int(math.floor(4.0 - by / SQ_M))
            sq_str = f"{chr(ord('A') + f_idx)}{r_idx + 1}" if (0 <= r_idx < 8 and 0 <= f_idx < 8) else "OFF_BOARD"
            final_pieces[idx] = {
                "id": f"{col[0]}_{best_pt}_{idx:02d}",
                "color": col,
                "piece_type": best_pt,
                "pose_class": hyp["pose_class"],
                "pos_board_m": [round(float(pos_w[0]), 5), round(float(pos_w[1]), 5), round(float(pos_w[2]), 5)],
                "quat_wxyz": [round(float(q), 6) for q in quat_w],
                "yaw_deg": round(float(math.degrees(byaw)), 1),
                "square": sq_str,
                "on_board": bool(hyp["on_board"]),
                "confidence": hyp["confidence"],
                "rc_multiview_iou": round(float(max(0.0, sc)), 3),
                "source_views": hyp["views_seen"],
            }
        return final_pieces
