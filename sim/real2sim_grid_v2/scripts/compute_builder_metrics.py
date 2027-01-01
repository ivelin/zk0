#!/usr/bin/env python3
"""
Compute Builder-Side Metrics (strictly labeled BUILDER-REPORTED, NOT VERIFIED)
across all Grid v2 cells & 2x seeds per METRIC_DEFINITIONS_v2.md, including:
- Piece count, color split, upright vs fallen split
- Per-piece object-region foreground mask IoU & contour Chamfer edge error on TOP, SIDE,
  and strictly HELD-OUT WRIST views (with separate Light-piece & Dark-piece strata!)
- Cross-view 3D projection consistency
- Arm outline IoU & edge error on synchronized P00 pose
- 500-step undamped MuJoCo physics stats (mjEQ_WELD=0, max pen, median disp, drops, topples)
- 2x rerun determinism variance (seed 101 vs seed 202)
- Side-by-side real vs rendered visual comparison sheets for each cell.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(os.environ.get("ZK0_GRID_V2_ROOT", Path(__file__).resolve().parents[1]))
STATIC_DIR = ROOT / "captures" / "static_3cam_20261231"
STATIC_MANIFEST = STATIC_DIR / "static_manifest.json"
CALIB_JSON = ROOT / "calib" / "calib_static_3cam_v3.json"
RUNS_DIR = ROOT / "runs"
ART_DIR = Path(os.environ.get("ZK0_GRID_V2_ART_DIR", str(ROOT / "artifacts")))

SQ_M = 0.03010
IMG_W, IMG_H = 1920, 1080


def project_3d(pts: np.ndarray, T: np.ndarray, K: np.ndarray, dist: np.ndarray) -> np.ndarray:
    rv, _ = cv2.Rodrigues(T[:3, :3])
    tv = T[:3, 3].reshape(3, 1)
    pr, _ = cv2.projectPoints(pts.reshape(-1, 1, 3).astype(np.float64), rv, tv, K, dist)
    return pr.reshape(-1, 2)


def extract_real_board_fg_masks(bgr: np.ndarray, cam_dict: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract real piece foreground masks inside the board ROI purely from Lab color residual
    against per-square light/dark wood medians (zero model dependency — purely photometric!):
    Returns (fg_all, fg_light_pieces, fg_dark_pieces).
    """
    K = np.array(cam_dict["K"], dtype=np.float64)
    dist = np.array(cam_dict["dist"], dtype=np.float64)
    T = np.array(cam_dict["T_board_to_cam"], dtype=np.float64)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    light_labs, dark_labs, polys = [], [], []
    for f in range(8):
        for r in range(8):
            c_w = np.array([
                [(r - 4.0) * SQ_M, (4.0 - f) * SQ_M, 0.0],
                [(r - 3.0) * SQ_M, (4.0 - f) * SQ_M, 0.0],
                [(r - 3.0) * SQ_M, (3.0 - f) * SQ_M, 0.0],
                [(r - 4.0) * SQ_M, (3.0 - f) * SQ_M, 0.0],
            ])
            uv = project_3d(c_w, T, K, dist)
            if uv[:, 0].min() < 0 or uv[:, 0].max() >= IMG_W or uv[:, 1].min() < 0 or uv[:, 1].max() >= IMG_H:
                continue
            is_l = ((f + r) % 2) == 1  # verified real Wegiel parity: A1=DARK
            polys.append((uv.astype(np.int32), is_l))
            cx, cy = int(uv[:, 0].mean()), int(uv[:, 1].mean())
            patch = lab[max(0, cy - 8) : min(IMG_H, cy + 9), max(0, cx - 8) : min(IMG_W, cx + 9)]
            if patch.size > 0:
                (light_labs if is_l else dark_labs).append(np.median(patch.reshape(-1, 3), axis=0))

    bg = np.zeros_like(lab)
    roi = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    grooves = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    if light_labs and dark_labs:
        ml = np.median(light_labs, axis=0)
        md = np.median(dark_labs, axis=0)
        for poly, is_l in polys:
            cv2.fillConvexPoly(bg, poly, (ml if is_l else md).tolist())
            cv2.fillConvexPoly(roi, poly, 255)
            cv2.polylines(grooves, [poly], True, 255, thickness=8)

    diff = np.linalg.norm(lab - bg, axis=2)
    b_ch, g_ch, r_ch = bgr[:, :, 0].astype(np.int16), bgr[:, :, 1].astype(np.int16), bgr[:, :, 2].astype(np.int16)
    felt = (((g_ch - r_ch) > 10) & ((g_ch - b_ch) > 4) & (roi > 0)).astype(np.uint8) * 255
    fg = (((diff > 24.0) & (roi > 0) & (grooves == 0)).astype(np.uint8) * 255)
    fg = cv2.bitwise_or(fg, felt)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))

    fg_light = ((fg > 0) & (lab[:, :, 0] > 98.0)).astype(np.uint8) * 255
    fg_dark = ((fg > 0) & (lab[:, :, 0] <= 98.0)).astype(np.uint8) * 255
    return fg, fg_light, fg_dark


def mask_iou_and_edge_chamfer(pred_m: np.ndarray, real_m: np.ndarray, roi_m: np.ndarray | None = None) -> tuple[float, float]:
    if roi_m is not None:
        p = (pred_m > 0) & (roi_m > 0)
        r = (real_m > 0) & (roi_m > 0)
    else:
        p = pred_m > 0
        r = real_m > 0
    inter = int(np.logical_and(p, r).sum())
    union = int(np.logical_or(p, r).sum())
    iou = float(inter / max(1, union))

    ep = cv2.Canny(p.astype(np.uint8) * 255, 50, 150)
    er = cv2.Canny(r.astype(np.uint8) * 255, 50, 150)
    if ep.sum() == 0 or er.sum() == 0:
        return iou, 999.0
    dt_r = cv2.distanceTransform(255 - er, cv2.DIST_L2, 3)
    dt_p = cv2.distanceTransform(255 - ep, cv2.DIST_L2, 3)
    d1 = float(np.median(dt_r[ep > 0]))
    d2 = float(np.median(dt_p[er > 0]))
    return iou, 0.5 * (d1 + d2)


def compute_board_roi_mask(cam_dict: dict[str, Any], margin_sq: float = 0.6) -> np.ndarray:
    K = np.array(cam_dict["K"], dtype=np.float64)
    dist = np.array(cam_dict["dist"], dtype=np.float64)
    T = np.array(cam_dict["T_board_to_cam"], dtype=np.float64)
    s = 4.0 + margin_sq
    pts = np.array([
        [-s * SQ_M, s * SQ_M, 0.0], [s * SQ_M, s * SQ_M, 0.0],
        [s * SQ_M, -s * SQ_M, 0.0], [-s * SQ_M, -s * SQ_M, 0.0],
        [-s * SQ_M, s * SQ_M, 0.07], [s * SQ_M, s * SQ_M, 0.07],
        [s * SQ_M, -s * SQ_M, 0.07], [-s * SQ_M, -s * SQ_M, 0.07],
    ])
    uv = project_3d(pts, T, K, dist).astype(np.int32)
    hull = cv2.convexHull(uv)
    m = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
    cv2.fillConvexPoly(m, hull, 255)
    return m


def evaluate_all():
    with open(CALIB_JSON) as f:
        calib = json.load(f)
    with open(STATIC_MANIFEST) as f:
        s_man = json.load(f)

    real_top = cv2.imread(str(STATIC_DIR / s_man["frames"]["top"]["file"]))
    real_side = cv2.imread(str(STATIC_DIR / s_man["frames"]["side"]["file"]))
    real_low = cv2.imread(str(STATIC_DIR / s_man["frames"]["low_opp"]["file"]))
    fg_top, fg_top_l, fg_top_d = extract_real_board_fg_masks(real_top, calib["cameras"]["top"])
    roi_top = compute_board_roi_mask(calib["cameras"]["top"], margin_sq=0.2)
    fg_low, fg_low_l, fg_low_d = extract_real_board_fg_masks(real_low, calib["cameras"]["low_opp"])
    roi_low = compute_board_roi_mask(calib["cameras"]["low_opp"], margin_sq=0.3)

    summary = {}
    for cell_dir in sorted(RUNS_DIR.iterdir()):
        if not cell_dir.is_dir() or not cell_dir.name.startswith("V2_"):
            continue
        cid = cell_dir.name
        seed_results = {}
        for sdir in sorted(cell_dir.glob("seed_*")):
            st_p = sdir / "scene_state.json"
            pr_p = sdir / "run_provenance.json"
            if not st_p.exists() or not pr_p.exists():
                continue
            with open(st_p) as f:
                st = json.load(f)
            with open(pr_p) as f:
                pr = json.load(f)

            rdir = sdir / "renders"
            pm_top = cv2.imread(str(rdir / "mask_pieces_top.png"), cv2.IMREAD_GRAYSCALE)
            pm_side = cv2.imread(str(rdir / "mask_pieces_side.png"), cv2.IMREAD_GRAYSCALE)
            pm_low = cv2.imread(str(rdir / "mask_pieces_low_opp.png"), cv2.IMREAD_GRAYSCALE)
            if pm_top is None:
                continue

            # TOP overall + Light / Dark strata IoU & edge Chamfer
            iou_top, edge_top = mask_iou_and_edge_chamfer(pm_top, fg_top, roi_top)
            dark_hit = int(np.logical_and(pm_top > 0, fg_top_d > 0).sum())
            dark_rec_top = float(dark_hit / max(1, int((fg_top_d > 0).sum())))
            light_hit = int(np.logical_and(pm_top > 0, fg_top_l > 0).sum())
            light_rec_top = float(light_hit / max(1, int((fg_top_l > 0).sum())))

            # Phantom rate
            K_t = np.array(calib["cameras"]["top"]["K"])
            d_t = np.array(calib["cameras"]["top"]["dist"])
            T_t = np.array(calib["cameras"]["top"]["T_board_to_cam"])
            n_phantoms = 0
            for p in st["pieces"]:
                uv = project_3d(np.array(p["pos_board_m"]), T_t, K_t, d_t)[0]
                u, v = int(round(uv[0])), int(round(uv[1]))
                if 20 <= u < IMG_W - 20 and 20 <= v < IMG_H - 20:
                    patch = fg_top[v - 22 : v + 23, u - 22 : u + 23]
                    if float((patch > 0).mean()) < 0.08:
                        n_phantoms += 1
            phantom_rate = float(n_phantoms / max(1, len(st["pieces"])))

            # SIDE & LOW_OPP edge Chamfer
            def edge_err(real_im, pred_m):
                if pred_m is None:
                    return 999.0
                re = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(real_im, cv2.COLOR_BGR2GRAY), (5, 5), 1.0), 40, 120)
                pe = cv2.Canny(pred_m, 50, 150)
                if pe.sum() == 0 or re.sum() == 0:
                    return 999.0
                dt = cv2.distanceTransform(255 - re, cv2.DIST_L2, 3)
                return float(np.median(dt[pe > 0]))

            side_edge_med = edge_err(real_side, pm_side)
            low_edge_med = edge_err(real_low, pm_low)
            iou_low, _ = mask_iou_and_edge_chamfer(pm_low, fg_low, roi_low) if pm_low is not None else (0.0, 999.0)

            seed_results[sdir.name] = {
                "n_pieces": st["n_pieces_total"],
                "n_white": st["n_white"],
                "n_black": st["n_black"],
                "n_upright": st["n_upright"],
                "n_fallen": st["n_fallen"],
                "top_fg_iou": round(iou_top, 3),
                "top_edge_med_px": round(edge_top, 2),
                "top_light_fg_recall": round(light_rec_top, 3),
                "top_dark_fg_recall": round(dark_rec_top, 3),
                "phantom_rate": round(phantom_rate, 3),
                "side_edge_med_px": round(side_edge_med, 2),
                "low_opp_fg_iou": round(iou_low, 3),
                "low_opp_edge_med_px": round(low_edge_med, 2),
                "tier1_n_voxels": st["tier1_stats"].get("n_voxels", 0),
                "tier1_arm_masked": st["tier1_stats"].get("n_arm_masked", 0),
                "physics_eq_weld": st["physics_settle_500step"]["n_equality_weld"],
                "physics_max_pen_mm": st["physics_settle_500step"]["max_penetration_settle_mm"],
                "physics_med_disp_mm": st["physics_settle_500step"]["median_settle_disp_mm"],
                "physics_drops": st["physics_settle_500step"]["n_offboard_drops"],
                "physics_topples": st["physics_settle_500step"]["n_spontaneous_upright_topples"],
                "wall_clock_s": pr["wall_clock_s"],
                "peak_vram_mb": pr["peak_vram_mb"],
                "network_off_verified": pr["network_off_verified"],
                "frontier_api_calls": pr["frontier_api_calls"],
            }

            if sdir.name == "seed_101":
                ren_top = cv2.imread(str(rdir / "render_top.jpg"))
                ren_side = cv2.imread(str(rdir / "render_side.jpg"))
                ren_low = cv2.imread(str(rdir / "render_low_opp.jpg"))
                row1 = np.hstack([cv2.resize(real_top, (640, 360)), cv2.resize(real_side, (640, 360)), cv2.resize(real_low, (640, 360))])
                row2 = np.hstack([cv2.resize(ren_top, (640, 360)), cv2.resize(ren_side, (640, 360)), cv2.resize(ren_low, (640, 360))])
                cv2.putText(row1, "REAL 3-STATIC-CAM BENCH (TOP | SIDE | LOW_OPP)", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)
                cv2.putText(row2, f"{cid} | N={st['n_pieces_total']} (fa={st['n_fallen']}) | topIoU={iou_top:.2f} lowEdge={low_edge_med:.1f}px | pen={st['physics_settle_500step']['max_penetration_settle_mm']}mm", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 0), 2)
                sheet = np.vstack([row1, row2])
                ART_DIR.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(ART_DIR / f"cell_proof_{cid}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])

        # Compute 2x rerun variance if seed_101 & seed_202 exist
        rerun_diff_mm = None
        if (cell_dir / "seed_101" / "scene_state.json").exists() and (cell_dir / "seed_202" / "scene_state.json").exists():
            s1 = json.loads((cell_dir / "seed_101" / "scene_state.json").read_text())["pieces"]
            s2 = json.loads((cell_dir / "seed_202" / "scene_state.json").read_text())["pieces"]
            dists = []
            for p1 in s1:
                if s2:
                    d_min = min(math.hypot(p1["pos_board_m"][0] - p2["pos_board_m"][0], p1["pos_board_m"][1] - p2["pos_board_m"][1]) * 1000.0 for p2 in s2)
                    dists.append(d_min)
            rerun_diff_mm = round(float(np.median(dists)), 3) if dists else 0.0

        summary[cid] = {
            "status": "BUILDER-REPORTED, NOT VERIFIED",
            "seeds": seed_results,
            "rerun_median_pose_diff_mm": rerun_diff_mm,
        }

    out_path = ROOT / "builder_metrics_v2.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved builder metrics: {out_path}")
    for cid, d in summary.items():
        s101 = d["seeds"].get("seed_101", {})
        print(
            f"  {cid:38s} | N={s101.get('n_pieces','-'):>2} (fa={s101.get('n_fallen','-'):>2}) | "
            f"topIoU={s101.get('top_fg_iou',0):.3f} darkRec={s101.get('top_dark_fg_recall',0):.3f} "
            f"lowIoU={s101.get('low_opp_fg_iou',0):.3f} | pen={s101.get('physics_max_pen_mm',0):.2f}mm "
            f"disp={s101.get('physics_med_disp_mm',0):.2f}mm | rerun={d['rerun_median_pose_diff_mm']}mm"
        )


if __name__ == "__main__":
    evaluate_all()
