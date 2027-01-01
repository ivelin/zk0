#!/usr/bin/env python3
"""Task-Agnostic Hybrid 2D-Fast-Path + Doubt-Threshold -> 3D Spatial Visual Clearance Gate.

Scope: SO-101 only, TX-101 parity owed.

Implements the unanimous 3-seat blind expert panel specification:
  1. Two-Scale 1:1 Native Cropping (`crop_native_workspace_roi` with adjusted `K_crop`,
     `crop_native_target_window` 560x560 native 1:1 — zero whole-room downscaling).
  2. Four Physics Self-Consistency Laws (Known-Size +/-18%, Known-Position <=25 px /
     levelness |v_L - v_R| <= 15 px, Multi-View Agreement <= 8 mm, Strict Progress <= 0.75).
  3. FK-First Dual-Camera Non-Target Corridor Check (TOP + SIDE 1080p, zero `absdiff`
     jaw-tip hunting; checks target pocket + non-target intrusion + TOP occlusion).
  4. Inverted Burden-of-Proof Doubt Threshold (`evaluate_hybrid_2d_3d_gate`):
     - Fast 2D path (< 15 ms CPU) is allowed ONLY in high-altitude free space (`z_m > z_safe_m`)
       or verified zero-clutter scenes matching a fresh 3D Sim-Twin hash when ALL doubt checks clear.
     - ANY doubt trigger — OR any descent <= `z_safe_m`, clutter, occlusion, or unhashed scene —
       latches `0 deg/s` stationary hold (`HOLD_0_DPS_FOR_3D`), invokes the 3D Spatial Stage,
       and applies panel speed tiering (`<= 5 deg/s`, `<= 3 deg/s`, or `0 deg/s` First Responder halt).
  5. Fail-Closed Veto-Only VLM Safety Critic Parser (`parse_vlm_safety_veto`).

TOOL_SELECTION_WAIVER: Pure geometric FK-corridor projection, 4-law physics invariant verifier,
and dual-camera pixel-change occlusion check (paired with Apache-2.0 SAM 2.1 + DA3/MapAnything-Apache
in `ooda/spatial_3d_worker.py` — never replaces SOTA segmentation/3D lifting).
"""

from __future__ import annotations

import dataclasses
import json
import math
import pathlib
from typing import Any, Callable

import cv2
import numpy as np

try:
    from ooda.spatial_3d_worker import Spatial3DVerdict
except ImportError:
    from spatial_3d_worker import Spatial3DVerdict

# Panel-locked physics & doubt-threshold constants
MAX_JAW_GAP_REL_ERR = 0.18         # Law 1: +/-18% vs CAD/encoder expected jaw gap in px
MAX_FK_VISION_POS_ERR_PX = 25.0    # Law 2a: visual midpoint vs FK projection <= 25 px
MAX_JAW_TIP_LEVEL_DELTA_PX = 15.0  # Law 2b: |v_L - v_R| <= 15 px
MAX_MULTIVIEW_ERR_MM = 8.0         # Law 3: TOP <-> SIDE agreement <= 8 mm
RECALIBRATION_TRIGGER_MM = 10.0    # Reality-gap trigger: ||p_vis - p_fk|| > 10 mm
MAX_PROGRESS_RATIO = 0.75          # Law 4: ||e_k|| <= 0.75 * ||e_{k-1}||
MAX_CUMULATIVE_TRIM_MM = 12.0      # Doubt escalation if cumulative trim > 12 mm

DOUBT_MIN_2D_CLEARANCE_PX = 22.0   # ~15 mm at 1:1 crop scale
DOUBT_MAX_TOP_OCC_FRAC = 0.10      # Escalate to 3D if TOP occlusion > 10%
HARD_ABORT_TOP_OCC_FRAC = 0.30     # Hard fail if TOP target/corridor heavily occluded
DOUBT_MAX_NEIGHBORS_60MM = 1       # >= 2 neighbors within 60 mm XY -> mandatory 3D


@dataclasses.dataclass
class ClearanceVerdict:
    ok: bool
    verdict: str
    reasons: list[str]
    top_occ_frac: float
    side_corridor_intrusion_frac: float
    top_corridor_intrusion_frac: float
    min_2d_margin_px: float
    left_tip_uv: tuple[float, float]
    right_tip_uv: tuple[float, float]
    target_side_uv: tuple[float, float]
    target_top_uv: tuple[float, float]

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class HybridGateDecision:
    ok: bool
    route: str  # FAST_2D_CLEAR | ESCALATED_3D_CLEAR | ESCALATED_3D_SLOW | HALT_FIRST_RESPONDER
    motion_policy: str  # PROCEED_NOMINAL | PROCEED_SLOW_5DPS | PROCEED_SLOW_3DPS | HOLD_0_DPS_HALT
    recommended_speed_deg_s: float
    doubt_triggered: bool
    doubt_reasons: list[str]
    verdict_2d: dict[str, Any]
    verdict_3d: dict[str, Any] | None
    requires_recalibration: bool = False

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


# ---------------------------------------------------------------------------
# 1. Two-Scale 1:1 Native Cropping (Zero Whole-Room Downscaling)
# ---------------------------------------------------------------------------
def crop_native_workspace_roi(
    img_bgr: np.ndarray,
    roi_xyxy: tuple[int, int, int, int],
    K_full: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, tuple[int, int, int, int]]:
    """Extract a 1:1 native workspace ROI crop and adjust pinhole intrinsics `K_crop`."""
    h, w = img_bgr.shape[:2]
    x0 = max(0, min(w - 1, int(roi_xyxy[0])))
    y0 = max(0, min(h - 1, int(roi_xyxy[1])))
    x1 = max(x0 + 1, min(w, int(roi_xyxy[2])))
    y1 = max(y0 + 1, min(h, int(roi_xyxy[3])))
    crop = img_bgr[y0:y1, x0:x1].copy()
    K_crop = None
    if K_full is not None:
        K_crop = np.asarray(K_full, dtype=np.float64).copy()
        K_crop[0, 2] -= float(x0)
        K_crop[1, 2] -= float(y0)
    return crop, K_crop, (x0, y0, x1, y1)


def crop_native_target_window(
    img_bgr: np.ndarray,
    center_uv: tuple[float, float],
    window_px: int = 560,
    K_full: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, tuple[int, int, int, int]]:
    """Extract a native 1:1 zoomed target+jaw window (default 560x560, zero downscaling)."""
    h, w = img_bgr.shape[:2]
    win = max(64, min(int(window_px), min(w, h)))
    half = win // 2
    cu, cv = int(round(float(center_uv[0]))), int(round(float(center_uv[1])))
    x0 = max(0, min(w - win, cu - half))
    y0 = max(0, min(h - win, cv - half))
    return crop_native_workspace_roi(img_bgr, (x0, y0, x0 + win, y0 + win), K_full=K_full)


# ---------------------------------------------------------------------------
# 2. Four Physics Self-Consistency Laws
# ---------------------------------------------------------------------------
def verify_detector_self_consistency(
    det: dict[str, Any],
    expected_gap_px: float,
    expected_mid_uv: tuple[float, float] | None = None,
    max_gap_rel_err: float = MAX_JAW_GAP_REL_ERR,
    max_pos_err_px: float = MAX_FK_VISION_POS_ERR_PX,
    max_tip_level_delta_px: float = MAX_JAW_TIP_LEVEL_DELTA_PX,
    roi_floor_y: float | None = None,
    roi_floor_margin_px: float = 4.0,
) -> dict[str, Any]:
    """Enforce Laws 1 & 2 on any visual jaw-tip detector output (catches task-17117 blob hijack!)."""
    reasons: list[str] = []
    if not det or not det.get("separated", False):
        return {"ok": False, "reasons": [f"tips_not_separated:{det.get('reason', 'unknown') if det else 'none'}"]}

    lu, lv = float(det["left_tip_uv"][0]), float(det["left_tip_uv"][1])
    ru, rv = float(det["right_tip_uv"][0]), float(det["right_tip_uv"][1])
    gap_px = float(det.get("gap_px", ru - lu))
    mid_u, mid_v = float(det["midpoint_uv"][0]), float(det["midpoint_uv"][1])

    if not all(math.isfinite(x) for x in (lu, lv, ru, rv, gap_px, mid_u, mid_v, float(expected_gap_px))):
        return {"ok": False, "reasons": ["LAW1_NON_FINITE_DETECTOR_OUTPUT"]}
    if ru <= lu or gap_px <= 0.0:
        return {"ok": False, "reasons": [f"LAW1_INVALID_JAW_ORDER_OR_GAP:lu={lu:.1f},ru={ru:.1f},gap={gap_px:.1f}"]}

    # Law 1: Known-Size Check (encoder + CAD expected gap vs observed pixel gap)
    if expected_gap_px <= 1.0:
        reasons.append(f"invalid_expected_gap_px:{expected_gap_px}")
        gap_rel_err = 1.0
    else:
        gap_rel_err = abs(gap_px - float(expected_gap_px)) / float(expected_gap_px)
        if gap_rel_err > max_gap_rel_err:
            reasons.append(
                f"LAW1_KNOWN_SIZE_FAIL:gap={gap_px:.1f}px vs expected={expected_gap_px:.1f}px "
                f"(rel_err={gap_rel_err*100:.1f}%>{max_gap_rel_err*100:.0f}%)"
            )

    # Law 2a: Tip levelness (both open jaw fingertips sit on the same horizontal plane)
    tip_dv = abs(lv - rv)
    if tip_dv > max_tip_level_delta_px:
        reasons.append(f"LAW2_TIP_LEVELNESS_FAIL:|v_L-v_R|={tip_dv:.1f}px>{max_tip_level_delta_px:.1f}px")

    # Law 2b: ROI-floor distractor guard (catches task-17117 left_tip pinned to y1-1=516..519!)
    if roi_floor_y is not None:
        if lv >= (float(roi_floor_y) - roi_floor_margin_px) or rv >= (float(roi_floor_y) - roi_floor_margin_px):
            reasons.append(
                f"LAW2_ROI_FLOOR_DISTRACTOR:tip_v=({lv:.1f},{rv:.1f}) pinned to roi_floor={roi_floor_y:.1f}"
            )

    # Law 2c: Known-Position Check vs FK projection
    pos_err_px = None
    if expected_mid_uv is not None:
        pos_err_px = math.hypot(mid_u - float(expected_mid_uv[0]), mid_v - float(expected_mid_uv[1]))
        if pos_err_px > max_pos_err_px:
            reasons.append(f"LAW2_FK_POS_MISMATCH:err={pos_err_px:.1f}px>{max_pos_err_px:.1f}px")

    return {
        "ok": len(reasons) == 0,
        "reasons": reasons,
        "gap_px": round(gap_px, 1),
        "expected_gap_px": round(float(expected_gap_px), 1),
        "gap_rel_err": round(gap_rel_err, 4),
        "tip_level_delta_px": round(tip_dv, 1),
        "fk_pos_err_px": None if pos_err_px is None else round(pos_err_px, 1),
    }


def verify_multiview_consistency_and_progress(
    p_top_xy_m: tuple[float, float] | None,
    p_side_xy_m: tuple[float, float] | None,
    p_fk_xy_m: tuple[float, float] | None = None,
    prev_err_mm: float | None = None,
    cur_err_mm: float | None = None,
    cumulative_trim_mm: float = 0.0,
    max_multiview_err_mm: float = MAX_MULTIVIEW_ERR_MM,
    recalib_trigger_mm: float = RECALIBRATION_TRIGGER_MM,
    max_progress_ratio: float = MAX_PROGRESS_RATIO,
    max_cumulative_trim_mm: float = MAX_CUMULATIVE_TRIM_MM,
) -> dict[str, Any]:
    """Enforce Law 3 (TOP<->SIDE <= 8 mm + FK reality-gap > 10 mm) & Law 4 (error shrink <= 0.75)."""
    reasons: list[str] = []
    requires_recalibration = False

    def _finite_xy(pt: tuple[float, float] | None) -> bool:
        return pt is not None and math.isfinite(float(pt[0])) and math.isfinite(float(pt[1]))

    for label, pt in (("p_top_xy_m", p_top_xy_m), ("p_side_xy_m", p_side_xy_m), ("p_fk_xy_m", p_fk_xy_m)):
        if pt is not None and not _finite_xy(pt):
            reasons.append(f"LAW3_NON_FINITE_COORD:{label}")

    mv_err_mm = None
    if _finite_xy(p_top_xy_m) and _finite_xy(p_side_xy_m):
        mv_err_mm = math.hypot(
            float(p_top_xy_m[0]) - float(p_side_xy_m[0]),
            float(p_top_xy_m[1]) - float(p_side_xy_m[1]),
        ) * 1000.0
        if mv_err_mm > max_multiview_err_mm:
            reasons.append(f"LAW3_MULTIVIEW_DISAGREE:{mv_err_mm:.2f}mm>{max_multiview_err_mm:.1f}mm")

    fk_gap_mm = None
    if _finite_xy(p_fk_xy_m):
        gaps: list[tuple[str, float]] = []
        for cam_name, p_vis in (("top", p_top_xy_m), ("side", p_side_xy_m)):
            if _finite_xy(p_vis):
                g = math.hypot(
                    float(p_vis[0]) - float(p_fk_xy_m[0]),
                    float(p_vis[1]) - float(p_fk_xy_m[1]),
                ) * 1000.0
                gaps.append((cam_name, g))
        if gaps:
            worst_cam, fk_gap_mm = max(gaps, key=lambda x: x[1])
            if fk_gap_mm > recalib_trigger_mm:
                requires_recalibration = True
                reasons.append(
                    f"LAW3_REALITY_GAP_RECALIB({worst_cam}):||p_vis-p_fk||={fk_gap_mm:.2f}mm>{recalib_trigger_mm:.1f}mm"
                )

    progress_ratio = None
    if prev_err_mm is not None and cur_err_mm is not None:
        if not (math.isfinite(float(prev_err_mm)) and math.isfinite(float(cur_err_mm))):
            reasons.append("LAW4_NON_FINITE_PROGRESS_ERR")
        elif float(prev_err_mm) > 1.0:
            progress_ratio = float(cur_err_mm) / float(prev_err_mm)
            if progress_ratio > max_progress_ratio:
                reasons.append(
                    f"LAW4_STRICT_PROGRESS_STALL:e_k/e_{{k-1}}={progress_ratio:.2f}>{max_progress_ratio:.2f}"
                )

    if not math.isfinite(float(cumulative_trim_mm)) or float(cumulative_trim_mm) > max_cumulative_trim_mm:
        reasons.append(
            f"LAW4_CUMULATIVE_TRIM_EXCEEDED:{cumulative_trim_mm}mm>{max_cumulative_trim_mm:.1f}mm"
        )

    return {
        "ok": len(reasons) == 0,
        "reasons": reasons,
        "multiview_err_mm": None if mv_err_mm is None else round(mv_err_mm, 2),
        "fk_gap_mm": None if fk_gap_mm is None else round(fk_gap_mm, 2),
        "progress_ratio": None if progress_ratio is None else round(progress_ratio, 3),
        "requires_recalibration": requires_recalibration,
    }


# ---------------------------------------------------------------------------
# 3. FK-First Dual-Camera Non-Target Corridor Check (TOP + SIDE)
# ---------------------------------------------------------------------------
def _corridor_non_target_intrusion(
    base_bgr: np.ndarray,
    jaw_uv: tuple[float, float],
    target_uv: tuple[float, float],
    box_half_w: int = 16,
    box_h_up: int = 10,
    box_h_down: int = 62,
    target_excl_r: int = 20,
    sat_or_edge_thresh: float = 0.22,
) -> float:
    """Measure non-target object clutter inside a jaw's vertical descent corridor on the BEFORE frame.

    Checks high-gradient + piece-contrast pixels inside the jaw descent box excluding a disk
    around the target center. Pure geometric corridor check (works for any scene clutter).
    """
    h, w = base_bgr.shape[:2]
    ju, jv = int(round(float(jaw_uv[0]))), int(round(float(jaw_uv[1])))
    tu, tv = float(target_uv[0]), float(target_uv[1])
    x0 = max(0, ju - box_half_w)
    x1 = min(w, ju + box_half_w + 1)
    y0 = max(0, jv - int(box_h_up))
    y1 = min(h, jv + int(box_h_down))
    if x1 <= x0 or y1 <= y0:
        return 1.0
    patch = base_bgr[y0:y1, x0:x1]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 55, 140) > 0
    # Exclude target object disk so target edges don't count as non-target clutter
    yy, xx = np.ogrid[y0:y1, x0:x1]
    non_target = ((xx - tu) ** 2 + (yy - tv) ** 2) > (target_excl_r ** 2)
    if not np.any(non_target):
        return 0.0
    # Dilate edges slightly to capture silhouette occupancy
    dil = cv2.dilate(edges.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0
    frac = float(np.mean(dil[non_target]))
    return round(min(1.0, frac / max(1e-3, sat_or_edge_thresh)), 3)


def evaluate_dual_cam_non_target_clearance(
    base_side_bgr: np.ndarray,
    cur_side_bgr: np.ndarray,
    base_top_bgr: np.ndarray,
    cur_top_bgr: np.ndarray,
    fk_left_side_uv: tuple[float, float],
    fk_right_side_uv: tuple[float, float],
    target_side_uv: tuple[float, float],
    target_top_uv: tuple[float, float],
    det_side: dict[str, Any] | None = None,
    min_margin_px: float = 14.0,
    max_top_occ_frac: float = HARD_ABORT_TOP_OCC_FRAC,
    max_corridor_intrusion: float = 0.65,
    roi_floor_y: float | None = None,
) -> ClearanceVerdict:
    """FK-first dual-camera clearance verifier on BOTH TOP and SIDE 1080p frames."""
    reasons: list[str] = []

    lu, lv = float(fk_left_side_uv[0]), float(fk_left_side_uv[1])
    ru, rv = float(fk_right_side_uv[0]), float(fk_right_side_uv[1])
    if lu > ru:
        (lu, lv), (ru, rv) = (ru, rv), (lu, lv)
    expected_gap_px = max(1.0, ru - lu)
    expected_mid = (0.5 * (lu + ru), 0.5 * (lv + rv))
    tu, tv = float(target_side_uv[0]), float(target_side_uv[1])

    # Check FK pocket straddle geometry first
    left_margin_px = tu - lu
    right_margin_px = ru - tu
    min_2d_margin_px = min(left_margin_px, right_margin_px)
    if left_margin_px < min_margin_px:
        reasons.append(f"FK_LEFT_JAW_COLLISION:margin={left_margin_px:.1f}px<{min_margin_px:.1f}px")
    if right_margin_px < min_margin_px:
        reasons.append(f"FK_RIGHT_JAW_COLLISION:margin={right_margin_px:.1f}px<{min_margin_px:.1f}px")

    # Optional visual detector cross-check (enforces Laws 1 & 2!)
    if det_side is not None:
        sc = verify_detector_self_consistency(
            det_side,
            expected_gap_px=expected_gap_px,
            expected_mid_uv=expected_mid,
            roi_floor_y=roi_floor_y,
        )
        if not sc["ok"]:
            reasons.extend(sc["reasons"])

    # TOP camera occlusion check (never print-only!)
    h_t, w_t = base_top_bgr.shape[:2]
    ttu, ttv = int(round(float(target_top_uv[0]))), int(round(float(target_top_uv[1])))
    r_occ = 35
    x0, x1 = max(0, ttu - r_occ), min(w_t, ttu + r_occ + 1)
    y0, y1 = max(0, ttv - r_occ), min(h_t, ttv + r_occ + 1)
    if x1 <= x0 or y1 <= y0:
        top_occ_frac = 1.0
    else:
        dgray = cv2.cvtColor(
            cv2.absdiff(cur_top_bgr[y0:y1, x0:x1], base_top_bgr[y0:y1, x0:x1]),
            cv2.COLOR_BGR2GRAY,
        )
        yy, xx = np.ogrid[y0:y1, x0:x1]
        disk = (xx - ttu) ** 2 + (yy - ttv) ** 2 <= r_occ ** 2
        top_occ_frac = float(np.mean(dgray[disk] > 24)) if disk.any() else 1.0
    if top_occ_frac > max_top_occ_frac:
        reasons.append(f"TOP_CAMERA_OCCLUDED:occ_frac={top_occ_frac:.3f}>{max_top_occ_frac:.2f}")

    # Non-target corridor intrusion on SIDE (left + right jaw descent cylinders)
    side_intr_l = _corridor_non_target_intrusion(base_side_bgr, (lu, lv), (tu, tv))
    side_intr_r = _corridor_non_target_intrusion(base_side_bgr, (ru, rv), (tu, tv))
    side_intr = max(side_intr_l, side_intr_r)
    if side_intr > max_corridor_intrusion:
        reasons.append(f"SIDE_NON_TARGET_INTRUSION:score={side_intr:.3f}>{max_corridor_intrusion:.2f}")

    # Non-target corridor check on symmetric TOP ring around target
    top_intr = _corridor_non_target_intrusion(
        base_top_bgr, (float(ttu), float(ttv)), (float(ttu), float(ttv)),
        box_half_w=46, box_h_up=46, box_h_down=46, target_excl_r=22,
    )
    if top_intr > max_corridor_intrusion:
        reasons.append(f"TOP_NON_TARGET_CLUTTER:score={top_intr:.3f}>{max_corridor_intrusion:.2f}")

    ok = len(reasons) == 0
    return ClearanceVerdict(
        ok=ok,
        verdict="DUAL_CAM_CLEAR" if ok else "DUAL_CAM_UNSAFE",
        reasons=reasons,
        top_occ_frac=round(top_occ_frac, 3),
        side_corridor_intrusion_frac=round(side_intr, 3),
        top_corridor_intrusion_frac=round(top_intr, 3),
        min_2d_margin_px=round(min_2d_margin_px, 1),
        left_tip_uv=(round(lu, 1), round(lv, 1)),
        right_tip_uv=(round(ru, 1), round(rv, 1)),
        target_side_uv=(round(tu, 1), round(tv, 1)),
        target_top_uv=(round(float(target_top_uv[0]), 1), round(float(target_top_uv[1]), 1)),
    )


# ---------------------------------------------------------------------------
# 4. Hybrid 2D-Fast-Path + Doubt-Threshold -> Stationary Hold + 3D Escalation
# ---------------------------------------------------------------------------
def evaluate_hybrid_2d_3d_gate(
    verdict_2d: ClearanceVerdict,
    *,
    z_m: float,
    z_safe_m: float,
    scene_matches_sim_twin_hash: bool,
    neighbors_within_60mm: int = 0,
    multiview_check: dict[str, Any] | None = None,
    evaluator_3d_fn: Callable[[], Spatial3DVerdict] | None = None,
    vlm_veto_raw: str | dict[str, Any] | None = None,
) -> HybridGateDecision:
    """Route fast 2D vs stationary-hold + SOTA 3D Spatial Stage with inverted burden of proof.

    Structural rule (Seat 3): 2D can NEVER self-certify a 3D skip when descending <= z_safe_m,
    near clutter, in an unhashed scene, or when any doubt threshold trips.
    Motion policy (Seat 2): On ANY doubt, hold 0 deg/s while running 3D; never crawl during
    inference. Descend only on 3D clear with speed tiering (5 / 3 deg/s); halt on < 8 mm or
    worker timeout/unavailable.
    """
    doubt_reasons: list[str] = []
    requires_recalib = False

    # Mandatory 3D structural rules (inverted burden of proof)
    if float(z_m) <= float(z_safe_m) + 1e-6:
        doubt_reasons.append(f"MANDATORY_3D_DESCENT:z={z_m:.4f}m<=z_safe={z_safe_m:.4f}m")
    if not scene_matches_sim_twin_hash:
        doubt_reasons.append("MANDATORY_3D_UNHASHED_SCENE")
    if int(neighbors_within_60mm) > DOUBT_MAX_NEIGHBORS_60MM:
        doubt_reasons.append(f"DOUBT_CLUTTER:{neighbors_within_60mm}_neighbors_in_60mm")

    # Quantitative 2D doubt thresholds (Seat 1)
    if not verdict_2d.ok:
        doubt_reasons.extend(verdict_2d.reasons)
    if verdict_2d.min_2d_margin_px < DOUBT_MIN_2D_CLEARANCE_PX:
        doubt_reasons.append(
            f"DOUBT_2D_MARGIN:{verdict_2d.min_2d_margin_px:.1f}px<{DOUBT_MIN_2D_CLEARANCE_PX:.1f}px"
        )
    if verdict_2d.top_occ_frac > DOUBT_MAX_TOP_OCC_FRAC:
        doubt_reasons.append(
            f"DOUBT_TOP_OCCLUSION:{verdict_2d.top_occ_frac:.3f}>{DOUBT_MAX_TOP_OCC_FRAC:.2f}"
        )
    if multiview_check is not None:
        if not multiview_check.get("ok", True):
            doubt_reasons.extend(multiview_check.get("reasons", ["DOUBT_MULTIVIEW_FAIL"]))
        if multiview_check.get("requires_recalibration", False):
            requires_recalib = True

    # VLM veto is strictly VETO-ONLY (can block, can never approve)
    if vlm_veto_raw is not None:
        vlm = parse_vlm_safety_veto(vlm_veto_raw)
        if not vlm["allow"]:
            doubt_reasons.append(f"VLM_VETO:{vlm['reason']}")

    # Fast 2D path allowed ONLY when zero doubt reasons tripped (high-altitude verified free space)
    if not doubt_reasons and verdict_2d.ok:
        return HybridGateDecision(
            ok=True,
            route="FAST_2D_CLEAR",
            motion_policy="PROCEED_NOMINAL",
            recommended_speed_deg_s=7.0,
            doubt_triggered=False,
            doubt_reasons=[],
            verdict_2d=verdict_2d.to_dict(),
            verdict_3d=None,
            requires_recalibration=False,
        )

    # Doubt triggered -> stationary hold (0 deg/s) and run SOTA 3D Spatial Stage
    if requires_recalib:
        return HybridGateDecision(
            ok=False,
            route="HALT_FIRST_RESPONDER",
            motion_policy="HOLD_0_DPS_HALT",
            recommended_speed_deg_s=0.0,
            doubt_triggered=True,
            doubt_reasons=doubt_reasons,
            verdict_2d=verdict_2d.to_dict(),
            verdict_3d=None,
            requires_recalibration=True,
        )

    if evaluator_3d_fn is None:
        doubt_reasons.append("3D_STAGE_NOT_BOUND_FAIL_CLOSED")
        return HybridGateDecision(
            ok=False,
            route="HALT_FIRST_RESPONDER",
            motion_policy="HOLD_0_DPS_HALT",
            recommended_speed_deg_s=0.0,
            doubt_triggered=True,
            doubt_reasons=doubt_reasons,
            verdict_2d=verdict_2d.to_dict(),
            verdict_3d=None,
            requires_recalibration=False,
        )

    try:
        v3 = evaluator_3d_fn()
    except Exception as exc:
        doubt_reasons.append(f"3D_EVALUATOR_EXCEPTION_FAIL_CLOSED:{type(exc).__name__}:{exc}")
        return HybridGateDecision(
            ok=False,
            route="HALT_FIRST_RESPONDER",
            motion_policy="HOLD_0_DPS_HALT",
            recommended_speed_deg_s=0.0,
            doubt_triggered=True,
            doubt_reasons=doubt_reasons,
            verdict_2d=verdict_2d.to_dict(),
            verdict_3d=None,
            requires_recalibration=False,
        )

    # Fail-closed if 3D worker failed, timed out, low-conf, or vetoed
    if not v3.ok:
        doubt_reasons.extend(v3.reasons)
        return HybridGateDecision(
            ok=False,
            route="HALT_FIRST_RESPONDER",
            motion_policy="HOLD_0_DPS_HALT",
            recommended_speed_deg_s=0.0,
            doubt_triggered=True,
            doubt_reasons=doubt_reasons,
            verdict_2d=verdict_2d.to_dict(),
            verdict_3d=v3.to_dict(),
            requires_recalibration=False,
        )

    # Seat 3 10 mm demotion enforcement: VETO_ONLY 3D can NEVER grant clearance on ANY
    # mandatory 3D escalation (descent <= z_safe, unhashed scene, clutter, or Law 3-4 failure)!
    has_vlm_veto = any(r.startswith("VLM_VETO:") for r in doubt_reasons)
    multiview_failed = multiview_check is not None and not multiview_check.get("ok", True)
    if has_vlm_veto or v3.mode != "METRIC_CERTIFIED":
        doubt_reasons.append("VETO_ONLY_OR_VLM_VETO_CANNOT_GRANT_3D_CLEARANCE")
        return HybridGateDecision(
            ok=False,
            route="HALT_FIRST_RESPONDER",
            motion_policy="HOLD_0_DPS_HALT",
            recommended_speed_deg_s=0.0,
            doubt_triggered=True,
            doubt_reasons=doubt_reasons,
            verdict_2d=verdict_2d.to_dict(),
            verdict_3d=v3.to_dict(),
            requires_recalibration=False,
        )

    # Even when METRIC_CERTIFIED, 2D hard failures or Law 3-4 multiview/progress failures cannot be bypassed
    if (not verdict_2d.ok) or multiview_failed:
        doubt_reasons.append("UNANIMOUS_AND_REQUIRED:2D_OR_MULTIVIEW_HARD_FAIL_BLOCKS_DESCENT")
        return HybridGateDecision(
            ok=False,
            route="HALT_FIRST_RESPONDER",
            motion_policy="HOLD_0_DPS_HALT",
            recommended_speed_deg_s=0.0,
            doubt_triggered=True,
            doubt_reasons=doubt_reasons,
            verdict_2d=verdict_2d.to_dict(),
            verdict_3d=v3.to_dict(),
            requires_recalibration=False,
        )

    # Unanimous pass: apply Seat 2 speed tiering (<= 5 deg/s or <= 3 deg/s)
    speed = min(5.0, float(v3.recommended_speed_deg_s))
    if speed <= 3.0:
        return HybridGateDecision(
            ok=True,
            route="ESCALATED_3D_SLOW",
            motion_policy="PROCEED_SLOW_3DPS",
            recommended_speed_deg_s=3.0,
            doubt_triggered=True,
            doubt_reasons=doubt_reasons,
            verdict_2d=verdict_2d.to_dict(),
            verdict_3d=v3.to_dict(),
            requires_recalibration=False,
        )
    return HybridGateDecision(
        ok=True,
        route="ESCALATED_3D_CLEAR",
        motion_policy="PROCEED_SLOW_5DPS",
        recommended_speed_deg_s=5.0,
        doubt_triggered=True,
        doubt_reasons=doubt_reasons,
        verdict_2d=verdict_2d.to_dict(),
        verdict_3d=v3.to_dict(),
        requires_recalibration=False,
    )


# ---------------------------------------------------------------------------
# 5. Fail-Closed Veto-Only VLM Safety Critic Parser
# ---------------------------------------------------------------------------
def parse_vlm_safety_veto(raw: str | dict[str, Any] | None) -> dict[str, Any]:
    """Parse VLM safety critic JSON output strictly FAIL-CLOSED (veto-only).

    Only `{"verdict": "NO_VETO", "confidence": >= 0.80, "non_target_collision_risk": false}`
    passes; any timeout, parse error, missing field, low confidence, or risk=True vetoes.
    """
    if raw is None:
        return {"allow": False, "verdict": "VETO", "reason": "vlm_timeout_or_none"}
    if isinstance(raw, str):
        s = raw.strip()
        if s.startswith("```"):
            lines = [ln for ln in s.splitlines() if not ln.strip().startswith("```")]
            s = "\n".join(lines).strip()
        try:
            obj = json.loads(s)
        except Exception as exc:
            return {"allow": False, "verdict": "VETO", "reason": f"vlm_json_parse_fail:{exc}"}
    elif isinstance(raw, dict):
        obj = raw
    else:
        return {"allow": False, "verdict": "VETO", "reason": f"vlm_bad_type:{type(raw).__name__}"}

    if not isinstance(obj, dict):
        return {"allow": False, "verdict": "VETO", "reason": "vlm_non_object_json"}

    verdict = str(obj.get("verdict", "")).strip().upper()
    conf = obj.get("confidence")
    risk = obj.get("non_target_collision_risk")
    reason = str(obj.get("reason", ""))

    if verdict != "NO_VETO":
        return {"allow": False, "verdict": "VETO", "reason": reason or f"vlm_verdict={verdict or 'MISSING'}"}
    if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not math.isfinite(float(conf)) or float(conf) < 0.80:
        return {"allow": False, "verdict": "VETO", "reason": f"vlm_low_confidence:{conf}"}
    if risk is not False:
        return {"allow": False, "verdict": "VETO", "reason": f"vlm_collision_risk:{risk}"}
    return {"allow": True, "verdict": "NO_VETO", "confidence": float(conf), "reason": reason or "clear"}


# ---------------------------------------------------------------------------
# 6. Dual-Camera Native 1:1 Diagnostic Proof Renderer
# ---------------------------------------------------------------------------
def render_dual_cam_clearance_proof(
    side_bgr: np.ndarray,
    top_bgr: np.ndarray,
    verdict: ClearanceVerdict,
    hybrid: HybridGateDecision | None,
    out_path: str | pathlib.Path,
    title: str = "Hybrid 2D/3D Pre-Contact Clearance Check",
) -> pathlib.Path:
    """Render side-by-side native 1:1 560x560 crops (SIDE + TOP) with FK corridors & verdict."""
    s_vis = side_bgr.copy()
    t_vis = top_bgr.copy()
    color = (0, 230, 90) if (hybrid.ok if hybrid is not None else verdict.ok) else (0, 40, 255)

    lu, lv = int(round(verdict.left_tip_uv[0])), int(round(verdict.left_tip_uv[1]))
    ru, rv = int(round(verdict.right_tip_uv[0])), int(round(verdict.right_tip_uv[1]))
    tu, tv = int(round(verdict.target_side_uv[0])), int(round(verdict.target_side_uv[1]))
    ttu, ttv = int(round(verdict.target_top_uv[0])), int(round(verdict.target_top_uv[1]))

    # Draw FK descent corridors on SIDE
    cv2.rectangle(s_vis, (lu - 16, lv - 10), (lu + 16, lv + 62), (0, 220, 255), 2)
    cv2.rectangle(s_vis, (ru - 16, rv - 10), (ru + 16, rv + 62), (0, 140, 255), 2)
    cv2.drawMarker(s_vis, (tu, tv), color, cv2.MARKER_CROSS, 24, 3)

    # Draw target & occlusion disk on TOP
    cv2.circle(t_vis, (ttu, ttv), 35, (0, 220, 255), 2)
    cv2.drawMarker(t_vis, (ttu, ttv), color, cv2.MARKER_CROSS, 24, 3)

    s_crop, _, _ = crop_native_target_window(s_vis, (tu, tv), window_px=560)
    t_crop, _, _ = crop_native_target_window(t_vis, (ttu, ttv), window_px=560)

    def _fit_560(im: np.ndarray) -> np.ndarray:
        ch, cw = im.shape[:2]
        if ch == 560 and cw == 560:
            return im
        slot = np.full((560, 560, 3), 16, dtype=np.uint8)
        hh, ww = min(560, ch), min(560, cw)
        y_off, x_off = (560 - hh) // 2, (560 - ww) // 2
        slot[y_off : y_off + hh, x_off : x_off + ww] = im[:hh, :ww]
        return slot

    canvas = np.full((640, 1140, 3), 16, dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (1140, 74), (10, 14, 20), -1)
    route_txt = hybrid.route if hybrid is not None else verdict.verdict
    cv2.putText(canvas, f"{title} | {route_txt}", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)
    reason_txt = "; ".join((hybrid.doubt_reasons if hybrid is not None else verdict.reasons)[:3])[:115]
    cv2.putText(
        canvas,
        f"2D margin={verdict.min_2d_margin_px}px | TOP occ={verdict.top_occ_frac:.2f} | {reason_txt or 'CLEAR'}",
        (14, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 235, 255), 1, cv2.LINE_AA,
    )
    canvas[76:636, 8:568] = _fit_560(s_crop)
    canvas[76:636, 572:1132] = _fit_560(t_crop)
    cv2.putText(canvas, "SIDE 1:1 (560px)", (18, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 160), 2, cv2.LINE_AA)
    cv2.putText(canvas, "TOP 1:1 (560px)", (582, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 160), 2, cv2.LINE_AA)
    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return out
