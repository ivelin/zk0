#!/usr/bin/env python3
"""Structural <1s Intrinsic-vs-Extrinsic OODA Bump Recovery Guard.

Compares current dual-1080p bench frames against calibrated reference frames across
three independent zones (background/camera, board plane, arm base/clamp mount):
  - L0_NOMINAL:     all probes ok & all zones <= thresh_px -> safe to reuse cached extrinsics
  - L1_CAMERA_BUMP: global camera shifted -> invalidate H_cam only (keep board & arm intrinsic state)
  - L2_BOARD_BUMP:  board shifted relative to camera -> invalidate H_board + object poses
  - L3_BASE_MOVED:  arm base/clamp shifted relative to camera -> invalidate T_arm_to_board + object poses
  - FAULT:          any required ORB probe returned ok=False or raised -> fail CLOSED
                    (blind_open_loop_motion_allowed=False, human_ack_required=True, exit 2)

Always preserves 100% of intrinsic knowledge (`zk0-asset-index-v1`, STS3215 gentleness profile,
archive rules, Beta posteriors, approved SOTA perception stack) so OODA resets fast without
forgetting prior learning.

Zero physical arm motion.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import time
from typing import Any

import cv2
import numpy as np

ALL_EXTRINSIC_KEYS = [
    "H_side_px_to_cmd_xy",
    "H_top_px_to_board_rc",
    "board_pose_xy_yaw",
    "H_board_rc_to_px",
    "T_arm_to_board",
    "T_arm_to_table",
    "live_piece_poses_world",
]


def _zone_shift_orb(
    ref_gray: np.ndarray,
    cur_gray: np.ndarray,
    box_xyxy: tuple[int, int, int, int] | None = None,
) -> dict[str, Any]:
    """Robust zone-to-zone displacement via ORB + Lowe ratio test + RANSAC affine/translation."""
    if box_xyxy is not None:
        x0, y0, x1, y1 = box_xyxy
        pad = 160
        cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
        cx1, cy1 = min(cur_gray.shape[1], x1 + pad), min(cur_gray.shape[0], y1 + pad)
        m_ref = np.zeros_like(ref_gray, dtype=np.uint8)
        m_ref[y0:y1, x0:x1] = 255
        m_cur = np.zeros_like(cur_gray, dtype=np.uint8)
        m_cur[cy0:cy1, cx0:cx1] = 255
    else:
        m_ref = None
        m_cur = None
    orb = cv2.ORB_create(1500)
    kp1, d1 = orb.detectAndCompute(ref_gray, m_ref)
    kp2, d2 = orb.detectAndCompute(cur_gray, m_cur)
    if d1 is None or d2 is None or len(kp1) < 8 or len(kp2) < 8:
        return {"ok": False, "dx_px": 0.0, "dy_px": 0.0, "mag_px": 0.0, "mad_px": 0.0, "matches": 0, "reason": "insufficient_features"}
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    knn = bf.knnMatch(d1, d2, k=2)
    good = [m[0] for m in knn if len(m) == 2 and m[0].distance < 0.72 * m[1].distance]
    if len(good) < 8:
        return {"ok": False, "dx_px": 0.0, "dy_px": 0.0, "mag_px": 0.0, "mad_px": 0.0, "matches": len(good), "reason": "low_ratio_matches"}
    pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good])
    # RANSAC partial affine (translation + rotation + scale) rejects repetitive brick/checker mismatches
    mat, inl_mask = cv2.estimateAffinePartial2D(pts1, pts2, method=cv2.RANSAC, ransacReprojThreshold=4.0)
    if mat is None or inl_mask is None or int(inl_mask.sum()) < 6:
        diff = pts2 - pts1
        dx, dy = float(np.median(diff[:, 0])), float(np.median(diff[:, 1]))
        mad = float(np.median(np.hypot(diff[:, 0] - dx, diff[:, 1] - dy)))
        return {"ok": False, "dx_px": round(dx, 2), "dy_px": round(dy, 2), "mag_px": round(float(np.hypot(dx, dy)), 2), "mad_px": round(mad, 2), "matches": len(good), "inliers": 0, "reason": "ransac_failed"}
    inl = inl_mask.ravel().astype(bool)
    diff = pts2[inl] - pts1[inl]
    dx, dy = float(np.median(diff[:, 0])), float(np.median(diff[:, 1]))
    mad = float(np.median(np.hypot(diff[:, 0] - dx, diff[:, 1] - dy)))
    rot_deg = float(np.degrees(np.arctan2(mat[1, 0], mat[0, 0])))
    return {
        "ok": True,
        "dx_px": round(dx, 2),
        "dy_px": round(dy, 2),
        "mag_px": round(float(np.hypot(dx, dy)), 2),
        "rot_deg": round(rot_deg, 2),
        "mad_px": round(mad, 2),
        "matches": len(good),
        "inliers": int(inl.sum()),
    }


def _safe_zone_shift(
    ref_gray: np.ndarray,
    cur_gray: np.ndarray,
    box_xyxy: tuple[int, int, int, int] | None = None,
) -> dict[str, Any]:
    """Run _zone_shift_orb and convert any exception into a fail-closed ok=False probe record."""
    try:
        res = _zone_shift_orb(ref_gray, cur_gray, box_xyxy)
    except Exception as exc:
        return {
            "ok": False,
            "dx_px": 0.0,
            "dy_px": 0.0,
            "mag_px": 0.0,
            "mad_px": 0.0,
            "matches": 0,
            "reason": f"exception:{type(exc).__name__}:{exc}",
        }
    if not isinstance(res, dict) or not res.get("ok"):
        out = dict(res) if isinstance(res, dict) else {"dx_px": 0.0, "dy_px": 0.0, "mag_px": 0.0, "mad_px": 0.0, "matches": 0}
        out["ok"] = False
        out.setdefault("reason", "probe_returned_not_ok")
        return out
    return res


def _read_gray_or_raise(path: pathlib.Path, label: str) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label} frame: {path}")
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None or img.size == 0:
        raise ValueError(f"Unreadable or empty {label} frame: {path}")
    return img


def evaluate_drift(
    ref_side: pathlib.Path,
    cur_side: pathlib.Path,
    ref_top: pathlib.Path,
    cur_top: pathlib.Path,
    thresh_px: float = 3.5,
) -> dict[str, Any]:
    t0 = time.monotonic()
    rs = _read_gray_or_raise(ref_side, "ref_side")
    cs = _read_gray_or_raise(cur_side, "cur_side")
    rt = _read_gray_or_raise(ref_top, "ref_top")
    ct = _read_gray_or_raise(cur_top, "cur_top")

    # Global camera shift (brick wall/background static anchors on side; full frame/upper floor on top)
    side_bg = _safe_zone_shift(rs, cs, (1150, 0, 1920, 700))
    if not side_bg["ok"] or side_bg.get("matches", 0) < 20:
        side_bg = _safe_zone_shift(rs, cs, None)
    top_bg = _safe_zone_shift(rt, ct, (0, 0, 900, 320))

    # Board region (top-cam central/right chessboard area)
    top_board_raw = _safe_zone_shift(rt, ct, (820, 180, 1860, 960))
    board_rel_dx = round(float(top_board_raw.get("dx_px", 0.0)) - float(top_bg.get("dx_px", 0.0)), 2)
    board_rel_dy = round(float(top_board_raw.get("dy_px", 0.0)) - float(top_bg.get("dy_px", 0.0)), 2)
    board_rel_mag = round(float(np.hypot(board_rel_dx, board_rel_dy)), 2)

    # Arm base / clamp mount region (left lower side cam + lower left/center top cam)
    side_base_raw = _safe_zone_shift(rs, cs, (0, 420, 620, 1080))
    base_rel_dx = round(float(side_base_raw.get("dx_px", 0.0)) - float(side_bg.get("dx_px", 0.0)), 2)
    base_rel_dy = round(float(side_base_raw.get("dy_px", 0.0)) - float(side_bg.get("dy_px", 0.0)), 2)
    base_rel_mag = round(float(np.hypot(base_rel_dx, base_rel_dy)), 2)

    # Also measure top-cam parked-arm relative motion for cross-check
    top_arm_raw = _safe_zone_shift(rt, ct, (200, 720, 1300, 1080))
    top_arm_rel_mag = round(
        float(
            np.hypot(
                float(top_arm_raw.get("dx_px", 0.0)) - float(top_bg.get("dx_px", 0.0)),
                float(top_arm_raw.get("dy_px", 0.0)) - float(top_bg.get("dy_px", 0.0)),
            )
        ),
        2,
    )

    required_probes = {
        "side_background_cam": side_bg,
        "top_background_cam": top_bg,
        "top_board_raw": top_board_raw,
        "side_arm_base_raw": side_base_raw,
        "top_arm_raw": top_arm_raw,
    }
    failed_probes = [
        {"zone": name, "reason": str(probe.get("reason", "probe_failed"))}
        for name, probe in required_probes.items()
        if not probe.get("ok", False)
    ]

    invalidated: list[str] = []
    triggers: list[str] = []
    recovery_steps: list[str] = []
    level = "L0_NOMINAL"
    human_ack_required = False

    if failed_probes:
        level = "FAULT"
        human_ack_required = True
        for fp in failed_probes:
            triggers.append(f"PROBE_FAULT:{fp['zone']}:{fp['reason']}")
        invalidated = list(ALL_EXTRINSIC_KEYS)
        recovery_steps.append("halt_motion_inspect_cameras_and_require_human_ack")
    else:
        cam_side_bumped = side_bg["mag_px"] > thresh_px
        cam_top_bumped = top_bg["mag_px"] > thresh_px
        board_bumped = (board_rel_mag > thresh_px) or (top_board_raw.get("mad_px", 0.0) > 10.0)
        base_moved = (base_rel_mag > max(thresh_px, 6.0)) or (top_arm_rel_mag > max(thresh_px, 6.0))

        if cam_side_bumped or cam_top_bumped:
            level = "L1_CAMERA_BUMP"
            if cam_side_bumped:
                triggers.append(f"SIDE_CAMERA_SHIFT:{side_bg['mag_px']:.1f}px")
                invalidated.append("H_side_px_to_cmd_xy")
            if cam_top_bumped:
                triggers.append(f"TOP_CAMERA_SHIFT:{top_bg['mag_px']:.1f}px")
                invalidated.append("H_top_px_to_board_rc")
            recovery_steps.append("re_anchor_camera_homographies_from_fresh_frame")

        if board_bumped:
            level = "L2_BOARD_BUMP"
            triggers.append(f"BOARD_SHIFT_REL:{board_rel_mag:.1f}px(mad={top_board_raw.get('mad_px', 0):.1f}px)")
            for k in ["board_pose_xy_yaw", "H_board_rc_to_px", "live_piece_poses_world"]:
                if k not in invalidated:
                    invalidated.append(k)
            recovery_steps.append("re_detect_board_corners_and_resync_sam2_masks")

        if base_moved:
            level = "L3_BASE_MOVED"
            human_ack_required = True
            triggers.append(f"ARM_BASE_SHIFT_REL:side={base_rel_mag:.1f}px,top={top_arm_rel_mag:.1f}px")
            for k in ["T_arm_to_board", "T_arm_to_table", "H_side_px_to_cmd_xy", "live_piece_poses_world"]:
                if k not in invalidated:
                    invalidated.append(k)
            recovery_steps.append("block_open_loop_motion_until_2pt_autonomous_arm_reanchor")

    elapsed_ms = (time.monotonic() - t0) * 1000.0
    return {
        "schema": "zk0-ooda-extrinsic-guard-v1",
        "checked_at": dt.datetime.now().isoformat(),
        "elapsed_ms": round(elapsed_ms, 1),
        "threshold_px": thresh_px,
        "recovery_level": level,
        "blind_open_loop_motion_allowed": (level == "L0_NOMINAL") and (not failed_probes),
        "human_ack_required": human_ack_required,
        "failed_probes": failed_probes,
        "triggers": triggers,
        "zones": {
            "side_background_cam": side_bg,
            "top_background_cam": top_bg,
            "top_board_raw": top_board_raw,
            "top_board_rel_to_cam": {"dx_px": board_rel_dx, "dy_px": board_rel_dy, "mag_px": board_rel_mag},
            "side_arm_base_raw": side_base_raw,
            "side_arm_base_rel_to_cam": {"dx_px": base_rel_dx, "dy_px": base_rel_dy, "mag_px": base_rel_mag},
            "top_arm_raw": top_arm_raw,
            "top_arm_rel_mag_px": top_arm_rel_mag,
        },
        "preserved_intrinsic_state": [
            "zk0-asset-index-v1 (8 CC-BY-4.0 bundles, shapes/dimensions/SHA-256)",
            "sts3215_gentleness_sram_profile (accel=6, vel=180/300, torque=600/450, pan_abort=350/450mA)",
            "fold_up_before_pan_and_taped_jaw_floor_22pct",
            "archive_fast_lookup_rules (21 rules)",
            "beta_skill_posteriors (metrics_log.jsonl)",
            "approved_sota_vision_stack (SAM 2.1 Hiera Tiny + RT-DETR v2 + ByteTrack)",
        ],
        "invalidated_extrinsic_state": invalidated,
        "recommended_recovery_sequence": recovery_steps or ["proceed_with_cached_extrinsics"],
        "references": {
            "ref_side": str(ref_side.name),
            "cur_side": str(cur_side.name),
            "ref_top": str(ref_top.name),
            "cur_top": str(cur_top.name),
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Intrinsic-vs-Extrinsic OODA drift & bump recovery guard.")
    ap.add_argument("--ref-side", type=pathlib.Path, required=True)
    ap.add_argument("--cur-side", type=pathlib.Path, required=True)
    ap.add_argument("--ref-top", type=pathlib.Path, required=True)
    ap.add_argument("--cur-top", type=pathlib.Path, required=True)
    ap.add_argument("--thresh-px", type=float, default=3.5)
    ap.add_argument("--out", type=pathlib.Path, default=None)
    args = ap.parse_args(argv)

    rep = evaluate_drift(args.ref_side, args.cur_side, args.ref_top, args.cur_top, thresh_px=args.thresh_px)
    if args.out:
        args.out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2))
    return 0 if rep["recovery_level"] == "L0_NOMINAL" else 2


if __name__ == "__main__":
    raise SystemExit(main())
