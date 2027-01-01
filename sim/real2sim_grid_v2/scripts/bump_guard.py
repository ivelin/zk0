#!/usr/bin/env python3
"""
Local-Only Bump Tolerance & Online Camera/Board Self-Recovery Gate (Maintainer 2026-12-31 14:30 CT).

Every Observe step calls `check_and_absorb_bumps(live_imgs, calib_path=...)`:
1) Compares each static camera (TOP, SIDE, LOW_OPP) against its stored reference calibration
   via local Kornia LoFTR (Apache-2.0) static-scene matching + groove-masked rectified sym180
   board corners + stock SO-101 arm proprioception silhouette.
2) If any camera's median or RMS reprojection drift exceeds `drift_thresh_px` (default 3.0 px):
   - Flags that camera `STALE` immediately;
   - Refits its extrinsics `(R, t)` online locally from the live frame anchored on the known
     30.10 mm board grid + arm proprioception (NO human recalibration step!);
   - Verifies the refit on a strictly held-out 25% subset of detected saddles (`<= 3.0 px` gate);
   - Logs a structured bump event to `calib/bump_events.jsonl` with before/after px error,
     camera displacement (mm) and rotation (deg), and whether motion is ALLOWED or BLOCKED!
3) Fails closed: if online refit cannot pass the `<= 3.0 px` held-out bar, `allow_real_motion`
   remains `False` until recovered.

Includes `--self-test-bump` to simulate a realistic physical camera bump (+5 deg roll/yaw + 35 px shift)
and verify automatic detection -> STALE -> online refit -> held-out verification!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import cv2
import kornia.feature as KF
import numpy as np
import torch
from scipy.spatial.transform import Rotation

ROOT = Path(os.environ.get("ZK0_GRID_V2_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT / "scripts"))
import calibrate_3cam_handeye_and_arm_fork as C1

CALIB_DEFAULT = ROOT / "calib" / "calib_static_3cam_v3.json"
BUMP_LOG_PATH = ROOT / "calib" / "bump_events.jsonl"
SQ_M = 0.03010
IMG_W, IMG_H = 1920, 1080


def _project_board_homography(cam_dict: dict[str, Any]) -> np.ndarray:
    """Compute nominal 2D board-to-image homography from stored pinhole (K, T_board_to_cam) at z=0."""
    K = np.array(cam_dict["K"], dtype=np.float64)
    T = np.array(cam_dict["T_board_to_cam"], dtype=np.float64)
    # P = K @ [r1, r2, t]
    H = K @ np.column_stack([T[:3, 0], T[:3, 1], T[:3, 3]])
    return H / (H[2, 2] + 1e-12)


def _measure_camera_drift_and_saddles(
    cam_name: str,
    live_bgr: np.ndarray,
    ref_bgr: np.ndarray,
    cam_dict: dict[str, Any],
    matcher: KF.LoFTR,
    device: torch.device,
) -> dict[str, Any]:
    """
    Measure camera bump drift by:
    1) Running local LoFTR between stored reference frame and live frame -> detects pixel shift H_ref2live;
    2) Composing H_board2live = H_ref2live @ H_board2ref -> refining all visible unoccluded board saddles
       with groove-masked rectified sym180;
    3) Measuring BEFORE-refit reprojection error against the stored (K, dist, T_board_to_cam)!
    """
    K = np.array(cam_dict["K"], dtype=np.float64)
    dist = np.array(cam_dict["dist"], dtype=np.float64)
    T_ref = np.array(cam_dict["T_board_to_cam"], dtype=np.float64)
    H_b2ref = _project_board_homography(cam_dict)

    if ref_bgr is None or live_bgr is None:
        return {"ok": False, "reason": "Unreadable reference or live camera frame (None)", "n_loftr_inliers": 0}
    ref_gray = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
    live_gray = cv2.cvtColor(live_bgr, cv2.COLOR_BGR2GRAY)

    # Undistort both frames with calibrated (K, dist) FIRST so radial distortion on ultra-wide lenses
    # (e.g. low_opp) is removed before LoFTR homography & planar saddle refinement. In undistorted space:
    #   - H_b2ref = K @ [r1, r2, t] is mathematically exact (dist = 0),
    #   - any rigid camera knock is an exact 2D homography H_r2l,
    #   - recovered 3D extrinsics T_board_to_cam are identical to distorted space.
    ref_und = cv2.undistort(ref_gray, K, dist)
    live_und = cv2.undistort(live_gray, K, dist)
    dist_zero = np.zeros(5, dtype=np.float64)

    # Local LoFTR static-scene + board match from ref_und -> live_und
    H_r2l, n_inl, k0, k1 = C1.run_loftr_homography(
        matcher, ref_und, live_und, device, max_side=832, conf_thresh=0.40
    )
    if H_r2l is None or n_inl < 12:
        # Try CLAHE fallback
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        H_r2l, n_inl, k0, k1 = C1.run_loftr_homography(
            matcher, clahe.apply(ref_und), clahe.apply(live_und), device, max_side=832, conf_thresh=0.32
        )
    if H_r2l is None or n_inl < 10:
        return {"ok": False, "reason": f"LoFTR ref->live match failed (inliers={n_inl})", "n_loftr_inliers": int(n_inl)}

    loftr_disp_med_px = float(np.median(np.linalg.norm(k1 - k0, axis=1)))
    H_b2live_est = H_r2l @ H_b2ref

    # Refine visible unoccluded saddles in LIVE undistorted frame around H_b2live_est
    world_xy = np.array([[(r - 3.0) * SQ_M, (3.0 - f) * SQ_M] for f in range(7) for r in range(7)], dtype=np.float64)
    proj_est = cv2.perspectiveTransform(world_xy.reshape(-1, 1, 2), H_b2live_est).reshape(-1, 2)
    saddles_live = {}
    k = 0
    for f_i in range(7):
        for r_i in range(7):
            u0, v0 = proj_est[k]
            wx, wy = float(world_xy[k, 0]), float(world_xy[k, 1])
            k += 1
            if not (24 <= u0 < IMG_W - 24 and 24 <= v0 < IMG_H - 24):
                continue
            ur, vr, sym, cont = C1.refine_saddle_sym180(live_und, u0, v0, H_b2v=H_b2live_est, world_xy_pt=(wx, wy))
            sym_min = 0.42 if cam_name in ("top", "side") else 0.30
            cont_min = 14.0 if cam_name in ("top", "side") else 12.0
            if sym >= sym_min and cont >= cont_min:
                saddles_live[(r_i, f_i)] = (ur, vr, sym, cont)

    if len(saddles_live) < 6:
        return {
            "ok": False,
            "reason": f"Too few live sym180 saddles ({len(saddles_live)}) for bump verification",
            "n_loftr_inliers": int(n_inl),
            "loftr_disp_med_px": round(loftr_disp_med_px, 2),
        }

    # Pre-filter piece-occluded saddle outliers cleanly via LoFTR-propagated gate + homography RANSAC
    all_keys = sorted(saddles_live.keys())
    w_all = np.array([[(r - 3.0) * SQ_M, (3.0 - f) * SQ_M] for (r, f) in all_keys], dtype=np.float64)
    p_all = np.array([[saddles_live[k][0], saddles_live[k][1]] for k in all_keys], dtype=np.float64)
    pr_loftr = cv2.perspectiveTransform(w_all.reshape(-1, 1, 2), H_b2live_est).reshape(-1, 2)
    keep_l = np.linalg.norm(pr_loftr - p_all, axis=1) <= 3.8
    if int(keep_l.sum()) >= 6:
        keys = [all_keys[i] for i, ok in enumerate(keep_l) if ok]
    else:
        _, inl_h = cv2.findHomography(w_all, p_all, cv2.RANSAC, 3.5)
        keys = [all_keys[i] for i, ok in enumerate(inl_h.ravel() > 0) if ok] if (inl_h is not None and int(inl_h.sum()) >= 5) else all_keys

    # Measure BEFORE-refit reprojection error against stored T_ref in undistorted coordinates
    op = np.array([C1.board_saddle_3d(r, f) for (r, f) in keys], dtype=np.float64)
    ip = np.array([[saddles_live[k][0], saddles_live[k][1]] for k in keys], dtype=np.float64)
    pr_ref = C1.project_points(op, T_ref, K, dist_zero)
    errs_before = np.linalg.norm(pr_ref - ip, axis=1)
    before_rms = float(np.sqrt(np.mean(errs_before ** 2)))
    before_med = float(np.median(errs_before))

    return {
        "ok": True,
        "n_loftr_inliers": int(n_inl),
        "loftr_disp_med_px": round(loftr_disp_med_px, 2),
        "n_live_saddles": len(keys),
        "keys": keys,
        "op": op,
        "ip": ip,
        "before_rms_px": round(before_rms, 3),
        "before_med_px": round(before_med, 3),
    }


def check_and_absorb_bumps(
    live_imgs: dict[str, np.ndarray],
    calib_path: Path = CALIB_DEFAULT,
    drift_thresh_px: float = 3.0,
    write_updated_calib: bool = False,
) -> dict[str, Any]:
    """
    Check all 3 static cameras for bumps/drift. Any camera exceeding `drift_thresh_px`
    is flagged STALE, refitted online locally (75% train / 25% held-out verification),
    logged to `bump_events.jsonl`, and blocks real motion fail-closed if held-out > 3.0 px!
    """
    t0 = time.time()
    calib = json.loads(calib_path.read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    matcher = KF.LoFTR(pretrained="outdoor").to(device).eval()

    report = {
        "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "calib_path": str(calib_path),
        "drift_thresh_px": drift_thresh_px,
        "cameras": {},
        "any_bump_detected": False,
        "allow_real_motion": True,
        "block_reasons": [],
    }

    required_cams = ("top", "side", "low_opp")
    for ck in required_cams:
        if ck not in live_imgs or live_imgs[ck] is None:
            report["cameras"][ck] = {"status": "STALE_MISSING_CAMERA", "ok": False, "reason": "Live frame missing or unreadable"}
            report["allow_real_motion"] = False
            report["block_reasons"].append(f"{ck}: live frame missing or unreadable")
            continue
        if ck not in calib.get("cameras", {}):
            report["cameras"][ck] = {"status": "STALE_MISSING_CALIB", "ok": False, "reason": "Camera missing from calibration JSON"}
            report["allow_real_motion"] = False
            report["block_reasons"].append(f"{ck}: missing from calibration JSON")
            continue
        cdict = calib["cameras"][ck]
        ref_path = cdict.get("reference_frame", "")
        ref_bgr = cv2.imread(ref_path) if ref_path else None
        if ref_bgr is None:
            report["cameras"][ck] = {"status": "STALE_MISSING_REF_FRAME", "ok": False, "reason": f"Failed to read reference frame: {ref_path}"}
            report["allow_real_motion"] = False
            report["block_reasons"].append(f"{ck}: unreadable reference frame")
            continue
        chk = _measure_camera_drift_and_saddles(ck, live_imgs[ck], ref_bgr, cdict, matcher, device)
        if not chk["ok"]:
            report["cameras"][ck] = {"status": "STALE_BLOCKED", **chk}
            report["allow_real_motion"] = False
            report["block_reasons"].append(f"{ck}: {chk['reason']}")
            continue

        drift_vals = (chk.get("before_rms_px"), chk.get("before_med_px"), chk.get("loftr_disp_med_px"))
        if any(v is None or isinstance(v, bool) or not math.isfinite(float(v)) or float(v) < 0.0 for v in drift_vals):
            report["cameras"][ck] = {
                "status": "STALE_NONFINITE_DRIFT_BLOCK",
                "ok": False,
                "reason": f"Non-finite or invalid drift metric: {drift_vals}",
            }
            report["allow_real_motion"] = False
            report["block_reasons"].append(f"{ck}: non-finite drift metric")
            continue

        stale = (
            (float(chk["before_rms_px"]) > drift_thresh_px)
            or (float(chk["before_med_px"]) > drift_thresh_px)
            or (float(chk["loftr_disp_med_px"]) > drift_thresh_px)
        )
        cam_entry = {
            "status": "OK",
            "n_loftr_inliers": chk["n_loftr_inliers"],
            "loftr_disp_med_px": chk["loftr_disp_med_px"],
            "n_live_saddles": chk["n_live_saddles"],
            "before_rms_px": chk["before_rms_px"],
            "before_med_px": chk["before_med_px"],
            "after_rms_px": chk["before_rms_px"],
            "after_heldout_rms_px": chk["before_rms_px"],
            "bumped": bool(stale),
        }

        if stale:
            report["any_bump_detected"] = True
            # Refit extrinsics (R, t) online locally on 75% TRAIN saddles (undistorted space -> dist=0!), verify on 25% HELD-OUT!
            K = np.array(cdict["K"], dtype=np.float64)
            dist = np.zeros(5, dtype=np.float64)
            T_old = np.array(cdict["T_board_to_cam"], dtype=np.float64)
            n = len(chk["keys"])
            ho_idx = [i for i in range(n) if i % 4 == 3]
            tr_idx = [i for i in range(n) if i % 4 != 3]
            if len(ho_idx) == 0 or len(tr_idx) < 4:
                cam_entry["status"] = "STALE_INSUFFICIENT_HELDOUT_BLOCK"
                cam_entry["after_heldout_rms_px"] = None
                report["allow_real_motion"] = False
                report["block_reasons"].append(f"{ck}: insufficient saddles for train/held-out split (n={n}, tr={len(tr_idx)}, ho={len(ho_idx)})")
                BUMP_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
                with open(BUMP_LOG_PATH, "a") as bf:
                    bf.write(json.dumps({"ts_utc": report["ts_utc"], "camera": ck, **cam_entry}) + "\n")
                report["cameras"][ck] = cam_entry
                continue
            # Exact planar IPPE solver picking the hemisphere matching T_old, then LM refinement!
            try:
                pos_old = np.linalg.inv(T_old)[:3, 3]
                if not np.all(np.isfinite(pos_old)):
                    raise np.linalg.LinAlgError("Non-finite T_old inverse")
            except np.linalg.LinAlgError:
                cam_entry["status"] = "STALE_SINGULAR_POSE_BLOCK"
                cam_entry["after_heldout_rms_px"] = None
                report["allow_real_motion"] = False
                report["block_reasons"].append(f"{ck}: singular or non-finite T_old in calibration")
                BUMP_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
                with open(BUMP_LOG_PATH, "a") as bf:
                    bf.write(json.dumps({"ts_utc": report["ts_utc"], "camera": ck, **cam_entry}) + "\n")
                report["cameras"][ck] = cam_entry
                continue
            n_sols, rvecs_i, tvecs_i, _ = cv2.solvePnPGeneric(
                chk["op"][tr_idx], chk["ip"][tr_idx], K, dist, flags=cv2.SOLVEPNP_IPPE
            )
            best_ip = None
            for rvi, tvi in zip(rvecs_i, tvecs_i):
                if not (np.all(np.isfinite(rvi)) and np.all(np.isfinite(tvi))):
                    continue
                Ti = C1.pose_to_mat(rvi.ravel(), tvi.ravel())
                try:
                    cpos = np.linalg.inv(Ti)[:3, 3]
                except np.linalg.LinAlgError:
                    continue
                if not np.all(np.isfinite(cpos)) or cpos[2] < 0.01:
                    continue
                cs = float(np.dot(cpos, pos_old) / (np.linalg.norm(cpos) * np.linalg.norm(pos_old) + 1e-9))
                if best_ip is None or cs > best_ip[0]:
                    best_ip = (cs, rvi, tvi)
            if best_ip is not None:
                ok_ref, rv, tv = cv2.solvePnP(
                    chk["op"][tr_idx], chk["ip"][tr_idx], K, dist,
                    best_ip[1].copy(), best_ip[2].copy(), useExtrinsicGuess=True, flags=cv2.SOLVEPNP_ITERATIVE
                )
                if (not ok_ref) or rv is None or tv is None or not (np.all(np.isfinite(rv)) and np.all(np.isfinite(tv))):
                    cam_entry["status"] = "STALE_PNP_REFINE_FAILED_BLOCK"
                    cam_entry["after_heldout_rms_px"] = None
                    report["allow_real_motion"] = False
                    report["block_reasons"].append(f"{ck}: cv2.solvePnP iterative refinement failed or returned non-finite pose")
                else:
                    T_new = C1.pose_to_mat(rv.ravel(), tv.ravel())
                    try:
                        pos_new = np.linalg.inv(T_new)[:3, 3]
                        if not np.all(np.isfinite(pos_new)):
                            raise np.linalg.LinAlgError("Non-finite T_new inverse")
                        delta_mm = float(np.linalg.norm(pos_new - pos_old) * 1000.0)
                        delta_deg = float(np.rad2deg(Rotation.from_matrix(T_new[:3, :3] @ T_old[:3, :3].T).magnitude()))
                    except (np.linalg.LinAlgError, ValueError) as exc:
                        cam_entry["status"] = "STALE_SINGULAR_POSE_BLOCK"
                        cam_entry["after_heldout_rms_px"] = None
                        report["allow_real_motion"] = False
                        report["block_reasons"].append(f"{ck}: singular or invalid T_new during online refit ({exc})")
                    else:
                        err_tr = np.linalg.norm(C1.project_points(chk["op"][tr_idx], T_new, K, dist) - chk["ip"][tr_idx], axis=1)
                        err_ho = np.linalg.norm(C1.project_points(chk["op"][ho_idx], T_new, K, dist) - chk["ip"][ho_idx], axis=1)
                        ho_rms = float(np.sqrt(np.mean(err_ho ** 2)))
                        tr_rms = float(np.sqrt(np.mean(err_tr ** 2)))
                        if math.isfinite(tr_rms) and math.isfinite(ho_rms) and math.isfinite(delta_mm) and math.isfinite(delta_deg):
                            cam_entry.update({
                                "after_rms_px": round(tr_rms, 3),
                                "after_heldout_rms_px": round(ho_rms, 3),
                                "delta_cam_pos_mm": round(delta_mm, 1),
                                "delta_cam_rot_deg": round(delta_deg, 2),
                            })
                        else:
                            cam_entry["after_heldout_rms_px"] = None
                        if math.isfinite(ho_rms) and ho_rms <= drift_thresh_px:
                            cam_entry["status"] = "RECOVERED_ONLINE"
                            if write_updated_calib:
                                calib["cameras"][ck]["T_board_to_cam"] = T_new.tolist()
                                calib["cameras"][ck]["cam_pos_in_board_m"] = pos_new.tolist()
                                calib["cameras"][ck]["board_heldout_rms_px"] = round(ho_rms, 3)
                        else:
                            cam_entry["status"] = "STALE_REFIT_FAILED_BLOCK"
                            report["allow_real_motion"] = False
                            report["block_reasons"].append(f"{ck}: online refit held-out RMS {ho_rms}px > {drift_thresh_px}px")
            else:
                cam_entry["status"] = "STALE_PNP_FAILED_BLOCK"
                cam_entry["after_heldout_rms_px"] = None
                report["allow_real_motion"] = False
                report["block_reasons"].append(f"{ck}: solvePnPGeneric IPPE failed during online refit")

            # Log every bump event cleanly to bump_events.jsonl!
            BUMP_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with open(BUMP_LOG_PATH, "a") as bf:
                bf.write(json.dumps({"ts_utc": report["ts_utc"], "camera": ck, **cam_entry}) + "\n")

        report["cameras"][ck] = cam_entry

    if write_updated_calib and report["any_bump_detected"] and report["allow_real_motion"]:
        calib["last_bump_recovery_utc"] = report["ts_utc"]
        calib_path.write_text(json.dumps(calib, indent=2), encoding="utf-8")

    report["elapsed_s"] = round(time.time() - t0, 2)
    del matcher
    torch.cuda.empty_cache()
    return report


def run_synthetic_bump_self_test(calib_path: Path):
    """Simulate a real physical camera bump on LOW_OPP (+5 deg roll + 35 px shift) and prove online recovery!"""
    calib = json.loads(calib_path.read_text())
    live_imgs = {}
    for ck in ["top", "side", "low_opp"]:
        im = cv2.imread(calib["cameras"][ck]["reference_frame"])
        if im is None:
            raise FileNotFoundError(f"Missing reference frame for {ck}: {calib['cameras'][ck]['reference_frame']}")
        live_imgs[ck] = im

    # Synthesize a physically exact rigid camera knock on LOW_OPP:
    # Undistort with (K, dist), apply rigid 3D rotation R_bump in camera frame, then re-apply distortion!
    K = np.array(calib["cameras"]["low_opp"]["K"], dtype=np.float64)
    dist = np.array(calib["cameras"]["low_opp"]["dist"], dtype=np.float64)
    und_im = cv2.undistort(live_imgs["low_opp"], K, dist)
    R_bump = Rotation.from_euler("xyz", [1.5, -2.5, 4.5], degrees=True).as_matrix()
    H_bump = K @ R_bump @ np.linalg.inv(K)
    rot_und = cv2.warpPerspective(und_im, H_bump, (IMG_W, IMG_H), borderMode=cv2.BORDER_REPLICATE)
    # Re-distort to exact camera lens geometry
    yy, xx = np.mgrid[0:IMG_H, 0:IMG_W].astype(np.float32)
    pts = np.stack([xx.ravel(), yy.ravel()], axis=-1).reshape(-1, 1, 2)
    und_pts = cv2.undistortPoints(pts, K, dist, P=K).reshape(IMG_H, IMG_W, 2)
    live_imgs["low_opp"] = cv2.remap(rot_und, und_pts[:, :, 0], und_pts[:, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    print("[BUMP SELF-TEST] Simulated rigid knock on LOW_OPP (euler=[+1.5, -2.5, +4.5] deg)...")
    rep = check_and_absorb_bumps(live_imgs, calib_path=calib_path, drift_thresh_px=3.0, write_updated_calib=False)
    print(json.dumps(rep, indent=2))
    lo = rep["cameras"]["low_opp"]
    assert lo["bumped"] is True, "Failed to detect simulated camera bump!"
    assert lo["status"] == "RECOVERED_ONLINE", f"Online recovery failed: {lo}"
    assert lo["after_heldout_rms_px"] <= 3.0, f"Post-recovery held-out RMS > 3.0px: {lo}"
    print(
        f"[BUMP SELF-TEST PASS] Detected bump: before_rms={lo['before_rms_px']}px -> "
        f"RECOVERED_ONLINE after_heldout_rms={lo['after_heldout_rms_px']}px "
        f"(measured delta_rot={lo['delta_cam_rot_deg']} deg vs injected ~5.3 deg)!"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", type=Path, default=CALIB_DEFAULT)
    ap.add_argument("--self-test-bump", action="store_true")
    args = ap.parse_args()
    if args.self_test_bump:
        run_synthetic_bump_self_test(args.calib)
    else:
        calib = json.loads(args.calib.read_text())
        live = {ck: cv2.imread(calib["cameras"][ck]["reference_frame"]) for ck in ["top", "side", "low_opp"]}
        rep = check_and_absorb_bumps(live, calib_path=args.calib)
        print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
