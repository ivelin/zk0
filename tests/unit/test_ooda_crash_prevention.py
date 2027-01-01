#!/usr/bin/env python3
"""Unmocked unit tests for reusable 3T OODA crash-prevention, view-aware & ChArUco modules.

Zero unittest.mock usage. Zero private camera images, secrets, or local machine paths.
"""

from __future__ import annotations

import pathlib
import socket
import tempfile
import threading
import time
import unittest

import cv2
import numpy as np

from ooda.charuco_dual_cam_calib import (
    DEFAULT_SQUARES_X,
    DEFAULT_SQUARES_Y,
    DEFAULT_SQUARE_LEN_M,
    _triangulate_dlt,
    build_charuco_board,
    calibrate_single_camera_charuco,
    calibrate_stereo_extrinsics,
    calibrate_stereo_extrinsics_multipose,
)
from ooda.first_responder_recovery import (
    ContactFrame,
    FirstResponderHaltError,
    FirstResponderRecovery,
    ReflexCapabilities,
    ResponderVote,
    compute_safe_hover_z,
    tx101_sim_screening_profile,
)
from ooda.spatial_3d_worker import (
    Spatial3DBackend,
    Spatial3DClient,
    Spatial3DVerdict,
    _recv_framed,
    _send_framed,
    classify_3d_clearance_verdict,
    compute_scale_locked_clearance_mm,
    normalize_low_light_linear,
)
from ooda.view_aware_planner import (
    ApproachCandidate,
    CameraViewStatus,
    fuse_best_visible_view,
    rank_approach_candidates,
)
from ooda.visual_clearance_gate import (
    ClearanceVerdict,
    crop_native_target_window,
    crop_native_workspace_roi,
    evaluate_hybrid_2d_3d_gate,
    parse_vlm_safety_veto,
    render_dual_cam_clearance_proof,
    verify_detector_self_consistency,
    verify_multiview_consistency_and_progress,
)


def _render_projected_charuco(
    board_img: np.ndarray,
    K: np.ndarray,
    rvec: np.ndarray,
    tvec: np.ndarray,
    out_w: int = 1280,
    out_h: int = 720,
) -> np.ndarray:
    bh, bw = board_img.shape[:2]
    bw_m = DEFAULT_SQUARES_X * DEFAULT_SQUARE_LEN_M
    bh_m = DEFAULT_SQUARES_Y * DEFAULT_SQUARE_LEN_M
    src_px = np.array([[0, 0], [bw - 1, 0], [bw - 1, bh - 1], [0, bh - 1]], dtype=np.float32)
    obj_3d = np.array(
        [[0.0, 0.0, 0.0], [bw_m, 0.0, 0.0], [bw_m, bh_m, 0.0], [0.0, bh_m, 0.0]],
        dtype=np.float64,
    )
    proj, _ = cv2.projectPoints(obj_3d, rvec, tvec, K, np.zeros(5))
    H = cv2.getPerspectiveTransform(src_px, proj.reshape(4, 2).astype(np.float32))
    return cv2.cvtColor(cv2.warpPerspective(board_img, H, (out_w, out_h), borderValue=200), cv2.COLOR_GRAY2BGR)


class TestOodaCrashPreventionStack(unittest.TestCase):
    def test_first_responder_five_stages_and_tx101_profile(self) -> None:
        self.assertGreaterEqual(compute_safe_hover_z(0.035), 0.085)
        tx = tx101_sim_screening_profile()
        self.assertEqual(tx.control_hz, 100.0)
        self.assertTrue(tx.has_mechanical_brake)
        self.assertEqual(tx.brake_location, "motor_high_speed_shaft")
        self.assertEqual(tx.brake_model, "SWB-03")
        self.assertEqual(tx.brake_engage_after_s, 5.0)
        self.assertTrue(tx.manual_brake_release_required)
        self.assertTrue(tx.telemetry_live_under_estop)
        self.assertTrue(tx.has_strain_gauge_fto)
        self.assertTrue(tx.has_piezo_slip)
        self.assertFalse(tx.has_tactile_barometer)  # LPS28DFW lab-only quarantine

        tm = {
            "state": np.zeros(6, dtype=np.float32),
            "current": np.array([10.0, 120.0, 90.0, 80.0, 10.0, 180.0], dtype=np.float32),
            "effort": np.zeros(6, dtype=np.float32),
            "tracking_error": np.array([0.0, 0.5, 0.4, 0.3, 0.1, 13.4], dtype=np.float32),
            "temperature": np.full(6, 26.0, dtype=np.float32),
            "voltage": np.full(6, 5.4, dtype=np.float32),
        }
        cf = ContactFrame.from_telemetry(tm)
        self.assertTrue(cf.degraded_no_tactile)
        self.assertIsNone(cf.tactile_pressure_kpa)

        with tempfile.TemporaryDirectory(prefix="zk0_fr_") as td:
            fr = FirstResponderRecovery(capabilities=ReflexCapabilities(), incidents_dir=pathlib.Path(td))
            with self.assertRaises(FirstResponderHaltError) as ctx:
                fr.handle_anomaly("DriverGrabAnomalyError", "release_stick_err=13.4%", cf)
            self.assertIn("STAGE_0_FREEZE_IN_PLACE", fr.stage_history)
            self.assertIn("STAGE_4_ESCALATE_HUMAN_SUPERVISOR", fr.stage_history)
            self.assertTrue(pathlib.Path(ctx.exception.incident_card["incident_card_path"]).is_file())

            ok_v = lambda role: (lambda f, a, c: ResponderVote(role, True, 0.95, "LIGHT_GRAZE", "ok", "reverse"))
            fr_force = FirstResponderRecovery(
                capabilities=ReflexCapabilities(),
                incidents_dir=pathlib.Path(td),
                visual_triage_fn=ok_v("visual_diagnostics"),
                physics_triage_fn=ok_v("physics_and_load"),
                sim_rehearsal_fn=ok_v("recovery_path_planner"),
                micro_step_fn=lambda s: {"ok": False, "force_rose": True, "reason": "spike"},
            )
            with self.assertRaises(FirstResponderHaltError):
                fr_force.handle_anomaly("DriverApproachContactError", "graze", cf)
            self.assertIn("STAGE_0_RE_FREEZE_IN_PLACE", fr_force.stage_history)

            # P2-1 guards: negative/NaN micro-step cap, NaN hover z, missing thermal, sanitized filename
            with self.assertRaises(ValueError):
                compute_safe_hover_z(float("nan"))
            cf_no_temp = ContactFrame.from_telemetry({"state": np.zeros(6)})
            self.assertTrue(np.isinf(cf_no_temp.max_temp_c))
            fr_neg_step = FirstResponderRecovery(
                capabilities=ReflexCapabilities(),
                incidents_dir=pathlib.Path(td),
                visual_triage_fn=ok_v("visual_diagnostics"),
                physics_triage_fn=ok_v("physics_and_load"),
                sim_rehearsal_fn=ok_v("recovery_path_planner"),
                micro_step_fn=lambda s: {"ok": True},
            )
            with self.assertRaises(FirstResponderHaltError) as ctx_neg:
                fr_neg_step.handle_anomaly(
                    "../../Evil/Path", "neg micro step", cf,
                    context={"micro_recovery_steps": [{"primitive": "rev", "delta_mm": -5.0, "delta_deg": 0.0}]},
                )
            card_p = pathlib.Path(ctx_neg.exception.incident_card["incident_card_path"]).resolve()
            self.assertEqual(card_p.parent, pathlib.Path(td).resolve())
            self.assertNotIn("..", card_p.name)
            with self.assertRaises(FirstResponderHaltError):
                fr_neg_step.handle_anomaly("ThermalMissing", "no temp", cf_no_temp)

    def test_hybrid_2d_3d_routing_demotion_and_four_laws(self) -> None:
        v2_clean = ClearanceVerdict(
            ok=True, verdict="DUAL_CAM_CLEAR", reasons=[], top_occ_frac=0.02,
            side_corridor_intrusion_frac=0.1, top_corridor_intrusion_frac=0.1,
            min_2d_margin_px=30.0, left_tip_uv=(960.0, 420.0), right_tip_uv=(1060.0, 420.0),
            target_side_uv=(1010.0, 460.0), target_top_uv=(1100.0, 540.0),
        )
        # Fast 2D allowed ONLY above z_safe in verified zero-clutter free space
        d_fast = evaluate_hybrid_2d_3d_gate(
            v2_clean, z_m=0.110, z_safe_m=0.088, scene_matches_sim_twin_hash=True, neighbors_within_60mm=0
        )
        self.assertTrue(d_fast.ok)
        self.assertEqual(d_fast.route, "FAST_2D_CLEAR")

        # Oblique Z-occlusion below z_safe MUST trigger 3D and halt
        d_mm = compute_scale_locked_clearance_mm(
            np.array([[0.20, -0.15, 0.055]]), np.array([[0.20, -0.15, 0.047]]), pad_margin_m=0.004
        )
        self.assertAlmostEqual(d_mm, 4.0, places=1)
        d_halt = evaluate_hybrid_2d_3d_gate(
            v2_clean, z_m=0.060, z_safe_m=0.088, scene_matches_sim_twin_hash=True,
            evaluator_3d_fn=lambda: classify_3d_clearance_verdict(
                d_3d_min_mm=d_mm, low_conf_frac=0.01, anchor_residual_mm=2.0,
                pinhole_calibrated=True, latency_ms=12.0, backend="dav2_small",
            ),
        )
        self.assertFalse(d_halt.ok)
        self.assertEqual(d_halt.route, "HALT_FIRST_RESPONDER")
        self.assertEqual(d_halt.recommended_speed_deg_s, 0.0)

        # VETO_ONLY demotion when uncalibrated NEVER grants clearance (neither directly nor in hybrid gate!)
        v3_uncal = classify_3d_clearance_verdict(
            d_3d_min_mm=20.0, low_conf_frac=0.0, anchor_residual_mm=None,
            pinhole_calibrated=False, latency_ms=12.0, backend="dav2_small",
        )
        self.assertEqual(v3_uncal.mode, "VETO_ONLY")
        self.assertFalse(v3_uncal.ok)
        self.assertEqual(v3_uncal.decision, "VETO_ONLY_NO_CLEARANCE")
        self.assertEqual(v3_uncal.recommended_speed_deg_s, 0.0)
        # Even if a spoofed VETO_ONLY verdict had ok=True, evaluate_hybrid_2d_3d_gate MUST block on mandatory 3D descent!
        spoofed_v3 = Spatial3DVerdict(
            ok=True, decision="CLEAR_3D", mode="VETO_ONLY", d_3d_min_mm=25.0,
            recommended_speed_deg_s=5.0, low_conf_frac=0.0, anchor_residual_mm=None,
            latency_ms=5.0, backend="spoof", reasons=[],
        )
        d_uncal_descent = evaluate_hybrid_2d_3d_gate(
            v2_clean, z_m=0.060, z_safe_m=0.088, scene_matches_sim_twin_hash=True,
            evaluator_3d_fn=lambda: spoofed_v3,
        )
        self.assertFalse(d_uncal_descent.ok)
        self.assertEqual(d_uncal_descent.route, "HALT_FIRST_RESPONDER")
        # Multiview check failure MUST block even with METRIC_CERTIFIED 3D!
        v3_cert = classify_3d_clearance_verdict(
            d_3d_min_mm=20.0, low_conf_frac=0.01, anchor_residual_mm=2.0,
            pinhole_calibrated=True, latency_ms=10.0, backend="dav2_small",
        )
        self.assertTrue(v3_cert.ok)
        d_mv_fail = evaluate_hybrid_2d_3d_gate(
            v2_clean, z_m=0.110, z_safe_m=0.088, scene_matches_sim_twin_hash=True,
            multiview_check={"ok": False, "reasons": ["LAW4_STRICT_PROGRESS_STALL"], "requires_recalibration": False},
            evaluator_3d_fn=lambda: v3_cert,
        )
        self.assertFalse(d_mv_fail.ok)
        self.assertEqual(d_mv_fail.route, "HALT_FIRST_RESPONDER")
        # evaluator_3d_fn raising exception MUST fail closed
        d_exc = evaluate_hybrid_2d_3d_gate(
            v2_clean, z_m=0.060, z_safe_m=0.088, scene_matches_sim_twin_hash=True,
            evaluator_3d_fn=lambda: (_ for _ in ()).throw(RuntimeError("gpu boom")),
        )
        self.assertFalse(d_exc.ok)
        self.assertEqual(d_exc.route, "HALT_FIRST_RESPONDER")

        # Laws 1-4 + cropping + VLM fail-closed + P2 edge cases (bool conf, ru<=lu, side FK gap, <560px render)
        sc = verify_detector_self_consistency(
            {"separated": True, "left_tip_uv": [855.0, 516.0], "right_tip_uv": [1010.0, 473.0],
             "gap_px": 155.0, "midpoint_uv": [932.5, 494.5]},
            expected_gap_px=96.0, roi_floor_y=517.0,
        )
        self.assertFalse(sc["ok"])
        sc_swapped = verify_detector_self_consistency(
            {"separated": True, "left_tip_uv": [1010.0, 450.0], "right_tip_uv": [910.0, 450.0],
             "gap_px": 100.0, "midpoint_uv": [960.0, 450.0]},
            expected_gap_px=100.0,
        )
        self.assertFalse(sc_swapped["ok"])
        mv = verify_multiview_consistency_and_progress(
            (0.200, -0.150), (0.212, -0.150), (0.185, -0.150), prev_err_mm=10.0, cur_err_mm=9.0
        )
        self.assertFalse(mv["ok"])
        self.assertTrue(mv["requires_recalibration"])
        # Side differs > 10 mm from FK even when TOP matches FK exactly!
        mv_side_gap = verify_multiview_consistency_and_progress(
            (0.200, -0.150), (0.215, -0.150), (0.200, -0.150)
        )
        self.assertTrue(mv_side_gap["requires_recalibration"])
        self.assertFalse(parse_vlm_safety_veto(None)["allow"])
        self.assertFalse(parse_vlm_safety_veto({"verdict": "NO_VETO", "confidence": True, "non_target_collision_risk": False})["allow"])
        self.assertTrue(parse_vlm_safety_veto('{"verdict":"NO_VETO","confidence":0.92,"non_target_collision_risk":false}')["allow"])

        img = np.full((1080, 1920, 3), 40, dtype=np.uint8)
        K = np.array([[1290.0, 0.0, 960.0], [0.0, 1290.0, 540.0], [0.0, 0.0, 1.0]])
        _, K_c, _ = crop_native_workspace_roi(img, (400, 120, 1400, 920), K_full=K)
        self.assertEqual(K_c[0, 2], 560.0)
        win, _, _ = crop_native_target_window(img, (1000.0, 500.0), window_px=560)
        self.assertEqual(win.shape[:2], (560, 560))
        norm = normalize_low_light_linear(win)
        self.assertGreater(float(norm.mean()), 200.0)
        # Small frame (<560x560) render must not crash
        small = np.full((240, 320, 3), 80, dtype=np.uint8)
        with tempfile.TemporaryDirectory(prefix="zk0_proof_") as td_p:
            out_p = render_dual_cam_clearance_proof(small, small, v2_clean, d_fast, pathlib.Path(td_p) / "proof.jpg")
            self.assertTrue(out_p.is_file())

    def test_af_unix_ipc_worker_and_view_aware_and_charuco(self) -> None:
        # 1. Fail-closed spatial_3d_worker edge cases (empty obstacles, negative/NaN residual, NaN low_conf, bad shapes, future ts)
        self.assertLess(compute_scale_locked_clearance_mm(np.array([[0.2, 0.0, 0.1]]), np.empty((0, 3))), 0.0)
        v_neg_res = classify_3d_clearance_verdict(
            d_3d_min_mm=20.0, low_conf_frac=0.0, anchor_residual_mm=-1.0,
            pinhole_calibrated=True, latency_ms=5.0, backend="test",
        )
        self.assertFalse(v_neg_res.ok)
        self.assertEqual(v_neg_res.mode, "VETO_ONLY")
        v_nan_lc = classify_3d_clearance_verdict(
            d_3d_min_mm=20.0, low_conf_frac=float("nan"), anchor_residual_mm=1.0,
            pinhole_calibrated=True, latency_ms=5.0, backend="test",
        )
        self.assertFalse(v_nan_lc.ok)

        # Uncertified server MUST NOT trust caller-spoofed pinhole_calibrated=True!
        backend_uncal = Spatial3DBackend(offline_only=True)
        resp_spoof = backend_uncal.evaluate_request({
            "jaw_points_xyz_m": [[0.2, -0.15, 0.08]],
            "obstacle_points_xyz_m": [[0.2, -0.15, 0.05]],
            "low_conf_frac": 0.01, "anchor_residual_mm": 1.5, "pinhole_calibrated": True,
        })
        self.assertFalse(resp_spoof["ok"])
        self.assertEqual(resp_spoof["mode"], "VETO_ONLY")

        # 2. Zero-contact dual-camera ChArUco pinhole, single-pair holdout, & multi-pose Kabsch certification
        board, _ = build_charuco_board()
        b_img = board.generateImage((1400, 1000), marginSize=0, borderBits=1)
        K_gt = np.array([[1050.0, 0.0, 640.0], [0.0, 1050.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        poses = [
            (np.array([0.15, -0.10, 0.05]), np.array([-0.10, -0.07, 0.45])),
            (np.array([-0.25, 0.18, -0.12]), np.array([-0.08, -0.08, 0.50])),
            (np.array([0.32, 0.22, 0.18]), np.array([-0.11, -0.06, 0.48])),
            (np.array([-0.18, -0.28, 0.10]), np.array([-0.09, -0.09, 0.52])),
            (np.array([0.28, -0.24, -0.16]), np.array([-0.12, -0.05, 0.46])),
            (np.array([-0.30, 0.10, 0.22]), np.array([-0.07, -0.09, 0.55])),
        ]
        cal = calibrate_single_camera_charuco([_render_projected_charuco(b_img, K_gt, r, t) for r, t in poses], board=board)
        self.assertTrue(cal["ok"])
        self.assertLess(cal["rms_px"], 1.0)
        K_e, d_e = np.asarray(cal["K"], dtype=np.float64), np.asarray(cal["dist"], dtype=np.float64)

        # Single-pair uses 75/25 held-out split and NEVER unlocks METRIC_CERTIFIED
        st = calibrate_stereo_extrinsics(
            K_e, d_e, K_e, d_e,
            _render_projected_charuco(b_img, K_gt, np.array([0.08, -0.05, 0.02]), np.array([-0.10, -0.07, 0.46])),
            _render_projected_charuco(b_img, K_gt, np.array([0.52, -0.35, 0.12]), np.array([-0.11, -0.06, 0.52])),
            board=board,
        )
        self.assertTrue(st["ok"])
        self.assertFalse(st["unlocks_metric_certified"])
        self.assertGreaterEqual(st["heldout_corners"], 4)
        self.assertLess(st["triangulation_rms_mm"], 2.0)

        # Multi-pose stereo with fixed rigid transform R_ab, T_ab (baseline ~0.22 m) across 6 poses (4 train + 2 holdout)
        R_ab_gt, _ = cv2.Rodrigues(np.array([0.05, -0.35, 0.04]))
        T_ab_gt = np.array([0.22, -0.03, 0.06], dtype=np.float64)
        shared_pairs = []
        for r_a, t_a in poses:
            Ra, _ = cv2.Rodrigues(r_a)
            Rb = R_ab_gt @ Ra
            tb = R_ab_gt @ t_a + T_ab_gt
            r_b, _ = cv2.Rodrigues(Rb)
            fa = _render_projected_charuco(b_img, K_gt, r_a, t_a)
            fb = _render_projected_charuco(b_img, K_gt, r_b.ravel(), tb)
            shared_pairs.append((fa, fb))
        mp_small = calibrate_stereo_extrinsics_multipose(
            K_e, d_e, K_e, d_e, shared_pairs[:2], board=board, holdout_count=1
        )
        self.assertFalse(mp_small["unlocks_metric_certified"])  # 1 train + 1 holdout MUST NOT certify!
        mp_full = calibrate_stereo_extrinsics_multipose(
            K_e, d_e, K_e, d_e, shared_pairs, board=board, holdout_count=2,
            cam_a_rms_px=cal["rms_px"], cam_b_rms_px=cal["rms_px"],
        )
        self.assertTrue(mp_full["ok"])
        self.assertTrue(mp_full["unlocks_metric_certified"])
        self.assertEqual(mp_full["metric_method"], "rigid_se3_kabsch_procrustes_det_pos1")
        self.assertLess(mp_full["heldout_triangulation_rms_mm"], 2.0)

        # Singular DLT guard returns NaN instead of dividing by zero
        P_zero = np.zeros((3, 4), dtype=np.float64)
        X_sing = _triangulate_dlt(P_zero, P_zero, np.array([[0.0], [0.0]]), np.array([[0.0], [0.0]]))
        self.assertTrue(np.all(np.isnan(X_sing)))

        # 3. Real AF_UNIX IPC worker backed by verified ChArUco manifest + client fail-closed guards
        with tempfile.TemporaryDirectory(prefix="zk0_ipc_") as td:
            sock_p = str(pathlib.Path(td) / "worker.sock")
            backend = Spatial3DBackend(offline_only=True, calib_manifest=mp_full)
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            srv.bind(sock_p)
            srv.listen(4)
            stop = threading.Event()

            def _loop() -> None:
                srv.settimeout(1.0)
                while not stop.is_set():
                    try:
                        conn, _ = srv.accept()
                    except socket.timeout:
                        continue
                    with conn:
                        _send_framed(conn, backend.evaluate_request(_recv_framed(conn)))

            th = threading.Thread(target=_loop, daemon=True)
            th.start()
            try:
                cli = Spatial3DClient(socket_path=sock_p, timeout_ms=400.0)
                self.assertTrue(cli.health()["ok"])
                res = cli.evaluate_3d_clearance(
                    {"jaw_points_xyz_m": [[0.2, -0.15, 0.08]], "obstacle_points_xyz_m": [[0.2, -0.15, 0.05]],
                     "low_conf_frac": 0.01, "anchor_residual_mm": 2.0},
                    capture_monotonic_s=time.monotonic(), q_snap_deg=[0.0] * 6, q_now_deg=[0.0] * 6,
                )
                self.assertTrue(res.ok)
                self.assertEqual(res.mode, "METRIC_CERTIFIED")

                # Future/negative staleness and mismatched joint shapes fail closed cleanly
                res_future = cli.evaluate_3d_clearance(
                    {"jaw_points_xyz_m": [[0.2, -0.15, 0.08]], "obstacle_points_xyz_m": [[0.2, -0.15, 0.05]]},
                    capture_monotonic_s=time.monotonic() + 2.0, q_snap_deg=[0.0] * 6, q_now_deg=[0.0] * 6,
                )
                self.assertFalse(res_future.ok)
                res_mismatch = cli.evaluate_3d_clearance(
                    {"jaw_points_xyz_m": [[0.2, -0.15, 0.08]], "obstacle_points_xyz_m": [[0.2, -0.15, 0.05]]},
                    capture_monotonic_s=time.monotonic(), q_snap_deg=[0.0] * 6, q_now_deg=[0.0] * 4,
                )
                self.assertFalse(res_mismatch.ok)
                res_nan_q = cli.evaluate_3d_clearance(
                    {"jaw_points_xyz_m": [[0.2, -0.15, 0.08]], "obstacle_points_xyz_m": [[0.2, -0.15, 0.05]]},
                    capture_monotonic_s=time.monotonic(), q_snap_deg=[0.0] * 6, q_now_deg=[float("nan")] * 6,
                )
                self.assertFalse(res_nan_q.ok)
            finally:
                stop.set()
                th.join(timeout=2.0)
                srv.close()

            down = Spatial3DClient(socket_path=str(pathlib.Path(td) / "none.sock")).evaluate_3d_clearance(
                {"jaw_points_xyz_m": [[0.2, -0.15, 0.08]], "obstacle_points_xyz_m": [[0.2, -0.15, 0.05]]},
                capture_monotonic_s=time.monotonic(), q_snap_deg=[0.0] * 6, q_now_deg=[0.0] * 6,
            )
            self.assertFalse(down.ok)
            self.assertEqual(down.decision, "WORKER_UNAVAILABLE")

        # 4. View-aware occlusion planning (zero new sensors) + NaN & 3-camera pair checks
        self.assertEqual(CameraViewStatus("bad", float("nan"), 0.9, True).visibility_score, 0.0)
        dec_3cam_disagree = fuse_best_visible_view([
            CameraViewStatus("c1", 0.9, 0.9, True, estimated_xy_m=(0.100, 0.100)),
            CameraViewStatus("c2", 0.9, 0.9, True, estimated_xy_m=(0.101, 0.100)),
            CameraViewStatus("c3", 0.9, 0.9, True, estimated_xy_m=(0.125, 0.100)),
        ])
        self.assertFalse(dec_3cam_disagree.ok)
        self.assertEqual(dec_3cam_disagree.action, "RETRACT_AND_REOBSERVE")
        dec_nan_xy = fuse_best_visible_view([
            CameraViewStatus("c1", 0.9, 0.9, True, estimated_xy_m=(0.100, 0.100)),
            CameraViewStatus("c2", 0.9, 0.9, True, estimated_xy_m=(float("nan"), 0.100)),
        ])
        self.assertFalse(dec_nan_xy.ok)

        ranked = rank_approach_candidates([
            ApproachCandidate("occluded_wr0", 0.0, 0.0, 0.0, 18.0, {"top": 0.15, "side": 0.50}, {"top": 0.10, "side": 0.50}),
            ApproachCandidate("clear_wr90", 30.0, 90.0, -15.0, 16.0, {"top": 0.85, "side": 0.92}, {"top": 0.82, "side": 0.90}),
        ])
        self.assertEqual(ranked[0].label, "clear_wr90")
        self.assertTrue(ranked[0].feasible)
        dec_single = fuse_best_visible_view([
            CameraViewStatus("top", 0.10, 0.10, self_consistent=False),
            CameraViewStatus("side", 0.90, 0.88, self_consistent=True, estimated_xy_m=(0.15, -0.15)),
        ])
        self.assertTrue(dec_single.ok)
        self.assertEqual(dec_single.action, "PROCEED_SINGLE_VIEW")


if __name__ == "__main__":
    unittest.main()
