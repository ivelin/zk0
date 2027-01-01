#!/usr/bin/env python3
"""Persistent Local Apache-2.0 SOTA 3D Spatial Worker & Fail-Closed IPC Client.

Scope: SO-101 only, TX-101 parity owed.

Shared across BOTH:
  - Phase A (Tier 1 Planner, Torque=0): Sim-Twin 3D obstacle heightfield & unknown-occupancy prisms.
  - Phase B (Tier 2 Navigator, stationary hover hold): live 3D clearance (`d_3d_min_mm`) on
    native 1:1 target+jaw crops when the 2D Doubt Threshold triggers or when descending <= z_safe.

Strictly permissive OSS only (Apache-2.0 / MIT, zero CUDA-only compiled extensions):
  - Segmentation: facebook/sam2.1-hiera-tiny (Apache-2.0, native transformers.Sam2Model)
  - 3D Depth/Recon: depth-anything/Depth-Anything-V2-Small-hf (HF AutoModelForDepthEstimation),
                    depth-anything/DA3-SMALL / DA3METRIC-LARGE (native depth_anything_3 loader),
                    or facebook/map-anything-apache (native mapanything loader — NEVER CC-BY-NC weights!)

Safety invariants enforced by construction:
  1. Split geometry roles: jaws come from FK + FK-seeded SAM 2.1 (never raw depth on matte black
     tape); 3D depth measures scene obstacles and inflates low-confidence pixels to keep-out prisms.
  2. Seat 3 10 mm demotion rule: unless a server-verified dual-camera pinhole `(K, dist, R, t)`
     calibration manifest proves `<= 10.0 mm` held-out 3D error (`unlocks_metric_certified=True`
     and `0 <= anchor_residual_mm <= 10.0`), 3D verdicts run strictly in `VETO_ONLY` mode
     (can STOP/HOLD, NEVER grant metric clearance or override a 2D/G8 abort).
  3. IPC contract (Seat 2): AF_UNIX socket (`0o600`, no symlinks), hard 500 ms timeout, 600 ms
     frame-staleness cutoff (rejecting negative/future timestamps), 0.5 deg joint-motion cutoff,
     strictly FAIL-CLOSED (never falls back to 2D on timeout/down/NaN/shape-mismatch).
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import json
import math
import os
import pathlib
import socket
import struct
import tempfile
import time
from typing import Any

import cv2
import numpy as np

DEFAULT_SOCKET_PATH = str(
    pathlib.Path(os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir()) / "zk0_spatial_3d_worker.sock"
)
DEFAULT_IPC_TIMEOUT_MS = 500.0
DEFAULT_MAX_STALENESS_MS = 600.0
DEFAULT_MAX_JOINT_DELTA_DEG = 0.5
PINHOLE_DEMOTION_ERR_MM = 10.0

APPROVED_3D_MODELS = {
    "sam2": "facebook/sam2.1-hiera-tiny",
    "dav2_small": "depth-anything/Depth-Anything-V2-Small-hf",
    "da3_small": "depth-anything/DA3-SMALL",
    "da3_metric_large": "depth-anything/DA3METRIC-LARGE",
    "map_anything_apache": "facebook/map-anything-apache",
}


class Spatial3DWorkerUnavailableError(RuntimeError):
    """Raised fail-closed when the 3D spatial IPC worker is down, timed out, or stale."""


@dataclasses.dataclass
class Spatial3DVerdict:
    ok: bool
    decision: str  # CLEAR_3D | SLOW_3D | VETO_STOP | LOW_CONF_ABORT | WORKER_UNAVAILABLE
    mode: str  # METRIC_CERTIFIED | VETO_ONLY
    d_3d_min_mm: float | None
    recommended_speed_deg_s: float
    low_conf_frac: float
    anchor_residual_mm: float | None
    latency_ms: float
    backend: str
    reasons: list[str]
    obstacle_max_z_m: float | None = None
    unknown_occupancy_prisms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def normalize_low_light_linear(crop_bgr: np.ndarray, target_p98: float = 245.0) -> np.ndarray:
    """Linear p98 gain normalization for low-light stability (avoids CLAHE halo artifacts)."""
    f = crop_bgr.astype(np.float32)
    p98 = float(np.percentile(f, 98))
    if 5.0 < p98 < 200.0:
        f = np.clip(f * (float(target_p98) / p98), 0.0, 255.0)
    return f.astype(np.uint8)


def compute_scale_locked_clearance_mm(
    jaw_points_xyz_m: np.ndarray,
    obstacle_points_xyz_m: np.ndarray,
    pad_margin_m: float = 0.004,
) -> float:
    """Compute exact 3D Euclidean clearance (mm) between jaw swept points and obstacle cloud.

    Strictly fail-closed: returns -1.0 if either point cloud is empty, non-finite, malformed,
    or if pad_margin_m is negative/non-finite (never returns 999.0 mm on empty obstacles).
    """
    if not math.isfinite(float(pad_margin_m)) or float(pad_margin_m) < 0.0:
        return -1.0
    try:
        j_raw = np.asarray(jaw_points_xyz_m, dtype=np.float64)
        o_raw = np.asarray(obstacle_points_xyz_m, dtype=np.float64)
        if j_raw.size == 0 or o_raw.size == 0 or (j_raw.size % 3 != 0) or (o_raw.size % 3 != 0):
            return -1.0
        j_pts = j_raw.reshape(-1, 3)
        o_pts = o_raw.reshape(-1, 3)
    except Exception:
        return -1.0
    if not (np.all(np.isfinite(j_pts)) and np.all(np.isfinite(o_pts))):
        return -1.0
    # Vectorized exact pairwise L2 (small corridor point clouds: < 5 ms CPU)
    diff = j_pts[:, None, :] - o_pts[None, :, :]
    dists_m = np.linalg.norm(diff, axis=2)
    min_d_m = float(np.min(dists_m)) - float(pad_margin_m)
    return round(min_d_m * 1000.0, 2)


def classify_3d_clearance_verdict(
    *,
    d_3d_min_mm: float | None,
    low_conf_frac: float,
    anchor_residual_mm: float | None,
    pinhole_calibrated: bool,
    latency_ms: float,
    backend: str,
    max_low_conf_frac: float = 0.05,
    max_anchor_residual_mm: float = 5.0,
    min_clear_mm: float = 8.0,
    fast_clear_mm: float = 12.0,
    obstacle_max_z_m: float | None = None,
    unknown_occupancy_prisms: int = 0,
) -> Spatial3DVerdict:
    """Apply panel speed-tiering, fail-closed confidence, and Seat 3 10 mm demotion rule.

    In `VETO_ONLY` mode (uncalibrated or invalid/excessive anchor residual), this function
    NEVER returns `ok=True` or `decision="CLEAR_3D"` — it can only veto or hold at 0 deg/s.
    """
    reasons: list[str] = []
    anchor_valid = (
        anchor_residual_mm is not None
        and not isinstance(anchor_residual_mm, bool)
        and math.isfinite(float(anchor_residual_mm))
        and float(anchor_residual_mm) >= 0.0
    )
    metric_certified = (
        bool(pinhole_calibrated)
        and anchor_valid
        and float(anchor_residual_mm) <= PINHOLE_DEMOTION_ERR_MM
    )
    mode = "METRIC_CERTIFIED" if metric_certified else "VETO_ONLY"
    if not metric_certified:
        reasons.append(
            f"demoted_to_VETO_ONLY(pinhole_calibrated={pinhole_calibrated},anchor_res_mm={anchor_residual_mm})"
        )

    low_conf_valid = (
        low_conf_frac is not None
        and not isinstance(low_conf_frac, bool)
        and math.isfinite(float(low_conf_frac))
        and 0.0 <= float(low_conf_frac) <= 1.0
    )
    safe_low_conf = round(float(low_conf_frac), 4) if low_conf_valid else 1.0
    safe_anchor = round(float(anchor_residual_mm), 2) if anchor_valid else None
    safe_latency = round(float(latency_ms), 2) if math.isfinite(float(latency_ms)) else 0.0

    if not low_conf_valid:
        reasons.append(f"invalid_or_nan_low_conf_frac:{low_conf_frac}")
        return Spatial3DVerdict(
            ok=False,
            decision="LOW_CONF_ABORT",
            mode=mode,
            d_3d_min_mm=None,
            recommended_speed_deg_s=0.0,
            low_conf_frac=1.0,
            anchor_residual_mm=safe_anchor,
            latency_ms=safe_latency,
            backend=backend,
            reasons=reasons,
            obstacle_max_z_m=obstacle_max_z_m,
            unknown_occupancy_prisms=max(1, int(unknown_occupancy_prisms)),
        )

    if anchor_residual_mm is not None and not anchor_valid:
        reasons.append(f"invalid_negative_or_nan_anchor_residual:{anchor_residual_mm}")
        return Spatial3DVerdict(
            ok=False,
            decision="LOW_CONF_ABORT",
            mode="VETO_ONLY",
            d_3d_min_mm=None,
            recommended_speed_deg_s=0.0,
            low_conf_frac=safe_low_conf,
            anchor_residual_mm=None,
            latency_ms=safe_latency,
            backend=backend,
            reasons=reasons,
            obstacle_max_z_m=obstacle_max_z_m,
            unknown_occupancy_prisms=max(1, int(unknown_occupancy_prisms)),
        )

    if (
        d_3d_min_mm is None
        or isinstance(d_3d_min_mm, bool)
        or not math.isfinite(float(d_3d_min_mm))
        or float(d_3d_min_mm) < 0.0
    ):
        reasons.append("invalid_or_nan_3d_clearance")
        return Spatial3DVerdict(
            ok=False,
            decision="LOW_CONF_ABORT",
            mode=mode,
            d_3d_min_mm=None,
            recommended_speed_deg_s=0.0,
            low_conf_frac=safe_low_conf,
            anchor_residual_mm=safe_anchor,
            latency_ms=safe_latency,
            backend=backend,
            reasons=reasons,
            obstacle_max_z_m=obstacle_max_z_m,
            unknown_occupancy_prisms=max(1, int(unknown_occupancy_prisms)),
        )

    if float(low_conf_frac) > max_low_conf_frac:
        reasons.append(f"corridor_low_conf={float(low_conf_frac):.3f}>{max_low_conf_frac:.3f}->keepout_prism")
        return Spatial3DVerdict(
            ok=False,
            decision="LOW_CONF_ABORT",
            mode=mode,
            d_3d_min_mm=0.0,
            recommended_speed_deg_s=0.0,
            low_conf_frac=safe_low_conf,
            anchor_residual_mm=safe_anchor,
            latency_ms=safe_latency,
            backend=backend,
            reasons=reasons,
            obstacle_max_z_m=obstacle_max_z_m,
            unknown_occupancy_prisms=max(1, int(unknown_occupancy_prisms)),
        )

    if anchor_valid and float(anchor_residual_mm) > max_anchor_residual_mm:
        reasons.append(f"scale_anchor_residual={float(anchor_residual_mm):.2f}mm>{max_anchor_residual_mm:.1f}mm")
        return Spatial3DVerdict(
            ok=False,
            decision="LOW_CONF_ABORT",
            mode=mode,
            d_3d_min_mm=round(float(d_3d_min_mm), 2),
            recommended_speed_deg_s=0.0,
            low_conf_frac=safe_low_conf,
            anchor_residual_mm=safe_anchor,
            latency_ms=safe_latency,
            backend=backend,
            reasons=reasons,
            obstacle_max_z_m=obstacle_max_z_m,
            unknown_occupancy_prisms=max(1, int(unknown_occupancy_prisms)),
        )

    if float(d_3d_min_mm) < min_clear_mm:
        reasons.append(f"d_3d_min={float(d_3d_min_mm):.2f}mm<{min_clear_mm:.1f}mm")
        return Spatial3DVerdict(
            ok=False,
            decision="VETO_STOP",
            mode=mode,
            d_3d_min_mm=round(float(d_3d_min_mm), 2),
            recommended_speed_deg_s=0.0,
            low_conf_frac=safe_low_conf,
            anchor_residual_mm=safe_anchor,
            latency_ms=safe_latency,
            backend=backend,
            reasons=reasons,
            obstacle_max_z_m=obstacle_max_z_m,
            unknown_occupancy_prisms=int(unknown_occupancy_prisms),
        )

    # Seat 3 demotion hard rule: VETO_ONLY can NEVER grant clearance (`ok=True` / `CLEAR_3D`)!
    if mode != "METRIC_CERTIFIED":
        reasons.append("VETO_ONLY_cannot_grant_3d_clearance_hold_0_dps")
        return Spatial3DVerdict(
            ok=False,
            decision="VETO_ONLY_NO_CLEARANCE",
            mode="VETO_ONLY",
            d_3d_min_mm=round(float(d_3d_min_mm), 2),
            recommended_speed_deg_s=0.0,
            low_conf_frac=safe_low_conf,
            anchor_residual_mm=safe_anchor,
            latency_ms=safe_latency,
            backend=backend,
            reasons=reasons,
            obstacle_max_z_m=obstacle_max_z_m,
            unknown_occupancy_prisms=int(unknown_occupancy_prisms),
        )

    if float(d_3d_min_mm) < fast_clear_mm:
        speed = 3.0
        decision = "SLOW_3D"
    else:
        speed = 5.0
        decision = "CLEAR_3D"

    return Spatial3DVerdict(
        ok=True,
        decision=decision,
        mode=mode,
        d_3d_min_mm=round(float(d_3d_min_mm), 2),
        recommended_speed_deg_s=speed,
        low_conf_frac=safe_low_conf,
        anchor_residual_mm=safe_anchor,
        latency_ms=safe_latency,
        backend=backend,
        reasons=reasons,
        obstacle_max_z_m=obstacle_max_z_m,
        unknown_occupancy_prisms=int(unknown_occupancy_prisms),
    )


class Spatial3DBackend:
    """In-process Apache-2.0 3D spatial engine (runs inside the persistent GPU worker or Phase A).

    Loads cached `facebook/sam2.1-hiera-tiny` + optional Apache-2.0 depth model:
      - `depth-anything/Depth-Anything-V2-Small-hf` via HF `AutoModelForDepthEstimation`
      - `depth-anything/DA3-SMALL` / `DA3METRIC-LARGE` via native `depth_anything_3` loader
      - `facebook/map-anything-apache` via native `mapanything` loader

    Server-side calibration authority: `pinhole_calibrated` is NEVER blindly trusted from the
    request payload; `METRIC_CERTIFIED` requires a server-verified `calib_manifest` (or
    `calib_json_path`) with `unlocks_metric_certified=True` and measured held-out residual.
    """

    def __init__(
        self,
        prefer_device: str = "auto",
        offline_only: bool = True,
        calib_manifest: dict[str, Any] | None = None,
        calib_json_path: str | pathlib.Path | None = None,
    ) -> None:
        self.prefer_device = prefer_device
        self.offline_only = offline_only
        self._sam2_model: Any = None
        self._sam2_proc: Any = None
        self._depth_model: Any = None
        self._depth_proc: Any = None
        self._depth_loader_kind: str = "none"
        self._depth_model_id: str = "unloaded"
        self._device: str = "cpu"
        self._server_pinhole_certified: bool = False
        self._server_anchor_residual_mm: float | None = None
        if calib_json_path is not None:
            p = pathlib.Path(calib_json_path)
            if p.is_file():
                calib_manifest = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(calib_manifest, dict):
            self._bind_calibration_manifest(calib_manifest)

    def _bind_calibration_manifest(self, manifest: dict[str, Any]) -> None:
        """Bind server-trusted calibration state from a ChArUco multipose manifest."""
        unlocked = bool(manifest.get("unlocks_metric_certified", False)) and bool(manifest.get("ok", False))
        mp = manifest.get("stereo_multipose") if isinstance(manifest.get("stereo_multipose"), dict) else manifest
        rms = mp.get("heldout_triangulation_rms_mm")
        if unlocked and rms is not None and not isinstance(rms, bool) and math.isfinite(float(rms)) and 0.0 <= float(rms) <= PINHOLE_DEMOTION_ERR_MM:
            self._server_pinhole_certified = True
            self._server_anchor_residual_mm = float(rms)
        else:
            self._server_pinhole_certified = False
            self._server_anchor_residual_mm = None

    def probe_capabilities(self) -> dict[str, Any]:
        import sys

        info: dict[str, Any] = {
            "approved_models": dict(APPROVED_3D_MODELS),
            "sam2_loaded": self._sam2_model is not None,
            "depth_loaded": self._depth_model is not None,
            "depth_loader_kind": self._depth_loader_kind,
            "depth_model_id": self._depth_model_id,
            "server_pinhole_certified": self._server_pinhole_certified,
            "server_anchor_residual_mm": self._server_anchor_residual_mm,
            "device": self._device,
        }
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None:
            info["torch_version"] = getattr(torch_mod, "__version__", None)
            info["cuda_available"] = bool(torch_mod.cuda.is_available())
            if info["cuda_available"]:
                info["gpu_name"] = torch_mod.cuda.get_device_name(0)
        else:
            info["torch_version"] = None
            info["cuda_available"] = False
        return info

    def load_models(
        self,
        depth_model_id: str = "depth-anything/Depth-Anything-V2-Small-hf",
        strict_depth: bool = False,
    ) -> dict[str, Any]:
        """Warm-load SAM 2.1 Hiera Tiny and Apache-2.0 depth model via its native loader."""
        if depth_model_id not in set(APPROVED_3D_MODELS.values()):
            raise ValueError(f"Unapproved 3D model id: {depth_model_id!r}")
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation, Sam2Model, Sam2Processor

        if self.prefer_device == "auto":
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._device = self.prefer_device

        t0 = time.perf_counter()
        self._sam2_proc = Sam2Processor.from_pretrained(
            APPROVED_3D_MODELS["sam2"], local_files_only=self.offline_only
        )
        self._sam2_model = Sam2Model.from_pretrained(
            APPROVED_3D_MODELS["sam2"], local_files_only=self.offline_only
        ).to(self._device).eval()

        depth_loaded = False
        depth_err = ""
        try:
            if depth_model_id == APPROVED_3D_MODELS["dav2_small"]:
                self._depth_proc = AutoImageProcessor.from_pretrained(
                    depth_model_id, local_files_only=self.offline_only
                )
                self._depth_model = AutoModelForDepthEstimation.from_pretrained(
                    depth_model_id, local_files_only=self.offline_only
                ).to(self._device).eval()
                self._depth_loader_kind = "hf_depth_estimation"
                self._depth_model_id = depth_model_id
                depth_loaded = True
            elif depth_model_id in (APPROVED_3D_MODELS["da3_small"], APPROVED_3D_MODELS["da3_metric_large"]):
                from depth_anything_3.api import DepthAnything3  # native DA3 loader

                self._depth_proc = None
                self._depth_model = DepthAnything3.from_pretrained(
                    depth_model_id, local_files_only=self.offline_only
                ).to(self._device).eval()
                self._depth_loader_kind = "native_da3"
                self._depth_model_id = depth_model_id
                depth_loaded = True
            elif depth_model_id == APPROVED_3D_MODELS["map_anything_apache"]:
                from mapanything.models import MapAnything  # native MapAnything loader

                self._depth_proc = None
                self._depth_model = MapAnything.from_pretrained(
                    depth_model_id, local_files_only=self.offline_only
                ).to(self._device).eval()
                self._depth_loader_kind = "native_mapanything"
                self._depth_model_id = depth_model_id
                depth_loaded = True
            else:
                raise ValueError(f"No native loader registered for {depth_model_id!r}")
        except Exception as exc:
            depth_err = f"{type(exc).__name__}: {exc}"
            self._depth_model = None
            self._depth_proc = None
            self._depth_loader_kind = "load_failed"
            self._depth_model_id = "depth_load_failed"
            if strict_depth:
                raise RuntimeError(f"Failed to load {depth_model_id}: {depth_err}") from exc

        return {
            "device": self._device,
            "sam2_loaded": True,
            "depth_loaded": depth_loaded,
            "depth_loader_kind": self._depth_loader_kind,
            "depth_model_id": self._depth_model_id,
            "depth_err": depth_err,
            "load_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    def estimate_depth_crop(self, crop_bgr: np.ndarray) -> np.ndarray:
        """Run loaded Apache-2.0 depth model on a native 1:1 crop and return HxW float32 depth."""
        if self._depth_model is None:
            raise RuntimeError("Depth model not loaded; call load_models() first.")
        import torch
        from PIL import Image

        norm_bgr = normalize_low_light_linear(crop_bgr)
        rgb = cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2RGB)
        if self._depth_loader_kind == "hf_depth_estimation":
            pil_img = Image.fromarray(rgb)
            inputs = self._depth_proc(images=pil_img, return_tensors="pt").to(self._device)
            with torch.no_grad():
                pred = self._depth_model(**inputs).predicted_depth
            d = torch.nn.functional.interpolate(
                pred.unsqueeze(1), size=crop_bgr.shape[:2], mode="bicubic", align_corners=False
            ).squeeze().cpu().numpy().astype(np.float32)
            return d
        if self._depth_loader_kind == "native_da3":
            with torch.no_grad():
                out = self._depth_model.inference([rgb])
            return np.asarray(out.depth[0], dtype=np.float32)
        raise RuntimeError(f"Unsupported depth loader kind for single-crop depth: {self._depth_loader_kind}")

    def segment_crop_sam2(
        self, crop_bgr: np.ndarray, prompt_box_xyxy: tuple[int, int, int, int]
    ) -> tuple[np.ndarray, float]:
        """Run FK-seeded SAM 2.1 Hiera Tiny segmentation on a native 1:1 crop."""
        if self._sam2_model is None or self._sam2_proc is None:
            raise RuntimeError("SAM 2.1 not loaded; call load_models() first.")
        import torch
        from PIL import Image

        norm_bgr = normalize_low_light_linear(crop_bgr)
        rgb = cv2.cvtColor(norm_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        inputs = self._sam2_proc(
            images=pil_img,
            input_boxes=[[list(prompt_box_xyxy)]],
            return_tensors="pt",
        ).to(self._device)
        with torch.no_grad():
            outputs = self._sam2_model(**inputs)
        masks = self._sam2_proc.post_process_masks(
            outputs.pred_masks.cpu(), inputs["original_sizes"]
        )[0]
        scores = outputs.iou_scores.cpu().numpy().reshape(-1)
        best_idx = int(np.argmax(scores))
        mask_bool = (masks[0, best_idx].numpy() > 0).astype(np.uint8)
        return mask_bool, float(scores[best_idx])

    def evaluate_request(self, req: dict[str, Any]) -> dict[str, Any]:
        """Evaluate a live hover-checkpoint or Phase A 3D clearance request (fail-closed).

        Server-side calibration authority: never trusts caller-claimed `pinhole_calibrated=True`
        unless `self._server_pinhole_certified` is True from a verified calibration manifest.
        """
        t0 = time.perf_counter()
        if not isinstance(req, dict):
            return classify_3d_clearance_verdict(
                d_3d_min_mm=None, low_conf_frac=1.0, anchor_residual_mm=None,
                pinhole_calibrated=False, latency_ms=0.0, backend="invalid_request",
            ).to_dict()
        if req.get("cmd") == "health":
            return {"ok": True, "ts": time.time(), "capabilities": self.probe_capabilities()}

        # Server-side authority: caller cannot spoof pinhole_calibrated=True or lower anchor residual!
        pinhole_cal = bool(self._server_pinhole_certified)
        caller_anchor = req.get("anchor_residual_mm")
        if caller_anchor is not None and not isinstance(caller_anchor, bool):
            try:
                caller_anchor_f = float(caller_anchor)
            except Exception:
                caller_anchor_f = float("nan")
        elif isinstance(caller_anchor, bool):
            caller_anchor_f = float("nan")
        else:
            caller_anchor_f = None

        if self._server_anchor_residual_mm is not None and caller_anchor_f is not None:
            if not math.isfinite(caller_anchor_f) or caller_anchor_f < 0.0:
                anchor_res: float | None = caller_anchor_f  # preserve invalid value to trigger fail-closed abort
            else:
                anchor_res = max(self._server_anchor_residual_mm, caller_anchor_f)
        elif self._server_anchor_residual_mm is not None:
            anchor_res = self._server_anchor_residual_mm
        else:
            anchor_res = caller_anchor_f

        raw_low_conf = req.get("low_conf_frac", 0.0)
        try:
            low_conf = float("nan") if isinstance(raw_low_conf, bool) else float(raw_low_conf)
        except Exception:
            low_conf = float("nan")
        raw_pad = req.get("pad_margin_m", 0.004)
        try:
            pad_margin_m = float("nan") if isinstance(raw_pad, bool) else float(raw_pad)
        except Exception:
            pad_margin_m = float("nan")

        # Optional live crop path: invoke SAM 2.1 + depth inference when image crop is supplied
        if req.get("crop_bgr_b64") is not None and req.get("prompt_box_xyxy") is not None:
            if self._sam2_model is None or self._depth_model is None:
                return classify_3d_clearance_verdict(
                    d_3d_min_mm=None,
                    low_conf_frac=1.0,
                    anchor_residual_mm=anchor_res,
                    pinhole_calibrated=pinhole_cal,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    backend="sam2_or_depth_unloaded_fail_closed",
                ).to_dict()
            buf = np.frombuffer(base64.b64decode(req["crop_bgr_b64"]), dtype=np.uint8)
            crop = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            if crop is None:
                return classify_3d_clearance_verdict(
                    d_3d_min_mm=None, low_conf_frac=1.0, anchor_residual_mm=anchor_res,
                    pinhole_calibrated=pinhole_cal, latency_ms=(time.perf_counter() - t0) * 1000.0,
                    backend="bad_crop_decode",
                ).to_dict()
            box = tuple(int(v) for v in req["prompt_box_xyxy"])
            mask, sam_iou = self.segment_crop_sam2(crop, box)
            depth_map = self.estimate_depth_crop(crop)
            if sam_iou < 0.5 or not np.any(mask > 0) or not np.all(np.isfinite(depth_map)):
                return classify_3d_clearance_verdict(
                    d_3d_min_mm=None, low_conf_frac=1.0, anchor_residual_mm=anchor_res,
                    pinhole_calibrated=pinhole_cal, latency_ms=(time.perf_counter() - t0) * 1000.0,
                    backend=self._depth_model_id,
                ).to_dict()
            # Back-project obstacle pixels outside jaw mask if K_crop supplied
            K_crop = req.get("K_crop")
            if K_crop is not None and req.get("jaw_points_xyz_m") is not None:
                Kc = np.asarray(K_crop, dtype=np.float64).reshape(3, 3)
                obs_mask = (mask == 0) & (depth_map > 0.05) & (depth_map < 2.0)
                ys, xs = np.nonzero(obs_mask)
                if len(xs) > 0:
                    step = max(1, len(xs) // 256)
                    xs, ys = xs[::step], ys[::step]
                    zs = depth_map[ys, xs].astype(np.float64)
                    X = (xs - Kc[0, 2]) * zs / Kc[0, 0]
                    Y = (ys - Kc[1, 2]) * zs / Kc[1, 1]
                    req = dict(req)
                    req["obstacle_points_xyz_m"] = np.stack([X, Y, zs], axis=1).tolist()

        jaw_pts = req.get("jaw_points_xyz_m")
        obs_pts = req.get("obstacle_points_xyz_m")

        if jaw_pts is None or obs_pts is None:
            v = classify_3d_clearance_verdict(
                d_3d_min_mm=None,
                low_conf_frac=1.0,
                anchor_residual_mm=anchor_res,
                pinhole_calibrated=pinhole_cal,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                backend=self._depth_model_id,
            )
            return v.to_dict()

        d_mm = compute_scale_locked_clearance_mm(
            np.asarray(jaw_pts, dtype=np.float64),
            np.asarray(obs_pts, dtype=np.float64),
            pad_margin_m=pad_margin_m,
        )
        obs_raw = np.asarray(obs_pts, dtype=np.float64)
        obs_max_z: float | None = None
        if obs_raw.size > 0 and obs_raw.size % 3 == 0 and np.all(np.isfinite(obs_raw)):
            obs_max_z = round(float(np.max(obs_raw.reshape(-1, 3)[:, 2])), 5)
        v = classify_3d_clearance_verdict(
            d_3d_min_mm=d_mm,
            low_conf_frac=low_conf,
            anchor_residual_mm=anchor_res,
            pinhole_calibrated=pinhole_cal,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            backend=self._depth_model_id if self._depth_model is not None else "sam2_fk_3d_cloud",
            obstacle_max_z_m=obs_max_z,
            unknown_occupancy_prisms=int(req.get("unknown_occupancy_prisms", 0)),
        )
        return v.to_dict()


def _send_framed(sock: socket.socket, payload: dict[str, Any]) -> None:
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    sock.sendall(struct.pack("!I", len(raw)) + raw)


def _recv_framed(sock: socket.socket) -> dict[str, Any]:
    hdr = b""
    while len(hdr) < 4:
        chunk = sock.recv(4 - len(hdr))
        if not chunk:
            raise EOFError("IPC socket closed while reading length header")
        hdr += chunk
    n = struct.unpack("!I", hdr)[0]
    if n <= 0 or n > 64 * 1024 * 1024:
        raise ValueError(f"Invalid IPC frame size: {n}")
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(65536, n - len(buf)))
        if not chunk:
            raise EOFError("IPC socket closed mid-payload")
        buf.extend(chunk)
    return json.loads(buf.decode("utf-8"))


class Spatial3DClient:
    """Zero-torch fail-closed AF_UNIX IPC client called by the 20 Hz runner (`zk0` env)."""

    def __init__(
        self,
        socket_path: str = DEFAULT_SOCKET_PATH,
        timeout_ms: float = DEFAULT_IPC_TIMEOUT_MS,
        max_staleness_ms: float = DEFAULT_MAX_STALENESS_MS,
        max_joint_delta_deg: float = DEFAULT_MAX_JOINT_DELTA_DEG,
    ) -> None:
        self.socket_path = socket_path
        self.timeout_s = max(0.05, float(timeout_ms) / 1000.0)
        self.max_staleness_ms = float(max_staleness_ms)
        self.max_joint_delta_deg = float(max_joint_delta_deg)

    def health(self) -> dict[str, Any]:
        return self._rpc({"cmd": "health"})

    def evaluate_3d_clearance(
        self,
        payload: dict[str, Any],
        capture_monotonic_s: float,
        q_snap_deg: np.ndarray | list[float],
        q_now_deg: np.ndarray | list[float],
    ) -> Spatial3DVerdict:
        """Query the persistent 3D worker with strict staleness, joint-motion, and timeout guards.

        NEVER falls back to 2D on timeout/down/stale/NaN — always returns a fail-closed
        `WORKER_UNAVAILABLE` / `LOW_CONF_ABORT` verdict with `recommended_speed_deg_s=0.0`.
        """
        t0 = time.perf_counter()
        try:
            cap_t = float(capture_monotonic_s)
            staleness_ms = (time.monotonic() - cap_t) * 1000.0
            q_now = np.asarray(q_now_deg, dtype=np.float64).reshape(-1)
            q_snap = np.asarray(q_snap_deg, dtype=np.float64).reshape(-1)
            if q_now.size == 0 or q_now.shape != q_snap.shape or not (np.all(np.isfinite(q_now)) and np.all(np.isfinite(q_snap))):
                raise ValueError(f"invalid_or_mismatched_joint_vectors:now={q_now.shape},snap={q_snap.shape}")
            q_delta = float(np.max(np.abs(q_now - q_snap)))
        except Exception as exc:
            return Spatial3DVerdict(
                ok=False,
                decision="LOW_CONF_ABORT",
                mode="VETO_ONLY",
                d_3d_min_mm=None,
                recommended_speed_deg_s=0.0,
                low_conf_frac=1.0,
                anchor_residual_mm=None,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                backend="ipc_client_guard",
                reasons=[f"invalid_client_guard_inputs:{type(exc).__name__}:{exc}"],
                unknown_occupancy_prisms=1,
            )

        if not math.isfinite(staleness_ms) or staleness_ms < -5.0 or staleness_ms > self.max_staleness_ms:
            return Spatial3DVerdict(
                ok=False,
                decision="LOW_CONF_ABORT",
                mode="VETO_ONLY",
                d_3d_min_mm=None,
                recommended_speed_deg_s=0.0,
                low_conf_frac=1.0,
                anchor_residual_mm=None,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                backend="ipc_client_guard",
                reasons=[f"invalid_or_stale_frame:{staleness_ms:.1f}ms(allowed 0..{self.max_staleness_ms:.1f}ms)"],
                unknown_occupancy_prisms=1,
            )
        if not math.isfinite(q_delta) or q_delta > self.max_joint_delta_deg:
            return Spatial3DVerdict(
                ok=False,
                decision="LOW_CONF_ABORT",
                mode="VETO_ONLY",
                d_3d_min_mm=None,
                recommended_speed_deg_s=0.0,
                low_conf_frac=1.0,
                anchor_residual_mm=None,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                backend="ipc_client_guard",
                reasons=[f"arm_moved_during_3d_eval:max_dq={q_delta:.2f}deg>{self.max_joint_delta_deg:.2f}deg"],
                unknown_occupancy_prisms=1,
            )
        try:
            resp = self._rpc(payload)
            return Spatial3DVerdict(**resp)
        except Exception as exc:
            return Spatial3DVerdict(
                ok=False,
                decision="WORKER_UNAVAILABLE",
                mode="VETO_ONLY",
                d_3d_min_mm=None,
                recommended_speed_deg_s=0.0,
                low_conf_frac=1.0,
                anchor_residual_mm=None,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                backend="ipc_client_fail_closed",
                reasons=[f"worker_ipc_error:{type(exc).__name__}:{exc}"],
                unknown_occupancy_prisms=1,
            )

    def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(self.timeout_s)
            sock.connect(self.socket_path)
            _send_framed(sock, payload)
            return _recv_framed(sock)


def serve_worker(
    socket_path: str = DEFAULT_SOCKET_PATH,
    load_weights: bool = True,
    calib_json_path: str | pathlib.Path | None = None,
) -> None:
    backend = Spatial3DBackend(offline_only=True, calib_json_path=calib_json_path)
    if load_weights:
        print("Warm-loading Apache-2.0 spatial models:", backend.load_models(), flush=True)
    sock_p = pathlib.Path(socket_path)
    if sock_p.is_symlink():
        raise RuntimeError(f"Refusing to bind AF_UNIX socket on symlink: {socket_path}")
    if sock_p.exists():
        sock_p.unlink()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    old_umask = os.umask(0o177)
    try:
        srv.bind(socket_path)
        os.chmod(socket_path, 0o600)
    finally:
        os.umask(old_umask)
    srv.listen(8)
    print(f"Spatial3DWorker listening on {socket_path}", flush=True)
    try:
        while True:
            conn, _ = srv.accept()
            with conn:
                conn.settimeout(2.0)
                try:
                    req = _recv_framed(conn)
                    resp = backend.evaluate_request(req)
                except Exception as exc:
                    resp = Spatial3DVerdict(
                        ok=False,
                        decision="LOW_CONF_ABORT",
                        mode="VETO_ONLY",
                        d_3d_min_mm=None,
                        recommended_speed_deg_s=0.0,
                        low_conf_frac=1.0,
                        anchor_residual_mm=None,
                        latency_ms=0.0,
                        backend="worker_exception",
                        reasons=[f"worker_err:{type(exc).__name__}:{exc}"],
                        unknown_occupancy_prisms=1,
                    ).to_dict()
                _send_framed(conn, resp)
    finally:
        srv.close()
        if sock_p.exists():
            sock_p.unlink()


def main() -> int:
    ap = argparse.ArgumentParser(description="Persistent Apache-2.0 SOTA 3D Spatial IPC Worker.")
    ap.add_argument("--serve", action="store_true", help="Start AF_UNIX worker loop.")
    ap.add_argument("--socket", default=DEFAULT_SOCKET_PATH)
    ap.add_argument("--no-load-weights", action="store_true", help="Skip model weight load (IPC/unit test mode).")
    ap.add_argument("--health", action="store_true", help="Query running worker health.")
    args = ap.parse_args()
    if args.health:
        print(json.dumps(Spatial3DClient(args.socket).health(), indent=2))
        return 0
    if args.serve:
        serve_worker(args.socket, load_weights=not args.no_load_weights)
        return 0
    print(json.dumps(Spatial3DBackend().probe_capabilities(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
