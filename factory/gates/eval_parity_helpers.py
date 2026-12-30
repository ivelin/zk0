#!/usr/bin/env python3
"""Shared Eval Parity, Physics Safety & Holdout Governance Helpers v2 (Hardened per 34414fa8).

Zero `assert` statements (`python -O` immune).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

EVAL_WIDTH = 640
EVAL_HEIGHT = 480
EVAL_FPS_BLIND = 20
MAX_REPLAY_QPOS_ERR_DEG = 0.05
MAX_REPLAY_OBJ_XYZ_ERR_MM = 2.0
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

# Pinned banned pre-repair V1 prompt manifest filename/SHA prefixes
BANNED_V1_SUBSTRINGS = ("frozen_rich_prompts_522scenes_20261226",)
BANNED_V1_SHA256S: set[str] = {
    "2a2aba0dabfa2a020f1ee4e15044039ec4b7c21a536cd1dde66994e0aac9890a",  # FROZEN_RICH_PROMPTS_522SCENES_20261226.jsonl
}


def require_mujoco_410_and_zero_neq(mujoco_version: str, m_neq: int, *, scene_id: str) -> None:
    if mujoco_version != "4.1.0":
        raise RuntimeError(f"MuJoCo version mismatch on {scene_id}: got {mujoco_version!r}, expected '4.1.0'")
    if type(m_neq) is not int or m_neq != 0:
        raise RuntimeError(f"m.neq != 0 (or non-int) weld violation on {scene_id}: m.neq={m_neq!r}")


def clamp_and_log_grip_cmd(raw_cmd: np.ndarray) -> tuple[np.ndarray, bool, float, float]:
    cmd = np.asarray(raw_cmd, dtype=np.float64).copy()
    if cmd.shape != (6,):
        raise ValueError(f"Expected cmd shape (6,), got {cmd.shape}")
    if not np.isfinite(cmd).all():
        raise ValueError(f"Non-finite command vector rejected: {cmd.tolist()}")
    raw_g5 = float(cmd[5])
    was_clamped = (raw_g5 < 0.0 or raw_g5 > 100.0)
    cmd[5] = float(np.clip(raw_g5, 0.0, 100.0))
    return cmd, was_clamped, raw_g5, float(cmd[5])


def verify_holdout22_v2_manifest_not_v1(
    manifest_path: str | Path,
    expected_sha256: str,
    *,
    banned_sha256s: set[str] | None = None,
) -> str:
    p = Path(manifest_path)
    if not isinstance(expected_sha256, str) or not HEX64_RE.match(expected_sha256):
        raise ValueError(f"expected_sha256 must be 64-char lowercase hex, got {expected_sha256!r}")
    low = p.name.lower()
    if any(b in low for b in BANNED_V1_SUBSTRINGS):
        raise ValueError(f"PRE-REPAIR V1 PROMPT MANIFEST REJECTED (R09): {p.name}")
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    banned = set(BANNED_V1_SHA256S) | set(banned_sha256s or ())
    if h in banned:
        raise ValueError(f"PRE-REPAIR V1 PROMPT MANIFEST SHA REJECTED (R09): {h}")
    if h != expected_sha256:
        raise ValueError(f"HOLDOUT22_V2 manifest SHA mismatch: {h} != {expected_sha256}")
    return h


def fence_eval_chain_500(
    scene_ids: list[str],
    *,
    final_seal_eval: bool = False,
    muse_auth_ref: str | None = None,
    rulings_registry_path: Path | None = None,
    locked_id_set: set[str] | None = None,
) -> dict[str, Any]:
    def _norm(s: str) -> str:
        return re.sub(r"[-_\s]+", "", s.upper())

    locked = [
        s for s in scene_ids
        if any(tok in _norm(s) for tok in ("V6EVAL", "CHAIN500", "L3VOLCAB")) or (locked_id_set and s in locked_id_set)
    ]
    approved = False
    if final_seal_eval is True and isinstance(muse_auth_ref, str) and muse_auth_ref.strip():
        if rulings_registry_path is not None and rulings_registry_path.is_file():
            reg = json.loads(rulings_registry_path.read_text(encoding="utf-8"))
            approved = muse_auth_ref.strip() in set((reg.get("approved_chain500_auths") or {}).keys())
        else:
            # Fail closed: require rulings_registry_path to unlock Chain-500!
            approved = False
    if locked and not approved:
        raise RuntimeError(
            f"V6-EVAL-CHAIN-500 FENCE VIOLATION (R09): {len(locked)} locked scene(s) accessed "
            f"without final_seal_eval=True + registry-approved muse_auth_ref (sample={locked[:3]})"
        )
    return {"checked": len(scene_ids), "locked_seen": len(locked), "authorized": approved}


def assert_replay_within_bounds(max_qpos_err_deg: float, max_obj_xyz_err_mm: float, *, scene_id: str) -> None:
    for nm, val, lim in (
        ("max_qpos_err_deg", max_qpos_err_deg, MAX_REPLAY_QPOS_ERR_DEG),
        ("max_obj_xyz_err_mm", max_obj_xyz_err_mm, MAX_REPLAY_OBJ_XYZ_ERR_MM),
    ):
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)) or float(val) < 0.0:
            raise ValueError(f"REPLAY METRIC INVALID (R12) on {scene_id}: {nm}={val!r} (must be finite >= 0)")
        if float(val) > lim:
            raise ValueError(f"REPLAY DRIFT FAIL (R12) on {scene_id}: {nm}={float(val):.4f} > {lim}")
