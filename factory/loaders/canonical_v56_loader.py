#!/usr/bin/env python3
"""Canonical Multi-Modal V5.6+ Data Loader v2 (Hardened per Independent Verifier 34414fa8).

Zero `assert` statements (100% `python -O` immune).
Fixes ALL Round-1 findings from 34414fa8:
  - `resolve_camera_slots`: rejects empty strings, duplicate keys, uppercase bypasses,
    `overhead`/`top`/`above`/`front`/`side` in wrist slot, `left`/`right`/`side`/`wrist`/`front`
    in top slot, `wrist`/`top`/`above`/`overhead` in front slot.
  - `from_telemetry_specs`: rescales `approach_slice`/`hold_slice` by `CANONICAL_FPS / src_fps`
    after resampling!
  - `resample_to_20hz`: rejects bool/non-finite/<=0 `src_fps` & non-finite `arr`; uses fixed
    20 Hz step grid (`np.arange(0, dur + 1e-9, 0.05)`) to preserve exact cadence.
  - `check11_verify_arrays`: removes silent `enforce_cross_domain=False` kill-switch (always
    enforced!), casts to `float64`, guards finite `corr5` & `-1.0 <= corr5 <= 0.25`.
  - `read_real_rgb_parquet_checked`: `raise_on_fail: bool = True` default!
  - `assert_manifest_prompt_parity`: fails on empty manifest, compares raw stripped vs raw
    bytes (rejects unstripped runtime `\\n` drift!), rejects non-str prompts.
  - `extract_telemetry_action_deg` / `decode_native_mp4_frame`: strict bounds & type checks
    (no silent clamp, no 6-char string or bool elements).
  - `CanonicalActionDataset`: validates `segments` and implements `__len__`/`__getitem__`.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any
import unicodedata

import numpy as np
from PIL import Image

CONTRACT_VERSION = "SO101_CANONICAL_PHYSICAL_V2_DRAFT"
ACTION_CONVENTION_ID = "SO101_ABSOLUTE_ACTION_DEG_WR_MINUS_90_GRIP_0OPEN_100CLOSED_V1"
CANONICAL_FPS = 20.0
TARGET_OFFSET = 1
MIN_NATIVE_LONG = 640
MIN_NATIVE_SHORT = 480
LETTERBOX_SIZE = 512

ALL_SOURCE_CLASSES = {
    "born_sim", "born_sim_410", "b2b_block", "b2b_cable",
    "born_sim_tier2_nondenied", "real_rgb", "holdout22_v2",
}

BANNED_FRONT_TOKENS = ("wrist", "top", "above", "overhead")
BANNED_WRIST_TOKENS = ("top", "above", "overhead", "front", "side")
BANNED_TOP_TOKENS = ("left", "right", "side", "wrist", "front")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def self_loader_sha256() -> str:
    return sha256_file(Path(__file__).resolve())


def _clean_zero(v: float) -> float:
    return 0.0 if v == 0.0 else v


def _is_finite_real(v: object) -> bool:
    return isinstance(v, (int, float, np.number)) and not isinstance(v, (bool, np.bool_)) and math.isfinite(float(v))


def normalize_prompt(text: str) -> str:
    if not isinstance(text, str):
        raise ValueError(f"Prompt must be str, got {type(text)}")
    out = unicodedata.normalize("NFC", text).strip()
    if not out:
        raise ValueError("Empty prompt after normalization")
    return out


def assert_manifest_prompt_parity(
    runtime_prompts_by_id: dict[str, str],
    manifest_rows: list[dict[str, Any]],
    *,
    strict_exact_bytes: bool = True,
) -> dict[str, Any]:
    if not manifest_rows:
        raise ValueError("assert_manifest_prompt_parity: empty manifest_rows rejected")
    mismatches = []
    missing = []
    for r in manifest_rows:
        sid = r.get("seg_id") or r.get("segment_id")
        if not isinstance(sid, str) or not sid:
            raise ValueError(f"Manifest row missing string seg_id: {r}")
        raw_exp = r.get("prompt") if "prompt" in r else r.get("prompt_text")
        if not isinstance(raw_exp, str):
            raise ValueError(f"{sid}: manifest prompt must be str, got {type(raw_exp)}")
        expected = normalize_prompt(raw_exp)
        if sid not in runtime_prompts_by_id:
            missing.append(sid)
            continue
        raw_act = runtime_prompts_by_id[sid]
        if not isinstance(raw_act, str):
            raise ValueError(f"{sid}: runtime prompt must be str, got {type(raw_act)}")
        # strict_exact_bytes catches unstripped trailing '\n' drift in runtime!
        actual = raw_act if strict_exact_bytes else normalize_prompt(raw_act)
        if actual.encode("utf-8") != expected.encode("utf-8"):
            mismatches.append({"seg_id": sid, "expected_head": expected[:60], "actual_head": actual[:60]})
    if missing or mismatches:
        raise ValueError(
            f"MANIFEST PROMPT PARITY FAIL (R02): missing={len(missing)} mismatches={len(mismatches)} samples={mismatches[:5]}"
        )
    return {"checked": len(manifest_rows), "missing": 0, "mismatches": 0, "pass": True}


def _check_cam_key(name: str, val: object, banned_tokens: tuple[str, ...]) -> str | None:
    if val is None:
        return None
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"{name} must be non-empty string or None, got {val!r}")
    s = val.strip()
    low = s.lower()
    if any(tok in low for tok in banned_tokens):
        raise ValueError(f"CAMERA SLOT SCRAMBLE (R04): {s!r} forbidden in {name} (matched {banned_tokens})")
    return s


def resolve_camera_slots(
    *,
    camera1_key: str | None,
    camera2_key: str | None,
    camera3_key: str | None,
) -> dict[str, Any]:
    c1 = _check_cam_key("camera1 (front)", camera1_key, BANNED_FRONT_TOKENS)
    if c1 is None:
        raise ValueError("camera1 (front/middle) is mandatory")
    c2 = _check_cam_key("camera2 (wrist)", camera2_key, BANNED_WRIST_TOKENS)
    c3 = _check_cam_key("camera3 (top)", camera3_key, BANNED_TOP_TOKENS)
    non_null = [k for k in (c1, c2, c3) if k is not None]
    if len(non_null) != len(set(non_null)):
        raise ValueError(f"DUPLICATE CAMERA KEY ACROSS SLOTS (R04): {(c1, c2, c3)}")
    return {
        "slots": {"camera1": c1, "camera2": c2, "camera3": c3},
        "masks": {
            "camera1_padding_mask": True,
            "camera2_padding_mask": c2 is not None,
            "camera3_padding_mask": c3 is not None,
        },
    }


def preprocess_frame_to_512(arr_hwc_u8: np.ndarray) -> np.ndarray:
    if not isinstance(arr_hwc_u8, np.ndarray) or arr_hwc_u8.ndim != 3 or arr_hwc_u8.shape[2] != 3 or arr_hwc_u8.dtype != np.uint8:
        raise ValueError("Expected HWC uint8 RGB numpy array")
    h, w = int(arr_hwc_u8.shape[0]), int(arr_hwc_u8.shape[1])
    if max(w, h) < MIN_NATIVE_LONG or min(w, h) < MIN_NATIVE_SHORT:
        raise ValueError(f"SUB-VGA FRAME REJECTED (R03): native {w}x{h} < {MIN_NATIVE_LONG}x{MIN_NATIVE_SHORT}")
    im = Image.fromarray(arr_hwc_u8, mode="RGB")
    scale = min(float(LETTERBOX_SIZE) / float(w), float(LETTERBOX_SIZE) / float(h))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    src_ar, dst_ar = float(w) / float(h), float(nw) / float(nh)
    if abs(dst_ar - src_ar) > 0.02:
        raise ValueError(f"ASPECT RATIO DISTORTION (R03): {w}x{h} ({src_ar:.4f}) -> {nw}x{nh} ({dst_ar:.4f})")
    im_r = im.resize((nw, nh), Image.Resampling.BICUBIC)
    canvas = Image.new("RGB", (LETTERBOX_SIZE, LETTERBOX_SIZE), (0, 0, 0))
    canvas.paste(im_r, ((LETTERBOX_SIZE - nw) // 2, (LETTERBOX_SIZE - nh) // 2))
    out = np.asarray(canvas, dtype=np.float32) / 255.0
    return np.transpose(out, (2, 0, 1)).copy()


def decode_native_mp4_frame(mp4_path: Path, frame_idx: int) -> tuple[np.ndarray, dict[str, Any]]:
    import av
    if type(frame_idx) is not int or frame_idx < 0:
        raise IndexError(f"frame_idx must be non-negative int, got {frame_idx!r}")
    with av.open(str(mp4_path)) as c:
        stream = c.streams.video[0]
        w, h = int(stream.width), int(stream.height)
        fps = float(stream.average_rate) if stream.average_rate else 0.0
        if max(w, h) < MIN_NATIVE_LONG or min(w, h) < MIN_NATIVE_SHORT:
            raise ValueError(f"SUB-VGA MP4 REJECTED (R03): {mp4_path.name} is {w}x{h}@{fps:.1f}fps")
        frames = [f.to_ndarray(format="rgb24") for f in c.decode(stream)]
    if not frames:
        raise ValueError(f"Empty MP4: {mp4_path}")
    if frame_idx >= len(frames):
        raise IndexError(f"frame_idx={frame_idx} out of range [0, {len(frames)}) for {mp4_path.name}")
    return frames[frame_idx], {"width": w, "height": h, "fps": round(fps, 3), "n_frames": len(frames)}


def resample_to_20hz(arr: np.ndarray, src_fps: float) -> np.ndarray:
    if not _is_finite_real(src_fps) or float(src_fps) <= 0.0:
        raise ValueError(f"Invalid src_fps={src_fps!r} (must be finite positive number)")
    if not isinstance(arr, np.ndarray) or arr.ndim != 2 or arr.shape[1] != 6 or arr.shape[0] < 1:
        raise ValueError(f"Expected ndarray (N>=1, 6), got {getattr(arr, 'shape', type(arr))}")
    arr64 = arr.astype(np.float64, copy=False)
    if not np.isfinite(arr64).all():
        raise ValueError("Non-finite values in resample_to_20hz input")
    sfps = float(src_fps)
    if abs(sfps - CANONICAL_FPS) <= 0.1 or arr64.shape[0] == 1:
        return arr64.astype(np.float32, copy=True)
    dur = float(arr64.shape[0] - 1) / sfps
    t_src = np.linspace(0.0, dur, arr64.shape[0], dtype=np.float64)
    # Fixed-step 20 Hz grid preserves exact cadence (no stretching on short segments!)
    t_dst = np.arange(0.0, dur + 1e-9, 1.0 / CANONICAL_FPS, dtype=np.float64)
    out = np.empty((len(t_dst), 6), dtype=np.float32)
    for d in range(5):
        out[:, d] = np.interp(t_dst, t_src, arr64[:, d]).astype(np.float32)
    nearest_idx = np.clip(np.round(t_dst * sfps).astype(np.int64), 0, arr64.shape[0] - 1)
    out[:, 5] = arr64[nearest_idx, 5].astype(np.float32)
    return out


def assert_four_hashes(expected: dict[str, str], *, manifest_path: Path, stats_path: Path, trainer_path: Path) -> dict[str, str]:
    actual = {
        "manifest_sha256": sha256_file(manifest_path),
        "stats_sha256": sha256_file(stats_path),
        "loader_sha256": self_loader_sha256(),
        "trainer_sha256": sha256_file(trainer_path),
    }
    mismatches = {k: {"expected": expected.get(k), "actual": actual[k]} for k in actual if expected.get(k) != actual[k]}
    if mismatches:
        raise RuntimeError(f"FOUR-HASH STARTUP ASSERT FAILED: {json.dumps(mismatches)}")
    return actual


def _dim6_stats(arr: np.ndarray) -> dict[str, list[float]]:
    a64 = arr.astype(np.float64, copy=False)
    if a64.ndim != 2 or a64.shape[1] != 6 or a64.shape[0] < 1 or not np.isfinite(a64).all():
        raise ValueError("Invalid or non-finite 6-dim array")
    return {
        "min": [_clean_zero(round(float(x), 4)) for x in a64.min(axis=0)],
        "max": [_clean_zero(round(float(x), 4)) for x in a64.max(axis=0)],
        "mean": [_clean_zero(round(float(x), 4)) for x in a64.mean(axis=0)],
        "std": [_clean_zero(round(float(x), 4)) for x in a64.std(axis=0)],
    }


def read_real_rgb_parquet_checked(
    parquet_path: Path,
    *,
    source_class: str = "real_rgb",
    raise_on_fail: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    import pyarrow.parquet as pq
    t = pq.read_table(str(parquet_path), columns=["observation.state", "action"])
    q_arr = np.asarray(t["observation.state"].to_pylist(), dtype=np.float64)
    a_arr = np.asarray(t["action"].to_pylist(), dtype=np.float64)
    rep = check11_verify_arrays(q_arr, a_arr, source_class=source_class)
    if raise_on_fail and not rep["pass"]:
        raise ValueError(f"real_rgb Check 11 FAIL on {parquet_path.name}: {rep['failures']}")
    return q_arr.astype(np.float32), a_arr.astype(np.float32), rep


def extract_telemetry_action_deg(tel: dict[str, Any], s0: int, s1: int, *, source_class: str, seg_id: str) -> tuple[np.ndarray, np.ndarray]:
    base = source_class.split("EVAL_ONLY::", 1)[1] if source_class.startswith("EVAL_ONLY::") else source_class
    if base not in ALL_SOURCE_CLASSES:
        raise ValueError(f"{seg_id}: unknown source_class {source_class!r}")
    if type(s0) is not int or type(s1) is not int:
        raise ValueError(f"{seg_id}: slice bounds must be ints, got ({s0!r}, {s1!r})")
    frs = tel.get("frames") or []
    if not (0 <= s0 < s1 <= len(frs)):
        raise IndexError(f"{seg_id}: out-of-bounds slice [{s0}, {s1}) for n_frames={len(frs)}")
    q_list, a_list = [], []
    for idx in range(s0, s1):
        f = frs[idx]
        if "qpos_deg" not in f:
            raise ValueError(f"{seg_id} frame[{idx}]: missing 'qpos_deg'")
        if "action_deg" not in f:
            raise ValueError(f"{seg_id} frame[{idx}]: FAIL-CLOSED missing 'action_deg'")
        qv, av = f["qpos_deg"], f["action_deg"]
        if not isinstance(qv, (list, tuple, np.ndarray)) or len(qv) != 6 or not all(_is_finite_real(x) for x in qv):
            raise ValueError(f"{seg_id} frame[{idx}]: qpos_deg must be 6 finite numbers")
        if not isinstance(av, (list, tuple, np.ndarray)) or len(av) != 6 or not all(_is_finite_real(x) for x in av):
            raise ValueError(f"{seg_id} frame[{idx}]: action_deg must be 6 finite numbers")
        q_list.append([float(x) for x in qv])
        a_list.append([float(x) for x in av])
    return np.asarray(q_list, dtype=np.float32), np.asarray(a_list, dtype=np.float32)


def check11_verify_arrays(
    q_arr: np.ndarray,
    a_arr: np.ndarray,
    *,
    source_class: str,
    approach_slice: tuple[int, int] | None = None,
    hold_slice: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Always-enforced Check 11 (NO kill-switch, NO real_rgb exemption, float64 math!)."""
    base = source_class.split("EVAL_ONLY::", 1)[1] if source_class.startswith("EVAL_ONLY::") else source_class
    if base not in ALL_SOURCE_CLASSES:
        raise ValueError(f"Unknown source_class {source_class!r}")
    if not isinstance(q_arr, np.ndarray) or not isinstance(a_arr, np.ndarray):
        raise ValueError("q_arr and a_arr must be numpy arrays")
    q64 = q_arr.astype(np.float64, copy=False)
    a64 = a_arr.astype(np.float64, copy=False)
    if q64.ndim != 2 or a64.ndim != 2 or q64.shape != a64.shape or q64.shape[1] != 6 or q64.shape[0] < 1:
        raise ValueError(f"{source_class}: invalid shapes q={q64.shape}, a={a64.shape}")
    if not np.isfinite(q64).all() or not np.isfinite(a64).all():
        raise ValueError(f"{source_class}: non-finite state/action")

    delta = a64 - q64
    arm4_med_lag = [_clean_zero(round(float(np.median(delta[:, d])), 4)) for d in range(4)]
    wr_diff_med = _clean_zero(float(np.median(delta[:, 4])))
    a5_min = _clean_zero(float(a64[:, 5].min()))
    a5_max = _clean_zero(float(a64[:, 5].max()))
    corr5 = float(np.corrcoef(q64[:, 5], a64[:, 5])[0, 1]) if (q64[:, 5].std() > 1e-6 and a64[:, 5].std() > 1e-6) else 0.0
    failures: list[str] = []

    for d in range(4):
        if abs(arm4_med_lag[d]) > 10.0:
            failures.append(f"dim{d} median(action-state)={arm4_med_lag[d]} deg outside [-10, +10]")
    if float(max(np.abs(q64[:, :4]).max(), np.abs(a64[:, :4]).max())) > 360.0:
        failures.append("dims 0..3 exceed +-360 deg physical bound")
    if not (-100.0 <= wr_diff_med <= -80.0):
        failures.append(f"wrist_roll median(action[4]-state[4])={wr_diff_med:.3f} outside [-100, -80] deg")
    if not (a5_min >= -0.5 and a5_max <= 100.5):
        failures.append(f"action[5] range [{a5_min:.2f}, {a5_max:.2f}] outside [-0.5, 100.5] pct")
    if not math.isfinite(corr5) or not (-1.0 <= corr5 <= 0.25):
        failures.append(f"gripper polarity inverted or invalid (corr(q5,a5)={corr5!r}; expected [-1.0, +0.25])")

    phase_checks: dict[str, float] = {}
    if approach_slice is not None:
        s0, s1 = approach_slice
        if not (0 <= s0 < s1 <= q64.shape[0]):
            raise ValueError(f"{source_class}: bad approach_slice={approach_slice} for N={q64.shape[0]}")
        aq, aa = _clean_zero(float(q64[s0:s1, 5].mean())), _clean_zero(float(a64[s0:s1, 5].mean()))
        phase_checks.update({"approach_q_grip_deg": round(aq, 3), "approach_a_grip_pct": round(aa, 3)})
        if not (aq > 60.0 and aa < 15.0):
            failures.append(f"approach polarity fail: q={aq:.2f} deg, a={aa:.2f}%")
    if hold_slice is not None:
        s0, s1 = hold_slice
        if not (0 <= s0 < s1 <= q64.shape[0]):
            raise ValueError(f"{source_class}: bad hold_slice={hold_slice} for N={q64.shape[0]}")
        hq, ha = _clean_zero(float(q64[s0:s1, 5].mean())), _clean_zero(float(a64[s0:s1, 5].mean()))
        phase_checks.update({"hold_q_grip_deg": round(hq, 3), "hold_a_grip_pct": round(ha, 3)})
        if not (hq < 45.0 and ha > 85.0):
            failures.append(f"hold polarity fail: q={hq:.2f} deg, a={ha:.2f}%")

    return {
        "source_class": source_class,
        "is_sim": base != "real_rgb",
        "n_frames": int(q64.shape[0]),
        "arm4_median_lag_deg": arm4_med_lag,
        "wrist_roll_diff_median_deg": round(wr_diff_med, 4),
        "grip_q_a_corr": _clean_zero(round(corr5, 4)) if math.isfinite(corr5) else corr5,
        "action_grip_min": round(a5_min, 4),
        "action_grip_max": round(a5_max, 4),
        "state": _dim6_stats(q64),
        "action": _dim6_stats(a64),
        "action_minus_state": _dim6_stats(delta),
        "phase_checks": phase_checks,
        "pass": len(failures) == 0,
        "failures": failures,
    }


def build_per_source_class_action_state_table(
    grouped_arrays: dict[str, tuple[np.ndarray, np.ndarray, dict[str, Any]]],
    *,
    manifest_sha256: str,
) -> dict[str, Any]:
    total_frames = sum(int(v[0].shape[0]) for v in grouped_arrays.values())
    table: dict[str, Any] = {}
    skew_flags: list[str] = []
    for cls_name in sorted(grouped_arrays.keys()):
        q_arr, a_arr, kw = grouped_arrays[cls_name]
        entry = check11_verify_arrays(
            q_arr, a_arr, source_class=cls_name,
            approach_slice=kw.get("approach_slice"), hold_slice=kw.get("hold_slice"),
        )
        share = round(float(q_arr.shape[0]) / max(1, total_frames), 4)
        entry["frame_share"] = share
        if not cls_name.startswith("EVAL_ONLY::") and share > 0.35 and len(grouped_arrays) > 2:
            skew_flags.append(f"{cls_name}={share:.1%}")
        table[cls_name] = entry
    return {
        "schema": "zk0-action-convention-check11/v2",
        "contract_version": CONTRACT_VERSION,
        "action_convention": ACTION_CONVENTION_ID,
        "manifest_sha256": manifest_sha256,
        "loader_sha256": self_loader_sha256(),
        "frame_share_skew_flags": skew_flags,
        "per_source_class_action_state_table": table,
    }


def _rescale_slice(sl: tuple[int, int] | None, src_fps: float, max_n: int) -> tuple[int, int] | None:
    if sl is None:
        return None
    s0, s1 = int(sl[0]), int(sl[1])
    ratio = CANONICAL_FPS / float(src_fps)
    ns0 = max(0, min(max_n - 1, int(round(s0 * ratio))))
    ns1 = max(ns0 + 1, min(max_n, int(round(s1 * ratio))))
    return (ns0, ns1)


class CanonicalActionDataset:
    def __init__(self, segments: list[dict[str, Any]], *, split: str, chunk_size: int = 50, target_offset: int = TARGET_OFFSET) -> None:
        if split not in ("train", "eval"):
            raise ValueError(f"Invalid split: {split!r}")
        if type(chunk_size) is not int or chunk_size < 1:
            raise ValueError(f"Invalid chunk_size: {chunk_size!r}")
        if target_offset != TARGET_OFFSET:
            raise ValueError(f"Mixed target_offset rejected (R10): got {target_offset}, locked {TARGET_OFFSET}")
        if not isinstance(segments, list) or not segments:
            raise ValueError("segments must be a non-empty list")
        self.split = split
        self.action_convention = ACTION_CONVENTION_ID
        self.chunk_size = chunk_size
        self.target_offset = target_offset
        self.loader_sha256 = self_loader_sha256()
        self.segments = segments

    def __len__(self) -> int:
        return len(self.segments)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.segments[idx]

    @classmethod
    def from_telemetry_specs(cls, specs: list[dict[str, Any]], *, split: str, chunk_size: int = 50) -> "CanonicalActionDataset":
        if not specs:
            raise ValueError(f"Empty specs for split={split!r}")
        segs = []
        for sp in specs:
            tel = json.loads(Path(sp["telemetry_path"]).read_text(encoding="utf-8"))
            q_arr, a_arr = extract_telemetry_action_deg(tel, int(sp["s0"]), int(sp["s1"]), source_class=sp["source_class"], seg_id=sp["seg_id"])
            src_fps = float(sp.get("src_fps", CANONICAL_FPS))
            q_arr = resample_to_20hz(q_arr, src_fps)
            a_arr = resample_to_20hz(a_arr, src_fps)
            app_r = _rescale_slice(sp.get("approach_slice"), src_fps, q_arr.shape[0])
            hol_r = _rescale_slice(sp.get("hold_slice"), src_fps, q_arr.shape[0])
            rep = check11_verify_arrays(q_arr, a_arr, source_class=sp["source_class"], approach_slice=app_r, hold_slice=hol_r)
            if not rep["pass"]:
                raise ValueError(f"Check 11 FAIL ({split}/{sp['seg_id']}): {rep['failures']}")
            segs.append({
                "seg_id": str(sp["seg_id"]), "source_class": str(sp["source_class"]),
                "prompt": normalize_prompt(sp["prompt"]), "q_arr": q_arr, "a_arr": a_arr,
            })
        return cls(segs, split=split, chunk_size=chunk_size, target_offset=TARGET_OFFSET)

    def build_action_chunk(self, seg_idx: int, frame_idx: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        seg = self.segments[seg_idx]
        q_arr, a_arr = seg["q_arr"], seg["a_arr"]
        span = q_arr.shape[0]
        if not (0 <= frame_idx < span):
            raise IndexError(f"frame_idx={frame_idx} out of range [0, {span})")
        chunk = np.empty((self.chunk_size, 6), dtype=np.float32)
        is_pad = np.zeros(self.chunk_size, dtype=bool)
        for k in range(self.chunk_size):
            ti = frame_idx + self.target_offset + k
            if ti < span:
                chunk[k] = a_arr[ti]
            else:
                chunk[k] = a_arr[-1]
                is_pad[k] = True
        return q_arr[frame_idx].copy(), chunk, is_pad


def assert_eval_parity(train_ds: CanonicalActionDataset, eval_ds: CanonicalActionDataset) -> None:
    if type(eval_ds) is not type(train_ds):
        raise RuntimeError(f"Eval loader type mismatch: {type(eval_ds)} vs {type(train_ds)}")
    if eval_ds.action_convention != train_ds.action_convention:
        raise RuntimeError("Eval action_convention mismatch")
    if eval_ds.loader_sha256 != train_ds.loader_sha256 or eval_ds.loader_sha256 != self_loader_sha256():
        raise RuntimeError("Eval loader_sha256 mismatch")
    if eval_ds.chunk_size != train_ds.chunk_size or eval_ds.target_offset != train_ds.target_offset:
        raise RuntimeError("Eval chunk_size/target_offset mismatch")
    if train_ds.split != "train" or eval_ds.split != "eval":
        raise RuntimeError(f"Invalid splits: {train_ds.split!r}/{eval_ds.split!r}")
