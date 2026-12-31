#!/usr/bin/env python3
"""Full 11-Check Primary-Byte Manifest Curation Gate (`v5.1-11checks-primary-bytes`).

Closes ALL Round-1 regressions & bypasses from Independent Verifier 34414fa8:
  - Restores Checks 6 (prompt completeness), 8 (trace sets), and 9 (capacity match)!
  - Check 1: `--seal-ledger-json` fail-closed default (explicit `--allow-no-seal-ledger` opt-out)
             + checks `ledger["seals"][sr]["status"] == "SEALED"` (not just key membership!).
  - Check 3: Restores `is_denied`/`denylist_status` check + `--exclusions-json` tie-out + default
             fail-closed `--require-leg2` (`--allow-skip-leg2` explicit opt-out).
  - Check 4: Checks BOTH `seg_id` & `segment_id`, restores `source_episode_id` & `subgoals`
             derived IDs, `freeze22`/`holdout` pool checks, rejects 0-row exclusion file.
  - Check 5: Probes ALL paths in `video_path` AND `video_paths` (dict/list) via PyAV + `v53_segment_key`.
  - Check 7: Supports `--required-cells-json` so missing `task x primitive` cells (0 rows) FAIL!
  - Check 10: Restores FULL `v4` forbidden regex + `len(model_inputs) > 0` + `classification`
              (`REAL_COMPATIBLE` vs `PRIVILEGED`) + `oracle_measurement_carveout` + 100% row scan!
  - Check 11: Checks ALL 6 dims (`0..3` lag `<=10 deg` & `±360°`, `4` wr, `5` grip polarity &
              `-1.0 <= corr5 <= 0.25`), `action_grip_min/max == action.min/max[5]`, `n_frames >= 1`,
              `isinstance(pc, dict)` + rejects partial pairs even with waiver, NO `real_rgb`
              exemption, on-disk `loader_sha256`, `manifest_sha256` bind, `rulings_registry.json`!
"""
from __future__ import annotations

import argparse
from collections import Counter
import datetime
import hashlib
import json
import math
import pathlib
import re
import sys

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
EXPECTED_CONVENTION = "SO101_ABSOLUTE_ACTION_DEG_WR_MINUS_90_GRIP_0OPEN_100CLOSED_V1"
CANONICAL_9_VERBS = {"approach", "grasp", "lift", "carry", "move", "place_release", "hold", "hold_position", "retreat"}
PLACEHOLDER_RE = re.compile(r"\b(the object|target object|target block|base block|the item|the destination|target location)\b", re.IGNORECASE)
FORBIDDEN_PRIV_RE = re.compile(r"(gt_|ground_truth|object_pose|obj_pos|world_state|scene_graph|oracle|privileged|sim_contact|cfrc|true_dist|future_frame|depth_gt|mask_gt|seg_gt|force_torque|tactile)", re.IGNORECASE)


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_fin(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _reject_nonfinite(tok: str) -> None:
    raise ValueError(f"Non-finite JSON constant rejected: {tok}")


def _load_jsonl(p: pathlib.Path) -> list[dict]:
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _probe_mp4_wh(p: pathlib.Path) -> tuple[int, int]:
    import av
    with av.open(str(p)) as c:
        if not c.streams.video:
            raise ValueError("no_video_stream")
        s = c.streams.video[0]
        w, h = s.width, s.height
        if w is None or h is None or int(w) <= 0 or int(h) <= 0:
            raise ValueError("invalid_video_dims")
        return int(w), int(h)


def _resolve_video_entry(raw_val: object, *, media_root: str | None, require_relative: bool) -> tuple[str | None, str | None]:
    if not isinstance(raw_val, str) or not raw_val.strip():
        return None, "malformed_path"
    s = raw_val.strip()
    p = pathlib.Path(s)
    if require_relative:
        if p.is_absolute():
            return None, "absolute_path_in_relpath"
        if ".." in p.parts:
            return None, "path_traversal_relpath"
    if not p.is_absolute():
        if not media_root:
            return None, "relative_path_without_media_root"
        root_res = pathlib.Path(media_root).resolve()
        joined = root_res / p
        resolved = joined.resolve()
        if not resolved.is_relative_to(root_res):
            return None, "path_escape_outside_media_root"
        return str(resolved), None
    if media_root:
        root_res = pathlib.Path(media_root).resolve()
        resolved = p.resolve()
        if not resolved.is_relative_to(root_res):
            return None, "path_escape_outside_media_root"
        return str(resolved), None
    return str(p.resolve()), None


def _collect_row_video_entries(r: dict, media_root: str | None = None) -> tuple[list[str], list[dict]]:
    """Returns (resolved_paths, errors). Never silently drops malformed entries."""
    out: list[str] = []
    errs: list[dict] = []
    if "video_path" in r and r["video_path"] is not None:
        rp, err = _resolve_video_entry(r["video_path"], media_root=media_root, require_relative=False)
        if err:
            errs.append({"field": "video_path", "err": err, "raw": repr(r["video_path"])})
        elif rp:
            out.append(rp)
    if "video_paths" in r and r["video_paths"] is not None:
        vps = r["video_paths"]
        if isinstance(vps, dict):
            for k, v in vps.items():
                rp, err = _resolve_video_entry(v, media_root=media_root, require_relative=False)
                if err:
                    errs.append({"field": f"video_paths.{k}", "err": err, "raw": repr(v)})
                elif rp:
                    out.append(rp)
        elif isinstance(vps, list):
            for idx, v in enumerate(vps):
                rp, err = _resolve_video_entry(v, media_root=media_root, require_relative=False)
                if err:
                    errs.append({"field": f"video_paths[{idx}]", "err": err, "raw": repr(v)})
                elif rp:
                    out.append(rp)
        else:
            errs.append({"field": "video_paths", "err": "malformed_container"})
    if "videos" in r and r["videos"] is not None:
        vids = r["videos"]
        if not isinstance(vids, dict) or not vids:
            errs.append({"field": "videos", "err": "malformed_container"})
        else:
            for cam, ent in vids.items():
                if isinstance(ent, dict):
                    has_path = "path" in ent and ent["path"] is not None
                    has_rel = "relpath" in ent and ent["relpath"] is not None
                    if not has_path and not has_rel:
                        errs.append({"field": f"videos.{cam}", "err": "missing_path_and_relpath"})
                    elif has_rel and not has_path:
                        rp, err = _resolve_video_entry(ent["relpath"], media_root=media_root, require_relative=True)
                        if err:
                            errs.append({"field": f"videos.{cam}.relpath", "err": err, "raw": repr(ent["relpath"])})
                        elif rp:
                            out.append(rp)
                    else:
                        rp, err = _resolve_video_entry(ent["path"], media_root=media_root, require_relative=False)
                        if err:
                            errs.append({"field": f"videos.{cam}.path", "err": err, "raw": repr(ent["path"])})
                        elif rp:
                            out.append(rp)
                elif isinstance(ent, str):
                    rp, err = _resolve_video_entry(ent, media_root=media_root, require_relative=False)
                    if err:
                        errs.append({"field": f"videos.{cam}", "err": err, "raw": repr(ent)})
                    elif rp:
                        out.append(rp)
                else:
                    errs.append({"field": f"videos.{cam}", "err": "malformed_entry"})
    return out, errs


def _iter_row_video_paths(r: dict, media_root: str | None = None) -> list[str]:
    paths, _ = _collect_row_video_entries(r, media_root=media_root)
    return paths


def main() -> int:
    ap = argparse.ArgumentParser(description="v5.1 Full 11-Check Primary-Byte Manifest Curation Gate")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--sealed-prompts", required=True)
    ap.add_argument("--seal-ledger-json", default=None)
    ap.add_argument("--allow-no-seal-ledger", action="store_true")
    ap.add_argument("--exclusions-json", default=None)
    ap.add_argument("--allow-skip-leg2", action="store_true")
    ap.add_argument("--eval-exclude-jsonl", action="append", default=[])
    ap.add_argument("--allow-no-eval-exclude", action="store_true")
    ap.add_argument("--allow-skip-vga", action="store_true")
    ap.add_argument("--media-root", default=None, help="Root dir for relative videos[cam].relpath entries")
    ap.add_argument("--is-distillation-traces", action="store_true")
    ap.add_argument("--min-cell-count", type=int, default=0)
    ap.add_argument("--required-cells-json", default=None)
    ap.add_argument("--model-config-json", required=True)
    ap.add_argument("--ruled-ceilings-json", default=None)
    ap.add_argument("--channel-inventory-json", required=True)
    ap.add_argument("--action-stats-json", required=True)
    ap.add_argument("--canonical-loader-path", required=True)
    ap.add_argument("--rulings-registry-json", default=None)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    mpath = pathlib.Path(args.manifest)
    msha = sha256_file(mpath)
    rows = _load_jsonl(mpath)
    sp = json.loads(pathlib.Path(args.sealed_prompts).read_text(encoding="utf-8"))
    registry = json.loads(pathlib.Path(args.rulings_registry_json).read_text(encoding="utf-8")) if args.rulings_registry_json else {"approved_waivers": {}}
    approved_waivers = set((registry.get("approved_waivers") or {}).keys())
    checks: dict[str, dict] = {}

    # Check 1: Seal lineage against external seal ledger (fail-closed default!)
    if not args.seal_ledger_json and not args.allow_no_seal_ledger:
        checks["1_seal_lineage"] = {"pass": False, "error": "missing --seal-ledger-json (fail-closed default)"}
    else:
        seals_map = (json.loads(pathlib.Path(args.seal_ledger_json).read_text(encoding="utf-8")).get("seals") or {}) if args.seal_ledger_json else None
        bad_seal = []
        for r in rows:
            sr = r.get("seal_ref") or r.get("seal_sha256") or r.get("source_seal")
            if not sr:
                bad_seal.append(r.get("seg_id") or r.get("segment_id"))
            elif seals_map is not None:
                ent = seals_map.get(str(sr))
                if not isinstance(ent, dict) or str(ent.get("status", "")).upper() != "SEALED":
                    bad_seal.append(r.get("seg_id") or r.get("segment_id"))
        checks["1_seal_lineage"] = {"pass": len(rows) > 0 and len(bad_seal) == 0, "ledger_checked": seals_map is not None, "bad_count": len(bad_seal)}

    # Check 2: Prompt byte-for-byte identity
    bad_prompt = []
    for r in rows:
        sid = r.get("seg_id") or r.get("segment_id")
        pt = r.get("prompt") if "prompt" in r else r.get("prompt_text", "")
        if sid not in sp or not isinstance(pt, str) or pt.encode("utf-8") != str(sp[sid]).encode("utf-8"):
            bad_prompt.append(sid)
    checks["2_prompt_integrity"] = {"pass": len(bad_prompt) == 0, "bad_count": len(bad_prompt)}

    # Check 3: Certification status (Leg 0, denylist, exclusions tie-out, default fail-closed Leg 2!)
    bad_leg0 = [r.get("seg_id") or r.get("segment_id") for r in rows if str(r.get("leg0_verdict", "")).upper() != "PASS"]
    denied = [r.get("seg_id") or r.get("segment_id") for r in rows if r.get("is_denied") or "DENIED" in str(r.get("denylist_status", "")).upper()]
    bad_leg2 = [r.get("seg_id") or r.get("segment_id") for r in rows if not args.allow_skip_leg2 and str(r.get("leg2_verdict", "")).upper() != "PASS"]
    excl_ok = True
    if args.exclusions_json:
        ex = json.loads(pathlib.Path(args.exclusions_json).read_text(encoding="utf-8"))
        excl_ids = set((ex.get("excluded_by_id") or {}).keys())
        train_ids = {r.get("seg_id") or r.get("segment_id") for r in rows}
        exp_tot = ex.get("expected_census_total")
        excl_ok = (len(train_ids & excl_ids) == 0) and (exp_tot is None or len(train_ids) + len(excl_ids) == int(exp_tot))
    checks["3_certification_status"] = {"pass": len(bad_leg0) == 0 and len(denied) == 0 and len(bad_leg2) == 0 and excl_ok, "bad_leg0": len(bad_leg0), "denied": len(denied), "bad_leg2": len(bad_leg2), "excl_ok": excl_ok}

    # Check 4: Split hygiene (full v4 parity: seg_id/segment_id, scene_id, source_episode_id, subgoals, holdout pool)
    if not args.eval_exclude_jsonl and not args.allow_no_eval_exclude:
        checks["4_split_hygiene"] = {"pass": False, "error": "missing --eval-exclude-jsonl (fail-closed default)"}
    else:
        ev_ids, ev_scenes, ev_eps = set(), set(), set()
        ev_count = 0
        for ep in args.eval_exclude_jsonl:
            erows = _load_jsonl(pathlib.Path(ep))
            ev_count += len(erows)
            for r in erows:
                for k in ("seg_id", "segment_id"):
                    if r.get(k): ev_ids.add(str(r[k]))
                if r.get("scene_id"): ev_scenes.add(str(r["scene_id"]))
                if r.get("source_episode_id"): ev_eps.add(str(r["source_episode_id"]))
                for j, sg in enumerate(r.get("subgoals") or []):
                    if r.get("scene_id") and sg.get("primitive"):
                        ev_ids.add(f"{r['scene_id']}__sub{j:02d}_{sg['primitive']}")
        ov = []
        for r in rows:
            sid = str(r.get("seg_id") or r.get("segment_id") or "")
            if sid in ev_ids or "freeze22" in sid.lower() or "holdout" in str(r.get("pool", "")).lower():
                ov.append(sid)
            if r.get("scene_id") and str(r["scene_id"]) in ev_scenes:
                ov.append(str(r["scene_id"]))
            if r.get("source_episode_id") and str(r["source_episode_id"]) in ev_eps:
                ov.append(str(r["source_episode_id"]))
        empty_ev = (not args.allow_no_eval_exclude) and ev_count == 0
        checks["4_split_hygiene"] = {"pass": (not empty_ev) and len(ov) == 0, "eval_rows_loaded": ev_count, "overlap_count": len(ov)}

    # Check 5: Payload integrity (VGA default ON + fail-closed PyAV probe w/ media-root containment)
    sub_vga, mp4_bad, missing_vpaths, probed = [], [], [], 0
    probed_min_w, probed_min_h = None, None
    if not args.allow_skip_vga:
        for r in rows:
            sid = r.get("seg_id") or r.get("segment_id")
            w = int(r.get("native_cam_width") or r.get("native_min_width") or 0)
            h = int(r.get("native_cam_height") or r.get("native_min_height") or 0)
            if max(w, h) < 640 or min(w, h) < 480 or r.get("upscaled_from_below_vga"):
                sub_vga.append(sid)
            vlist, verrs = _collect_row_video_entries(r, media_root=args.media_root)
            for e in verrs:
                mp4_bad.append({"seg_id": sid, **e})
            if not vlist and not verrs:
                missing_vpaths.append(sid)
            for vp in vlist:
                p = pathlib.Path(vp)
                if not p.is_file():
                    mp4_bad.append({"seg_id": sid, "err": "missing", "path": vp})
                else:
                    try:
                        mw, mh = _probe_mp4_wh(p)
                    except Exception as exc:
                        mp4_bad.append({"seg_id": sid, "err": "probe_error", "detail": type(exc).__name__, "path": vp})
                        continue
                    probed += 1
                    probed_min_w = mw if probed_min_w is None else min(probed_min_w, mw)
                    probed_min_h = mh if probed_min_h is None else min(probed_min_h, mh)
                    if max(mw, mh) < 640 or min(mw, mh) < 480:
                        mp4_bad.append({"seg_id": sid, "dims": [mw, mh]})
    checks["5_payload_integrity"] = {
        "pass": args.allow_skip_vga or (len(rows) > 0 and len(sub_vga) == 0 and len(mp4_bad) == 0 and len(missing_vpaths) == 0),
        "sub_vga": len(sub_vga), "mp4_bad": len(mp4_bad),
        "missing_video_paths": len(missing_vpaths), "mp4_probed": probed,
        "mp4_bad_samples": mp4_bad[:10],
    }

    # Check 6: Prompt completeness & 9-verb vocabulary (restored from v4!)
    bad_verb, placeholders, short_p = [], [], []
    for r in rows:
        sid = r.get("seg_id") or r.get("segment_id")
        verb = r.get("canonical_label") or r.get("primitive")
        raw_pt = r.get("prompt") if "prompt" in r else r.get("prompt_text")
        if not isinstance(raw_pt, str):
            short_p.append(sid)
            continue
        pt = raw_pt.strip()
        if verb not in CANONICAL_9_VERBS:
            bad_verb.append((sid, verb))
        if PLACEHOLDER_RE.search(pt):
            placeholders.append(sid)
        if len(pt) < 40:
            short_p.append(sid)
    checks["6_prompt_completeness"] = {"pass": len(bad_verb) == 0 and len(placeholders) == 0 and len(short_p) == 0, "bad_verb": len(bad_verb), "placeholders": len(placeholders), "short": len(short_p)}

    # Check 7: Balance + required-cells floor check (catches 0-row missing cells!)
    by_source = Counter(str(r.get("source_class") or r.get("source_type") or "unknown") for r in rows)
    by_cell = Counter(f"{r.get('task') or 'unknown'}/{r.get('canonical_label') or r.get('primitive') or 'unknown'}" for r in rows)
    low_cells = [f"{k}={v}" for k, v in by_cell.items() if args.min_cell_count > 0 and v < args.min_cell_count]
    missing_cells = []
    if args.required_cells_json:
        req = json.loads(pathlib.Path(args.required_cells_json).read_text(encoding="utf-8")).get("required_cells") or []
        missing_cells = [c for c in req if by_cell.get(c, 0) < max(1, args.min_cell_count)]
    checks["7_balance_report"] = {"pass": len(rows) > 0 and len(low_cells) == 0 and len(missing_cells) == 0, "by_source": dict(by_source), "low_cells": low_cells, "missing_cells": missing_cells}

    # Check 8: Trace sets (restored from v4!)
    bad_traces = []
    if args.is_distillation_traces:
        for r in rows:
            if r.get("hint_assisted") is True or str(r.get("interface_track", "")).upper() != "TRACK_H_HONEST" or not r.get("certification_record_ref"):
                bad_traces.append(r.get("seg_id") or r.get("segment_id") or r.get("trace_id"))
    checks["8_trace_sets"] = {"pass": (not args.is_distillation_traces) or len(bad_traces) == 0, "bad_count": len(bad_traces)}

    # Check 9: Capacity match (restored from v4 Amendment 1!)
    cfg = json.loads(pathlib.Path(args.model_config_json).read_text(encoding="utf-8"))
    spec_rw = cfg.get("resize_imgs_with_padding") or [512, 512]
    spec_w, spec_h = int(cfg.get("image_width") or spec_rw[0]), int(cfg.get("image_height") or spec_rw[1])
    spec_sd = int(cfg.get("state_dim") or cfg.get("max_state_dim") or 6)
    spec_hz = float(cfg.get("state_hz") or cfg.get("fps") or 20.0)
    spec_txt = int(cfg.get("tokenizer_max_length") or cfg.get("max_text_tokens") or 512)
    min_w = min((int(r.get("native_cam_width") or r.get("native_min_width") or 0) for r in rows), default=0)
    min_h = min((int(r.get("native_cam_height") or r.get("native_min_height") or 0) for r in rows), default=0)
    if probed > 0 and probed_min_w is not None and probed_min_h is not None:
        min_w = min(min_w, probed_min_w)
        min_h = min(min_h, probed_min_h)
    min_sd = min((int(r.get("state_dim") or spec_sd) for r in rows), default=0)
    min_hz = min((float(r.get("state_hz") or r.get("fps") or spec_hz) for r in rows), default=0.0)
    trunc = sum(1 for r in rows if int(r.get("prompt_token_count") or int(len((r.get("prompt") or r.get("prompt_text") or "").split()) * 1.5)) > spec_txt)
    ruled = json.loads(pathlib.Path(args.ruled_ceilings_json).read_text(encoding="utf-8")) if args.ruled_ceilings_json else {}
    cam_ok = (min_w >= spec_w and min_h >= spec_h) or bool(ruled.get("camera_views", {}).get("ruling_ref"))
    c9_pass = cam_ok and min_sd >= spec_sd and min_hz >= spec_hz and trunc == 0
    checks["9_capacity_match"] = {
        "pass": c9_pass, "min_wh": [min_w, min_h], "spec_wh": [spec_w, spec_h],
        "probed_min_wh": [probed_min_w, probed_min_h] if probed > 0 else None,
        "min_state_dim": min_sd, "min_hz": min_hz, "truncated_prompts": trunc,
    }

    # Check 10: Input-channel purity (full v4 regex + classification + 100% row scan!)
    inv = json.loads(pathlib.Path(args.channel_inventory_json).read_text(encoding="utf-8"))
    model_inputs = inv.get("model_input_channels") or []
    oracle_ok = bool(inv.get("oracle_measurement_carveout", False)) and bool(inv.get("oracle_preregistration_ref"))
    bad_ch = []
    for ch in model_inputs:
        nm = str(ch.get("name") or "")
        cls = str(ch.get("classification") or "").upper()
        if cls not in ("REAL_COMPATIBLE", "PRIVILEGED"):
            bad_ch.append(f"unclassified:{nm}")
        elif cls == "REAL_COMPATIBLE":
            if not (ch.get("hardware_source") or "").strip():
                bad_ch.append(f"no_hw:{nm}")
            if FORBIDDEN_PRIV_RE.search(nm):
                bad_ch.append(f"priv_name:{nm}")
        elif cls == "PRIVILEGED" and not oracle_ok:
            bad_ch.append(f"priv:{nm}")
    leaked = sorted({str(k) for r in rows for k in (r.get("model_input_keys") or []) if FORBIDDEN_PRIV_RE.search(str(k)) and not oracle_ok})
    checks["10_input_channel_purity"] = {"pass": len(model_inputs) > 0 and len(bad_ch) == 0 and len(leaked) == 0, "rows_scanned": len(rows), "bad_ch": bad_ch, "leaked": leaked}

    # Check 11: Primary-byte action-convention gate (ALL 6 dims, ALL classes incl. real_rgb!)
    loader_path = pathlib.Path(args.canonical_loader_path)
    actual_loader_sha = sha256_file(loader_path) if loader_path.is_file() else ""
    c11_errs: list[str] = []
    per_cls: dict[str, dict] = {}
    ast_doc: dict = {}
    try:
        ast_doc = json.loads(pathlib.Path(args.action_stats_json).read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
    except Exception as exc:
        c11_errs.append(f"invalid action_stats_json: {exc}")

    if not c11_errs and not isinstance(ast_doc, dict):
        c11_errs.append("action_stats_json root must be a JSON object")
    elif not c11_errs and isinstance(ast_doc, dict):
        if not actual_loader_sha or ast_doc.get("loader_sha256") != actual_loader_sha:
            c11_errs.append(f"loader_sha256 mismatch vs on-disk canonical loader ({ast_doc.get('loader_sha256')} != {actual_loader_sha})")
        if ast_doc.get("manifest_sha256") != msha:
            c11_errs.append(f"manifest_sha256 mismatch ({ast_doc.get('manifest_sha256')} != {msha})")
        if ast_doc.get("action_convention") != EXPECTED_CONVENTION:
            c11_errs.append(f"action_convention mismatch: {ast_doc.get('action_convention')!r}")
        tbl = ast_doc.get("per_source_class_action_state_table")
        if not isinstance(tbl, dict) or not tbl:
            c11_errs.append("missing per_source_class_action_state_table")
        else:
            missing_src = sorted(s for s in by_source if s not in tbl)
            if missing_src:
                c11_errs.append(f"manifest source_class(es) omitted from Check 11: {missing_src}")
            if not any(k.startswith("EVAL_ONLY::") for k in tbl):
                c11_errs.append("missing EVAL_ONLY::* split in Check 11")
            for cls_name, e in sorted(tbl.items()):
                errs = []
                if not isinstance(e, dict):
                    errs.append("entry must be dict")
                else:
                    if type(e.get("n_frames")) is not int or e["n_frames"] < 1:
                        errs.append(f"n_frames={e.get('n_frames')!r} must be positive int")
                    for blk in ("state", "action", "action_minus_state"):
                        b = e.get(blk)
                        if not isinstance(b, dict) or any(not isinstance(b.get(sk), list) or len(b[sk]) != 6 or not all(_is_fin(x) for x in b[sk]) for sk in ("min", "max", "mean", "std")):
                            errs.append(f"invalid {blk} 6-dim stats block")
                        elif blk in ("state", "action"):
                            if any(abs(float(x)) > 360.0 for x in b["min"][:4] + b["max"][:4]):
                                errs.append(f"{blk} dims 0..3 exceed +-360 deg")
                    lags = e.get("arm4_median_lag_deg")
                    if not isinstance(lags, list) or len(lags) != 4 or not all(_is_fin(x) and abs(float(x)) <= 10.0 for x in lags):
                        errs.append(f"arm4_median_lag_deg={lags!r} invalid or exceeds +-10 deg")
                    wr = e.get("wrist_roll_diff_median_deg")
                    if not _is_fin(wr) or not (-100.0 <= float(wr) <= -80.0):
                        errs.append(f"wrist_roll_diff_median_deg={wr!r} outside [-100, -80]")
                    amin, amax = e.get("action_grip_min"), e.get("action_grip_max")
                    if not (_is_fin(amin) and _is_fin(amax) and -0.5 <= float(amin) <= float(amax) <= 100.5):
                        errs.append(f"action_grip range [{amin!r}, {amax!r}] invalid")
                    else:
                        act_b = e.get("action") if isinstance(e.get("action"), dict) else {}
                        if isinstance(act_b.get("min"), list) and len(act_b["min"]) == 6 and _is_fin(act_b["min"][5]) and abs(float(amin) - float(act_b["min"][5])) > 1e-3:
                            errs.append(f"action_grip_min={amin} != action.min[5]={act_b['min'][5]}")
                        if isinstance(act_b.get("max"), list) and len(act_b["max"]) == 6 and _is_fin(act_b["max"][5]) and abs(float(amax) - float(act_b["max"][5])) > 1e-3:
                            errs.append(f"action_grip_max={amax} != action.max[5]={act_b['max'][5]}")
                    corr5 = e.get("grip_q_a_corr")
                    if not _is_fin(corr5) or not (-1.0 <= float(corr5) <= 0.25):
                        errs.append(f"gripper polarity inverted/invalid: grip_q_a_corr={corr5!r}")
                    pc = e.get("phase_checks")
                    waiver = e.get("single_phase_waiver_ref")
                    waiver_ok = isinstance(waiver, str) and waiver in approved_waivers
                    if waiver and not waiver_ok:
                        errs.append(f"unapproved single_phase_waiver_ref={waiver!r}")
                    if not isinstance(pc, dict):
                        errs.append("phase_checks must be dict")
                    else:
                        app_k = ("approach_q_grip_deg", "approach_a_grip_pct")
                        hol_k = ("hold_q_grip_deg", "hold_a_grip_pct")
                        has_app, has_hol = all(k in pc for k in app_k), all(k in pc for k in hol_k)
                        part_app = any(k in pc for k in app_k) and not has_app
                        part_hol = any(k in pc for k in hol_k) and not has_hol
                        if part_app or part_hol:
                            errs.append(f"partial phase_checks pair rejected: {pc}")
                        if not (has_app and has_hol) and not waiver_ok:
                            errs.append("missing approach+hold phase_checks (and no approved registry waiver)")
                        if has_app and not (_is_fin(pc["approach_q_grip_deg"]) and _is_fin(pc["approach_a_grip_pct"]) and float(pc["approach_q_grip_deg"]) > 60.0 and float(pc["approach_a_grip_pct"]) < 15.0):
                            errs.append(f"approach polarity fail: {pc}")
                        if has_hol and not (_is_fin(pc["hold_q_grip_deg"]) and _is_fin(pc["hold_a_grip_pct"]) and float(pc["hold_q_grip_deg"]) < 45.0 and float(pc["hold_a_grip_pct"]) > 85.0):
                            errs.append(f"hold polarity fail: {pc}")
                per_cls[cls_name] = {"pass": len(errs) == 0, "errors": errs}
                if errs:
                    c11_errs.append(f"{cls_name}: {'; '.join(errs)}")
    checks["11_action_convention_and_dist"] = {
        "pass": len(c11_errs) == 0, "manifest_sha256_bound": msha,
        "on_disk_loader_sha256": actual_loader_sha, "per_class_status": per_cls, "failures": c11_errs,
    }

    overall = all(c["pass"] for c in checks.values())
    rep = {
        "schema": "zk0-data-curation-gate-audit/v5.1-11checks-primary-bytes",
        "audited_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "manifest_sha256": msha, "overall_mechanical_pass": overall, "checks": checks,
    }
    pathlib.Path(args.out_json).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"overall_mechanical_pass": overall, "checks_pass": {k: v["pass"] for k, v in checks.items()}}, indent=2))
    return 0 if overall else 2


if __name__ == "__main__":
    sys.exit(main())
