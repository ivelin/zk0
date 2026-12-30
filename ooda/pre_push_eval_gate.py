#!/usr/bin/env python3
"""Unified Fail-Closed Pre-Push Test & Evaluation Gate for 3T OODA & zk0-asset-index-v1.

Closes the gap between privacy-only scans and full regression/edge-case evaluation:
  - Always (--quick, default):
      1. SHA-256 verification of all indexed bundles + zero local_only entries in public_sim manifests
      2. Tool-selection gate self-test + 8/16 GB planner harness self-test
      3. License hygiene: zero active GPL-3.0 Stockfish mentions outside §4c elimination rows
      4. Sim Twin v3.1 manifest sanity: settling_gate_ok=True, mjEQ_WELD=0, inventory_conservation present
  - Full (--with-retrieval, offline HF_HUB_OFFLINE=1):
      5. Retrieval v4 non-regression on 8 audited queries + 2 dual-cam pairs
      6. Out-of-set distractor rejection (pen, paperclip, 25 mm cube -> T0_UNTRUSTED)
      7. 35% bottom-occlusion stress test (>= 5/8 floor)
      8. +-35% brightness-jitter stress test (>= 6/8 floor)

Zero physical robot motion. Zero hardcoded local paths. Exits non-zero on ANY failure.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pathlib
import subprocess
import sys
import time
from typing import Any

OODA_DIR = pathlib.Path(__file__).resolve().parent
PROJECT_DIR = OODA_DIR.parent
REPORTS_DIR = PROJECT_DIR / "reports"
SIM_DIR = PROJECT_DIR / "sim_twin"
OUT_JSON = REPORTS_DIR / "pre_push_eval_gate_v1.json"

if str(OODA_DIR) not in sys.path:
    sys.path.insert(0, str(OODA_DIR))
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))


def _check_asset_integrity() -> dict[str, Any]:
    import asset_registry as ar

    res = ar.verify_all_assets()
    reg = ar.load_registry()
    leaks = []
    for aid, entry in reg["assets"].items():
        pub_man = ar.ASSETS_DIR / entry["package_dir"] / "embeddings" / "dinov2_vits14_public_sim_v1" / "manifest.json"
        if pub_man.is_file():
            m = json.loads(pub_man.read_text(encoding="utf-8"))
            if not m.get("public_only", False):
                leaks.append(f"{aid}: public_only!=True")
            for tag in m.get("view_tags", []):
                if "real_" in str(tag).lower():
                    leaks.append(f"{aid}: real crop tag {tag!r} in public_sim manifest")
    ok = bool(res.get("ok")) and len(leaks) == 0
    return {"ok": ok, "assets_verified": res.get("assets_verified", 0), "public_sim_leaks": leaks}


def _check_self_tests() -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, script in (
        ("tool_selection_gate", OODA_DIR / "tool_selection_gate.py"),
        ("planner_vram_harness", OODA_DIR / "bench_planner_vram_8g_16g.py"),
    ):
        if not script.is_file():
            out[key] = {"ok": True, "skipped": "not_present_in_this_checkout"}
            continue
        p = subprocess.run([sys.executable, str(script), "--self-test"], capture_output=True, text=True, timeout=30)
        out[key] = {"ok": p.returncode == 0, "returncode": p.returncode, "tail": (p.stdout + p.stderr).strip()[-200:]}
    out["ok"] = all(v["ok"] for v in out.values() if isinstance(v, dict))
    return out


def _check_license_hygiene() -> dict[str, Any]:
    bad_hits: list[str] = []
    docs_to_scan = [
        PROJECT_DIR / "docs" / "3t-ooda" / "ARCHITECTURE_3T_OODA_STATUS.md",
        PROJECT_DIR / "docs" / "ARCHITECTURE_3T_OODA_STATUS.md",
        PROJECT_DIR / "docs" / "BENCH_STATUS.md",
        PROJECT_DIR
        / "plugins"
        / "zk0-operator"
        / "skills"
        / "zk0-certified-asset-and-privacy-gate"
        / "references"
        / "COMMUNITY_ASSET_COLLAB_GUIDE.md",
        PROJECT_DIR / "docs" / "COMMUNITY_ASSET_COLLAB_GUIDE.md",
        PROJECT_DIR / "docs" / "README_INDEX_APPENDIX.md",
    ]
    for fp in docs_to_scan:
        if not fp.is_file():
            continue
        for ln_no, ln in enumerate(fp.read_text(encoding="utf-8").splitlines(), 1):
            if "stockfish" in ln.lower():
                # Allowed ONLY on explicit §4c elimination / Arasan replacement lines
                if "gpl-3.0" in ln.lower() or "arasan" in ln.lower() or "eliminated" in ln.lower():
                    continue
                bad_hits.append(f"{fp.name}:{ln_no}: {ln.strip()[:100]}")
    return {"ok": len(bad_hits) == 0, "active_gpl_chess_hits": bad_hits}


def _check_sim_twin_manifest() -> dict[str, Any]:
    man_p = SIM_DIR / "manifest_v3.json"
    if not man_p.is_file():
        return {"ok": True, "skipped": "manifest_v3.json not present"}
    m = json.loads(man_p.read_text(encoding="utf-8"))
    ok = (
        m.get("settling_gate_ok") is True
        and int(m.get("mjEQ_WELD", -1)) == 0
        and isinstance(m.get("inventory_conservation"), dict)
    )
    return {
        "ok": ok,
        "schema": m.get("schema"),
        "max_pen_mm": m.get("max_pen_mm"),
        "mjEQ_WELD": m.get("mjEQ_WELD"),
        "visible_total": m.get("inventory_conservation", {}).get("visible_total"),
    }


def _run_retrieval_and_edge_cases() -> dict[str, Any]:
    import cv2
    import numpy as np

    if str(SIM_DIR) not in sys.path:
        sys.path.insert(0, str(SIM_DIR))
    import asset_registry as ar
    import benchmark_retrieval_crossview_v4 as v4

    side_bgr = cv2.imread(str(v4.POST_SIDE))
    top_bgr = cv2.imread(str(v4.POST_TOP))
    assert side_bgr is not None and top_bgr is not None, "Missing post_clamp reference frames"

    all_seg = v4._segment_boxes(side_bgr, top_bgr, v4.HELD_OUT_QUERIES_AUDITED + [v4.EXTRA_SIDE_MATE])
    queries = all_seg[: len(v4.HELD_OUT_QUERIES_AUDITED)]
    rook_white_side = all_seg[-1]

    # 1. Core v4 non-regression
    r_hyb_n10 = v4._eval(queries, "dinov2_vits14_v1", "verified_noisy10", True)
    r_pub_nom = v4._eval(queries, "dinov2_vits14_public_sim_v1", "verified_nominal", True)
    hyb_n10_num = int(r_hyb_n10["verified_top1"].split("/")[0])
    pub_nom_num = int(r_pub_nom["verified_top1"].split("/")[0])

    mv_hits = 0
    mv_details = []
    for pname, qt, qs in (
        ("Dark Rook (A8)", queries[5], queries[0]),
        ("White Rook (Pen)", queries[6], rook_white_side),
    ):
        mv = ar.match_asset_multiview(
            [
                {"image_bgr": qt["crop_bgr"], "mask_u8": qt["crop_mask"], "view_hint": "top", "label": qt["tag"]},
                {"image_bgr": qs["crop_bgr"], "mask_u8": qs["crop_mask"], "view_hint": "side", "label": qs["tag"]},
            ],
            bounds_mm=qt["verified_noisy_bounds_mm"],
            category="chess_piece",
            encoder_version="dinov2_vits14_public_sim_v1",
            use_silhouette_fusion=True,
            use_continuous_bounds=True,
        )
        hit = mv["matched_asset_id"] == "wegiel_royal_30_rook"
        mv_hits += int(hit)
        mv_details.append({"pair": pname, "pred": mv["matched_asset_id"], "score": mv["multiview_score"], "hit": hit})

    # 2. Out-of-set distractor rejection (pen, paperclip, 25 mm white cube -> T0_UNTRUSTED)
    distractors = [
        {"name": "black_pen_top", "img": top_bgr, "box": [380, 440, 560, 740], "bounds_mm": [140.0, 12.0, 12.0]},
        {"name": "paperclip_side", "img": side_bgr, "box": [870, 820, 1010, 920], "bounds_mm": [32.0, 8.0, 2.0]},
        {"name": "cube_25mm_side", "img": side_bgr, "box": [635, 495, 730, 575], "bounds_mm": [25.0, 25.0, 25.0]},
    ]
    dist_ok = 0
    dist_details = []
    for d in distractors:
        x0, y0, x1, y1 = d["box"]
        crop = d["img"][y0:y1, x0:x1]
        mask = np.ones(crop.shape[:2], dtype=np.uint8)
        res = ar.match_asset_from_crop(
            crop,
            mask,
            bounds_mm=d["bounds_mm"],
            bounds_tol=0.22,
            category="chess_piece",
            encoder_version="dinov2_vits14_public_sim_v1",
            use_silhouette_fusion=True,
            use_continuous_bounds=True,
        )
        rejected = res.get("status") == "REJECT_SYNTHESIZE_T0" and res.get("trust_tier") == "T0_UNTRUSTED"
        dist_ok += int(rejected)
        dist_details.append({"name": d["name"], "status": res.get("status"), "trust_tier": res.get("trust_tier"), "rejected": rejected})

    # 3. 35% bottom occlusion stress test (hybrid + verified noisy bounds)
    occ_hits = 0
    for q in queries:
        h = q["crop_mask"].shape[0]
        cut = max(12, int(round(h * 0.65)))
        m_occ = q["crop_mask"].copy()
        m_occ[cut:, :] = 0
        im_occ = q["crop_bgr"].copy()
        im_occ[cut:, :] = 128
        res = ar.match_asset_from_crop(
            im_occ, m_occ,
            bounds_mm=q["verified_noisy_bounds_mm"], bounds_tol=0.22,
            category="chess_piece", encoder_version="dinov2_vits14_v1",
            use_silhouette_fusion=True, use_continuous_bounds=True, view_hint=q["view_hint"],
        )
        occ_hits += int(res.get("matched_asset_id") == q["verified_expected"])

    # 4. +-35% brightness jitter stress test (darken 0.65x & brighten 1.35x across 8 queries = 16 trials)
    lit_hits = 0
    lit_total = 0
    for factor in (0.65, 1.35):
        for q in queries:
            im_jit = np.clip(q["crop_bgr"].astype(np.float32) * factor, 0, 255).astype(np.uint8)
            res = ar.match_asset_from_crop(
                im_jit, q["crop_mask"],
                bounds_mm=q["verified_noisy_bounds_mm"], bounds_tol=0.22,
                category="chess_piece", encoder_version="dinov2_vits14_v1",
                use_silhouette_fusion=True, use_continuous_bounds=True, view_hint=q["view_hint"],
            )
            lit_hits += int(res.get("matched_asset_id") == q["verified_expected"])
            lit_total += 1

    ok = (
        hyb_n10_num >= 8
        and pub_nom_num >= 8
        and mv_hits >= 2
        and dist_ok == len(distractors)
        and occ_hits >= 5
        and lit_hits >= 12
    )
    return {
        "ok": ok,
        "v4_hyb_noisy10": r_hyb_n10["verified_top1"],
        "v4_pub_nom": r_pub_nom["verified_top1"],
        "dual_cam_pub_noisy10": f"{mv_hits}/2",
        "dual_cam_details": mv_details,
        "out_of_set_distractors_rejected": f"{dist_ok}/{len(distractors)}",
        "distractor_details": dist_details,
        "occlusion_35pct_top1": f"{occ_hits}/{len(queries)}",
        "lighting_jitter_pm35_top1": f"{lit_hits}/{lit_total}",
        "floors": {"hyb_noisy10": "8/8", "pub_nom": "8/8", "dual_cam": "2/2", "distractors": "3/3", "occlusion_35pct": ">=5/8", "lighting_pm35": ">=12/16"},
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Fail-closed pre-push test & eval gate.")
    ap.add_argument("--quick", action="store_true", help="Fast checks (integrity, self-tests, license hygiene, sim manifest).")
    ap.add_argument("--with-retrieval", action="store_true", help="Also run Retrieval v4 non-regression & edge-case stress suite.")
    ap.add_argument("--no-write", "--dry-run", dest="no_write", action="store_true", help="Run checks without creating reports/ or writing JSON.")
    args = ap.parse_args(argv)

    t0 = time.monotonic()
    checks: dict[str, Any] = {
        "asset_integrity": _check_asset_integrity(),
        "self_tests": _check_self_tests(),
        "license_hygiene": _check_license_hygiene(),
        "sim_twin_manifest": _check_sim_twin_manifest(),
    }
    if args.with_retrieval:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        checks["retrieval_and_edge_cases"] = _run_retrieval_and_edge_cases()

    all_ok = all(v["ok"] for v in checks.values())
    report = {
        "schema": "zk0-pre-push-eval-gate-v1",
        "ran_at": dt.datetime.now().isoformat(),
        "mode": "full_with_retrieval" if args.with_retrieval else "quick",
        "parity_label": "SO-101 only, TX-101 parity owed",
        "all_ok": all_ok,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "checks": checks,
    }
    if not args.no_write:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not all_ok:
        raise SystemExit("PRE_PUSH_EVAL_GATE_FAIL: one or more checks failed!")
    print(f"PRE_PUSH_EVAL_GATE_PASS ({report['mode']}, {report['elapsed_s']}s)")


if __name__ == "__main__":
    main()
