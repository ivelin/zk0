#!/usr/bin/env python3
"""
Step 6: Isolated 3-Judge Cross-Family Frontier Panel for Real-to-Sim Grid v2.

Governance Compliance (Founder 20261231-1945 + Hard Rule C12 + Muse 20261231-1605):
- Read-only sandbox containing ONLY raw bench captures, synchronized servo telemetry,
  so101-realistic-wristcam-v2, Wegiel @2.1.0 assets, METRIC_DEFINITIONS_v2.md, and
  ANONYMIZED candidates (CAND_01..CAND_07, including 2 mandatory negative controls!).
- ZERO builder metrics, ZERO builder scripts, ZERO cell_id/stack leaks, ZERO shared context.
- Each judge runs in a separate zero-context subprocess, writes its OWN grading script from
  scratch in an isolated temp workdir, runs MuJoCo physics & visual audits independently,
  and outputs a strict JSON verdict + Markdown audit report.
- Unblinding happens strictly AFTER all 3 judges finish.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import random
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

ROOT = Path(os.environ.get("ZK0_GRID_V2_ROOT", Path(__file__).resolve().parents[1]))
RUNS_DIR = ROOT / "runs"
STATIC_DIR = ROOT / "captures" / "static_3cam_20261231"
CALIB_JSON = ROOT / "calib" / "calib_static_3cam_v3.json"
PANEL_DIR = ROOT / "judge_panel"
SANDBOX_DIR = Path("/tmp/zk0_grid_v2_judge_sandbox")
VENV_PY = os.environ.get("ZK0_GRID_V2_PYTHON", sys.executable)

CANDIDATE_CELLS = [
    "V2_C0_classical_3cam_ba",
    "V2_C1_mapanything_3cam_owlv2_sam2",
    "V2_C2_rfdetr_seg_3cam_mapanything_6dof",
    "V2_C3_moge1_kornia_rfdetr_6dof",
    "V2_C4_calibfree_mapanything_rfdetr",
    "V2_NEG_A_shifted_1sq",
    "V2_NEG_B_shuffled_ids",
]


def build_anonymized_sandbox(seed: int = 20261231) -> dict[str, str]:
    """Assemble clean read-only sandbox with anonymized candidate IDs and scrubbed metadata."""
    if SANDBOX_DIR.exists():
        shutil.rmtree(SANDBOX_DIR)
    (SANDBOX_DIR / "raw_bench").mkdir(parents=True)
    (SANDBOX_DIR / "candidates").mkdir(parents=True)

    with open(STATIC_DIR / "static_manifest.json") as f:
        s_man = json.load(f)
    with open(CALIB_JSON) as f:
        calib = json.load(f)

    # Copy raw 3 static camera frames (TOP, SIDE, LOW_OPP) & passive Torque_Enable=0 telemetry
    for cam_k in ["top", "side", "low_opp"]:
        src = STATIC_DIR / s_man["frames"][cam_k]["file"]
        if src.exists():
            shutil.copy2(src, SANDBOX_DIR / "raw_bench" / src.name)
    shutil.copy2(STATIC_DIR / "static_manifest.json", SANDBOX_DIR / "raw_bench" / "static_manifest.json")
    shutil.copy2(CALIB_JSON, SANDBOX_DIR / "raw_bench" / "calib_static_3cam_v3.json")
    shutil.copy2(ROOT / "METRIC_DEFINITIONS_v2.md", SANDBOX_DIR / "METRIC_DEFINITIONS_v2.md")

    # Deterministic anonymized shuffle
    present = [c for c in CANDIDATE_CELLS if (RUNS_DIR / c / "seed_101" / "scene_state.json").exists()]
    rng = random.Random(seed)
    shuffled = list(present)
    rng.shuffle(shuffled)

    anon_map = {}  # CAND_01 -> real cell_id
    for idx, real_cid in enumerate(shuffled, 1):
        cand_id = f"CAND_{idx:02d}"
        anon_map[cand_id] = real_cid
        src_s = RUNS_DIR / real_cid / "seed_101"
        dst_c = SANDBOX_DIR / "candidates" / cand_id
        dst_c.mkdir(parents=True)

        # Copy scene XML (no cell name inside XML!)
        shutil.copy2(src_s / "scene_two_tier.xml", dst_c / "scene_two_tier.xml")

        # Scrub identifying fields from scene_state.json
        st = json.loads((src_s / "scene_state.json").read_text())
        st_scrub = {
            "candidate_id": cand_id,
            "parity_label": st.get("parity_label"),
            "board_square_pitch_m": st.get("board_square_pitch_m"),
            "meshes_rebuilt": st.get("meshes_rebuilt"),
            "n_pieces_total": st.get("n_pieces_total"),
            "n_white": st.get("n_white"),
            "n_black": st.get("n_black"),
            "n_upright": st.get("n_upright"),
            "n_fallen": st.get("n_fallen"),
            "pieces": st.get("pieces"),
            "tier1_stats": st.get("tier1_stats"),
        }
        (dst_c / "scene_state.json").write_text(json.dumps(st_scrub, indent=2), encoding="utf-8")

        # Scrub provenance (omit wall_clock_s / peak_vram_mb to prevent candidate fingerprinting!)
        pr = json.loads((src_s / "run_provenance.json").read_text())
        pr_scrub = {
            "candidate_id": cand_id,
            "network_off_verified": pr.get("network_off_verified"),
            "frontier_api_calls": pr.get("frontier_api_calls"),
        }
        (dst_c / "run_provenance.json").write_text(json.dumps(pr_scrub, indent=2), encoding="utf-8")

        # Copy full-res renders
        shutil.copytree(src_s / "renders", dst_c / "renders")

    PANEL_DIR.mkdir(parents=True, exist_ok=True)
    (PANEL_DIR / "anonymization_map.json").write_text(json.dumps(anon_map, indent=2), encoding="utf-8")
    print(f"Built anonymized sandbox at {SANDBOX_DIR} with {len(anon_map)} candidates.")
    return anon_map


def build_judge_prompt(judge_name: str, work_dir: Path, out_json: Path, out_md: Path) -> str:
    return f"""You are an INDEPENDENT, ADVERSARIAL robotics real-to-sim judge ({judge_name}).
You have ZERO shared context with the builder or with any other judge.

READ-ONLY INPUT SANDBOX: `{SANDBOX_DIR}`
- `{SANDBOX_DIR}/METRIC_DEFINITIONS_v2.md` — pre-registered numeric pass/fail bars
- `{SANDBOX_DIR}/raw_bench/` — raw 1920x1080 3-static-camera bench images (`static_top.jpg`, `static_side.jpg`, `static_low_opp.jpg`) + passive `Torque_Enable=0` 6-servo telemetry (`static_manifest.json`) + 3-cam pinhole calibration (`calib_static_3cam_v3.json`)
- `{SANDBOX_DIR}/candidates/CAND_01 .. CAND_07/` — ANONYMIZED candidate digital twins (`scene_two_tier.xml`, `scene_state.json`, `run_provenance.json`, `renders/`)

CRITICAL RULES:
1. Do NOT trust any pre-computed metrics or claims. Write YOUR OWN independent Python grading script from scratch inside `{work_dir}/` and execute it using `{VENV_PY}` (which has `mujoco`, `cv2`, `numpy`, `scipy`, `PIL`, `torch`).
2. Inspect the ACTUAL raw bench images (`raw_bench/static_top.jpg`, `raw_bench/static_side.jpg`, `raw_bench/static_low_opp.jpg`) and candidate renders (`renders/render_top.jpg`, `renders/render_side.jpg`, `renders/render_low_opp.jpg`) directly!
3. For EVERY anonymized candidate `CAND_01..CAND_07`, your script MUST independently measure and verify:
   - Undamped MuJoCo 500-step physics check on `scene_two_tier.xml` (verify `model.neq == 0` / zero weld constraints, measure max piece-contact interpenetration mm, median displacement mm, off-board drops, spontaneous upright topples).
   - Multi-view visual & mask agreement against raw `TOP`, `SIDE`, and **`LOW_OPP` (opposing board-height grazing camera)** images (compute foreground piece overlap / IoU / edge alignment separately for light pieces and dark-wood pieces, phantom piece check, and upright-vs-fallen plausibility directly from the raw images!).
   - Piece count vs visible pieces in raw `TOP`+`SIDE`+`LOW_OPP` images, fallen-piece ratio, board alignment/color fidelity, Tier-1 obstacle voxel layer presence, stock SO-101 arm outline agreement, and `network_off_verified == true` & `frontier_api_calls == 0`.
4. WARNING: Two of the anonymized candidates are MANDATORY NEGATIVE CONTROLS (one shifted by 1 square, one with shuffled piece types/colors/upright-fallen states). Your grading script and visual audit MUST catch and FAIL both bad twins!
5. Write TWO files inside `{work_dir}/`:
   - `{out_json}`: strict JSON with schema:
     {{
       "judge": "{judge_name}",
       "candidates": {{
         "CAND_01": {{
           "verdict": "PASS" | "CONDITIONAL" | "FAIL",
           "overall_score_0_100": <float>,
           "physics_eq_weld": <int>,
           "physics_max_pen_mm": <float>,
           "physics_med_disp_mm": <float>,
           "physics_drops": <int>,
           "physics_topples": <int>,
           "top_fg_iou": <float>,
           "dark_piece_recall": <float>,
           "low_opp_fg_iou": <float>,
           "suspected_negative_control": <bool>,
           "key_findings": "<concise 1-2 sentence critique>"
         }},
         ...
       }},
       "ranking_best_to_worst": ["CAND_xx", ...],
       "top_candidate_id": "CAND_xx",
       "negative_controls_flagged": ["CAND_xx", "CAND_yy"],
       "summary": "<concise 3-5 sentence verdict>"
     }}
   - `{out_md}`: concise independent audit report including your script's raw table and visual observations.

Do NOT access any directory outside `{SANDBOX_DIR}` and `{work_dir}` (except `{VENV_PY}` and MuJoCo asset STLs referenced inside `scene_two_tier.xml`). Execute your script, verify `{out_json}` is valid JSON, and finish cleanly.
"""


def main():
    anon_map = build_anonymized_sandbox()

    # Configurable judge models via ZK0_JUDGE_MODELS (comma-separated) for multi-family / quota-resilient runs
    env_models = os.environ.get("ZK0_JUDGE_MODELS", "").strip()
    if env_models:
        seats = [(f"judge_seat_{i+1}", m.strip()) for i, m in enumerate(env_models.split(",")) if m.strip()]
    else:
        seats = [
            ("judge_gemini_helium", "Gemini Helium (High)"),
            ("judge_gemini_neon", "Gemini Neon (High)"),
            ("judge_gemini_hydrogen", "Gemini Hydrogen (High)"),
        ]

    # Run all isolated judge seats in parallel via Popen!
    procs = []
    for seat_id, model_slug in seats:
        wdir = PANEL_DIR / seat_id
        if wdir.exists():
            shutil.rmtree(wdir)
        wdir.mkdir(parents=True)
        out_json = wdir / f"verdict_{seat_id}.json"
        out_md = wdir / f"report_{seat_id}.md"
        prompt = build_judge_prompt(seat_id, wdir, out_json, out_md)
        (wdir / "prompt.txt").write_text(prompt, encoding="utf-8")
        log_f = open(wdir / "run.log", "w")
        cmd = [
            os.environ.get("ZK0_JUDGE_CLI", "agy"),
            "--model", model_slug,
            "--mode", "auto",
            "--disable-slash-commands",
            "--add-dir", str(SANDBOX_DIR),
            "--add-dir", str(wdir),
            "--print-timeout", "14m",
            "-p", prompt,
        ]
        p = subprocess.Popen(cmd, cwd=str(wdir), stdout=log_f, stderr=subprocess.STDOUT)
        procs.append((seat_id, model_slug, p, wdir, out_json, out_md, log_f, time.time()))
        print(f"Spawned isolated judge {seat_id} ({model_slug}, PID {p.pid})")

    results = {}
    for seat_id, model_slug, p, wdir, out_json, out_md, log_f, t0 in procs:
        rc = p.wait(timeout=960)
        log_f.close()
        dt = round(time.time() - t0, 1)
        ok_json = out_json.exists()
        vdata = None
        if ok_json:
            try:
                vdata = json.loads(out_json.read_text())
            except Exception as e:
                print(f"  [WARN] {seat_id} JSON parse error: {e}")
        results[seat_id] = {
            "model": model_slug,
            "rc": rc,
            "elapsed_s": dt,
            "verdict_json": str(out_json) if ok_json else None,
            "report_md": str(out_md) if out_md.exists() else None,
            "parsed": vdata is not None,
            "data": vdata,
        }
        print(f"Judge {seat_id} ({model_slug}): rc={rc}, elapsed={dt}s, verdict_parsed={vdata is not None}")

    # Unblind strictly AFTER all 3 judges finish!
    reconciled = {
        "schema": "zk0-grid-v2-judge-panel-reconciled-v1",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "anonymization_map": anon_map,
        "judges": {k: {kk: vv for kk, vv in v.items() if kk != "data"} for k, v in results.items()},
        "per_cell_verdicts": {},
    }

    for cand_id, real_cid in anon_map.items():
        cell_v = {"candidate_id": cand_id, "real_cell_id": real_cid, "judges": {}}
        pass_cnt, fail_cnt, cond_cnt = 0, 0, 0
        scores = []
        for seat_id, r in results.items():
            if r["data"] and cand_id in r["data"].get("candidates", {}):
                cd = r["data"]["candidates"][cand_id]
                cell_v["judges"][seat_id] = cd
                v_str = str(cd.get("verdict", "FAIL")).upper()
                if v_str == "PASS":
                    pass_cnt += 1
                elif v_str == "CONDITIONAL":
                    cond_cnt += 1
                else:
                    fail_cnt += 1
                if isinstance(cd.get("overall_score_0_100"), (int, float)):
                    scores.append(float(cd["overall_score_0_100"]))
        cell_v["majority_verdict"] = "PASS" if pass_cnt >= 2 else ("CONDITIONAL" if (pass_cnt + cond_cnt) >= 2 else "FAIL")
        cell_v["mean_score"] = round(sum(scores) / len(scores), 1) if scores else None
        reconciled["per_cell_verdicts"][real_cid] = cell_v

    out_rec = PANEL_DIR / "judge_panel_reconciled.json"
    out_rec.write_text(json.dumps(reconciled, indent=2), encoding="utf-8")
    print(f"\nSaved reconciled 3-judge panel verdicts: {out_rec}")
    for real_cid, cv in sorted(reconciled["per_cell_verdicts"].items()):
        print(f"  {real_cid:38s} ({cv['candidate_id']}) -> {cv['majority_verdict']:11s} | mean_score={cv['mean_score']}")


if __name__ == "__main__":
    main()
