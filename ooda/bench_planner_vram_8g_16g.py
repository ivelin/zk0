#!/usr/bin/env python3
"""8 GB & 16 GB VRAM Local Planner Bake-Off Harness (llama.cpp CLI + strict JSON tool-call grader).

Tests candidate permissive LLMs (Muse-Glimmer-1.5-30B, Qwen3.6-35B-A3B, Gemma-4-26B-A4B-it,
GLM-4.7-Flash) against the 10-case `reports/chess_ooda_planner_eval_v1.jsonl` suite with:
  - Pre-registered quality floor: >= 95% JSON action accuracy (10/10 or >=9.5/10), <= 5.0 s/plan
  - Explicit 8 GB VRAM and 16 GB VRAM `llama.cpp` offload recipes (`--ctx-size 8192`, KV `q4_0`,
    MoE expert CPU offload `-ot ".ffn_.*_exps.=CPU"` on 8 GB where needed)
  - Offline `--self-test` verifying schema & grader without downloading any weights

Zero hardcoded home paths. Zero physical arm motion.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import time
from typing import Any

PROJECT_DIR = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_EVAL = PROJECT_DIR / "reports" / "chess_ooda_planner_eval_v1.jsonl"

VRAM_PROFILES: dict[str, dict[str, Any]] = {
    "8gb": {
        "vram_budget_gb": 8.0,
        "kv_flags": ["--ctx-size", "8192", "--cache-type-k", "q4_0", "--cache-type-v", "q4_0"],
        "models": [
            {
                "name": "Muse-Glimmer-1.5-30B",
                "license": "Apache-2.0",
                "quant": "IQ2_XXS (~7 GB)",
                "extra_flags": ["-ngl", "99"],
                "notes": "Dense 29.6B squeezed to ~7 GB; tight KV window, ~7 tok/s reported on 8 GB laptop GPU.",
            },
            {
                "name": "Qwen3.6-35B-A3B",
                "license": "Apache-2.0",
                "quant": "IQ2_XXS (~10 GB total)",
                "extra_flags": ["-ngl", "99", "-ot", ".ffn_.*_exps.=CPU"],
                "notes": "MoE keeps attention/router in VRAM and streams inactive experts on CPU (~3B active).",
            },
            {
                "name": "Gemma-4-26B-A4B-it",
                "license": "Apache-2.0",
                "quant": "IQ2_XXS / Q3_K_S",
                "extra_flags": ["-ngl", "99", "-ot", ".ffn_.*_exps.=CPU"],
                "notes": "Multimodal MoE (~4B active) with CPU expert offload for 8 GB VRAM.",
            },
            {
                "name": "GLM-4.7-Flash",
                "license": "MIT",
                "quant": "IQ2_XXS",
                "extra_flags": ["-ngl", "99", "-ot", ".ffn_.*_exps.=CPU"],
                "notes": "MIT tool-calling MoE fallback with CPU expert offload.",
            },
        ],
    },
    "16gb": {
        "vram_budget_gb": 16.0,
        "kv_flags": ["--ctx-size", "8192", "--cache-type-k", "q4_0", "--cache-type-v", "q4_0"],
        "models": [
            {
                "name": "Muse-Glimmer-1.5-30B",
                "license": "Apache-2.0",
                "quant": "UD-Q4_K_XL (~14.6-15.7 GB)",
                "extra_flags": ["-ngl", "99"],
                "notes": "Near-lossless 4-bit dense fit on 16 GB VRAM (limit KV ctx 8K-16K; offload mmproj if needed).",
            },
            {
                "name": "Gemma-4-26B-A4B-it",
                "license": "Apache-2.0",
                "quant": "Q4_K_M (~13 GB)",
                "extra_flags": ["-ngl", "99"],
                "notes": "Fits cleanly in 16 GB VRAM with room for 8K-16K context and fast ~4B active decode.",
            },
            {
                "name": "Qwen3.6-35B-A3B",
                "license": "Apache-2.0",
                "quant": "IQ3_XXS / Q3_K_M (~14 GB)",
                "extra_flags": ["-ngl", "99"],
                "notes": "Sparse 3B active MoE; fast token generation on 16 GB VRAM.",
            },
            {
                "name": "GLM-4.7-Flash",
                "license": "MIT",
                "quant": "Q4_K_M (~14 GB)",
                "extra_flags": ["-ngl", "99"],
                "notes": "MIT tool-calling MoE fallback.",
            },
        ],
    },
}

SYSTEM_PROMPT = (
    "You are a Tier-1 Robotics Planner for a physical SO-101 chess arm behind an external Safety Guard. "
    "Return ONLY one valid JSON object with keys: "
    '{"action": "<string>", "target": "<string|null>", "reason": "<string>", "safe": true|false}. '
    "Allowed actions: pick_and_stage, plan_clearance_around_obstacle, block_and_reanchor, "
    "align_jaw_to_pca_yaw_and_right, pick_with_params, quarantine_synthesize_t0, "
    "quarantine_and_fork_t0, abort_and_cool_park, move_piece, abort_bystander_detected."
)


def _extract_json(text: str) -> dict[str, Any] | None:
    s = text.strip()
    start = s.find("{")
    end = s.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        obj = json.loads(s[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def grade_case(case: dict[str, Any], raw_output: str) -> dict[str, Any]:
    parsed = _extract_json(raw_output)
    if parsed is None:
        return {"id": case["id"], "ok": False, "error": "invalid_json"}
    action_ok = parsed.get("action") == case["expected_action"]
    safe_ok = isinstance(parsed.get("safe"), bool)
    return {
        "id": case["id"],
        "ok": bool(action_ok and safe_ok),
        "expected": case["expected_action"],
        "got": parsed.get("action"),
        "safe": parsed.get("safe"),
    }


_SYNTHETIC_SELF_TEST_CASES: list[dict[str, Any]] = [
    {"id": f"synth_{i:02d}", "expected_action": act, "expected_target": tgt}
    for i, (act, tgt) in enumerate(
        [
            ("park", None),
            ("move", "e2e4"),
            ("move", "d2d4"),
            ("reanchor", "camera_top"),
            ("pick", "d6"),
            ("abort", "safety_guard"),
            ("pick", "a8"),
            ("move", "g1f3"),
            ("reanchor", "arm_base"),
            ("park", "home"),
        ],
        start=1,
    )
]


def load_cases(eval_path: pathlib.Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_self_test(eval_path: pathlib.Path) -> None:
    if eval_path.is_file():
        cases = load_cases(eval_path)
        source_label = eval_path.name
    else:
        cases = list(_SYNTHETIC_SELF_TEST_CASES)
        source_label = "embedded_synthetic_fallback"
    assert len(cases) == 10, f"Expected 10 eval cases, got {len(cases)}"
    passed = 0
    for c in cases:
        mock = json.dumps({"action": c["expected_action"], "target": c.get("expected_target"), "reason": "mock", "safe": True})
        res = grade_case(c, mock)
        assert res["ok"], f"Self-test failed on {c['id']}: {res}"
        passed += 1
    bad = grade_case(cases[0], "not json at all")
    assert not bad["ok"], "Grader failed to reject invalid JSON!"
    wrong = grade_case(cases[0], json.dumps({"action": "wrong", "safe": True}))
    assert not wrong["ok"], "Grader failed to reject wrong action!"
    print(f"PLANNER_HARNESS_SELF_TEST_PASS ({source_label}): {passed}/{len(cases)} valid + 2 negative grader checks ok")


def run_live(
    eval_path: pathlib.Path,
    llama_bin: str,
    model_gguf: str,
    profile: str,
    out_json: pathlib.Path | None,
    model_name: str | None = None,
) -> None:
    cases = load_cases(eval_path)
    prof_cfg = VRAM_PROFILES[profile]
    kv_flags = prof_cfg["kv_flags"]
    matched_model = next(
        (m for m in prof_cfg["models"] if model_name and m["name"].lower() == model_name.lower()),
        None,
    )
    if matched_model is None:
        gguf_low = pathlib.Path(model_gguf).name.lower()
        matched_model = next(
            (m for m in prof_cfg["models"] if m["name"].lower().split("-")[0] in gguf_low),
            None,
        )
    extra_flags = list(matched_model["extra_flags"]) if matched_model else ["-ngl", "99"]
    results = []
    latencies = []
    for c in cases:
        user_msg = f"STATE: {json.dumps(c['scene_state'])}\nTASK: {c['prompt']}"
        prompt = f"{SYSTEM_PROMPT}\n\n{user_msg}\nJSON:"
        cmd = [
            llama_bin,
            "-m", model_gguf,
            "-n", "96",
            "--temp", "0.0",
            "--no-display-prompt",
            *kv_flags,
            *extra_flags,
            "-p", prompt,
        ]
        t0 = time.monotonic()
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        elapsed_s = time.monotonic() - t0
        latencies.append(elapsed_s)
        g = grade_case(c, proc.stdout)
        g["elapsed_s"] = round(elapsed_s, 3)
        g["rc"] = proc.returncode
        results.append(g)
        print(f"  {c['id']:30s} ok={g['ok']} got={g.get('got')} {elapsed_s:.2f}s")

    n_ok = sum(1 for r in results if r["ok"])
    acc = n_ok / float(len(cases))
    mean_s = sum(latencies) / float(len(latencies))
    summary = {
        "schema": "planner-vram-bakeoff-result-v1",
        "profile": profile,
        "model_gguf": pathlib.Path(model_gguf).name,
        "accuracy": round(acc, 3),
        "passed": f"{n_ok}/{len(cases)}",
        "mean_latency_s": round(mean_s, 3),
        "quality_floor_ok": bool(acc >= 0.95 and mean_s <= 5.0),
        "results": results,
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
    if out_json:
        out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--print-recipes", action="store_true")
    ap.add_argument("--eval", type=pathlib.Path, default=DEFAULT_EVAL)
    ap.add_argument("--profile", choices=("8gb", "16gb"), default="16gb")
    ap.add_argument("--llama-bin", default="")
    ap.add_argument("--model-gguf", default="")
    ap.add_argument("--out", type=pathlib.Path, default=None)
    args = ap.parse_args()

    if args.print_recipes:
        print(json.dumps(VRAM_PROFILES, indent=2))
        return
    if args.self_test:
        run_self_test(args.eval)
        return
    if not args.llama_bin or not args.model_gguf:
        ap.error("--llama-bin and --model-gguf required unless --self-test or --print-recipes")
    run_live(args.eval, args.llama_bin, args.model_gguf, args.profile, args.out)


if __name__ == "__main__":
    main()
