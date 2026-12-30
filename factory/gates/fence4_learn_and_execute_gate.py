#!/usr/bin/env python3
"""Fence 4 Gate Checker (HARDENED) — Learn-and-Execute Closed-Loop Smoke Required Before >30-Min Runs.

Closes Postmortem `20261230-1158` Action Item 4 + Independent Audit `f7d60022` P0/P1 fixes.
Fail-closed rules:
  - Missing, non-numeric, bool, non-finite, or <=0 `planned_gpu_minutes` FAILS (`rc=2`).
  - For `planned_gpu_minutes > 30`:
      * `loader_sha256` must be strict 64-char lowercase hex SHA-256.
      * Optional `--manifest`: every sim `source_class` in manifest must appear in `required_sim_source_classes`.
      * Each class record requires strict `check11_pass is True`, `closed_loop_exec_pass is True`,
        `type(n_episodes) is int and n_episodes >= 1`, strict 64-hex `summary_sha256`, matching
        `loader_sha256`, and (if `summary_path` present) verified on-disk SHA-256 match.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
REAL_CLASS_ALLOWLIST = {"real_rgb"}


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_hex64(v: object) -> bool:
    return isinstance(v, str) and bool(HEX64_RE.match(v))


def verify_fence4(spec: dict, *, manifest_path: Path | None = None) -> dict:
    failures: list[str] = []
    if not isinstance(spec, dict):
        return {"pass": False, "enforced": True, "failures": ["spec must be a JSON object"]}

    pm_raw = spec.get("planned_gpu_minutes")
    if not isinstance(pm_raw, (int, float)) or isinstance(pm_raw, bool) or not math.isfinite(float(pm_raw)):
        return {
            "pass": False, "enforced": True,
            "failures": [f"planned_gpu_minutes={pm_raw!r} missing, bool, non-numeric, or non-finite"],
        }
    planned_min = float(pm_raw)
    if planned_min <= 0.0:
        return {
            "pass": False, "enforced": True,
            "failures": [f"planned_gpu_minutes={planned_min} must be > 0"],
        }
    if planned_min <= 30.0:
        return {"pass": True, "enforced": False, "reason": f"planned_gpu_minutes={planned_min} <= 30.0"}

    req_classes = spec.get("required_sim_source_classes")
    if not isinstance(req_classes, list) or len(req_classes) == 0 or not all(isinstance(c, str) and c for c in req_classes):
        failures.append("required_sim_source_classes must be a non-empty list of class names for >30m run")
        req_classes = []

    if manifest_path is not None:
        m_sim = set()
        for ln in manifest_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            sc = str(r.get("source_class") or r.get("source_type") or "")
            if sc and sc not in REAL_CLASS_ALLOWLIST:
                m_sim.add(sc)
        missing_from_req = sorted(s for s in m_sim if s not in req_classes)
        if missing_from_req:
            failures.append(f"manifest sim source_class(es) missing from required_sim_source_classes: {missing_from_req}")

    expected_loader_sha = spec.get("loader_sha256")
    if not _is_hex64(expected_loader_sha):
        failures.append(f"loader_sha256={expected_loader_sha!r} must be strict 64-char lowercase hex SHA-256")

    loader_path_raw = spec.get("loader_path")
    if loader_path_raw:
        lp = Path(str(loader_path_raw))
        if not lp.is_file():
            failures.append(f"loader_path does not exist: {lp}")
        elif _is_hex64(expected_loader_sha) and _sha256_file(lp) != expected_loader_sha:
            failures.append(f"loader_path SHA-256 mismatch on disk for {lp}")

    evidence = spec.get("learn_and_execute_evidence")
    if not isinstance(evidence, dict):
        failures.append("learn_and_execute_evidence must be a JSON object")
        evidence = {}

    per_class: dict[str, str] = {}
    for cls in req_classes:
        rec = evidence.get(cls)
        if not isinstance(rec, dict):
            failures.append(f"{cls}: missing learn-and-execute smoke record")
            per_class[cls] = "MISSING"
            continue
        errs = []
        if rec.get("check11_pass") is not True:
            errs.append(f"check11_pass={rec.get('check11_pass')!r} (must be strict True)")
        if rec.get("closed_loop_exec_pass") is not True:
            errs.append(f"closed_loop_exec_pass={rec.get('closed_loop_exec_pass')!r} (must be strict True)")
        n_ep = rec.get("n_episodes")
        if type(n_ep) is not int or n_ep < 1:
            errs.append(f"n_episodes={n_ep!r} (must be int >= 1, not bool)")
        s_sha = rec.get("summary_sha256")
        if not _is_hex64(s_sha):
            errs.append(f"summary_sha256={s_sha!r} (must be 64-hex SHA-256)")
        if rec.get("loader_sha256") != expected_loader_sha:
            errs.append(f"loader_sha256 mismatch ({rec.get('loader_sha256')!r} != {expected_loader_sha!r})")
        s_path_raw = rec.get("summary_path")
        if s_path_raw:
            sp = Path(str(s_path_raw))
            if not sp.is_file():
                errs.append(f"summary_path missing on disk: {sp}")
            elif _is_hex64(s_sha) and _sha256_file(sp) != s_sha:
                errs.append(f"summary_path SHA-256 mismatch on disk for {sp}")
        per_class[cls] = "PASS" if not errs else "FAIL"
        if errs:
            failures.append(f"{cls}: {'; '.join(errs)}")

    return {
        "pass": len(failures) == 0,
        "enforced": True,
        "planned_gpu_minutes": planned_min,
        "per_class": per_class,
        "failures": failures,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec-json", required=True)
    ap.add_argument("--manifest", default=None, help="Optional manifest JSONL to cross-check all sim source_classes")
    args = ap.parse_args()
    mp = Path(args.manifest) if args.manifest else None
    res = verify_fence4(json.loads(Path(args.spec_json).read_text(encoding="utf-8")), manifest_path=mp)
    print(json.dumps(res, indent=2))
    return 0 if res["pass"] else 2


if __name__ == "__main__":
    sys.exit(main())
