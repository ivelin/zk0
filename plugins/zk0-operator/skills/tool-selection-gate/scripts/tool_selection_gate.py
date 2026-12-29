#!/usr/bin/env python3
"""Generic structural tool-selection pre-flight gate (No Heuristic Before SOTA Lookup).

Reads a project JSON registry defining `license_allowlist`, `disqualified_traps`, and
`deprecated_heuristics`, then checks target scripts or manifests and exits non-zero on
unwaived violations. Zero external dependencies (stdlib only).
"""

from __future__ import annotations

import argparse
import io
import json
import pathlib
import re
import tempfile
import tokenize
from typing import Any

_WAIVER_RE = re.compile(
    r"TOOL_SELECTION_WAIVER:[ \t]*([^,\r\n#]+),[ \t]*([^,\r\n#]+),[ \t]*([^,\r\n#]+)"
)


def load_registry(path: pathlib.Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _strip_line_comment_fallback(line: str) -> str:
    """Quote-aware fallback to strip '#' comments when tokenize cannot parse input."""
    in_quote: str | None = None
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_quote:
            escaped = True
            continue
        if in_quote:
            if ch == in_quote:
                in_quote = None
            continue
        if ch in ("'", '"'):
            in_quote = ch
        elif ch == "#":
            return line[:idx]
    return line


def _code_lines_without_comments(text: str) -> list[str]:
    """Return non-empty lines of executable code with Python '#' comments stripped."""
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (tokenize.TokenError, IndentationError):
        return [
            cleaned
            for ln in text.splitlines()
            if (cleaned := _strip_line_comment_fallback(ln).strip())
        ]

    raw_lines = text.splitlines()
    comment_cols: dict[int, int] = {}
    for tok in tokens:
        if tok.type == tokenize.COMMENT:
            lineno, col = tok.start
            comment_cols[lineno] = min(comment_cols.get(lineno, col), col)
    lines: list[str] = []
    for idx, raw in enumerate(raw_lines, start=1):
        cut = comment_cols.get(idx)
        cleaned = (raw[:cut] if cut is not None else raw).strip()
        if cleaned:
            lines.append(cleaned)
    return lines


def _has_valid_waiver(text: str, waiver: str | None = None) -> bool:
    """Validate TOOL_SELECTION_WAIVER: <benchmark_id>, <reason>, <expires>."""
    candidates: list[str] = []
    if waiver:
        candidates.append(waiver.strip())
        if not waiver.strip().startswith("TOOL_SELECTION_WAIVER:"):
            candidates.append(f"TOOL_SELECTION_WAIVER: {waiver.strip()}")
    candidates.append(text)
    for cand in candidates:
        for match in _WAIVER_RE.finditer(cand):
            if all(part.strip() for part in match.groups()):
                return True
    return False


def _compile_trap_pattern(pattern: str) -> re.Pattern[str]:
    try:
        return re.compile(pattern, re.IGNORECASE)
    except re.error:
        return re.compile(re.escape(pattern), re.IGNORECASE)


def check_script_text(
    text: str, label: str, registry: dict[str, Any], waiver: str | None = None
) -> list[dict[str, str]]:
    findings: list[dict[str, str]] = []
    code_lines = _code_lines_without_comments(text)
    code_text = "\n".join(code_lines)
    code_low = code_text.lower()

    for trap in registry.get("disqualified_traps", []):
        pat = str(trap["pattern"])
        regex = _compile_trap_pattern(pat)
        hits = [ln for ln in code_lines if regex.search(ln)]
        if hits:
            findings.append({
                "severity": trap.get("severity", "hard_block"),
                "rule": f"disqualified_trap:{pat}",
                "file": label,
                "reason": trap["reason"],
                "sample_line": hits[0][:120],
            })

    has_waiver = _has_valid_waiver(text, waiver=waiver)
    for heur in registry.get("deprecated_heuristics", []):
        hit_pat = next((p for p in heur.get("patterns", []) if p.lower() in code_low), None)
        if hit_pat:
            code_tokens = [
                tok for tok in heur.get("requires_one_of", [])
                if tok.strip() and "TOOL_SELECTION_WAIVER:" not in tok
            ]
            satisfied = has_waiver or any(tok in code_text for tok in code_tokens)
            if not satisfied:
                findings.append({
                    "severity": "heuristic_without_sota",
                    "rule": f"deprecated_heuristic:{heur['id']}",
                    "file": label,
                    "reason": heur["reason"],
                    "sample_line": hit_pat,
                })
    return findings


def check_manifest(manifest_path: pathlib.Path, registry: dict[str, Any]) -> list[dict[str, str]]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    findings: list[dict[str, str]] = []
    allow = set(registry.get("license_allowlist", ["MIT", "Apache-2.0", "CC-BY-4.0"]))
    lic = data.get("license_spdx") if "license_spdx" in data else data.get("license")
    if not isinstance(lic, str) or not lic.strip() or lic.strip() not in allow:
        findings.append({
            "severity": "hard_block",
            "rule": "license_allowlist",
            "file": str(manifest_path),
            "reason": (
                f"License {lic!r} is missing, empty, non-string, or outside allowlist "
                f"{sorted(allow)}."
            ),
            "sample_line": repr(lic),
        })
    return findings


def _check_manifest_dict(payload: dict[str, Any], registry: dict[str, Any]) -> list[dict[str, str]]:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump(payload, tf)
        tpath = pathlib.Path(tf.name)
    try:
        return check_manifest(tpath, registry)
    finally:
        tpath.unlink(missing_ok=True)


def run_self_test() -> int:
    sample_reg = {
        "license_allowlist": ["MIT", "Apache-2.0", "CC-BY-4.0"],
        "disqualified_traps": [
            {"pattern": "example_agpl_pkg", "reason": "license trap", "severity": "hard_block"},
            {"pattern": "hunyuan.*3d.*v2", "reason": "non-commercial license", "severity": "hard_block"},
        ],
        "deprecated_heuristics": [
            {
                "id": "naive_threshold",
                "patterns": ["cv2.inRange"],
                "requires_one_of": ["Sam2Model", "TOOL_SELECTION_WAIVER:"],
                "reason": "Use vetted segmentation model or logged waiver.",
            }
        ],
    }
    cases = [
        ("trap_inline_comment_bypass_blocked", bool(check_script_text("import example_agpl_pkg  # not banned\n", "a.py", sample_reg))),
        ("trap_regex_blocked", bool(check_script_text("model = 'hunyuan-3d-v2'\n", "r.py", sample_reg))),
        ("heuristic_blocked", bool(check_script_text("m = cv2.inRange(hsv, lo, hi)\n", "b.py", sample_reg))),
        ("comment_only_replacement_blocked", bool(check_script_text("# TODO: Sam2Model\nm = cv2.inRange(hsv, lo, hi)\n", "c1.py", sample_reg))),
        ("empty_waiver_blocked", bool(check_script_text("# TOOL_SELECTION_WAIVER:\nm = cv2.inRange(x, 0, 1)\n", "w1.py", sample_reg))),
        ("incomplete_waiver_blocked", bool(check_script_text("# TOOL_SELECTION_WAIVER: ref\nm = cv2.inRange(x, 0, 1)\n", "w2.py", sample_reg))),
        ("valid_waiver_passes", not check_script_text("# TOOL_SELECTION_WAIVER: bench-001, low-light fallback, 2027-02-01\nm = cv2.inRange(x, 0, 1)\n", "w3.py", sample_reg)),
        ("vetted_model_passes", not check_script_text("from transformers import Sam2Model\nm = cv2.inRange(x, 0, 1)\n", "c2.py", sample_reg)),
        ("manifest_agpl_blocked", bool(_check_manifest_dict({"license_spdx": "AGPL-3.0"}, sample_reg))),
        ("manifest_missing_blocked", bool(_check_manifest_dict({}, sample_reg))),
        ("manifest_null_blocked", bool(_check_manifest_dict({"license_spdx": None}, sample_reg))),
        ("manifest_empty_blocked", bool(_check_manifest_dict({"license_spdx": ""}, sample_reg))),
        ("manifest_nonstring_blocked", bool(_check_manifest_dict({"license_spdx": ["MIT"]}, sample_reg))),
        ("manifest_apache_passes", not _check_manifest_dict({"license_spdx": "Apache-2.0"}, sample_reg)),
    ]
    failed = [name for name, passed in cases if not passed]
    if failed:
        print(f"SELF-TEST: FAIL ({', '.join(failed)})")
        return 1
    print("SELF-TEST: PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Generic tool-selection pre-flight gate.")
    ap.add_argument("--registry", type=pathlib.Path, help="Path to JSON registry (approved_tool_stack.json).")
    ap.add_argument("--check-script", type=pathlib.Path, nargs="+")
    ap.add_argument("--check-manifest", type=pathlib.Path, nargs="+")
    ap.add_argument("--waiver", type=str, default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return run_self_test()
    if not args.registry:
        ap.error("--registry is required unless --self-test is passed")
    if not args.check_script and not args.check_manifest:
        ap.error("at least one of --check-script or --check-manifest is required")
    reg = load_registry(args.registry)
    findings: list[dict[str, str]] = []
    for sp in args.check_script or []:
        findings.extend(check_script_text(sp.read_text(encoding="utf-8"), str(sp), reg, waiver=args.waiver))
    for mp in args.check_manifest or []:
        findings.extend(check_manifest(mp, reg))
    print(json.dumps({"status": "FAIL" if findings else "PASS", "findings": findings}, indent=2))
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
