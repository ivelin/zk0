#!/usr/bin/env python3
"""C12 grader enclosure infrastructure checks (fail-closed, stdlib only).

This module enforces ONLY enclosure invariants:
  1. Hash-lock verification of locked files under factory/grader/.
  2. AST import firewall preventing grader modules from importing builder code
     (including submodule from-imports, relative imports, and dynamic imports).
  3. Fail-closed verdict resolution: returns "BENCH-REPORTED / NOT VERIFIED"
     unless a valid verdict satisfies three-level C12 separation and matches
     the exact claim_id + input_bundle_sha256.

It intentionally contains ZERO metric definitions, thresholds, or grading logic.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

DEFAULT_GRADER_ROOT = Path(__file__).resolve().parent
DEFAULT_LOCK_PATH = DEFAULT_GRADER_ROOT / "LOCK.json"

FAIL_CLOSED_LABEL = "BENCH-REPORTED / NOT VERIFIED"
HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")
COMMIT_RE = re.compile(r"\A[0-9a-f]{7,40}\Z")
SEMVER_RE = re.compile(r"\A[0-9]+\.[0-9]+\.[0-9]+\Z")

ALLOWED_ARM_SCOPES = frozenset({"SO-101", "TX-101", "SO-101+TX-101"})
REQUIRED_VERDICT_KEYS = frozenset(
    {
        "schema_version",
        "claim_id",
        "scene_id",
        "arm_scope",
        "input_bundle_sha256",
        "metric_registry_version",
        "metric_definitions_used",
        "held_out_pose_count",
        "builder",
        "signer",
        "independent_raw_frame_code",
        "known_answer_negative_controls_passed",
        "disqualifying_flaws",
        "binding_status",
        "all_pass",
        "grader_commit_sha",
        "created_utc",
    }
)
ALLOWED_VERDICT_KEYS = REQUIRED_VERDICT_KEYS | {"notes"}

# Builder package prefixes that grader referee/adapter code MUST NEVER import.
FORBIDDEN_BUILDER_IMPORTS = frozenset(
    {
        "ooda",
        "lerobot",
        "zk0",
        "src",
        "factory.loaders",
        "factory.gates",
    }
)

# Directories scanned by the AST import firewall when non-empty.
CODE_SUBDIRS = ("referee", "adapters")

FORBIDDEN_DYNAMIC_CALLS = frozenset({"__import__", "exec", "eval"})


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_ignored(rel: Path) -> bool:
    if rel == Path("LOCK.json"):
        return True
    if rel.name == ".gitkeep" and len(rel.parts) == 2 and rel.parts[0] in (*CODE_SUBDIRS, "verdicts"):
        return True
    if (
        len(rel.parts) == 2
        and rel.parts[0] == "__pycache__"
        and rel.name.startswith("enclosure_check.")
        and rel.suffix == ".pyc"
    ):
        return True
    return False


def verify_lock(
    grader_root: Path = DEFAULT_GRADER_ROOT,
    lock_path: Path = DEFAULT_LOCK_PATH,
) -> list[str]:
    """Verify every locked file hash and reject unexpected files/symlinks in grader_root."""
    errors: list[str] = []
    if not lock_path.is_file():
        return [f"Missing lock manifest: {lock_path.name}"]

    try:
        manifest = json.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"Unreadable lock manifest: {exc}"]

    if not isinstance(manifest, dict):
        return ["LOCK.json root must be a JSON object"]

    if manifest.get("schema_version") != "1.0.0":
        errors.append("LOCK.json schema_version must equal '1.0.0'")

    locked_files = manifest.get("files")
    if not isinstance(locked_files, dict) or not locked_files:
        errors.append("LOCK.json 'files' must be a non-empty object")
        return errors

    root_resolved = grader_root.resolve()
    for rel_str, expected_sha in sorted(locked_files.items()):
        rel_path = Path(rel_str)
        if rel_path.is_absolute() or ".." in rel_path.parts:
            errors.append(f"Illegal path in LOCK.json: {rel_str}")
            continue
        if not isinstance(expected_sha, str) or not HEX64_RE.fullmatch(expected_sha):
            errors.append(f"Invalid SHA-256 entry for {rel_str}")
            continue
        raw_target = grader_root / rel_path
        if raw_target.is_symlink():
            errors.append(f"Symlink forbidden in grader enclosure: {rel_str}")
            continue
        target = raw_target.resolve()
        try:
            target.relative_to(root_resolved)
        except ValueError:
            errors.append(f"Path escapes grader root: {rel_str}")
            continue
        if not target.is_file():
            errors.append(f"Locked file missing: {rel_str}")
            continue
        actual_sha = sha256_file(target)
        if actual_sha != expected_sha:
            errors.append(
                f"SHA-256 mismatch for {rel_str}: expected {expected_sha}, got {actual_sha}"
            )

    # Reject any symlink or unlisted file under grader_root (except root LOCK.json and allowed .gitkeep).
    for path in sorted(grader_root.rglob("*")):
        rel = path.relative_to(grader_root)
        if path.is_symlink():
            errors.append(f"Symlink forbidden under grader enclosure: {rel.as_posix()}")
            continue
        if not path.is_file():
            continue
        if _is_ignored(rel):
            continue
        if rel.as_posix() not in locked_files:
            errors.append(f"Unlisted file under grader enclosure: {rel.as_posix()}")

    return errors


def _matches_forbidden(module_name: str) -> bool:
    for prefix in FORBIDDEN_BUILDER_IMPORTS:
        if module_name == prefix or module_name.startswith(f"{prefix}."):
            return True
    return False


def _call_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _call_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def scan_import_firewall(grader_root: Path = DEFAULT_GRADER_ROOT) -> list[str]:
    """Fail if any Python file in referee/ or adapters/ imports builder code."""
    violations: list[str] = []
    for subdir in CODE_SUBDIRS:
        base = grader_root / subdir
        if not base.is_dir():
            continue
        for py_file in sorted(base.rglob("*.py")):
            rel_path = py_file.relative_to(grader_root)
            rel = rel_path.as_posix()
            # Package depth within factory/grader/ (e.g. referee/foo.py -> parts=("referee", "foo.py") -> depth=1).
            pkg_parts = ("factory", "grader", *rel_path.parts[:-1])
            try:
                tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel)
            except (OSError, SyntaxError) as exc:
                violations.append(f"{rel}: failed to parse ({exc})")
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if _matches_forbidden(alias.name):
                            violations.append(
                                f"{rel}:{node.lineno}: forbidden builder import '{alias.name}'"
                            )
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if node.level > 0:
                        ascend = node.level - 1
                        if ascend >= len(pkg_parts) - 1:
                            violations.append(
                                f"{rel}:{node.lineno}: relative import escapes grader enclosure (level={node.level})"
                            )
                            continue
                        base_pkg = pkg_parts[: len(pkg_parts) - ascend]
                        resolved_mod = ".".join((*base_pkg, mod)) if mod else ".".join(base_pkg)
                        candidates = [resolved_mod] + [
                            f"{resolved_mod}.{alias.name}" for alias in node.names
                        ]
                        for cand in candidates:
                            if _matches_forbidden(cand):
                                violations.append(
                                    f"{rel}:{node.lineno}: forbidden relative builder import '{cand}'"
                                )
                                break
                        continue
                    if _matches_forbidden(mod):
                        violations.append(
                            f"{rel}:{node.lineno}: forbidden builder import-from '{mod}'"
                        )
                        continue
                    for alias in node.names:
                        full = f"{mod}.{alias.name}" if mod else alias.name
                        if _matches_forbidden(full):
                            violations.append(
                                f"{rel}:{node.lineno}: forbidden builder submodule import '{full}'"
                            )
                elif isinstance(node, ast.Call):
                    cname = _call_name(node.func)
                    leaf = cname.split(".")[-1] if cname else ""
                    if cname in FORBIDDEN_DYNAMIC_CALLS or leaf == "__import__":
                        violations.append(
                            f"{rel}:{node.lineno}: forbidden dynamic code/import call '{cname}'"
                        )
                    elif cname in ("importlib.import_module", "import_module"):
                        violations.append(
                            f"{rel}:{node.lineno}: forbidden dynamic import call '{cname}'"
                        )
    return violations


def _norm(value: Any) -> str:
    return value.strip().lower() if isinstance(value, str) else ""


def validate_verdict_doc(
    verdict: Any,
    *,
    expected_claim_id: str,
    expected_bundle_sha256: str,
) -> list[str]:
    """Validate a verdict record against C12 fail-closed rules."""
    errors: list[str] = []
    if not isinstance(verdict, dict):
        return ["Verdict document must be a JSON object"]

    if not isinstance(expected_claim_id, str) or not expected_claim_id.strip():
        errors.append("expected_claim_id must be non-empty")

    extra_keys = sorted(set(verdict.keys()) - ALLOWED_VERDICT_KEYS)
    if extra_keys:
        errors.append(f"unexpected keys in verdict document: {extra_keys}")
    missing_keys = sorted(REQUIRED_VERDICT_KEYS - set(verdict.keys()))
    if missing_keys:
        errors.append(f"missing required keys in verdict document: {missing_keys}")

    if verdict.get("schema_version") != "1.0.0":
        errors.append("schema_version must equal '1.0.0'")
    if verdict.get("claim_id") != expected_claim_id:
        errors.append("claim_id does not match requested claim")
    if not isinstance(verdict.get("scene_id"), str) or not verdict["scene_id"].strip():
        errors.append("scene_id must be a non-empty string")
    if verdict.get("arm_scope") not in ALLOWED_ARM_SCOPES:
        errors.append(f"arm_scope must be one of {sorted(ALLOWED_ARM_SCOPES)}")
    if not isinstance(verdict.get("created_utc"), str) or len(verdict["created_utc"].strip()) < 10:
        errors.append("created_utc must be a string with length >= 10")

    bundle_sha = verdict.get("input_bundle_sha256")
    if (
        not isinstance(bundle_sha, str)
        or not HEX64_RE.fullmatch(bundle_sha)
        or bundle_sha != expected_bundle_sha256
    ):
        errors.append("input_bundle_sha256 mismatch or invalid")

    reg_ver = verdict.get("metric_registry_version")
    if not isinstance(reg_ver, str) or not SEMVER_RE.fullmatch(reg_ver):
        errors.append("metric_registry_version must be semver (MAJOR.MINOR.PATCH)")

    defs = verdict.get("metric_definitions_used")
    if not isinstance(defs, list) or not defs or not all(isinstance(d, str) and d.strip() for d in defs):
        errors.append("metric_definitions_used must be a non-empty list of strings")

    pose_count = verdict.get("held_out_pose_count")
    if not isinstance(pose_count, int) or isinstance(pose_count, bool) or pose_count < 2:
        errors.append("held_out_pose_count must be an integer >= 2")

    builder = verdict.get("builder")
    signer = verdict.get("signer")
    if not isinstance(builder, dict) or not isinstance(signer, dict):
        errors.append("builder and signer objects are required")
    else:
        for field in ("family", "seat", "host"):
            b_val = _norm(builder.get(field))
            s_val = _norm(signer.get(field))
            if not b_val or not s_val:
                errors.append(f"builder.{field} and signer.{field} must be non-empty")
            elif b_val == s_val:
                errors.append(f"C12 violation: builder.{field} equals signer.{field} ('{s_val}')")
        if not _norm(signer.get("model")):
            errors.append("signer.model must be non-empty")
        if not _norm(signer.get("signature_ref")):
            errors.append("signer.signature_ref must be non-empty")

    if verdict.get("independent_raw_frame_code") is not True:
        errors.append("independent_raw_frame_code must be true")
    if verdict.get("known_answer_negative_controls_passed") is not True:
        errors.append("known_answer_negative_controls_passed must be true")

    flaws = verdict.get("disqualifying_flaws")
    if not isinstance(flaws, list) or not all(isinstance(f, str) for f in flaws):
        errors.append("disqualifying_flaws must be a list of strings")

    commit_sha = verdict.get("grader_commit_sha")
    if not isinstance(commit_sha, str) or not COMMIT_RE.fullmatch(commit_sha):
        errors.append("grader_commit_sha must be a 7-40 char lowercase hex string")

    status = verdict.get("binding_status")
    if status not in ("BINDING", "DIAGNOSTIC_ONLY"):
        errors.append("binding_status must be BINDING or DIAGNOSTIC_ONLY")

    if not isinstance(verdict.get("all_pass"), bool):
        errors.append("all_pass must be a boolean")

    if status == "BINDING" and verdict.get("all_pass") is True and isinstance(flaws, list) and flaws:
        errors.append("BINDING all_pass=true forbidden when disqualifying_flaws is non-empty")

    return errors


def resolve_status_label(
    claim_id: str,
    input_bundle_sha256: str,
    verdict: dict[str, Any] | None,
) -> dict[str, Any]:
    """Resolve the display status for a claim (fail-closed by default)."""
    if verdict is None:
        return {
            "display_label": FAIL_CLOSED_LABEL,
            "binding_status": None,
            "all_pass": None,
            "verified": False,
            "reasons": ["no grader-signed verdict document present"],
        }

    errors = validate_verdict_doc(
        verdict,
        expected_claim_id=claim_id,
        expected_bundle_sha256=input_bundle_sha256,
    )
    if errors:
        return {
            "display_label": FAIL_CLOSED_LABEL,
            "binding_status": None,
            "all_pass": None,
            "verified": False,
            "reasons": errors,
        }

    flaws = verdict["disqualifying_flaws"]
    if verdict["binding_status"] == "BINDING" and not flaws:
        label = "VERIFIED PASS (BINDING)" if verdict["all_pass"] else "VERIFIED FAIL (BINDING)"
    elif flaws:
        label = "DISQUALIFIED (GRADER-VERIFIED)"
    else:
        label = "DIAGNOSTIC_ONLY (GRADER-VERIFIED)"

    return {
        "display_label": label,
        "binding_status": verdict["binding_status"],
        "all_pass": verdict["all_pass"],
        "verified": True,
        "reasons": [],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify C12 grader enclosure invariants.")
    parser.add_argument("--grader-root", type=Path, default=DEFAULT_GRADER_ROOT)
    parser.add_argument("--lock-path", type=Path, default=DEFAULT_LOCK_PATH)
    parser.add_argument("--verify-lock", action="store_true", help="Verify LOCK.json SHA-256 manifest")
    parser.add_argument("--scan-imports", action="store_true", help="Run AST builder-import firewall")
    args = parser.parse_args(argv)

    run_lock = args.verify_lock or not (args.verify_lock or args.scan_imports)
    run_imports = args.scan_imports or not (args.verify_lock or args.scan_imports)

    errors: list[str] = []
    checked: list[str] = []
    if run_lock:
        checked.append("lock")
        errors.extend(verify_lock(args.grader_root, args.lock_path))
    if run_imports:
        checked.append("AST import firewall")
        errors.extend(scan_import_firewall(args.grader_root))

    if errors:
        for err in errors:
            print(f"[C12-ENCLOSURE FAIL] {err}", file=sys.stderr)
        return 1

    print(f"[C12-ENCLOSURE OK] {' and '.join(checked)} verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
