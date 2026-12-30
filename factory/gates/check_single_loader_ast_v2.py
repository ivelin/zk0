#!/usr/bin/env python3
"""AST Gate v2.1 (Hardened per 34414fa8) — Full alias tracking + legacy/parquet/av/numpy bans.

Outside the exact resolved path of `canonical_v56_loader.py`, bans:
  1. Legacy & raw I/O imports (direct, from-import, aliased, or `importlib.import_module`):
     `v5_freeze_v2_data`, `run_v55_6k_train`, `pyarrow.parquet`, `pyarrow.dataset`, `av`, `pandas`
     plus `from pyarrow import parquet`, `from numpy import load`, `from av import open`, etc.
  2. Aliased call tracking: tracks `import numpy as npy; npy.load(...)`, `import av as _av; _av.open(...)`,
     `from pyarrow import parquet as p; p.read_table(...)`, `ParquetFile`, `read_parquet`, `read_pandas`.
  3. Raw field string constants: `arm_qpos_deg`, `grip_qpos_rad`, `qpos_deg`, `action_deg`.
  4. Raw file constants: `*.npz`, `*telemetry.json*`, `V5_FREEZE_V2_TRAIN_SEALED`.
  5. Subscript or `.get("gt")` / `.get(key="gt")`.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import sys

CANONICAL_LOADER_PATH = (Path(__file__).resolve().parent.parent / "loaders" / "canonical_v56_loader.py").resolve()
BANNED_IMPORT_PREFIXES = ("v5_freeze_v2_data", "run_v55_6k_train", "pyarrow.parquet", "pyarrow.dataset", "av")
BANNED_FIELDS = {"arm_qpos_deg", "grip_qpos_rad", "qpos_deg", "action_deg"}
BANNED_CALL_ATTRS = {"ParquetFile", "read_parquet", "read_pandas"}


def scan_file(path: Path) -> list[dict]:
    resolved = path.resolve()
    if resolved == CANONICAL_LOADER_PATH:
        return []
    tree = ast.parse(resolved.read_text(encoding="utf-8"), filename=str(resolved))
    v: list[dict] = []
    mod_aliases: dict[str, str] = {}
    func_aliases: dict[str, str] = {}

    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                as_n = a.asname or a.name.split(".")[0]
                mod_aliases[as_n] = a.name
                if any(a.name == p or a.name.startswith(p + ".") for p in BANNED_IMPORT_PREFIXES):
                    v.append({"file": str(path), "line": n.lineno, "rule": "BANNED_IMPORT", "value": a.name})
        elif isinstance(n, ast.ImportFrom) and n.module:
            mod = n.module
            if any(mod == p or mod.startswith(p + ".") for p in BANNED_IMPORT_PREFIXES):
                v.append({"file": str(path), "line": n.lineno, "rule": "BANNED_IMPORT_FROM", "value": mod})
            for a in n.names:
                full = f"{mod}.{a.name}"
                as_n = a.asname or a.name
                if mod == "pyarrow" and a.name in ("parquet", "dataset"):
                    mod_aliases[as_n] = full
                    v.append({"file": str(path), "line": n.lineno, "rule": "BANNED_IMPORT_FROM", "value": full})
                elif mod == "importlib" and a.name == "import_module":
                    func_aliases[as_n] = full
                elif (mod == "numpy" and a.name == "load") or (mod == "av" and a.name == "open") or (mod == "pandas" and a.name == "read_parquet"):
                    func_aliases[as_n] = full
                    v.append({"file": str(path), "line": n.lineno, "rule": "BANNED_DIRECT_IO_IMPORT", "value": full})
                elif any(full == p or full.startswith(p + ".") for p in BANNED_IMPORT_PREFIXES):
                    v.append({"file": str(path), "line": n.lineno, "rule": "BANNED_IMPORT_FROM", "value": full})
                else:
                    mod_aliases[as_n] = full

    for n in ast.walk(tree):
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            val = n.value
            if val in BANNED_FIELDS:
                v.append({"file": str(path), "line": n.lineno, "rule": "BANNED_RAW_FIELD", "value": val})
            elif val.endswith(".npz") or "telemetry.json" in val or "V5_FREEZE_V2_TRAIN_SEALED" in val:
                v.append({"file": str(path), "line": n.lineno, "rule": "BANNED_RAW_FILE", "value": val})
        elif isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant) and n.slice.value == "gt":
            v.append({"file": str(path), "line": n.lineno, "rule": "BANNED_GT_SUBSCRIPT"})
        elif isinstance(n, ast.Call):
            if isinstance(n.func, ast.Name) and n.func.id in func_aliases:
                target = func_aliases[n.func.id]
                if target == "importlib.import_module":
                    if n.args and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str):
                        tgt = n.args[0].value
                        if any(tgt == p or tgt.startswith(p + ".") for p in BANNED_IMPORT_PREFIXES):
                            v.append({"file": str(path), "line": n.lineno, "rule": "BANNED_DYNAMIC_IMPORT", "value": tgt})
                else:
                    v.append({"file": str(path), "line": n.lineno, "rule": "BANNED_ALIASED_IO_CALL", "value": target})
            elif isinstance(n.func, ast.Attribute):
                attr = n.func.attr
                if attr == "get":
                    if n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value == "gt":
                        v.append({"file": str(path), "line": n.lineno, "rule": "BANNED_GT_GET"})
                    for kw in n.keywords:
                        if kw.arg == "key" and isinstance(kw.value, ast.Constant) and kw.value.value == "gt":
                            v.append({"file": str(path), "line": n.lineno, "rule": "BANNED_GT_GET_KW"})
                if attr in BANNED_CALL_ATTRS:
                    v.append({"file": str(path), "line": n.lineno, "rule": "BANNED_IO_METHOD", "value": attr})
                base_expr = ast.unparse(n.func.value)
                root_tok = base_expr.split(".", 1)[0]
                canon = mod_aliases.get(root_tok, root_tok) + (base_expr[len(root_tok):] if "." in base_expr else "")
                if (canon in ("np", "numpy") and attr == "load") or (canon == "av" and attr == "open") or (canon in ("pyarrow.parquet", "pq") and attr in ("read_table", "ParquetFile", "read_pandas")) or (canon in ("pandas", "pd") and attr == "read_parquet"):
                    v.append({"file": str(path), "line": n.lineno, "rule": "BANNED_DIRECT_IO", "value": f"{canon}.{attr}"})
                if attr == "import_module" and n.args and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str):
                    tgt = n.args[0].value
                    if any(tgt == p or tgt.startswith(p + ".") for p in BANNED_IMPORT_PREFIXES):
                        v.append({"file": str(path), "line": n.lineno, "rule": "BANNED_DYNAMIC_IMPORT", "value": tgt})
    return v


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: check_single_loader_ast_v2.py <file.py> [...]", file=sys.stderr)
        return 2
    all_v = []
    for a in sys.argv[1:]:
        all_v.extend(scan_file(Path(a)))
    print(json.dumps({"pass": len(all_v) == 0, "violation_count": len(all_v), "violations": all_v}, indent=2))
    return 0 if not all_v else 2


if __name__ == "__main__":
    sys.exit(main())
