#!/usr/bin/env python3
"""Thin shim delegating to the canonical plugin tool_selection_gate.py (zero duplication)."""

from __future__ import annotations

import importlib.util
import pathlib
import sys

_CANONICAL = (
    pathlib.Path(__file__).resolve().parent.parent
    / "plugins"
    / "zk0-operator"
    / "skills"
    / "tool-selection-gate"
    / "scripts"
    / "tool_selection_gate.py"
)

_SPEC = importlib.util.spec_from_file_location("_zk0_canonical_tool_selection_gate", _CANONICAL)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Unable to load canonical tool_selection_gate.py from {_CANONICAL}")
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MOD
_SPEC.loader.exec_module(_MOD)


def __getattr__(name: str) -> object:
    return getattr(_MOD, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_MOD)))


def main() -> int:
    return int(_MOD.main())


if __name__ == "__main__":
    raise SystemExit(main())
