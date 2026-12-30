#!/usr/bin/env python3
"""Thin shim forwarding to the canonical plugin asset_registry.py (zero duplication)."""

from __future__ import annotations

import importlib.util
import pathlib
import sys

_CANONICAL = (
    pathlib.Path(__file__).resolve().parent.parent
    / "plugins"
    / "zk0-operator"
    / "skills"
    / "zk0-certified-asset-and-privacy-gate"
    / "scripts"
    / "asset_registry.py"
)

_SPEC = importlib.util.spec_from_file_location("_zk0_canonical_asset_registry", _CANONICAL)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Unable to load canonical asset_registry.py from {_CANONICAL}")
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _MOD
_SPEC.loader.exec_module(_MOD)


def __getattr__(name: str) -> object:
    return getattr(_MOD, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_MOD)))


def main(argv: list[str] | None = None) -> int:
    return int(_MOD.main(argv))


if __name__ == "__main__":
    raise SystemExit(main())
