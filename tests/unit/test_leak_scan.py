"""Unit tests for ci/leak_scan.py. Pattern literals are built at runtime."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ci"))
import leak_scan as ls  # noqa: E402


def _ip() -> str:
    return "100." + "64.0.1"


def _home() -> str:
    return "/home/" + "alice/proj"


def _tok() -> str:
    return "hf_" + ("x" * 10)


def test_cgnat_and_tsnet_and_home_and_token() -> None:
    assert "cgnat-ip" in ls.line_hits("host " + _ip())
    host = "box." + "ex" + "ample." + "ts" + ".net"
    assert "tsnet-host" in ls.line_hits(host)
    assert "home-path" in ls.line_hits(_home())
    assert "home-path" not in ls.line_hits("/home/user/app")
    assert "home-path" not in ls.line_hits("/Users/runner/work")
    assert "token-prefix" in ls.line_hits(_tok())


def test_scan_diff_only_added_lines() -> None:
    ip, tok = _ip(), _tok()
    diff = (
        "+++ b/notes.md\n"
        f"- old {ip}\n"
        "+ clean line\n"
        "+++ b/new.md\n"
        f"+ leaked {tok}\n"
    )
    err = ls.scan_diff(diff)
    assert err == ["new.md: token-prefix"]
    assert ls.scan_diff("+++ b/a.txt\n+ ok\n") == []
