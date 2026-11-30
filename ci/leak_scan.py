#!/usr/bin/env python3
"""Fail CI when added diff lines contain infrastructure leaks or token prefixes."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

ZERO = "0" * 40
ALLOW_HOME = {"user", "runner", "ubuntu", "USER", "<user>"}
CGNAT = re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b")
TSNET = re.compile(r"\b[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?(?:\.[A-Za-z0-9-]{1,63})*\.ts\.net\b", re.I)
HOME = re.compile(r"(?:/home|/Users)/([A-Za-z0-9._-]+)(/|$)")
TOKENS = re.compile(
    r"\b(?:hf_[A-Za-z0-9]{8,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"
    r"|xai-[A-Za-z0-9]{8,}|sk-[A-Za-z0-9]{8,}|AKIA[A-Z0-9]{12,})\b"
)


def repo_root() -> Path:
    env = os.environ.get("ZK0_ROOT", "").strip()
    return Path(env).resolve() if env else Path(__file__).resolve().parents[1]


def git(*args: str) -> str:
    r = subprocess.run(["git", *args], cwd=repo_root(), capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout or "").strip() or f"git {' '.join(args)}")
    return r.stdout


def _nz(v: str) -> str:
    s = v.strip()
    return s if s and s != ZERO else ""


def base_sha() -> str:
    event = os.environ.get("GITHUB_EVENT_NAME", "").strip()
    pr = _nz(os.environ.get("GITHUB_BASE_SHA", ""))
    before = _nz(os.environ.get("GITHUB_BEFORE", ""))
    ref = os.environ.get("GITHUB_REF", "").strip()
    if event == "pull_request" and pr:
        return pr
    if event == "push" and ref == "refs/heads/main" and before:
        return before
    if pr:
        return pr
    return git("merge-base", "origin/main", "HEAD").strip()


def line_hits(line: str) -> list[str]:
    hits: list[str] = []
    if CGNAT.search(line):
        hits.append("cgnat-ip")
    if TSNET.search(line):
        hits.append("tsnet-host")
    for m in HOME.finditer(line):
        if m.group(1) not in ALLOW_HOME:
            hits.append("home-path")
            break
    if TOKENS.search(line):
        hits.append("token-prefix")
    return hits


def added_lines(diff: str) -> list[tuple[str, str]]:
    path = ""
    out: list[tuple[str, str]] = []
    for raw in diff.splitlines():
        if raw.startswith("+++ b/"):
            path = raw[6:]
            continue
        if raw.startswith("+++"):
            continue
        if raw.startswith("+") and not raw.startswith("+++"):
            out.append((path, raw[1:]))
    return out


def scan_diff(diff: str) -> list[str]:
    errors: list[str] = []
    for path, line in added_lines(diff):
        kinds = line_hits(line)
        if kinds:
            errors.append(f"{path}: {', '.join(kinds)}")
    return errors


def main() -> int:
    base = base_sha()
    head = git("rev-parse", "HEAD").strip()
    if not base or base == head:
        print("leak-scan: missing or equal base SHA")
        return 1
    diff = git("diff", "-U0", base, head)
    errors = scan_diff(diff)
    if errors:
        print("CI leak-scan FAILED (added lines only):")
        for item in errors:
            print(f"  - {item}")
        return 1
    print("CI leak-scan passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
