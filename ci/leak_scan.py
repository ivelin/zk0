#!/usr/bin/env python3
"""Fail CI when added diff lines contain infrastructure leaks or token prefixes.

Residual (not covered): encoded or split literals, Windows paths, ~name, IPv6 ULA.
The cgnat-ip hits in tools/ci/hygiene_check.sh (that file's own detector regex)
are a documented known false positive, with no path allowlist.
Ruling C: a same-diff rewrite of ci.yml can still skip BASE materialization
until this checker is itself on BASE; HEAD bootstrap is only for that first merge.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

ZERO = "0" * 40
ALLOW_HOME = {
    "user",
    "runner",
    "ubuntu",
    "USER",
    "<user>",
    "user_zk0",
    "user_lerobot",
}
CGNAT = re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b")
TSNET = re.compile(
    r"\b[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9-]{1,63})*\.ts\.net\b",
    re.I,
)
HOME = re.compile(r"(?:/home|/Users)/([A-Za-z0-9._-]+)(?:/|\s|:|$)")
ROOT = re.compile(r"/root(?:/|\s|:|$)")
TOKENS = re.compile(
    r"(?:"
    r"\b[hH][fF]_[A-Za-z0-9]{8,}\b"
    r"|\b(?:ghp|ghs|gho|ghu)_[A-Za-z0-9]{20,}\b"
    r"|\bgithub_pat_[A-Za-z0-9_]{20,}\b"
    r"|\bxai-[A-Za-z0-9]{8,}\b"
    r"|\bsk-proj-[A-Za-z0-9-]{8,}\b"
    r"|\bsk-[A-Za-z0-9]+(?:-[A-Za-z0-9]+)+\b"
    r"|\bsk-[A-Za-z0-9]{8,}\b"
    r"|\b(?:AKIA|ASIA)[A-Z0-9]{12,}\b"
    r")"
)
PEM = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")
SECRET_NAME = re.compile(
    r"(?:^|/)\.env(?:$|\.)|(?:^|/)id_rsa(?:$|\.)|(?:^|/)credentials(?:$|\.)"
    r"|\.pem$|\.key$",
    re.I,
)


class GitError(RuntimeError):
    """A git command failed; the leak-scan must not continue on empty output."""


def repo_root() -> Path:
    env = os.environ.get("ZK0_ROOT", "").strip()
    return Path(env).resolve() if env else Path(__file__).resolve().parents[1]


def git(*args: str) -> str:
    r = subprocess.run(["git", *args], cwd=repo_root(), capture_output=True)
    stdout = (r.stdout or b"").decode("utf-8", errors="replace")
    stderr = (r.stderr or b"").decode("utf-8", errors="replace")
    if r.returncode != 0:
        err = (stderr or stdout).strip() or f"exit {r.returncode}"
        raise GitError(f"git {' '.join(args)}: {err}")
    return stdout


def _nz(v: str) -> str:
    s = v.strip()
    return s if s and s != ZERO else ""


def _head_sha() -> str:
    sha = _nz(os.environ.get("GITHUB_SHA", ""))
    if sha:
        return sha
    return git("rev-parse", "HEAD").strip()


def _refuse_self_diff(sha: str) -> str:
    head = _head_sha()
    if sha and head and sha == head:
        raise GitError(
            f"base SHA {sha} equals HEAD; refusing empty self-diff "
            "(set GITHUB_BEFORE on push to main, or a PR base SHA)"
        )
    return sha


def _merge_base() -> str:
    mb = git("merge-base", "origin/main", "HEAD").strip()
    if mb:
        return mb
    raise GitError("origin/main merge-base is empty")


def base_sha() -> str:
    event = os.environ.get("GITHUB_EVENT_NAME", "").strip()
    pr = _nz(os.environ.get("GITHUB_BASE_SHA", ""))
    before = _nz(os.environ.get("GITHUB_BEFORE", ""))
    ref = os.environ.get("GITHUB_REF", "").strip()
    if event == "pull_request":
        if pr:
            return _refuse_self_diff(pr)
        return _refuse_self_diff(_merge_base())
    if event == "push" and ref == "refs/heads/main" and before:
        return _refuse_self_diff(before)
    if pr:
        return _refuse_self_diff(pr)
    return _refuse_self_diff(_merge_base())


def line_hits(line: str) -> list[str]:
    hits: list[str] = []
    if CGNAT.search(line):
        hits.append("cgnat-ip")
    if TSNET.search(line):
        hits.append("tsnet-host")
    if ROOT.search(line):
        hits.append("home-path")
    else:
        for m in HOME.finditer(line):
            if m.group(1) not in ALLOW_HOME:
                hits.append("home-path")
                break
    if TOKENS.search(line) or PEM.search(line):
        hits.append("token-prefix")
    return hits


def added_lines(diff: str) -> list[tuple[str, str]]:
    path = ""
    seen_hunk = False
    out: list[tuple[str, str]] = []
    for raw in diff.splitlines():
        if raw.startswith("diff --git "):
            path = ""
            seen_hunk = False
            continue
        if not seen_hunk and raw.startswith("+++ "):
            rest = raw[4:]
            if rest.startswith("b/"):
                path = rest[2:]
            elif rest == "/dev/null":
                path = "/dev/null"
            continue
        if raw.startswith("@@"):
            seen_hunk = True
            continue
        if raw.startswith("+"):
            out.append((path, raw[1:]))
    return out


def binary_numstat_paths(numstat: str) -> list[str]:
    """Paths whose --numstat added/deleted counts are '-' (git binary files)."""
    paths: list[str] = []
    for raw in numstat.splitlines():
        parts = raw.split("\t")
        if len(parts) >= 3 and parts[0] == "-" and parts[1] == "-":
            paths.append(parts[2])
    return paths


def secret_like_path(path: str) -> bool:
    name = Path(path).name
    return bool(SECRET_NAME.search(path) or SECRET_NAME.search(name))


def scan_diff(diff: str, numstat: str = "") -> list[str]:
    errors: list[str] = []
    for path in binary_numstat_paths(numstat):
        if secret_like_path(path):
            errors.append(f"{path}: binary-secret-name")
    for path, line in added_lines(diff):
        kinds = line_hits(line)
        if kinds:
            errors.append(f"{path}: {', '.join(kinds)}")
    return errors


def main() -> int:
    try:
        base = base_sha()
        head = git("rev-parse", "HEAD").strip()
        diff = git("diff", "--text", "-U0", base, head)
        numstat = git("diff", "--numstat", base, head)
    except GitError as exc:
        print(f"CI leak-scan FAILED:\n  - git error: {exc}")
        return 1
    errors = scan_diff(diff, numstat)
    if errors:
        print("CI leak-scan FAILED (added lines only):")
        for item in errors:
            print(f"  - {item}")
        return 1
    print("CI leak-scan passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
