"""Unit tests for ci/leak_scan.py. Pattern literals are built at runtime."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ci"))
import leak_scan as ls  # noqa: E402

_BASE_ENV = (
    "GITHUB_BASE_SHA",
    "GITHUB_BEFORE",
    "GITHUB_EVENT_NAME",
    "GITHUB_REF",
    "GITHUB_SHA",
    "ZK0_ROOT",
)


@pytest.fixture(autouse=True)
def _clean_gh_env() -> None:
    saved = {k: os.environ.get(k) for k in _BASE_ENV}
    for k in _BASE_ENV:
        os.environ.pop(k, None)
    yield
    for k in _BASE_ENV:
        os.environ.pop(k, None)
    for k, v in saved.items():
        if v is not None:
            os.environ[k] = v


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
    assert "home-path" not in ls.line_hits("/home/user_zk0/.cache")
    assert "home-path" not in ls.line_hits("/home/user_lerobot/.cache")
    assert "token-prefix" in ls.line_hits(_tok())


def test_extra_token_and_path_patterns() -> None:
    assert "token-prefix" in ls.line_hits("ghs_" + ("a" * 20))
    assert "token-prefix" in ls.line_hits("gho_" + ("b" * 20))
    assert "token-prefix" in ls.line_hits("ghu_" + ("c" * 20))
    assert "token-prefix" in ls.line_hits("sk-proj-" + ("d" * 10))
    assert "token-prefix" in ls.line_hits("sk-" + "abc" + "-defghijk")
    assert "token-prefix" in ls.line_hits("ASIA" + ("A" * 12))
    assert "token-prefix" in ls.line_hits("HF_" + ("Z" * 10))
    pem = "-----BEGIN " + "RSA PRIVATE KEY-----"
    assert "token-prefix" in ls.line_hits(pem)
    assert "home-path" in ls.line_hits("/" + "root/" + "x")
    assert "home-path" in ls.line_hits("/home/" + "alice" + " leftover")
    assert "home-path" in ls.line_hits("/home/" + "alice" + ":bind")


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


def test_added_line_starting_with_plus_is_scanned() -> None:
    tok = _tok()
    diff = "+++ b/notes.md\n++ " + tok + "\n"
    lines = ls.added_lines(diff)
    assert lines == [("notes.md", "+ " + tok)]
    assert ls.scan_diff(diff) == ["notes.md: token-prefix"]
    deleted = "+++ /dev/null\n+ leftover\n"
    assert ls.added_lines(deleted) == [("/dev/null", " leftover")]


def _ensure_git() -> str:
    found = shutil.which("git")
    if found:
        return found
    env = os.environ.copy()
    env["DEBIAN_FRONTEND"] = "noninteractive"
    subprocess.check_call(["apt-get", "update", "-qq"], env=env)
    subprocess.check_call(
        ["apt-get", "install", "-y", "-qq", "--no-install-recommends", "git"],
        env=env,
    )
    found = shutil.which("git")
    if not found:
        raise FileNotFoundError("git")
    return found


def _git(*args: str, cwd: Path) -> str:
    git = _ensure_git()
    return subprocess.check_output([git, *args], cwd=cwd, text=True)


def _init_repo(root: Path) -> None:
    _git("init", cwd=root)
    _git("config", "user.email", "t@example.test", cwd=root)
    _git("config", "user.name", "t", cwd=root)
    (root / "seed.txt").write_text("seed\n", encoding="utf-8")
    _git("add", "seed.txt", cwd=root)
    _git("commit", "-m", "seed", cwd=root)


def _rev(root: Path) -> str:
    return _git("rev-parse", "HEAD", cwd=root).strip()


def test_live_git_binary_secret_name_fails(tmp_path: Path) -> None:
    repo = tmp_path / "secret"
    repo.mkdir()
    _init_repo(repo)
    base = _rev(repo)
    (repo / "id_rsa").write_bytes(b"\x00\xff\xfe\x00 binary")
    _git("add", "id_rsa", cwd=repo)
    _git("commit", "-m", "bin", cwd=repo)
    head = _rev(repo)
    os.environ["ZK0_ROOT"] = str(repo)
    os.environ["GITHUB_EVENT_NAME"] = "pull_request"
    os.environ["GITHUB_BASE_SHA"] = base
    os.environ["GITHUB_SHA"] = head
    assert ls.main() == 1


def test_live_git_binary_png_passes(tmp_path: Path) -> None:
    repo = tmp_path / "png"
    repo.mkdir()
    _init_repo(repo)
    base = _rev(repo)
    (repo / "icon.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\xff\xfe")
    _git("add", "icon.png", cwd=repo)
    _git("commit", "-m", "png", cwd=repo)
    head = _rev(repo)
    os.environ["ZK0_ROOT"] = str(repo)
    os.environ["GITHUB_EVENT_NAME"] = "pull_request"
    os.environ["GITHUB_BASE_SHA"] = base
    os.environ["GITHUB_SHA"] = head
    assert ls.main() == 0


def test_plus_plus_b_slash_after_hunk_is_content() -> None:
    tok = _tok()
    diff = "+++ b/notes.md\n@@ -0,0 +1 @@\n++ b/" + tok + "\n"
    lines = ls.added_lines(diff)
    assert lines == [("notes.md", "+ b/" + tok)]
    assert ls.scan_diff(diff) == ["notes.md: token-prefix"]


def test_git_decodes_invalid_utf8() -> None:
    raw = b"+++ b/ok.txt\n+ hello\xff\n"

    class Result:
        returncode = 0
        stdout = raw
        stderr = b""

    with mock.patch("subprocess.run", return_value=Result()):
        out = ls.git("diff", "--text")
    assert "hello" in out
    assert ls.scan_diff(out) == []


def test_stubbed_head_main_does_not_hide_token() -> None:
    tok = _tok()
    diff = "+++ b/leaked.txt\n+ " + tok + "\n"
    with mock.patch.object(ls, "main", return_value=0):
        assert ls.main() == 0
        assert ls.scan_diff(diff) == ["leaked.txt: token-prefix"]


def test_base_sha_pr_refuses_self_diff() -> None:
    sha = "a" * 40
    os.environ["GITHUB_EVENT_NAME"] = "pull_request"
    os.environ["GITHUB_BASE_SHA"] = sha
    os.environ["GITHUB_SHA"] = sha
    with pytest.raises(ls.GitError, match="refusing empty self-diff"):
        ls.base_sha()


def test_base_sha_empty_merge_base_fails_closed() -> None:
    os.environ["GITHUB_EVENT_NAME"] = "push"

    def fake_git(*args: str) -> str:
        if args[:3] == ("merge-base", "origin/main", "HEAD"):
            return "\n"
        if args[:2] == ("rev-parse", "HEAD"):
            return "c" * 40 + "\n"
        raise ls.GitError(f"unexpected {args}")

    with mock.patch.object(ls, "git", side_effect=fake_git):
        with pytest.raises(ls.GitError, match="merge-base is empty"):
            ls.base_sha()


def test_main_git_error_exits_nonzero() -> None:
    os.environ["GITHUB_EVENT_NAME"] = "pull_request"
    os.environ["GITHUB_BASE_SHA"] = "b" * 40
    os.environ["GITHUB_SHA"] = "c" * 40
    with mock.patch.object(ls, "git", side_effect=ls.GitError("boom")):
        assert ls.main() == 1


def test_main_clean_diff_ok() -> None:
    base, head = "b" * 40, "c" * 40
    os.environ["GITHUB_EVENT_NAME"] = "pull_request"
    os.environ["GITHUB_BASE_SHA"] = base
    os.environ["GITHUB_SHA"] = head

    def fake_git(*args: str) -> str:
        if args[:2] == ("rev-parse", "HEAD"):
            return head + "\n"
        if args[0] == "diff" and "--numstat" in args:
            return ""
        if args[0] == "diff":
            return "+++ b/ok.txt\n+ hello\n"
        raise ls.GitError(f"unexpected {args}")

    with mock.patch.object(ls, "git", side_effect=fake_git):
        assert ls.main() == 0
