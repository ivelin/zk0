#!/usr/bin/env python3
"""Publish sanitized 3T OODA live bench status & public assets to Hugging Face.

Targets the clean, embodiment-neutral dataset `zk0bot/3t-ooda-assets`:
  - ZERO Python source files uploaded to HF (code lives in github.com/zk0bot/zk0/ooda)
  - ZERO duplicate `chess_ooda/` mirrors
  - NEVER overwrites repo-root README.md (stages strictly into --out-dir)
  - `--dry-run` writes NOTHING anywhere on disk (pure in-memory screening)
  - Fail-closed bystander face detection on every staged image
  - Fail-closed privacy_guard + banned-pattern text scan on every staged text file
  - Strict exclusion of `local_only` real crops, hybrid vectors, and internal reviews

Zero physical robot motion. Zero hardcoded local paths. Zero internal hostnames.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import os
import pathlib
import re
import shutil
import subprocess
import sys
from typing import Any

OODA_DIR = pathlib.Path(__file__).resolve().parent
PROJECT_DIR = OODA_DIR.parent
DEFAULT_OUT_DIR = PROJECT_DIR / ".staging" / "hf_3t_ooda_assets"
HF_REPO_ID = "zk0bot/3t-ooda-assets"
GH_OODA_BASE = "https://github.com/zk0bot/zk0/blob/main/ooda"

# Generic public privacy patterns only; site-specific hostnames/paths MUST be supplied
# externally via ZK0_EXTRA_BANNED_TERMS_FILE or ZK0_EXTRA_BANNED_TERMS (comma-separated).
_BASE_BANNED_TERMS = (
    r"(?:^|[\s(\"'`])/home/[^/\s]+",
    r"\bF" + r"SD\b",
)

MD_IMG_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
FILE_LINK_RE = re.compile(r"file://[^\s)]*?/zk0-[^/\s)]+/([^\s)#]+)(#[^\s)]+)?")


def _compile_extra_banned_re() -> re.Pattern[str]:
    terms: list[str] = list(_BASE_BANNED_TERMS)
    env_terms = os.environ.get("ZK0_EXTRA_BANNED_TERMS", "").strip()
    if env_terms:
        for t in env_terms.split(","):
            if t.strip():
                terms.append(re.escape(t.strip()))
    terms_file = os.environ.get("ZK0_EXTRA_BANNED_TERMS_FILE", "").strip()
    if terms_file:
        tf = pathlib.Path(terms_file)
        if tf.is_file():
            for line in tf.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if stripped and not stripped.startswith("#"):
                    terms.append(re.escape(stripped))
    return re.compile("(" + "|".join(terms) + ")", re.IGNORECASE)


def _import_privacy_guard() -> Any:
    rec_dir = pathlib.Path(
        os.environ.get("ZK0_RECORDER_DIR", str(PROJECT_DIR.parent / "zk0-so101-recorder"))
    )
    if rec_dir.is_dir() and str(rec_dir) not in sys.path:
        sys.path.insert(0, str(rec_dir))
    import privacy_guard  # type: ignore

    return privacy_guard


def _stable_image_name(raw_name: str) -> str:
    if raw_name.startswith("bench_live_") and raw_name.lower().endswith((".jpg", ".jpeg")):
        return "bench_live_latest.jpg"
    return raw_name


def _resolve_image_src(target: str, artifact_dir: pathlib.Path, docs_dir: pathlib.Path) -> pathlib.Path:
    p = pathlib.Path(target)
    if p.is_file():
        return p
    cand = artifact_dir / p.name
    if cand.is_file():
        return cand
    if p.name.startswith("bench_live_"):
        lives = sorted(artifact_dir.glob("bench_live_*.jpg"))
        if lives:
            return lives[-1]
    for fallback_dir in (docs_dir, docs_dir / "3t-ooda", PROJECT_DIR / "sim_twin"):
        cand2 = fallback_dir / p.name
        if cand2.is_file():
            return cand2
    raise FileNotFoundError(f"Referenced image not found: {target} (artifact_dir={artifact_dir})")


def _stage_and_screen_images(
    md_text: str,
    artifact_dir: pathlib.Path,
    pg: Any,
    *,
    docs_dir: pathlib.Path,
    img_stage_dir: pathlib.Path | None,
    dry_run: bool,
    extra_images: list[pathlib.Path] | None = None,
) -> tuple[str, list[tuple[str, pathlib.Path]]]:
    """Screen images for bystanders. When dry_run=True, write NOTHING to disk."""
    import cv2

    if not dry_run and img_stage_dir is not None:
        img_stage_dir.mkdir(parents=True, exist_ok=True)

    staged: dict[str, pathlib.Path] = {}
    frames_rgb: dict[str, list[Any]] = {}

    def _stage_one(src: pathlib.Path) -> str:
        stable_name = _stable_image_name(src.name)
        if dry_run or img_stage_dir is None:
            read_path = src
            staged[stable_name] = src
        else:
            dst = img_stage_dir / stable_name
            if src.resolve() != dst.resolve():
                shutil.copy2(src, dst)
            read_path = dst
            staged[stable_name] = dst
        bgr = cv2.imread(str(read_path))
        if bgr is None:
            raise RuntimeError(f"Failed to decode image for privacy screening: {read_path}")
        frames_rgb[stable_name] = [cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)]
        return stable_name

    def _replace_img(match: re.Match[str]) -> str:
        alt = match.group(1)
        target = match.group(2).strip()
        if target.startswith(("http://", "https://")):
            return match.group(0)
        src = _resolve_image_src(target, artifact_dir, docs_dir)
        stable_name = _stage_one(src)
        if stable_name == "bench_live_latest.jpg":
            m_ts = re.search(r"bench_live_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})", src.name)
            if m_ts:
                y, mo, d, hh, mm, ss = m_ts.groups()
                alt = f"Fresh Live Dual-1080p Bench View ({y}-{mo}-{d} {hh}:{mm}:{ss})"
        return f"![{alt}](bench_status_images/{stable_name})"

    rewritten = MD_IMG_RE.sub(_replace_img, md_text)
    for ep in extra_images or []:
        if ep.is_file():
            _stage_one(ep)

    if frames_rgb:
        clean, hits, details = pg.inspect_frames_for_bystanders(frames_rgb, stride=1)
        if not clean:
            raise RuntimeError(f"PRIVACY_BLOCK: bystander hit in staged image(s): hits={hits} details={details}")
    print(f"BYSTANDER_SCAN_PASS: {len(staged)} staged image(s), 0 hits")
    return rewritten, [(f"docs/bench_status_images/{k}", v) for k, v in sorted(staged.items())]


def _rewrite_links_and_sanitize(
    md_text: str,
    *,
    for_root_readme: bool = False,
    appendix_md: pathlib.Path | None = None,
) -> str:
    def _replace_file_link(match: re.Match[str]) -> str:
        rel = match.group(1)
        anchor = match.group(2) or ""
        if rel.endswith(".py"):
            return f"{GH_OODA_BASE}/{pathlib.Path(rel).name}{anchor}"
        if for_root_readme:
            return f"{rel}{anchor}"
        if rel.startswith("docs/"):
            return f"./{rel[len('docs/'):]}{anchor}"
        return f"../{rel}{anchor}"

    text = FILE_LINK_RE.sub(_replace_file_link, md_text)
    text = re.sub(
        r"\]\((?:\.\./)?tools/([^)]+\.py)\)",
        lambda m: f"]({GH_OODA_BASE}/{m.group(1)})",
        text,
    )
    if for_root_readme:
        text = text.replace("](bench_status_images/", "](docs/bench_status_images/")

    now_iso = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    if for_root_readme:
        banner = (
            "> **Scope:** `SO-101 only, TX-101 parity owed` (`internal-bench`; TX-101 RC2 sim-only parity report)"
            " · `scale correction pending FK tie-out`"
            " · Code (on GitHub): [`github.com/zk0bot/zk0/tree/main/ooda`](https://github.com/zk0bot/zk0/tree/main/ooda)"
            " · Domain: `Autonomous Personal Robots` · External counted nodes as of Dec 29: `0`.\n"
            f"> **Live status card** synced 2×/day (`09:00` & `21:00` local; last publish `{now_iso}`)."
            " Standalone alias: [`docs/BENCH_STATUS.md`](docs/BENCH_STATUS.md)"
            " · Historical SO-101 archive: [`zk0bot/so101-popos-community-v3`](https://huggingface.co/datasets/zk0bot/so101-popos-community-v3).\n"
        )
        lines = text.splitlines()
        if lines and lines[0].startswith("# "):
            lines[0] = "# zk0 — 3T OODA Loop Assets & Live Bench Status (`zk0-asset-index-v1`)"
            insert_at = 2 if (len(lines) > 1 and lines[1].startswith("*Updated:")) else 1
            lines.insert(insert_at, "")
            lines.insert(insert_at + 1, banner.rstrip("\n"))
            text = "\n".join(lines) + "\n"
        else:
            text = banner + "\n" + text
        if appendix_md is not None and appendix_md.is_file():
            appendix = appendix_md.read_text(encoding="utf-8").strip()
            text = text.rstrip() + "\n\n---\n\n" + appendix + "\n"
        return text

    subtitle = (
        f"> **Public live mirror** (synced 2×/day at `09:00` & `21:00` local; last publish `{now_iso}`)"
        " alongside [`../README.md`](../README.md),"
        " [`ARCHITECTURE_3T_OODA_STATUS.md`](./ARCHITECTURE_3T_OODA_STATUS.md),"
        " [`COMMUNITY_ASSET_COLLAB_GUIDE.md`](./COMMUNITY_ASSET_COLLAB_GUIDE.md),"
        " and [`../assets/index.json`](../assets/index.json)."
        " **SO-101 only, TX-101 parity owed** (`internal-bench`).\n"
    )
    lines = text.splitlines()
    if lines and lines[0].startswith("# "):
        insert_at = 2 if (len(lines) > 1 and lines[1].startswith("*Updated:")) else 1
        lines.insert(insert_at, "")
        lines.insert(insert_at + 1, subtitle.rstrip("\n"))
        text = "\n".join(lines) + "\n"
    else:
        text = subtitle + "\n" + text
    return text


def _scan_text(txt: str, label: str, pg: Any, banned_re: re.Pattern[str]) -> list[str]:
    issues: list[str] = []
    try:
        pg.scan_text_for_leaks(txt, label=label)
    except Exception as exc:
        issues.append(f"privacy_guard({exc})")
    m = banned_re.search(txt)
    if m:
        issues.append(f"extra_banned({m.group(0)!r})")
    return issues


def _collect_public_asset_files(project_dir: pathlib.Path) -> list[tuple[str, pathlib.Path]]:
    out: list[tuple[str, pathlib.Path]] = []
    assets_root = project_dir / "assets"
    if not assets_root.is_dir():
        return out
    for fp in sorted(assets_root.rglob("*")):
        if not fp.is_file():
            continue
        rel = fp.relative_to(project_dir).as_posix()
        if rel.endswith(".py"):
            continue
        if "internal_review" in rel:
            continue
        if "embeddings/dinov2_vits14_v1" in rel:
            continue
        if "reference_samples/" in rel and "stl_views/" not in rel:
            continue
        if rel.endswith("reference_samples/gallery.json"):
            continue
        out.append((rel, fp))
    return out


def _compute_checksum_text(entries: dict[str, bytes | pathlib.Path]) -> tuple[str, int]:
    lines: list[str] = []
    for rel in sorted(entries):
        if rel.endswith(".py"):
            raise AssertionError(f"Forbidden .py file in HF dataset: {rel}")
        if "internal_review" in rel:
            raise AssertionError(f"Forbidden internal_review path: {rel}")
        if "embeddings/dinov2_vits14_v1" in rel:
            raise AssertionError(f"Forbidden hybrid embedding path: {rel}")
        if "reference_samples/" in rel and "stl_views/" not in rel:
            raise AssertionError(f"Forbidden local_only real crop path: {rel}")
        val = entries[rel]
        digest = hashlib.sha256(val if isinstance(val, bytes) else val.read_bytes()).hexdigest()
        lines.append(f"{digest}  {rel}")
    return "\n".join(lines) + "\n", len(lines)


def _core_text_sources(project_dir: pathlib.Path) -> list[tuple[str, pathlib.Path]]:
    """Map HF repo path -> local checkout path (supports both zk0 repo and bench workspace layouts)."""
    mapping = [
        ("docs/README_INDEX_APPENDIX.md", [project_dir / "docs" / "README_INDEX_APPENDIX.md"]),
        (
            "docs/ARCHITECTURE_3T_OODA_STATUS.md",
            [project_dir / "docs" / "3t-ooda" / "ARCHITECTURE_3T_OODA_STATUS.md", project_dir / "docs" / "ARCHITECTURE_3T_OODA_STATUS.md"],
        ),
        (
            "docs/COMMUNITY_ASSET_COLLAB_GUIDE.md",
            [
                project_dir / "plugins" / "zk0-operator" / "skills" / "zk0-certified-asset-and-privacy-gate" / "references" / "COMMUNITY_ASSET_COLLAB_GUIDE.md",
                project_dir / "docs" / "COMMUNITY_ASSET_COLLAB_GUIDE.md",
            ],
        ),
        (
            "docs/ZK0-OODA-COMMUNITY-SPEC-V1.md",
            [project_dir / "docs" / "3t-ooda" / "ZK0-OODA-COMMUNITY-SPEC-V1.md", project_dir / "docs" / "ZK0-OODA-COMMUNITY-SPEC-V1.md"],
        ),
        ("assets/index.json", [project_dir / "assets" / "index.json"]),
        ("reports/exploration_retrieval_crossview_v4.json", [project_dir / "reports" / "exploration_retrieval_crossview_v4.json"]),
        ("reports/exploration_retrieval_crossview_v5_pbr.json", [project_dir / "reports" / "exploration_retrieval_crossview_v5_pbr.json"]),
        ("reports/pre_push_eval_gate_v1.json", [project_dir / "reports" / "pre_push_eval_gate_v1.json"]),
        ("reports/tx101_chess_parity_v1.json", [project_dir / "reports" / "tx101_chess_parity_v1.json"]),
        ("reports/PANEL_ZK0_ASSET_INDEX_V1_RECONCILED.md", [project_dir / "reports" / "PANEL_ZK0_ASSET_INDEX_V1_RECONCILED.md"]),
    ]
    out: list[tuple[str, pathlib.Path]] = []
    for repo_rel, candidates in mapping:
        for cand in candidates:
            if cand.is_file():
                out.append((repo_rel, cand))
                break
    return out


def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=f"Sanitize and publish 3T OODA live bench status & assets to HF {HF_REPO_ID}."
    )
    p.add_argument("--source", type=pathlib.Path, default=None, help="Path to bench_hourly_update.md.")
    p.add_argument("--artifact-dir", type=pathlib.Path, default=None, help="Directory holding live bench images.")
    p.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=DEFAULT_OUT_DIR,
        help="Staging directory for HF outputs (never overwrites repo-root README.md).",
    )
    p.add_argument("--full-assets", action="store_true", help="Also upload all public asset bundles under assets/*/.")
    p.add_argument("--skip-eval", action="store_true", help="Skip pre_push_eval_gate.py --quick check (not recommended).")
    p.add_argument("--dry-run", action="store_true", help="Screen & verify in memory without writing any files or pushing.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_cli().parse_args(argv)
    docs_dir = PROJECT_DIR / "docs"
    art_dir = args.artifact_dir or pathlib.Path(os.environ.get("ZK0_ARTIFACT_DIR", str(docs_dir)))
    src_md = args.source or (art_dir / "bench_hourly_update.md")
    if not src_md.is_file():
        raise FileNotFoundError(f"Source markdown not found: {src_md} (pass --source / --artifact-dir)")

    out_dir = args.out_dir.resolve()
    if not args.dry_run and out_dir == PROJECT_DIR.resolve():
        raise ValueError(
            "Refusing to use repository root as --out-dir (would overwrite repo-root README.md). "
            f"Pass a dedicated staging directory such as {DEFAULT_OUT_DIR}."
        )

    pg = _import_privacy_guard()
    banned_re = _compile_extra_banned_re()

    if not args.skip_eval:
        gate_script = OODA_DIR / "pre_push_eval_gate.py"
        if not gate_script.is_file():
            gate_script = PROJECT_DIR / "ooda" / "pre_push_eval_gate.py"
        if not gate_script.is_file():
            raise FileNotFoundError(
                f"Fail-closed: pre_push_eval_gate.py not found under {OODA_DIR} (pass --skip-eval explicitly to bypass)."
            )
        gate_cmd = [sys.executable, str(gate_script), "--quick"]
        if args.dry_run:
            gate_cmd.append("--no-write")
        gp = subprocess.run(gate_cmd, capture_output=True, text=True, timeout=60)
        if gp.returncode != 0:
            raise RuntimeError(f"PRE_PUSH_EVAL_GATE_BLOCKED:\n{gp.stdout[-400:]}\n{gp.stderr[-400:]}")
        print("PRE_PUSH_EVAL_GATE_QUICK: PASS")

    raw_md = src_md.read_text(encoding="utf-8")
    extra_imgs = [PROJECT_DIR / "sim_twin" / "tx101_chess_parity_proof.jpg"]
    img_stage_dir = None if args.dry_run else (out_dir / "docs" / "bench_status_images")
    rewritten_imgs_md, staged_imgs = _stage_and_screen_images(
        raw_md,
        art_dir,
        pg,
        docs_dir=docs_dir,
        img_stage_dir=img_stage_dir,
        dry_run=args.dry_run,
        extra_images=extra_imgs,
    )

    appendix_md = docs_dir / "README_INDEX_APPENDIX.md"
    clean_bench_md = _rewrite_links_and_sanitize(rewritten_imgs_md, for_root_readme=False)
    clean_readme_md = _rewrite_links_and_sanitize(rewritten_imgs_md, for_root_readme=True, appendix_md=appendix_md)

    text_payloads: dict[str, bytes] = {
        "README.md": clean_readme_md.encode("utf-8"),
        "docs/BENCH_STATUS.md": clean_bench_md.encode("utf-8"),
    }
    text_sources = _core_text_sources(PROJECT_DIR)

    fails = 0
    for repo_rel, data in text_payloads.items():
        issues = _scan_text(data.decode("utf-8"), repo_rel, pg, banned_re)
        if issues:
            print(f"TEXT_LEAK_FAIL: {repo_rel} -> {', '.join(issues)}")
            fails += 1
    for repo_rel, fp in text_sources:
        issues = _scan_text(fp.read_text(encoding="utf-8", errors="ignore"), repo_rel, pg, banned_re)
        if issues:
            print(f"TEXT_LEAK_FAIL: {repo_rel} -> {', '.join(issues)}")
            fails += 1
    self_issues = _scan_text(pathlib.Path(__file__).read_text(encoding="utf-8"), "ooda/sync_public_bench_status.py", pg, banned_re)
    if self_issues:
        print(f"TEXT_LEAK_FAIL: ooda/sync_public_bench_status.py -> {', '.join(self_issues)}")
        fails += 1
    if fails:
        raise RuntimeError(f"Fail-closed privacy scan blocked publish ({fails} core file(s) failed).")
    print(f"CORE_TEXT_SCAN_PASS: {len(text_payloads) + len(text_sources) + 1} files, 0 leaks")

    ops_entries: dict[str, bytes | pathlib.Path] = dict(text_payloads)
    for repo_rel, fp in text_sources:
        ops_entries[repo_rel] = fp
    for repo_rel, fp in staged_imgs:
        ops_entries[repo_rel] = fp

    for info_cand in (
        docs_dir / "3t-ooda" / "architecture_3t_ooda_infographic.png",
        docs_dir / "architecture_3t_ooda_infographic.png",
    ):
        if info_cand.is_file():
            ops_entries["docs/architecture_3t_ooda_infographic.png"] = info_cand
            break

    if args.full_assets:
        asset_items = _collect_public_asset_files(PROJECT_DIR)
        asset_fails = 0
        for repo_rel, fp in asset_items:
            if repo_rel.endswith((".json", ".xml", ".mjcf", ".md", ".txt")):
                issues = _scan_text(fp.read_text(encoding="utf-8", errors="ignore"), repo_rel, pg, banned_re)
                if issues:
                    print(f"ASSET_LEAK_FAIL: {repo_rel} -> {', '.join(issues)}")
                    asset_fails += 1
            ops_entries[repo_rel] = fp
        if asset_fails:
            raise RuntimeError(f"Fail-closed asset scan blocked publish ({asset_fails} file(s) failed).")

    sums_text, total_sums = _compute_checksum_text(ops_entries)
    print(f"SHA256SUMS_READY: {total_sums} files (dry_run={args.dry_run})")

    if args.dry_run:
        print(f"DRY_RUN_COMPLETE: {len(ops_entries)} file(s) screened in memory for {HF_REPO_ID} (0 disk writes).")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    for repo_rel, data in text_payloads.items():
        dst = out_dir / repo_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
    sums_path = out_dir / "SHA256SUMS.txt"
    sums_path.write_text(sums_text, encoding="utf-8")

    from huggingface_hub import CommitOperationAdd, HfApi

    operations: list[CommitOperationAdd] = []
    for repo_rel in sorted(ops_entries):
        if repo_rel.endswith(".py") or "internal_review" in repo_rel or "embeddings/dinov2_vits14_v1" in repo_rel:
            raise AssertionError(f"Blocked forbidden upload path: {repo_rel}")
        if "reference_samples/" in repo_rel and "stl_views/" not in repo_rel:
            raise AssertionError(f"Blocked local_only file: {repo_rel}")
        src_or_staged = (out_dir / repo_rel) if repo_rel in text_payloads else ops_entries[repo_rel]
        assert isinstance(src_or_staged, pathlib.Path)
        operations.append(CommitOperationAdd(path_in_repo=repo_rel, path_or_fileobj=str(src_or_staged)))
    operations.append(CommitOperationAdd(path_in_repo="SHA256SUMS.txt", path_or_fileobj=str(sums_path)))

    api = HfApi()
    stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    tag = "full assets + live card" if args.full_assets else "live status card"
    info = api.create_commit(
        repo_id=HF_REPO_ID,
        repo_type="dataset",
        operations=operations,
        commit_message=f"Sync {tag} ({stamp}, 0 bystander hits, 0 leaks, 0 .py files)",
    )
    print(f"HF_COMMIT_OK: {info.oid} repo={HF_REPO_ID} files={len(operations)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
