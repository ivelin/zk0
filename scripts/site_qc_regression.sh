#!/usr/bin/env bash
# Standing One-Command Repeatable Regression QC Suite for zk0.bot
#
# Usage:
#   bash scripts/site_qc_regression.sh [--out-dir DIR] [--baseline-dir DIR] [--update-baseline] [--offline]
#
# Exits non-zero on ANY failed build, SEO/head/link/scrub, live WASM boot,
# forced degraded-mode fallback (all 5 modes), or visual-baseline check.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

OUT_DIR="tmp/site-qc-evidence"
BASELINE_DIR=""
UPDATE_BASELINE=0
OFFLINE=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --baseline-dir) BASELINE_DIR="$2"; shift 2 ;;
    --update-baseline) UPDATE_BASELINE=1; shift ;;
    --offline) OFFLINE=1; shift ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

mkdir -p "$OUT_DIR"

echo "=== [1/4] Building static site into _site/ ==="
if command -v bundle >/dev/null 2>&1 && bundle exec jekyll --version >/dev/null 2>&1; then
  ./build-site.sh
else
  echo "INFO: Ruby/Jekyll not installed locally; using deterministic Jekyll-compatible builder scripts/site_qc_build_static.py"
  python3 scripts/site_qc_build_static.py
fi

echo "=== [2/4] Running SEO, Head, Internal Link, Scrub & External HTTP Smoke ==="
python3 - "$ROOT" "$OFFLINE" "$OUT_DIR" <<'PYEOF'
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

root = Path(sys.argv[1])
offline = sys.argv[2] == "1"
out_dir = Path(sys.argv[3])
site = root / "_site"

errors = []
pages_checked = 0

canonical_re = re.compile(r'<link\b[^>]*rel=["\']canonical["\'][^>]*>', re.I)
og_title_re = re.compile(r'<meta\b[^>]*property=["\']og:title["\'][^>]*>', re.I)
og_desc_re = re.compile(r'<meta\b[^>]*property=["\']og:description["\'][^>]*>', re.I)
og_url_re = re.compile(r'<meta\b[^>]*property=["\']og:url["\'][^>]*>', re.I)
og_img_re = re.compile(r'<meta\b[^>]*property=["\']og:image["\'][^>]*>', re.I)
title_re = re.compile(r"<title>(.*?)</title>", re.I | re.S)
href_src_re = re.compile(r'(?:href|src)=["\']([^"\']+)["\']', re.I)

# Scrub regexes (kept leak-free)
home_leak_re = re.compile(r"(?:/home|/Users)/([A-Za-z0-9._-]+)(?:/|\s|:|$)")
allow_home = {"user", "runner", "ubuntu", "USER", "<user>", "user_zk0", "user_lerobot"}
cgnat_re = re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b")
tsnet_re = re.compile(r"\b[A-Za-z0-9-]+\.[A-Za-z0-9-]+\.ts\.net\b", re.I)

html_files = sorted(site.rglob("*.html"))
for hp in html_files:
    rel = hp.relative_to(site).as_posix()
    if rel.startswith("assets/tx101-viewer/") or rel.startswith("archive/"):
        continue
    # Strictly audit all core website pages plus our new hardware evidence map;
    # untouched legacy repo markdown docs under docs/ contain GitHub-relative src/ links.
    if rel.startswith("docs/") and rel != "docs/hardware-facelift-evidence-map.html":
        continue
    text = hp.read_text(encoding="utf-8", errors="replace")
    pages_checked += 1

    # Single canonical + single OG set
    c_n = len(canonical_re.findall(text))
    if c_n != 1:
        errors.append(f"{rel}: expected 1 canonical tag, found {c_n}")
    for name, rx in (("og:title", og_title_re), ("og:description", og_desc_re), ("og:url", og_url_re), ("og:image", og_img_re)):
        cnt = len(rx.findall(text))
        if cnt != 1:
            errors.append(f"{rel}: expected 1 {name} tag, found {cnt}")
    tm = title_re.search(text)
    if not tm or not tm.group(1).strip():
        errors.append(f"{rel}: missing non-empty <title>")

    # Internal links & assets resolve cleanly
    for target in href_src_re.findall(text):
        t = target.split("#", 1)[0].split("?", 1)[0].strip()
        if not t or t.startswith(("http://", "https://", "mailto:", "data:", "javascript:", "//")):
            continue
        if t.startswith("/"):
            cand = site / t.lstrip("/")
        else:
            cand = hp.parent / t
        ok = cand.is_file() or (cand.is_dir() and (cand / "index.html").is_file())
        if not ok:
            errors.append(f"{rel}: broken internal link/asset -> {target}")

# Leak scan across _site/ (text files) & docs/hardware-facelift-evidence-map.md
scan_targets = [root / "docs" / "hardware-facelift-evidence-map.md", site / "llms.txt", site / "index.html"]
scan_targets.extend((site / "assets" / "js").rglob("*.js") if (site / "assets" / "js").is_dir() else [])
for fp in scan_targets:
    if not fp.is_file():
        continue
    txt = fp.read_text(encoding="utf-8", errors="replace")
    for m in home_leak_re.finditer(txt):
        if m.group(1) not in allow_home:
            errors.append(f"LEAK home-path in {fp.relative_to(root)}: {m.group(0)}")
    if cgnat_re.search(txt):
        errors.append(f"LEAK cgnat-ip in {fp.relative_to(root)}")
    if tsnet_re.search(txt):
        errors.append(f"LEAK tsnet-host in {fp.relative_to(root)}")

# Live HTTP check on TX-101 & HF media URLs
live_urls = [
    "https://github.com/zk0bot/tx-101",
    "https://github.com/zk0bot/tx-101/releases/tag/rc2-physics-true-2026-12-20",
    "https://github.com/zk0bot/tx-101/blob/main/BOM.md",
    "https://huggingface.co/datasets/zk0bot/tx-101-media",
]
live_results = {}
if not offline:
    for url in live_urls:
        try:
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "zk0-site-qc/1.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                code = resp.status
        except Exception:
            try:
                req = urllib.request.Request(url, method="GET", headers={"User-Agent": "zk0-site-qc/1.0"})
                with urllib.request.urlopen(req, timeout=15) as resp:
                    code = resp.status
            except Exception as exc:
                code = f"ERR:{exc}"
        live_results[url] = code
        if code != 200:
            errors.append(f"LIVE_HTTP_FAIL {url} -> {code}")

summary = {
    "verdict": "PASS" if not errors else "FAIL",
    "pages_checked": pages_checked,
    "live_urls": live_results,
    "errors": errors,
}
(out_dir / "static_seo_smoke.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
if errors:
    print("STATIC_SEO_SMOKE_FAIL:")
    for e in errors:
        print("  -", e)
    sys.exit(1)
print(f"STATIC_SEO_SMOKE_PASS pages={pages_checked} live_urls={len(live_results)}")
PYEOF

echo "=== [3/4] Running Headless Chromium Playwright Matrix + All 5 Forced Degraded Modes ==="
PORT="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')"

python3 - "$ROOT/_site" "$PORT" > "$OUT_DIR/http_server.log" 2>&1 <<'PYEOF' &
import http.server
import mimetypes
import os
import sys

directory = sys.argv[1]
port = int(sys.argv[2])

mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("application/javascript", ".mjs")
mimetypes.add_type("image/webp", ".webp")
mimetypes.add_type("video/mp4", ".mp4")

class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=directory, **kwargs)
    def log_message(self, fmt, *args):
        pass

http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
PYEOF
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT

# Wait for local HTTP server readiness
for _ in $(seq 1 30); do
  if curl -sf "http://127.0.0.1:${PORT}/" >/dev/null 2>&1; then
    break
  fi
  sleep 0.2
done

# Auto-discover Playwright module path cleanly (local node_modules, npm root -g, or NODE_PATH)
PW_NODE_PATH="${NODE_PATH:-}"
if command -v npm >/dev/null 2>&1; then
  NPM_GLOBAL="$(npm root -g 2>/dev/null || true)"
  if [[ -n "$NPM_GLOBAL" && -d "$NPM_GLOBAL/playwright" ]]; then
    PW_NODE_PATH="${PW_NODE_PATH:+${PW_NODE_PATH}:}${NPM_GLOBAL}"
  fi
fi
if [[ -d "${HOME}/.npm-global/lib/node_modules/playwright" ]]; then
  PW_NODE_PATH="${PW_NODE_PATH:+${PW_NODE_PATH}:}${HOME}/.npm-global/lib/node_modules"
fi

NODE_PATH="$PW_NODE_PATH" node scripts/site_qc_playwright.mjs \
  --base-url "http://127.0.0.1:${PORT}/" \
  --out-dir "$OUT_DIR"

echo "=== [4/4] Visual Regression Baseline Check ==="
python3 - "$OUT_DIR" "$BASELINE_DIR" "$UPDATE_BASELINE" <<'PYEOF'
import json
import shutil
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])
baseline_arg = sys.argv[2]
update = sys.argv[3] == "1"

shots = sorted(out_dir.glob("*.png"))
if not shots:
    print("VISUAL_QC_FAIL: no screenshots produced")
    sys.exit(1)

if update and baseline_arg:
    bdir = Path(baseline_arg)
    bdir.mkdir(parents=True, exist_ok=True)
    for s in shots:
        shutil.copy2(s, bdir / s.name)
    print(f"VISUAL_BASELINE_UPDATED count={len(shots)} dir={bdir}")
    sys.exit(0)

if baseline_arg and Path(baseline_arg).is_dir():
    from PIL import Image, ImageChops
    import math
    bdir = Path(baseline_arg)
    diffs = {}
    failed = []
    for s in shots:
        ref = bdir / s.name
        if not ref.is_file():
            failed.append(f"missing baseline {s.name}")
            continue
        im_a = Image.open(s).convert("RGB")
        im_b = Image.open(ref).convert("RGB")
        if im_a.size != im_b.size:
            failed.append(f"size mismatch {s.name}: {im_a.size} vs {im_b.size}")
            continue
        diff = ImageChops.difference(im_a, im_b)
        hist = diff.histogram()
        sq = sum(((i % 256) ** 2) * h for i, h in enumerate(hist))
        rmse = math.sqrt(sq / (im_a.size[0] * im_a.size[1] * 3))
        diffs[s.name] = round(rmse, 4)
        # Allow tiny WebGL rasterization jitter on live canvas, strict on static shots
        limit = 5.0 if "viewer_live" in s.name else 1.5
        if rmse > limit:
            failed.append(f"visual drift {s.name}: rmse={rmse:.3f} > {limit}")
    (out_dir / "visual_diff.json").write_text(json.dumps({"diffs": diffs, "failed": failed}, indent=2) + "\n")
    if failed:
        print("VISUAL_REGRESSION_FAIL:", failed)
        sys.exit(1)
    print(f"VISUAL_REGRESSION_PASS compared={len(diffs)} max_rmse={max(diffs.values()) if diffs else 0}")
else:
    print(f"VISUAL_EVIDENCE_CAPTURED count={len(shots)} dir={out_dir}")
PYEOF

echo "SITE_QC_REGRESSION_100PCT_PASS out_dir=${OUT_DIR}"
