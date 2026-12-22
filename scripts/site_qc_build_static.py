#!/usr/bin/env python3
"""Deterministic Jekyll-compatible static builder for local QC when Ruby/Jekyll is absent.

Renders website/ pages (home.html + custom.html layouts), copies static assets,
root docs/, LICENSE, CONTRIBUTING.md, and get-zk0bot.sh into _site/ matching
./build-site.sh URLs (https://zk0.bot).
"""
from __future__ import annotations

import html
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEBSITE = ROOT / "website"
OUT = ROOT / "_site"

SITE_DEFAULTS = {
    "title": "zk0 - Decentralized Robotics AI",
    "description": "Open-source federated learning for SmolVLA on SO-101 arms — pooling compute, not data, into one shared model.",
    "url": "https://zk0.bot",
    "baseurl": "",
    "lang": "en",
    "og_image": "/docs/images/lerobot_flower_splash.png",
}


def parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    if not text.startswith("---\n"):
        return {}, text
    end = text.find("\n---\n", 4)
    if end == -1:
        return {}, text
    raw_fm = text[4:end]
    body = text[end + 5 :]
    meta: dict[str, str] = {}
    for line in raw_fm.splitlines():
        if ":" not in line or line.lstrip().startswith("#"):
            continue
        k, v = line.split(":", 1)
        k = k.strip()
        v = v.strip()
        if (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
            v = v[1:-1]
        meta[k] = v
    return meta, body


def md_to_html_basic(md: str) -> str:
    """Minimal Markdown-to-HTML converter for subpages when Jekyll/kramdown is unavailable."""
    if md.lstrip().startswith("<"):
        return md
    lines = md.splitlines()
    out: list[str] = []
    in_ul = False

    def inline(s: str) -> str:
        s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', s)
        s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
        s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
        return s

    for line in lines:
        s = line.strip()
        if s.startswith("- "):
            if not in_ul:
                out.append("<ul>")
                in_ul = True
            out.append(f"<li>{inline(s[2:])}</li>")
            continue
        if in_ul:
            out.append("</ul>")
            in_ul = False
        if not s:
            continue
        if s.startswith("### "):
            out.append(f"<h3>{inline(s[4:])}</h3>")
        elif s.startswith("## "):
            out.append(f"<h2>{inline(s[3:])}</h2>")
        elif s.startswith("# "):
            out.append(f"<h1>{inline(s[2:])}</h1>")
        elif s.startswith("<"):
            out.append(line)
        else:
            out.append(f"<p>{inline(s)}</p>")
    if in_ul:
        out.append("</ul>")
    return "\n".join(out)


def render_liquid(template: str, page: dict[str, str], content: str) -> str:
    # Expand {% include ... %} first
    def repl_include(m: re.Match[str]) -> str:
        inc_name = m.group(1).strip()
        inc_path = WEBSITE / "_includes" / inc_name
        return inc_path.read_text(encoding="utf-8") if inc_path.is_file() else ""

    text = re.sub(r"\{%-?\s*include\s+([^\s%]+)\s*-?%\}", repl_include, template)
    # Remove {%- feed_meta -%} / {% seo %} tags cleanly (home.html defines explicit head tags)
    text = re.sub(r"\{%-?\s*feed_meta\s*-?%\}", "", text)
    text = re.sub(r"\{%-?\s*seo\s*-?%\}", "", text)

    def eval_expr(expr: str) -> str:
        expr = expr.strip()
        if expr == "content":
            return content
        parts = [p.strip() for p in expr.split("|")]
        base = parts[0]
        if (base.startswith("'") and base.endswith("'")) or (base.startswith('"') and base.endswith('"')):
            val = base[1:-1]
        elif base.startswith("page."):
            val = page.get(base[5:], "")
        elif base.startswith("site."):
            val = SITE_DEFAULTS.get(base[5:], "")
        else:
            val = ""

        for flt in parts[1:]:
            if flt.startswith("default:"):
                arg = flt.split(":", 1)[1].strip()
                if not val:
                    if (arg.startswith("'") and arg.endswith("'")) or (arg.startswith('"') and arg.endswith('"')):
                        val = arg[1:-1]
                    elif arg.startswith("site."):
                        val = SITE_DEFAULTS.get(arg[5:], "")
                    elif arg.startswith("page."):
                        val = page.get(arg[5:], "")
                    else:
                        val = arg
            elif flt == "relative_url":
                val = val if val.startswith("/") else "/" + val
            elif flt.startswith("prepend:"):
                arg = flt.split(":", 1)[1].strip()
                if arg.startswith("site."):
                    prefix = SITE_DEFAULTS.get(arg[5:], "")
                elif (arg.startswith("'") and arg.endswith("'")) or (arg.startswith('"') and arg.endswith('"')):
                    prefix = arg[1:-1]
                else:
                    prefix = arg
                val = prefix + val
            elif flt.startswith("replace:"):
                args = flt.split(":", 1)[1].strip()
                m = re.match(r"['\"]([^'\"]*)['\"]\s*,\s*['\"]([^'\"]*)['\"]", args)
                if m:
                    val = val.replace(m.group(1), m.group(2))
            elif flt == "escape":
                val = html.escape(val, quote=True)
        return val

    text = re.sub(r"\{\{\s*(.*?)\s*\}\}", lambda m: eval_expr(m.group(1)), text)
    # Strip any residual simple Liquid control tags in custom.html
    text = re.sub(r"\{%-?\s*(?:if|elsif|else|endif|assign|for|endfor)[^%]*-?%\}", "", text)
    return text


def build() -> int:
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True, exist_ok=True)

    # Copy static assets & root files from website/
    for item in WEBSITE.iterdir():
        if item.name.startswith("_") or item.suffix == ".md":
            continue
        dst = OUT / item.name
        if item.is_dir():
            shutil.copytree(item, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(item, dst)

    # Copy root docs/, LICENSE, CONTRIBUTING.md, get-zk0bot.sh
    docs_src = ROOT / "docs"
    docs_dst = OUT / "docs"
    docs_dst.mkdir(parents=True, exist_ok=True)
    if docs_src.is_dir():
        for item in docs_src.rglob("*"):
            rel = item.relative_to(docs_src)
            target = docs_dst / rel
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            elif item.suffix == ".md":
                meta, body = parse_front_matter(item.read_text(encoding="utf-8"))
                title = meta.get("title") or item.stem.replace("-", " ")
                url_path = f"/docs/{rel.with_suffix('.html').as_posix()}"
                html_doc = (
                    f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
                    f"<meta name='viewport' content='width=device-width, initial-scale=1'>"
                    f"<title>{html.escape(title)} — zk0</title>"
                    f"<meta name='description' content='{html.escape(SITE_DEFAULTS['description'])}'>"
                    f"<link rel='canonical' href='{SITE_DEFAULTS['url']}{url_path}'>"
                    f"<meta property='og:title' content='{html.escape(title)}'>"
                    f"<meta property='og:description' content='{html.escape(SITE_DEFAULTS['description'])}'>"
                    f"<meta property='og:url' content='{SITE_DEFAULTS['url']}{url_path}'>"
                    f"<meta property='og:image' content='{SITE_DEFAULTS['url']}{SITE_DEFAULTS['og_image']}'>"
                    f"</head><body><main>{md_to_html_basic(body)}</main></body></html>"
                )
                target.with_suffix(".html").write_text(html_doc, encoding="utf-8")
            else:
                shutil.copy2(item, target)

    for extra in ("LICENSE", "CONTRIBUTING.md", "get-zk0bot.sh"):
        src = ROOT / extra
        if src.is_file():
            shutil.copy2(src, OUT / extra)
            if extra.endswith(".md"):
                meta, body = parse_front_matter(src.read_text(encoding="utf-8"))
                (OUT / src.with_suffix(".html").name).write_text(
                    f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
                    f"<title>{extra} — zk0</title>"
                    f"<meta name='description' content='{html.escape(SITE_DEFAULTS['description'])}'>"
                    f"<link rel='canonical' href='{SITE_DEFAULTS['url']}/{src.with_suffix('.html').name}'>"
                    f"<meta property='og:title' content='{extra}'>"
                    f"<meta property='og:description' content='{html.escape(SITE_DEFAULTS['description'])}'>"
                    f"<meta property='og:url' content='{SITE_DEFAULTS['url']}/{src.with_suffix('.html').name}'>"
                    f"<meta property='og:image' content='{SITE_DEFAULTS['url']}{SITE_DEFAULTS['og_image']}'>"
                    f"</head><body><main>{md_to_html_basic(body)}</main></body></html>",
                    encoding="utf-8",
                )

    # Render all Markdown pages in website/ (including archive/)
    for md_path in sorted(WEBSITE.rglob("*.md")):
        if any(p.startswith("_") for p in md_path.relative_to(WEBSITE).parts):
            continue
        meta, body = parse_front_matter(md_path.read_text(encoding="utf-8"))
        layout = meta.get("layout", "custom")
        permalink = meta.get("permalink", "")
        if permalink == "/":
            rel_out = Path("index.html")
            page_url = "/"
        elif permalink.endswith("/"):
            rel_out = Path(permalink.lstrip("/")) / "index.html"
            page_url = permalink
        elif permalink:
            rel_out = Path(permalink.lstrip("/"))
            page_url = permalink
        else:
            rel_out = md_path.relative_to(WEBSITE).with_suffix(".html")
            page_url = "/" + rel_out.as_posix()

        page_ctx = dict(meta)
        page_ctx["url"] = page_url
        rendered_body = md_to_html_basic(body) if layout != "home" else body

        layout_file = WEBSITE / "_layouts" / f"{layout}.html"
        if layout == "home" and layout_file.is_file():
            html_out = render_liquid(layout_file.read_text(encoding="utf-8"), page_ctx, rendered_body)
        else:
            title = page_ctx.get("title") or SITE_DEFAULTS["title"]
            desc = page_ctx.get("description") or SITE_DEFAULTS["description"]
            og_img = page_ctx.get("og_image") or SITE_DEFAULTS["og_image"]
            html_out = (
                f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
                f"<meta name='viewport' content='width=device-width, initial-scale=1'>"
                f"<title>{html.escape(title)}</title>"
                f"<meta name='description' content='{html.escape(desc)}'>"
                f"<link rel='canonical' href='{SITE_DEFAULTS['url']}{page_url}'>"
                f"<meta property='og:title' content='{html.escape(title)}'>"
                f"<meta property='og:description' content='{html.escape(desc)}'>"
                f"<meta property='og:url' content='{SITE_DEFAULTS['url']}{page_url}'>"
                f"<meta property='og:image' content='{SITE_DEFAULTS['url']}{og_img}'>"
                f"</head><body><main>{rendered_body}</main></body></html>"
            )

        out_file = OUT / rel_out
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(html_out, encoding="utf-8")

    # Ensure minimal sitemap.xml exists so internal link check matches Jekyll sitemap plugin
    sitemap = OUT / "sitemap.xml"
    if not sitemap.exists():
        sitemap.write_text(
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
            '  <url><loc>https://zk0.bot/</loc></url>\n'
            "</urlset>\n",
            encoding="utf-8",
        )

    print(f"STATIC_BUILD_OK out={OUT} index_bytes={(OUT / 'index.html').stat().st_size}")
    return 0


if __name__ == "__main__":
    sys.exit(build())
