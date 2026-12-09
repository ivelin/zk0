#!/usr/bin/env python3
"""Check that every relative markdown link in the playbook resolves.

Scans every ``*.md`` file under the playbook root (the parent of this
tool's directory, so a copied tree works unchanged), extracts inline
markdown links ``[text](target)`` — including image links — and
verifies each relative target.

Ignored targets: absolute URLs (``http://``, ``https://``), ``mailto:``
links, and pure in-page anchors (``#section``). For the rest, any
``#fragment`` suffix is stripped, the target is URL-decoded and
resolved relative to the directory of the linking file, and the
result must exist on disk (a file or a directory).

Every broken target is reported with its file and line number. Exits
0 when no broken target exists, 1 otherwise. Standard library only.
"""
import os
import re
import sys
from urllib.parse import unquote

PLAYBOOK_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
IGNORED_PREFIXES = ("http://", "https://", "mailto:", "#")


def iter_markdown_files():
    for dirpath, dirnames, filenames in os.walk(PLAYBOOK_ROOT):
        dirnames.sort()
        for name in sorted(filenames):
            if name.endswith(".md"):
                yield os.path.join(dirpath, name)


def main():
    broken = []
    links_checked = 0
    for path in iter_markdown_files():
        with open(path, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
        for lineno, line in enumerate(lines, start=1):
            for match in LINK_RE.finditer(line):
                target = match.group(1).strip()
                # A target may carry an optional "title" after a space;
                # the destination is the first token, possibly <wrapped>.
                if target.startswith("<") and ">" in target:
                    target = target[1:target.index(">")]
                else:
                    target = target.split()[0] if target.split() else ""
                if not target or target.startswith(IGNORED_PREFIXES):
                    continue
                target = target.split("#", 1)[0]
                if not target:
                    continue
                links_checked += 1
                resolved = os.path.normpath(
                    os.path.join(os.path.dirname(path), unquote(target)))
                if not os.path.exists(resolved):
                    broken.append("%s:%d: broken link target %r"
                                  % (os.path.relpath(path, PLAYBOOK_ROOT),
                                     lineno, match.group(1).strip()))
    if broken:
        print("check_links: %d broken link(s):" % len(broken))
        for item in broken:
            print("  - " + item)
        return 1
    print("check_links: OK — %d relative link(s) checked, none broken"
          % links_checked)
    return 0


if __name__ == "__main__":
    sys.exit(main())
