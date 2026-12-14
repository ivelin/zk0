#!/usr/bin/env python3
"""Verify the playbook README's tree map against the actual tree.

The README (``factory-playbook/README.md``) carries a "## The tree"
section whose fenced code block maps the playbook. This check holds
that map honest in both directions:

  (i) Existence — every path named in the tree block exists on disk.

  (ii) Accounting — every file actually in the tree is accounted for
       by the block. A file is accounted for when either
         - its own path is named in the block, or
         - an ancestor directory of the file is named in the block
           AND that directory's block line carries a descriptive
           comment (the text after "—"). A commented directory line
           describes the directory's contents collectively instead of
           enumerating them: in this playbook, the ``floors/`` line
           describes every floor pack collectively, and each ``rules/``
           directory line describes that directory's rule files
           collectively. A directory line with no comment enumerates
           its children individually, so every child must be named.

Paths in the block are relative to the repository root (the parent of
the playbook root); the playbook root is the parent of this tool's
directory, so a copied tree works unchanged. Exits 0 when the map and
the tree agree, 1 listing every disagreement otherwise. Standard
library only.
"""
import os
import sys

PLAYBOOK_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(PLAYBOOK_ROOT)
README = os.path.join(PLAYBOOK_ROOT, "README.md")

UNITS = ("│   ", "    ", "├── ", "└── ")


def parse_tree_block(lines):
    """Return (named, collective) from the README's tree block.

    named: dict repo-relative path -> is_directory
    collective: set of repo-relative directory paths whose block line
    carries a comment (contents described collectively).
    """
    in_section = False
    in_block = False
    block_lines = []
    for line in lines:
        if line.strip() == "## The tree":
            in_section = True
            continue
        if in_section and line.startswith("## "):
            break
        if in_section and line.strip() == "```":
            if in_block:
                break
            in_block = True
            continue
        if in_block:
            block_lines.append(line)
    if not block_lines:
        return None, None

    named = {}
    collective = set()
    dir_stack = {}
    for raw in block_lines:
        if not raw.strip():
            continue
        level = 0
        rest = raw
        while True:
            for unit in UNITS:
                if rest.startswith(unit):
                    level += 1
                    rest = rest[len(unit):]
                    break
            else:
                break
        if not rest.split():
            continue
        name = rest.split()[0]
        has_comment = "—" in rest
        is_dir = name.endswith("/")
        clean = name.rstrip("/")
        parts = [dir_stack[i] for i in range(level) if i in dir_stack]
        full = "/".join(parts + [clean])
        named[full] = is_dir
        if is_dir:
            dir_stack[level] = clean
            for deeper in [k for k in dir_stack if k > level]:
                del dir_stack[deeper]
            if has_comment:
                collective.add(full)
    return named, collective


def main():
    try:
        with open(README, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
    except OSError as exc:
        print("check_readme_tree: cannot read %s: %s" % (README, exc))
        return 1
    named, collective = parse_tree_block(lines)
    if named is None:
        print("check_readme_tree: FAIL — README.md has no '## The tree' "
              "code block to check against")
        return 1

    problems = []

    for path in sorted(named):
        if not os.path.exists(os.path.join(REPO_ROOT, path)):
            problems.append("tree block names a path that does not "
                            "exist: %s" % path)

    accounted = 0
    for dirpath, dirnames, filenames in os.walk(PLAYBOOK_ROOT):
        dirnames[:] = [d for d in sorted(dirnames) if d != "__pycache__"]
        for name in sorted(filenames):
            full = os.path.relpath(os.path.join(dirpath, name), REPO_ROOT)
            full = full.replace(os.sep, "/")
            if full in named:
                accounted += 1
                continue
            parts = full.split("/")
            ancestors = ["/".join(parts[:i])
                         for i in range(1, len(parts))]
            if any(a in collective for a in ancestors):
                accounted += 1
                continue
            problems.append("file is not accounted for by the tree "
                            "block: %s" % full)

    if problems:
        print("check_readme_tree: %d disagreement(s):" % len(problems))
        for problem in problems:
            print("  - " + problem)
        return 1
    print("check_readme_tree: OK — %d named path(s) exist, %d file(s) "
          "accounted for" % (len(named), accounted))
    return 0


if __name__ == "__main__":
    sys.exit(main())
