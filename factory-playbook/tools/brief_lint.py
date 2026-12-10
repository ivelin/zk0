#!/usr/bin/env python3
"""Gate a brief's constraints against the rules published in this playbook.

This implements the playbook rule CONSTRAINT-PROVENANCE for any brief
that follows the constraints-section convention.

Usage:

    brief_lint.py <file-or-dir> [...]

Each argument is a markdown brief file or a directory. A file passed
explicitly is always linted, and fails closed when it has no
Constraints section. For a directory, every ``*.md`` file under it
(recursively) that contains a Constraints section is linted, and the
report states how many files were checked; files without a
Constraints section are not briefs and are skipped.

Convention: a brief carries a constraints section — a markdown
heading whose text is exactly "Constraints" (any level,
case-insensitive). Inside that section, every bullet line (`- ...` or
`* ...`) is one constraint. Each constraint must carry its provenance
on its face, in exactly one of two forms:

  (a) a citation `[rule: <ID>]` naming a rule IN THIS PLAYBOOK whose
      source is founder-ruling and whose state is ruled or beyond
      (not superseded), or
  (b) the literal label `writer's caution` (matched case-insensitively).

Any other constraint line is a violation: it is printed with its line
number and the reason, and the lint exits 1. A brief with no
Constraints section fails closed (exit 1) — an uncheckable brief does
not dispatch. Prose lines inside the section are not constraints;
constraints stated as prose are outside this lint's contract, which is
why briefs put every constraint in a bullet.

The tool is self-contained (standard library only) and resolves rule
citations against the playbook tree it lives in: the playbook root is
the parent of this tool's directory, so a copied tree works unchanged.

Exit codes: 0 = pass, 1 = violations / missing section, 2 = usage or
unreadable input.
"""
import os
import re
import sys

PLAYBOOK_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

STATE_RANK = {"proposed": 0, "ruled": 1, "implemented": 2, "verified-standing": 3}

CITATION_RE = re.compile(r"\[rule:\s*([A-Za-z0-9][A-Za-z0-9\-]*)\s*\]")
CAUTION_RE = re.compile(r"writer's caution", re.IGNORECASE)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
BULLET_RE = re.compile(r"^\s*[-*]\s+(.*\S)\s*$")


def parse_rule_file(path):
    """Return (frontmatter dict, error string or None).

    The frontmatter is a deliberately small subset of YAML:
    ``key: value`` lines between ``---`` fences, where a value is
    either a plain scalar or an inline list ``[a, b, c]``.
    """
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None, "file does not start with a '---' frontmatter fence"
    fm = {}
    closed = False
    for line in lines[1:]:
        if line.strip() == "---":
            closed = True
            break
        if not line.strip():
            continue
        if ":" not in line:
            return None, "frontmatter line has no 'key: value' form: %r" % line
        key, _, value = line.partition(":")
        key = key.strip()
        value = value.strip()
        if value.startswith("[") and value.endswith("]"):
            inner = value[1:-1].strip()
            fm[key] = [v.strip() for v in inner.split(",")] if inner else []
        else:
            fm[key] = value
    if not closed:
        return None, "frontmatter fence is never closed"
    return fm, None


def load_playbook_rules():
    """Return (dict id -> frontmatter, list of (path, error))."""
    by_id, errors = {}, []
    for dirpath, dirnames, filenames in os.walk(PLAYBOOK_ROOT):
        dirnames.sort()
        if os.path.basename(dirpath) != "rules":
            continue
        for name in sorted(filenames):
            if not name.endswith(".md"):
                continue
            path = os.path.join(dirpath, name)
            fm, err = parse_rule_file(path)
            if err:
                errors.append((path, err))
            elif fm.get("id"):
                by_id[fm["id"]] = fm
    return by_id, errors


def find_constraints(lines):
    """Return [(lineno, text)] for each constraint bullet in the section.

    Returns None when the brief has no Constraints section at all.
    """
    in_section = False
    section_level = None
    found = False
    constraints = []
    for idx, line in enumerate(lines):
        heading = HEADING_RE.match(line)
        if heading:
            level = len(heading.group(1))
            title = heading.group(2).strip().rstrip("#").strip()
            if in_section and level <= section_level:
                in_section = False
            if title.lower() == "constraints":
                in_section = True
                found = True
                section_level = level
            continue
        if in_section:
            bullet = BULLET_RE.match(line)
            if bullet:
                constraints.append((idx + 1, bullet.group(1)))
    if not found:
        return None
    return constraints


def lint_file(path, by_id):
    """Return (checked: bool, problems: [str]). checked is False when
    the file has no Constraints section and was not required to."""
    try:
        with open(path, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
    except OSError as exc:
        return True, ["cannot read %s: %s" % (path, exc)]
    constraints = find_constraints(lines)
    if constraints is None:
        return False, []
    problems = []
    for lineno, text in constraints:
        citations = CITATION_RE.findall(text)
        if citations:
            for rid in citations:
                fm = by_id.get(rid)
                if fm is None:
                    problems.append(
                        "line %d: citation [rule: %s] does not resolve to "
                        "any rule in this playbook" % (lineno, rid))
                elif fm.get("source") != "founder-ruling":
                    problems.append(
                        "line %d: cited rule %s has source '%s', not "
                        "founder-ruling — it cannot carry a brief constraint"
                        % (lineno, rid, fm.get("source")))
                elif (fm.get("state") == "superseded"
                      or fm.get("state") not in STATE_RANK
                      or STATE_RANK[fm["state"]] < STATE_RANK["ruled"]):
                    problems.append(
                        "line %d: cited rule %s is at state '%s' — only a "
                        "rule at ruled or beyond can carry a brief constraint"
                        % (lineno, rid, fm.get("state")))
            continue
        if CAUTION_RE.search(text):
            continue
        problems.append(
            "line %d: constraint carries neither a [rule: <ID>] citation "
            "to a founder ruling nor the label \"writer's caution\": %s"
            % (lineno, text))
    return True, problems


def collect_targets(argv):
    """Expand files and directories into (explicit files, dir files)."""
    explicit, from_dirs = [], []
    for arg in argv:
        if os.path.isdir(arg):
            for dirpath, dirnames, filenames in os.walk(arg):
                dirnames.sort()
                for name in sorted(filenames):
                    if name.endswith(".md"):
                        from_dirs.append(os.path.join(dirpath, name))
        elif os.path.isfile(arg):
            explicit.append(arg)
        else:
            return None, "no such file or directory: %s" % arg
    return (explicit, from_dirs), None


def main(argv):
    if len(argv) < 2:
        print("usage: brief_lint.py <file-or-dir> [...]", file=sys.stderr)
        return 2
    targets, err = collect_targets(argv[1:])
    if err:
        print("brief_lint: %s" % err, file=sys.stderr)
        return 2
    explicit, from_dirs = targets

    by_id, parse_errors = load_playbook_rules()
    for rpath, perr in parse_errors:
        print("brief_lint: warning: playbook rule %s does not parse: %s"
              % (rpath, perr), file=sys.stderr)

    checked = 0
    failures = 0

    for path in explicit:
        try:
            with open(path, encoding="utf-8") as fh:
                lines = fh.read().splitlines()
        except OSError as exc:
            print("brief_lint: cannot read %s: %s" % (path, exc),
                  file=sys.stderr)
            return 2
        if find_constraints(lines) is None:
            print("brief_lint: FAIL — %s has no '## Constraints' section; "
                  "an uncheckable brief does not dispatch." % path)
            failures += 1
            checked += 1
            continue
        _, problems = lint_file(path, by_id)
        checked += 1
        if problems:
            failures += 1
            print("brief_lint: FAIL — %d violation(s) in %s:"
                  % (len(problems), path))
            for problem in problems:
                print("  - " + problem)
        else:
            print("brief_lint: OK — %s" % path)

    for path in from_dirs:
        was_checked, problems = lint_file(path, by_id)
        if not was_checked:
            continue
        checked += 1
        if problems:
            failures += 1
            print("brief_lint: FAIL — %d violation(s) in %s:"
                  % (len(problems), path))
            for problem in problems:
                print("  - " + problem)
        else:
            print("brief_lint: OK — %s" % path)

    print("brief_lint: %d file(s) checked, %d failure(s)" % (checked, failures))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
