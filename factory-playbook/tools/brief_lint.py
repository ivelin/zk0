#!/usr/bin/env python3
"""Gate a brief's constraints against the rules published in this playbook.

This implements the playbook rule CONSTRAINT-PROVENANCE for any brief
that follows the constraints-section convention.

Usage:

    brief_lint.py <file-or-dir> [...]
    brief_lint.py --self-test

Each argument is a markdown brief file or a directory. A file passed
explicitly is always linted, and fails closed when it has no
Constraints section. For a directory, every ``*.md`` file under it
(recursively, skipping ``fixtures/`` directories) that contains a
Constraints section is linted, and the report states how many files
were checked; files without a Constraints section are not briefs and
are skipped.

Convention: a brief carries a constraints section — a markdown
heading whose text is exactly "Constraints" (any level,
case-insensitive). Inside that section, every bullet line (`- ...` or
`* ...`) outside fenced code blocks is one constraint. Each constraint
must carry its provenance on its face, in exactly one of two forms:

  (a) a citation `[rule: <ID>]` naming a rule IN THIS PLAYBOOK whose
      source is founder-ruling and whose state is ruled or beyond
      (not superseded), or
  (b) the literal label `writer's caution` (matched case-insensitively).

Any other constraint line (including a line carrying both forms) is a
violation: it is printed with its line number and the reason, and the
lint exits 1. A brief with no Constraints section fails closed (exit 1)
— an uncheckable brief does not dispatch. Prose lines inside the
section are not constraints; constraints stated as prose are outside
this lint's contract, which is why briefs put every constraint in a
bullet.

With ``--self-test``, runs the fixture suite under
``tools/fixtures/brief_lint/``.

The tool is self-contained (standard library only) and resolves rule
citations against the playbook tree it lives in: the playbook root is
the parent of this tool's directory, so a copied tree works unchanged.

Exit codes: 0 = pass, 1 = violations / missing section, 2 = usage or
unreadable input.
"""
import os
import re
import sys

from _rule_lib import PLAYBOOK_ROOT, STATE_RANK, load_rules

CITATION_RE = re.compile(r"\[rule:\s*([A-Za-z0-9][A-Za-z0-9\-]*)\s*\]")
CAUTION_RE = re.compile(r"writer's caution", re.IGNORECASE)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
BULLET_RE = re.compile(r"^\s*[-*]\s+(.*\S)\s*$")
FENCE_RE = re.compile(r"^\s*(```|~~~)")


def load_playbook_rules():
    """Return (dict id -> frontmatter, list of (path, error))."""
    rules, errors = load_rules(PLAYBOOK_ROOT)
    by_id = {}
    for _, fm in rules:
        if fm.get("id"):
            by_id[fm["id"]] = fm
    return by_id, errors


def find_constraints(lines):
    """Return [(lineno, text)] for each constraint bullet in the section.

    Skips fenced code blocks so example snippets are never misparsed as
    headings or constraints. Returns None when the brief has no
    Constraints section at all.
    """
    in_section = False
    section_level = None
    in_fence = False
    fence_marker = None
    found = False
    constraints = []
    for idx, line in enumerate(lines):
        fence = FENCE_RE.match(line)
        if fence:
            marker = fence.group(1)
            if not in_fence:
                in_fence = True
                fence_marker = marker
            elif marker == fence_marker:
                in_fence = False
                fence_marker = None
            continue
        if in_fence:
            continue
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
        has_caution = bool(CAUTION_RE.search(text))
        if citations and has_caution:
            problems.append(
                "line %d: constraint carries both a [rule: <ID>] citation "
                "and \"writer's caution\" — must use exactly one form"
                % lineno
            )
            continue
        if citations:
            for rid in citations:
                fm = by_id.get(rid)
                if fm is None:
                    problems.append(
                        "line %d: citation [rule: %s] does not resolve to "
                        "any rule in this playbook" % (lineno, rid)
                    )
                elif fm.get("source") != "founder-ruling":
                    problems.append(
                        "line %d: cited rule %s has source '%s', not "
                        "founder-ruling — it cannot carry a brief constraint"
                        % (lineno, rid, fm.get("source"))
                    )
                elif (
                    fm.get("state") == "superseded"
                    or fm.get("state") not in STATE_RANK
                    or STATE_RANK[fm["state"]] < STATE_RANK["ruled"]
                ):
                    problems.append(
                        "line %d: cited rule %s is at state '%s' — only a "
                        "rule at ruled or beyond can carry a brief constraint"
                        % (lineno, rid, fm.get("state"))
                    )
            continue
        if has_caution:
            continue
        problems.append(
            "line %d: constraint carries neither a [rule: <ID>] citation "
            "to a founder ruling nor the label \"writer's caution\": %s"
            % (lineno, text)
        )
    return True, problems


def lint_explicit_file(path, by_id):
    """Lint a file explicitly supplied as a brief; fail closed if no Constraints section."""
    try:
        with open(path, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
    except OSError as exc:
        return ["cannot read %s: %s" % (path, exc)]
    if find_constraints(lines) is None:
        return [
            "%s has no '## Constraints' section; an uncheckable brief does not dispatch."
            % path
        ]
    _, problems = lint_file(path, by_id)
    return problems


def run_self_test(by_id):
    fixtures = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "brief_lint")
    cases = [
        ("pass_valid.md", True),
        ("fail_missing_section.md", False),
        ("fail_uncited.md", False),
        ("fail_unknown_rule.md", False),
        ("fail_non_founder_rule.md", False),
        ("fail_both_citation_and_caution.md", False),
    ]
    failures = 0
    for name, should_pass in cases:
        path = os.path.join(fixtures, name)
        if not os.path.isfile(path):
            print("SELF-TEST MISSING FIXTURE: %s" % path, file=sys.stderr)
            failures += 1
            continue
        problems = lint_explicit_file(path, by_id)
        ok = len(problems) == 0
        if ok != should_pass:
            print(
                "SELF-TEST FAIL %s: expected pass=%s, problems=%r"
                % (name, should_pass, problems),
                file=sys.stderr,
            )
            failures += 1
        else:
            print("SELF-TEST OK %s" % name)
    if failures:
        print("brief_lint self-test: %d failure(s)" % failures, file=sys.stderr)
        return 1
    print("brief_lint self-test: ALL PASS")
    return 0


def collect_targets(argv):
    """Expand files and directories into (explicit files, dir files)."""
    explicit, from_dirs = [], []
    for arg in argv:
        if os.path.isdir(arg):
            for dirpath, dirnames, filenames in os.walk(arg):
                dirnames[:] = [d for d in sorted(dirnames) if d != "fixtures"]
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
        print(
            "usage: brief_lint.py <file-or-dir> [...] | --self-test",
            file=sys.stderr,
        )
        return 2

    by_id, parse_errors = load_playbook_rules()
    for rpath, perr in parse_errors:
        print(
            "brief_lint: warning: playbook rule %s does not parse: %s"
            % (rpath, perr),
            file=sys.stderr,
        )

    if len(argv) == 2 and argv[1] == "--self-test":
        return run_self_test(by_id)

    targets, err = collect_targets(argv[1:])
    if err:
        print("brief_lint: %s" % err, file=sys.stderr)
        return 2
    explicit, from_dirs = targets

    checked = 0
    failures = 0

    for path in explicit:
        try:
            with open(path, encoding="utf-8") as fh:
                lines = fh.read().splitlines()
        except OSError as exc:
            print("brief_lint: cannot read %s: %s" % (path, exc), file=sys.stderr)
            return 2
        if find_constraints(lines) is None:
            print(
                "brief_lint: FAIL — %s has no '## Constraints' section; "
                "an uncheckable brief does not dispatch." % path
            )
            failures += 1
            checked += 1
            continue
        _, problems = lint_file(path, by_id)
        checked += 1
        if problems:
            failures += 1
            print(
                "brief_lint: FAIL — %d violation(s) in %s:" % (len(problems), path)
            )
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
            print(
                "brief_lint: FAIL — %d violation(s) in %s:" % (len(problems), path)
            )
            for problem in problems:
                print("  - " + problem)
        else:
            print("brief_lint: OK — %s" % path)

    print("brief_lint: %d file(s) checked, %d failure(s)" % (checked, failures))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
