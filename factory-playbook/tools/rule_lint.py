#!/usr/bin/env python3
"""Validate every rule file in the factory playbook against the rule format.

Run from the repository root:

    python3 factory-playbook/tools/rule_lint.py

Rule files are any ``*.md`` files under a ``rules/`` directory anywhere
inside the playbook (for example ``floors/<floor>/rules/<ID>.md``).

Checks, per rule file:
  - frontmatter parses and every required field is present and non-empty
  - kind / state / source are legal values
  - scope is an inline list ``[a, b, c]``
  - state is ruled or beyond -> source_ref is a real citation
    (present, and not the literal string ``none``)
  - state is implemented or beyond -> implementation is present and is
    a path that exists, resolved relative to the repository root
  - state is superseded -> successor is present and names another
    rule id present in the playbook
  - operative is present (covered by the required-field check)

Exits 0 when every rule file is valid, 1 on any violation, listing
every violation found. Standard library only.
"""
import os
import sys

# The playbook root is the parent of this tool's directory; the
# repository root is the parent of the playbook root. Implementation
# paths in rule files are relative to the repository root.
PLAYBOOK_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(PLAYBOOK_ROOT)

STATES = ["proposed", "ruled", "implemented", "verified-standing", "superseded"]
STATE_RANK = {"proposed": 0, "ruled": 1, "implemented": 2, "verified-standing": 3}
SOURCES = ["founder-ruling", "measurement", "agent-inference"]
KINDS = ["ruling", "outcome-policy", "procedure", "contract", "waiver"]
REQUIRED_FIELDS = ["id", "kind", "state", "source", "source_ref",
                   "scope", "owner", "implementation", "operative"]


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


def list_rule_files():
    """Return every ``*.md`` file under any ``rules/`` directory in the playbook."""
    found = []
    for dirpath, dirnames, filenames in os.walk(PLAYBOOK_ROOT):
        dirnames.sort()
        if os.path.basename(dirpath) != "rules":
            continue
        for name in sorted(filenames):
            if name.endswith(".md"):
                found.append(os.path.join(dirpath, name))
    return sorted(found)


def load_rules():
    """Return (list of (path, frontmatter), list of (path, error))."""
    rules, errors = [], []
    for path in list_rule_files():
        fm, err = parse_rule_file(path)
        if err:
            errors.append((path, err))
        else:
            rules.append((path, fm))
    return rules, errors


def display_name(path):
    return os.path.relpath(path, PLAYBOOK_ROOT)


def main():
    rules, parse_errors = load_rules()
    problems = []

    for path, err in parse_errors:
        problems.append("%s: %s" % (display_name(path), err))

    known_ids = {fm.get("id") for _, fm in rules}

    for path, fm in rules:
        name = display_name(path)
        for field in REQUIRED_FIELDS:
            value = fm.get(field)
            if value is None or value == "" or value == []:
                problems.append("%s: required field '%s' is missing or empty"
                                % (name, field))
        if fm.get("kind") not in KINDS:
            problems.append("%s: illegal kind '%s' (legal: %s)"
                            % (name, fm.get("kind"), ", ".join(KINDS)))
        state = fm.get("state")
        if state not in STATES:
            problems.append("%s: illegal state '%s' (legal: %s)"
                            % (name, state, ", ".join(STATES)))
            continue
        if fm.get("source") not in SOURCES:
            problems.append("%s: illegal source '%s' (legal: %s)"
                            % (name, fm.get("source"), ", ".join(SOURCES)))
        if not isinstance(fm.get("scope"), list):
            problems.append("%s: scope must be an inline list [a, b, c]" % name)
        if state in STATE_RANK and STATE_RANK[state] >= STATE_RANK["ruled"]:
            ref = (fm.get("source_ref") or "").strip()
            if not ref or ref.lower() == "none":
                problems.append(
                    "%s: state '%s' requires a source_ref citation" % (name, state))
        if state in STATE_RANK and STATE_RANK[state] >= STATE_RANK["implemented"]:
            impl = (fm.get("implementation") or "").strip()
            if not impl or impl.lower() == "none":
                problems.append(
                    "%s: state '%s' requires an implementation path" % (name, state))
            elif not os.path.exists(os.path.join(REPO_ROOT, impl)):
                problems.append(
                    "%s: implementation path does not exist: %s" % (name, impl))
        if state == "superseded":
            succ = (fm.get("successor") or "").strip()
            if not succ or succ.lower() == "none":
                problems.append("%s: superseded rule requires a successor" % name)
            elif succ not in known_ids:
                problems.append(
                    "%s: successor '%s' is not a rule in this playbook" % (name, succ))

    if problems:
        print("rule_lint: %d violation(s):" % len(problems))
        for problem in problems:
            print("  - " + problem)
        return 1
    print("rule_lint: OK - %d rule file(s) valid" % len(rules))
    return 0


if __name__ == "__main__":
    sys.exit(main())
