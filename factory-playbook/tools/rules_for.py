#!/usr/bin/env python3
"""Delivery tool: print the rules in force for one scope.

Run from the repository root:

    python3 factory-playbook/tools/rules_for.py <scope>

Prints one line per rule whose scope includes <scope>, whose state is
ruled or beyond, and which is not superseded:

    <operative sentence> [<id> - state: <state>]

When nothing matches, prints an explicit empty result:

    NO RULES IN FORCE for scope <scope>

followed by the current git commit short hash when one is available.
Emptiness is a visible, auditable fact, never silence.

Standard library only.
"""
import os
import subprocess
import sys

# The playbook root is the parent of this tool's directory; the
# repository root is the parent of the playbook root.
PLAYBOOK_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(PLAYBOOK_ROOT)

STATE_RANK = {"proposed": 0, "ruled": 1, "implemented": 2, "verified-standing": 3}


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


def git_commit_short_hash():
    """Return the current git commit short hash, or None if unavailable."""
    for root in (REPO_ROOT, PLAYBOOK_ROOT):
        try:
            out = subprocess.run(
                ["git", "-C", root, "rev-parse", "--short", "HEAD"],
                capture_output=True, text=True, timeout=10)
            value = out.stdout.strip()
            if out.returncode == 0 and value:
                return value
        except Exception:
            continue
    return None


def main(argv):
    if len(argv) != 2:
        print("usage: rules_for.py <scope>", file=sys.stderr)
        return 2
    scope = argv[1]
    rules, errors = load_rules()
    for path, err in errors:
        print("warning: %s: %s" % (path, err), file=sys.stderr)
    matched = []
    for _, fm in rules:
        state = fm.get("state", "")
        if state == "superseded" or state not in STATE_RANK:
            continue
        if STATE_RANK[state] < STATE_RANK["ruled"]:
            continue
        scopes = fm.get("scope") or []
        if scope in scopes:
            matched.append(fm)
    if not matched:
        commit = git_commit_short_hash()
        if commit:
            print("NO RULES IN FORCE for scope %s (commit %s)" % (scope, commit))
        else:
            print("NO RULES IN FORCE for scope %s" % scope)
        return 0
    for fm in matched:
        print("%s [%s - state: %s]" % (fm["operative"], fm["id"], fm["state"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
