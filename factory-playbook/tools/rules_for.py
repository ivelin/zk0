#!/usr/bin/env python3
"""Delivery tool: print the rules in force for one scope.

Run from the repository root:

    python3 factory-playbook/tools/rules_for.py <scope>
    python3 factory-playbook/tools/rules_for.py --list-scopes

Prints one line per rule whose scope includes <scope>, whose state is
ruled or beyond, and which is not superseded:

    <operative sentence> [<id> - state: <state>]

When nothing matches, prints an explicit empty result:

    NO RULES IN FORCE for scope <scope>

followed by the current git commit short hash when one is available.
Emptiness is a visible, auditable fact, never silence.

With ``--list-scopes``, prints every scope currently in force sorted
alphabetically with its active rule count. Standard library only.
"""
import subprocess
import sys

from _rule_lib import PLAYBOOK_ROOT, REPO_ROOT, STATE_RANK, load_rules


def git_commit_short_hash():
    """Return the current git commit short hash, or None if unavailable."""
    for root in (REPO_ROOT, PLAYBOOK_ROOT):
        try:
            out = subprocess.run(
                ["git", "-C", root, "rev-parse", "--short", "HEAD"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            value = out.stdout.strip()
            if out.returncode == 0 and value:
                return value
        except Exception:
            continue
    return None


def active_rules(rules):
    """Yield rule frontmatters whose state is ruled or beyond (not superseded)."""
    for _, fm in rules:
        state = fm.get("state", "")
        if state == "superseded" or state not in STATE_RANK:
            continue
        if STATE_RANK[state] < STATE_RANK["ruled"]:
            continue
        yield fm


def list_scopes(rules):
    counts = {}
    for fm in active_rules(rules):
        for sc in fm.get("scope") or []:
            counts[sc] = counts.get(sc, 0) + 1
    if not counts:
        print("NO SCOPES IN FORCE")
        return 0
    for sc in sorted(counts):
        print("%s (%d)" % (sc, counts[sc]))
    return 0


def main(argv):
    if len(argv) != 2:
        print(
            "usage: rules_for.py <scope> | --list-scopes",
            file=sys.stderr,
        )
        return 2
    arg = argv[1]
    rules, errors = load_rules()
    for path, err in errors:
        print("warning: %s: %s" % (path, err), file=sys.stderr)

    if arg == "--list-scopes":
        return list_scopes(rules)

    scope = arg
    matched = [
        fm for fm in active_rules(rules) if scope in (fm.get("scope") or [])
    ]
    if not matched:
        commit = git_commit_short_hash()
        if commit:
            print("NO RULES IN FORCE for scope %s (commit %s)" % (scope, commit))
        else:
            print("NO RULES IN FORCE for scope %s" % scope)
        print("hint: run with --list-scopes to see valid scopes.", file=sys.stderr)
        return 0
    for fm in matched:
        print("%s [%s - state: %s]" % (fm["operative"], fm["id"], fm["state"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
