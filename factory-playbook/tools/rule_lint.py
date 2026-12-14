#!/usr/bin/env python3
"""Validate every rule file in the factory playbook against the rule format.

Run from the repository root:

    python3 factory-playbook/tools/rule_lint.py

Rule files are any ``*.md`` files under a ``rules/`` directory anywhere
inside the playbook (for example ``floors/<floor>/rules/<ID>.md``).

Checks, per rule file:
  - frontmatter parses and every required field is present and non-empty
  - no unknown frontmatter fields outside the rule schema
  - id is UPPER-CASE-HYPHENATED, unique across the playbook, and matches
    the filename stem
  - kind / state / source are legal values
  - scope is an inline list ``[a, b, c]`` of non-empty kebab-case tokens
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

from _rule_lib import (
    ALLOWED_FIELDS,
    ID_RE,
    KINDS,
    PLAYBOOK_ROOT,
    REPO_ROOT,
    REQUIRED_FIELDS,
    SCOPE_RE,
    SOURCES,
    STATE_RANK,
    STATES,
    load_rules,
)


def display_name(path):
    return os.path.relpath(path, PLAYBOOK_ROOT)


def main():
    rules, parse_errors = load_rules()
    problems = []

    for path, err in parse_errors:
        problems.append("%s: %s" % (display_name(path), err))

    seen_ids = {}
    known_ids = {fm.get("id") for _, fm in rules if fm.get("id")}

    for path, fm in rules:
        name = display_name(path)
        for field in REQUIRED_FIELDS:
            value = fm.get(field)
            if value is None or value == "" or value == []:
                problems.append(
                    "%s: required field '%s' is missing or empty" % (name, field)
                )

        unknown = sorted(set(fm) - ALLOWED_FIELDS)
        if unknown:
            problems.append(
                "%s: unknown frontmatter field(s): %s" % (name, ", ".join(unknown))
            )

        rid = (fm.get("id") or "").strip()
        if rid:
            if not ID_RE.match(rid):
                problems.append(
                    "%s: id '%s' must be UPPER-CASE-HYPHENATED" % (name, rid)
                )
            stem = os.path.splitext(os.path.basename(path))[0]
            if stem != rid:
                problems.append(
                    "%s: filename stem '%s' does not match id '%s'"
                    % (name, stem, rid)
                )
            if rid in seen_ids:
                problems.append(
                    "%s: duplicate rule id '%s' (already defined in %s)"
                    % (name, rid, seen_ids[rid])
                )
            else:
                seen_ids[rid] = name

        if fm.get("kind") not in KINDS:
            problems.append(
                "%s: illegal kind '%s' (legal: %s)"
                % (name, fm.get("kind"), ", ".join(KINDS))
            )
        state = fm.get("state")
        if state not in STATES:
            problems.append(
                "%s: illegal state '%s' (legal: %s)"
                % (name, state, ", ".join(STATES))
            )
            continue
        if fm.get("source") not in SOURCES:
            problems.append(
                "%s: illegal source '%s' (legal: %s)"
                % (name, fm.get("source"), ", ".join(SOURCES))
            )
        scopes = fm.get("scope")
        if not isinstance(scopes, list):
            problems.append("%s: scope must be an inline list [a, b, c]" % name)
        else:
            for item in scopes:
                if not item or not SCOPE_RE.match(item):
                    problems.append(
                        "%s: scope entry %r must be non-empty lowercase kebab-case"
                        % (name, item)
                    )
        if state in STATE_RANK and STATE_RANK[state] >= STATE_RANK["ruled"]:
            ref = (fm.get("source_ref") or "").strip()
            if not ref or ref.lower() == "none":
                problems.append(
                    "%s: state '%s' requires a source_ref citation" % (name, state)
                )
        if state in STATE_RANK and STATE_RANK[state] >= STATE_RANK["implemented"]:
            impl = (fm.get("implementation") or "").strip()
            if not impl or impl.lower() == "none":
                problems.append(
                    "%s: state '%s' requires an implementation path" % (name, state)
                )
            elif not os.path.exists(os.path.join(REPO_ROOT, impl)):
                problems.append(
                    "%s: implementation path does not exist: %s" % (name, impl)
                )
        if state == "superseded":
            succ = (fm.get("successor") or "").strip()
            if not succ or succ.lower() == "none":
                problems.append("%s: superseded rule requires a successor" % name)
            elif succ not in known_ids:
                problems.append(
                    "%s: successor '%s' is not a rule in this playbook" % (name, succ)
                )

    if problems:
        print("rule_lint: %d violation(s):" % len(problems))
        for problem in problems:
            print("  - " + problem)
        return 1
    print("rule_lint: OK - %d rule file(s) valid" % len(rules))
    return 0


if __name__ == "__main__":
    sys.exit(main())
