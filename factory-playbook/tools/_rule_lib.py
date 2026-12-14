#!/usr/bin/env python3
"""Shared constants and parser helpers for factory-playbook rule tools.

Standard library only. All paths resolve relative to this module's
location so a copied playbook tree works unchanged.
"""
import os
import re

PLAYBOOK_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(PLAYBOOK_ROOT)

STATES = ["proposed", "ruled", "implemented", "verified-standing", "superseded"]
STATE_RANK = {"proposed": 0, "ruled": 1, "implemented": 2, "verified-standing": 3}
SOURCES = ["founder-ruling", "measurement", "agent-inference"]
KINDS = ["ruling", "outcome-policy", "procedure", "contract", "waiver"]
REQUIRED_FIELDS = [
    "id",
    "kind",
    "state",
    "source",
    "source_ref",
    "scope",
    "owner",
    "implementation",
    "operative",
]
OPTIONAL_FIELDS = ["successor"]
ALLOWED_FIELDS = set(REQUIRED_FIELDS) | set(OPTIONAL_FIELDS)

ID_RE = re.compile(r"^[A-Z0-9]+(?:-[A-Z0-9]+)*$")
SCOPE_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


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


def list_rule_files(playbook_root=PLAYBOOK_ROOT):
    """Return every ``*.md`` file under any ``rules/`` directory in the playbook."""
    found = []
    for dirpath, dirnames, filenames in os.walk(playbook_root):
        dirnames.sort()
        if os.path.basename(dirpath) != "rules":
            continue
        for name in sorted(filenames):
            if name.endswith(".md"):
                found.append(os.path.join(dirpath, name))
    return sorted(found)


def load_rules(playbook_root=PLAYBOOK_ROOT):
    """Return (list of (path, frontmatter), list of (path, error))."""
    rules, errors = [], []
    for path in list_rule_files(playbook_root):
        fm, err = parse_rule_file(path)
        if err:
            errors.append((path, err))
        else:
            rules.append((path, fm))
    return rules, errors
