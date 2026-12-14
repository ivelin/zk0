#!/usr/bin/env python3
"""Validate loop blueprints, loops/README.md index, and HANDOVER_REGISTER.md.

Run from the repository root:

    python3 factory-playbook/tools/loop_lint.py

Checks:
  - every loop blueprint in ``loops/`` (excluding ``README.md`` and
    ``HANDOVER_REGISTER.md``) contains all 9 required ``## `` sections
    defined in ``templates/loop-blueprint-template.md``
  - every loop blueprint file is listed in ``loops/README.md``'s
    blueprint index table, and every listed file exists on disk
  - every ``State`` value in ``loops/HANDOVER_REGISTER.md``'s register
    table is defined in its ``## State key`` section

Exits 0 when all checks pass, 1 otherwise. Standard library only.
"""
import os
import re
import sys

PLAYBOOK_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOOPS_DIR = os.path.join(PLAYBOOK_ROOT, "loops")
NON_BLUEPRINT_FILES = {"README.md", "HANDOVER_REGISTER.md"}

REQUIRED_HEADINGS = [
    "purpose",
    "trigger and cadence",
    "inputs",
    "state it persists (and where)",
    "checkpoint and resume procedure",
    "sandbox bounds",
    "quality gate",
    "escalation exits",
    "records it writes",
]

HEADING_RE = re.compile(r"^##\s+(.*\S)\s*$")
STATE_KEY_RE = re.compile(r"^-\s+\*\*([^*]+)\*\*")


def extract_section_lines(lines, heading_name):
    """Return lines belonging to ``## <heading_name>`` up to the next ``## ``."""
    in_section = False
    out = []
    target = heading_name.lower()
    for line in lines:
        m = HEADING_RE.match(line)
        if m:
            title = m.group(1).strip().lower()
            if in_section:
                break
            if title == target:
                in_section = True
            continue
        if in_section:
            out.append(line)
    return out


def check_blueprints(problems):
    files = sorted(
        name
        for name in os.listdir(LOOPS_DIR)
        if name.endswith(".md") and name not in NON_BLUEPRINT_FILES
    )
    for name in files:
        path = os.path.join(LOOPS_DIR, name)
        with open(path, encoding="utf-8") as fh:
            lines = fh.read().splitlines()
        headings = {
            m.group(1).strip().lower()
            for line in lines
            if (m := HEADING_RE.match(line))
        }
        missing = [req for req in REQUIRED_HEADINGS if req not in headings]
        if missing:
            problems.append(
                "loops/%s: missing required section(s): %s"
                % (name, ", ".join(missing))
            )
    return set(files)


def check_loops_readme(actual_files, problems):
    readme_path = os.path.join(LOOPS_DIR, "README.md")
    with open(readme_path, encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    section = extract_section_lines(lines, "The blueprints in this directory")
    listed = set()
    for line in section:
        s = line.strip()
        if not s.startswith("|") or s.startswith("|---") or s.startswith("| Blueprint"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if not cells:
            continue
        fname = cells[0].strip("`").strip()
        if fname.endswith(".md"):
            listed.add(fname)

    for fname in sorted(actual_files - listed):
        problems.append(
            "loops/README.md: blueprint not listed in index table: %s" % fname
        )
    for fname in sorted(listed - actual_files):
        problems.append(
            "loops/README.md: index table lists missing blueprint: %s" % fname
        )


def check_handover_register(problems):
    reg_path = os.path.join(LOOPS_DIR, "HANDOVER_REGISTER.md")
    with open(reg_path, encoding="utf-8") as fh:
        lines = fh.read().splitlines()

    key_lines = extract_section_lines(lines, "State key")
    defined_states = set()
    for line in key_lines:
        m = STATE_KEY_RE.match(line.strip())
        if m:
            defined_states.add(m.group(1).strip())

    reg_lines = extract_section_lines(lines, "The register")
    for idx, line in enumerate(reg_lines, start=1):
        s = line.strip()
        if not s.startswith("|") or s.startswith("|---") or s.startswith("| Routine"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if len(cells) < 5:
            continue
        routine = cells[0]
        state = cells[4]
        if state not in defined_states:
            problems.append(
                "loops/HANDOVER_REGISTER.md: register row %r uses undefined state %r "
                "(defined: %s)" % (routine, state, sorted(defined_states))
            )


def main():
    problems = []
    actual_files = check_blueprints(problems)
    check_loops_readme(actual_files, problems)
    check_handover_register(problems)

    if problems:
        print("loop_lint: %d violation(s):" % len(problems))
        for problem in problems:
            print("  - " + problem)
        return 1
    print(
        "loop_lint: OK - %d loop blueprint(s), README index, and handover register valid"
        % len(actual_files)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
