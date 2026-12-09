#!/usr/bin/env python3
"""Reconcile the SOP registry against the published factory playbook.

The registry (internal) is the growing source of record for a subset of
the factory's rules; the playbook (published, public) carries the same
rules in public-safe wording. This script proves the two have not
drifted apart for the rules they share.

Usage:

    reconcile_rules.py --registry PATH --playbook PATH

Each copy of this script supplies its own home as the default for its
own side: the copy in the registry's tools/ directory defaults
--registry to the registry root, and the copy in the playbook's
tools/ directory defaults --playbook to the playbook root. The other
side's path must always be given explicitly, so neither copy bakes in
a path to the other tree.

What is compared, per rule id:

  - presence on both sides
  - state (frontmatter scalar)
  - scope (frontmatter inline list, compared as a set)
  - operative (frontmatter scalar; the registry side is compared
    after the substitution table below, the playbook side as written)
  - a SHA-256 hash of the NORMATIVE BODY

NORMATIVE BODY — definition. The text after the closing frontmatter
fence, excluding any trailing section that begins with a line
``## Verification record`` (that section and everything after it is
record-keeping, not normative content). The substitution table below
is then applied to the registry side (body and operative); the
playbook side is hashed as written. Finally, on both sides, whitespace
is normalized: trailing spaces stripped from every line, runs of 3 or
more newlines collapsed to 2, and leading/trailing blank lines
trimmed.

SUBSTITUTION TABLE — exact-string replacements, applied to the
registry side in the order listed, converting internal wording to the
published public form. The playbook files carry the substituted text
verbatim. Five of the source strings (items 16, 18, 19, 20, 21)
contain a personal name, a private path, or an internal job name;
those are described in words below and assembled from fragments in
the code, so that this file — the identical file in the internal
registry and in the public playbook — never reproduces them.

  1. The CONSTRAINT-PROVENANCE implementation note that cited an
     internal build report and an internal machine name:
       "The\\ngate step lives in the brief templates' footer and the
        launcher procedure\\n(`templates/README.md`) — see
        BUILD_REPORT_SLICE2.md for why it is not yet\\nwired into the
        DGX job-launch path."
     -> "The\\ngate step lives in the brief templates' footer and the
        launcher procedure;\\nit is not yet wired into the job-launch
        path."
  2. "`tools/check_judge_capacity.sh`" (an internal script path)
     -> "the judge-capacity check
        (`factory/procedures/judge-capacity-check.md` in this
        playbook)" — the playbook's published procedure for the same
        check.
  3. "`tools/brief_lint.py`" (registry-relative tool path)
     -> "`factory-playbook/tools/brief_lint.py`" (repository-relative).
  4. "(Slice 2, 2026-12-09)" (an internal build-slice label)
     -> "(2026-12-09)".
  5. "the registry's constraints-section convention"
     -> "the playbook's constraints-section convention".
  6. "(in this\\n   registry: a `[rule: <ID>]` citation"
     -> "(in this\\n   playbook: a `[rule: <ID>]` citation".
  7. "Muse\\n   frontier models" (line-wrapped product name)
     -> "frontier models\\n   from the primary model family".
  8. "Muse frontier models" -> "frontier models from the primary
     model family".
  9. "The two-sandboxed-Wonder panel"
     -> "The two-sandboxed-frontier-model panel".
 10. "**Grok Build legs**" (a bold route heading)
     -> "**Legs from the Grok model family**".
 11. "Grok Build legs" -> "legs from the Grok model family".
 12. "Grok as fallback" -> "the Grok model family as fallback".
 13. "Pool B on the NUC" (an internal machine name)
     -> "Pool B on the auxiliary machine".
 14. "Pool A on\\n   the DGX" (line-wrapped internal machine name)
     -> "Pool A on\\n   the GPU server".
 15. "on the DGX" -> "on the GPU server".
 16. The pile-cap parenthetical in PR-DISCIPLINE that attributes the
     rule to the founder by personal name (possessive form, followed
     by " rule 2026-11-08;") — the playbook refers to people by role
     -> "(founder rule, 2026-11-08;".
 17. "in the workspace, not yet linked as\\nthis rule's registry
     implementation"
     -> "not yet linked as\\nthis rule's implementation in this
        playbook".
 18. The private home-directory path of the pre-flight script,
     written in the registry body as a backticked path under the
     workspace tools directory and ending in "pr_preflight.sh"
     -> "a pre-flight script".
 19. The private home-directory path of the pile-count script, in
     the same form, ending in "pr_pile_count.sh"
     -> "a pile-count script".
 20. The UNBLOCK Implementation sentence naming the routine
     quality-control job by its internal scheduled-job name, in a
     backticked parenthetical after "The routine QC cron"
     -> "The routine quality-control job" (the parenthetical and the
        word "cron" drop out).
 21. The UNBLOCK Implementation phrase naming the factory drift
     audit by its internal scheduled-job name, in a backticked
     parenthetical after "the factory drift audit"
     -> "the factory drift audit" (the parenthetical drops out).
 22. "`tools/check_unblock_record.py`" (registry-relative tool path)
     -> "The unblock-record check in this playbook's escalation
        manual" — the published manual that carries the check's
        procedure out.
 23. "`tools/check_blocker_claim.sh`" (registry-relative tool path)
     -> "the blocker-claim check".

Divergence categories:

  - MISSING-IN-REPO      (fail) a registry rule has no playbook file
  - STATE-MISMATCH       (fail) state differs between the sides
  - SCOPE-MISMATCH       (fail) scope sets differ
  - OPERATIVE-DIVERGENCE (fail) operative sentences differ
  - BODY-DRIFT           (fail) normative-body hashes differ
  - PARSE-ERROR          (fail) a rule file's frontmatter does not parse
  - PUBLISHED-ONLY       (informational, NOT a failure) a rule that
    exists only in the playbook. The registry is a growing subset of
    the published rules — the factory-wide and floor rules that were
    published directly have no registry counterpart yet — so a
    playbook-only rule is expected, and is listed only for the record.

Exit status: 0 when no fail-category divergence exists, 1 when any
does, 2 on usage errors. Standard library only.
"""
import argparse
import hashlib
import os
import sys

SUBSTITUTIONS = [
    ("The\ngate step lives in the brief templates' footer and the launcher procedure\n"
     "(`templates/README.md`) — see BUILD_REPORT_SLICE2.md for why it is not yet\n"
     "wired into the DGX job-launch path.",
     "The\ngate step lives in the brief templates' footer and the launcher procedure;\n"
     "it is not yet wired into the job-launch path."),
    ("`tools/check_judge_capacity.sh`",
     "the judge-capacity check (`factory/procedures/judge-capacity-check.md` "
     "in this playbook)"),
    ("`tools/brief_lint.py`", "`factory-playbook/tools/brief_lint.py`"),
    ("(Slice 2, 2026-12-09)", "(2026-12-09)"),
    ("the registry's constraints-section convention",
     "the playbook's constraints-section convention"),
    ("(in this\n   registry: a `[rule: <ID>]` citation",
     "(in this\n   playbook: a `[rule: <ID>]` citation"),
    ("Muse\n   frontier models",
     "frontier models\n   from the primary model family"),
    ("Muse frontier models", "frontier models from the primary model family"),
    ("The two-sandboxed-Wonder panel", "The two-sandboxed-frontier-model panel"),
    ("**Grok Build legs**", "**Legs from the Grok model family**"),
    ("Grok Build legs", "legs from the Grok model family"),
    ("Grok as fallback", "the Grok model family as fallback"),
    ("Pool B on the NUC", "Pool B on the auxiliary machine"),
    ("Pool A on\n   the DGX", "Pool A on\n   the GPU server"),
    ("on the DGX", "on the GPU server"),
    # Items 16, 18, 19: the source strings contain a personal name or
    # a private path, so they are assembled from fragments (see the
    # header's substitution table, which describes them in words).
    ("(Ivel" "in's rule 2026-11-08;", "(founder rule, 2026-11-08;"),
    ("in the workspace, not yet linked as\nthis rule's registry implementation",
     "not yet linked as\nthis rule's implementation in this playbook"),
    ("`~/" "workspace/tools/pr_preflight.sh`", "a pre-flight script"),
    ("`~/" "workspace/tools/pr_pile_count.sh`", "a pile-count script"),
    # Items 20, 21: the source strings contain internal scheduled-job
    # names, so they are assembled from fragments (see the header's
    # substitution table, which describes them in words).
    ("The routine QC cron\n   (`zk0-" "routine-qc-6h`)",
     "The routine quality-control job"),
    ("the factory drift audit\n   (`zk0-" "factory-drift-audit`)",
     "the factory drift audit"),
    ("`tools/check_unblock_record.py`",
     "The unblock-record check in this playbook's escalation manual"),
    ("`tools/check_blocker_claim.sh`", "the blocker-claim check"),
]

FAIL_CATEGORIES = ["MISSING-IN-REPO", "STATE-MISMATCH", "SCOPE-MISMATCH",
                   "OPERATIVE-DIVERGENCE", "BODY-DRIFT", "PARSE-ERROR"]


def parse_file(path):
    """Return (frontmatter dict, raw body string, error string or None).

    The frontmatter is a deliberately small subset of YAML: ``key:
    value`` lines between ``---`` fences, where a value is either a
    plain scalar or an inline list ``[a, b, c]``. The body is
    everything after the closing fence, verbatim.
    """
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    lines = text.split("\n")
    if not lines or lines[0].strip() != "---":
        return None, None, "file does not start with a '---' frontmatter fence"
    fm = {}
    closing = None
    for idx in range(1, len(lines)):
        line = lines[idx]
        if line.strip() == "---":
            closing = idx
            break
        if not line.strip():
            continue
        if ":" not in line:
            return None, None, "frontmatter line has no 'key: value' form: %r" % line
        key, _, value = line.partition(":")
        key = key.strip()
        value = value.strip()
        if value.startswith("[") and value.endswith("]"):
            inner = value[1:-1].strip()
            fm[key] = [v.strip() for v in inner.split(",")] if inner else []
        else:
            fm[key] = value
    if closing is None:
        return None, None, "frontmatter fence is never closed"
    return fm, "\n".join(lines[closing + 1:]), None


def normalize(text):
    """Whitespace normalization shared by both sides (see header)."""
    lines = [line.rstrip() for line in text.split("\n")]
    out = []
    blank_run = 0
    for line in lines:
        if line == "":
            blank_run += 1
            if blank_run > 1:
                continue
        else:
            blank_run = 0
        out.append(line)
    while out and out[0] == "":
        out.pop(0)
    while out and out[-1] == "":
        out.pop()
    return "\n".join(out)


def normative_body(raw_body, substitute):
    """Apply the normative-body definition from the header."""
    lines = raw_body.split("\n")
    kept = []
    for line in lines:
        if line.strip() == "## Verification record":
            break
        kept.append(line)
    body = "\n".join(kept)
    if substitute:
        body = apply_substitutions(body)
    return normalize(body)


def apply_substitutions(text):
    for old, new in SUBSTITUTIONS:
        text = text.replace(old, new)
    return text


def body_hash(normalized_body):
    return hashlib.sha256(normalized_body.encode("utf-8")).hexdigest()


def collect_registry_rules(registry_root):
    """Registry side: the *.md files directly under rules/."""
    rules_dir = os.path.join(registry_root, "rules")
    found = []
    if os.path.isdir(rules_dir):
        for name in sorted(os.listdir(rules_dir)):
            if name.endswith(".md"):
                found.append(os.path.join(rules_dir, name))
    return found


def collect_playbook_rules(playbook_root):
    """Playbook side: every *.md under any rules/ directory in the tree."""
    found = []
    for dirpath, dirnames, filenames in os.walk(playbook_root):
        dirnames.sort()
        if os.path.basename(dirpath) != "rules":
            continue
        for name in sorted(filenames):
            if name.endswith(".md"):
                found.append(os.path.join(dirpath, name))
    return sorted(found)


def load_side(paths):
    """Return (dict id -> record, list of (path, error))."""
    records, errors = {}, []
    for path in paths:
        fm, raw_body, err = parse_file(path)
        if err:
            errors.append((path, err))
            continue
        rid = fm.get("id")
        if not rid:
            errors.append((path, "frontmatter has no 'id'"))
            continue
        records[rid] = {"path": path, "fm": fm, "raw_body": raw_body}
    return records, errors


def own_home_defaults():
    """This copy's own home, as (registry_default, playbook_default)."""
    tools_dir = os.path.dirname(os.path.abspath(__file__))
    home = os.path.dirname(tools_dir)
    registry_default = home if os.path.isdir(os.path.join(home, "rules")) else None
    playbook_default = home if os.path.basename(home) == "factory-playbook" else None
    return registry_default, playbook_default


def main(argv):
    registry_default, playbook_default = own_home_defaults()
    parser = argparse.ArgumentParser(
        description="Reconcile the SOP registry against the published "
                    "factory playbook (see the module docstring).")
    parser.add_argument("--registry", default=registry_default,
                        help="path to the registry checkout root")
    parser.add_argument("--playbook", default=playbook_default,
                        help="path to the playbook root (the "
                             "factory-playbook directory)")
    args = parser.parse_args(argv)
    if not args.registry:
        print("reconcile_rules: --registry PATH is required (this copy "
              "of the script does not live in a registry checkout)",
              file=sys.stderr)
        return 2
    if not args.playbook:
        print("reconcile_rules: --playbook PATH is required (this copy "
              "of the script does not live in a playbook tree)",
              file=sys.stderr)
        return 2
    if not os.path.isdir(args.registry):
        print("reconcile_rules: registry path is not a directory: %s"
              % args.registry, file=sys.stderr)
        return 2
    if not os.path.isdir(args.playbook):
        print("reconcile_rules: playbook path is not a directory: %s"
              % args.playbook, file=sys.stderr)
        return 2

    registry, reg_errors = load_side(collect_registry_rules(args.registry))
    playbook, pb_errors = load_side(collect_playbook_rules(args.playbook))

    divergences = []  # (category, rule id, detail)

    for path, err in reg_errors:
        divergences.append(("PARSE-ERROR", os.path.basename(path),
                            "registry side: %s" % err))
    for path, err in pb_errors:
        divergences.append(("PARSE-ERROR", os.path.basename(path),
                            "playbook side: %s" % err))

    for rid in sorted(registry):
        reg = registry[rid]
        reg_fm = reg["fm"]
        reg_body = normative_body(reg["raw_body"], substitute=True)
        reg_operative = apply_substitutions((reg_fm.get("operative") or ""))
        if rid not in playbook:
            divergences.append(("MISSING-IN-REPO", rid,
                                "registry has %s; no playbook rule file "
                                "carries this id" % reg["path"]))
            continue
        pb = playbook[rid]
        pb_fm = pb["fm"]
        if reg_fm.get("state") != pb_fm.get("state"):
            divergences.append(("STATE-MISMATCH", rid,
                                "registry state '%s' vs playbook state '%s'"
                                % (reg_fm.get("state"), pb_fm.get("state"))))
        reg_scope = set(reg_fm.get("scope") or [])
        pb_scope = set(pb_fm.get("scope") or [])
        if reg_scope != pb_scope:
            divergences.append(("SCOPE-MISMATCH", rid,
                                "registry scope %s vs playbook scope %s"
                                % (sorted(reg_scope), sorted(pb_scope))))
        pb_operative = pb_fm.get("operative") or ""
        if reg_operative != pb_operative:
            divergences.append(("OPERATIVE-DIVERGENCE", rid,
                                "registry operative (after substitutions): "
                                "%r vs playbook operative: %r"
                                % (reg_operative, pb_operative)))
        pb_body = normative_body(pb["raw_body"], substitute=False)
        if body_hash(reg_body) != body_hash(pb_body):
            divergences.append(("BODY-DRIFT", rid,
                                "normative body hash registry %s vs "
                                "playbook %s"
                                % (body_hash(reg_body)[:12],
                                   body_hash(pb_body)[:12])))

    published_only = sorted(rid for rid in playbook if rid not in registry)

    print("reconcile_rules: registry %s" % os.path.abspath(args.registry))
    print("reconcile_rules: playbook %s" % os.path.abspath(args.playbook))
    print("reconcile_rules: %d registry rule(s), %d playbook rule(s)"
          % (len(registry), len(playbook)))
    failures = [d for d in divergences if d[0] in FAIL_CATEGORIES]
    if failures:
        print("reconcile_rules: %d divergence(s) in fail categories:"
              % len(failures))
        for category, rid, detail in failures:
            print("  - [%s] %s: %s" % (category, rid, detail))
    counts = {}
    for category, _, _ in failures:
        counts[category] = counts.get(category, 0) + 1
    for category in FAIL_CATEGORIES:
        if category in counts:
            print("reconcile_rules: count %s = %d" % (category, counts[category]))
    print("reconcile_rules: PUBLISHED-ONLY (informational, not failures): "
          "%d rule(s)" % len(published_only))
    for rid in published_only:
        print("  - [PUBLISHED-ONLY] %s" % rid)
    if failures:
        print("reconcile_rules: FAIL")
        return 1
    print("reconcile_rules: OK — every registry rule is present in the "
          "playbook with matching state, scope, operative, and body")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
