# Tools

Small tools support the rule files and the published tree of this
playbook. They are self-contained Python 3, standard library only
(`check_all.sh` is the one shell script), and all of them resolve their
paths relative to their own location, so a copied tree works
unchanged. Run them from the repository root unless a tool says
otherwise.

## `_rule_lib.py` — shared rule constants and parser

Shared internal module used by `rule_lint.py`, `rules_for.py`, and
`brief_lint.py` so frontmatter parsing, valid enum lists, and path
resolution stay identical across tools.

## `rule_lint.py` — the rule-schema lint

```
python3 factory-playbook/tools/rule_lint.py
```

Validates every rule file in the playbook — any `*.md` file under a
`rules/` directory — against the rule format described in the
[playbook map](../README.md):

- every required frontmatter field is present and non-empty, with no
  unknown fields outside the rule schema;
- `id` is `UPPER-CASE-HYPHENATED`, unique across the playbook, and
  matches the filename stem;
- `kind`, `state`, and `source` are legal values;
- `scope` is an inline list of non-empty lowercase kebab-case tokens;
- at state `ruled` or beyond, `source_ref` is a real citation;
- at state `implemented` or beyond, `implementation` is a path that
  exists, resolved relative to the repository root;
- at state `superseded`, `successor` names another rule in the
  playbook;
- `operative` is present.

It exits 0 when every rule file is valid, and exits non-zero listing
every violation otherwise.

**The lint runs before any rule change is committed.** A commit that
adds or edits a rule file without a clean lint run is not ready,
however small the change looks.

## `rules_for.py` — the delivery tool

```
python3 factory-playbook/tools/rules_for.py <scope>
python3 factory-playbook/tools/rules_for.py --list-scopes
```

Prints the rules in force for one scope: one line per rule whose
`scope` list includes the given scope, whose state is `ruled` or
beyond, and which is not superseded — the operative sentence, the
rule id, and its state.

When nothing matches, it prints exactly:

```
NO RULES IN FORCE for scope <scope>
```

plus the current git commit short hash when one is available.
Emptiness is a visible, auditable fact, never silence: if the tool
says no rules are in force for your task's scope, surface that to
your lane coordinator before acting. Run `--list-scopes` to see all
active scopes and their rule counts.

Use this tool — not memory, not a summary, not a search — to find
what binds a decision before you make it.

## `brief_lint.py` — the brief-constraints lint

```
python3 factory-playbook/tools/brief_lint.py <file-or-dir> [...]
python3 factory-playbook/tools/brief_lint.py --self-test
```

Implements the CONSTRAINT-PROVENANCE rule for briefs that follow the
constraints-section convention: a brief carries a `## Constraints`
section, and every bullet in it (outside fenced code blocks) is one
constraint. Each constraint must carry its provenance on its face, in
exactly one of two forms: either a `[rule: <ID>]` citation resolving
to a rule in this playbook whose source is `founder-ruling` and whose
state is `ruled` or beyond, or the literal label `writer's caution`
(not both).

A file passed explicitly fails closed when it has no Constraints
section — an uncheckable brief does not dispatch. For a directory,
every `*.md` file under it (skipping `fixtures/`) that contains a
Constraints section is linted, and the report states how many files
were checked. `--self-test` runs the fixtures under
`fixtures/brief_lint/`. Exits non-zero on any violation.

## `loop_lint.py` — the loop-blueprint and register lint

```
python3 factory-playbook/tools/loop_lint.py
```

Validates every loop blueprint in `loops/` against the 9 required
sections in [loop-blueprint-template.md](../templates/loop-blueprint-template.md),
checks that `loops/README.md` indexes the exact set of loop blueprints
on disk, and verifies that every `State` used in
`loops/HANDOVER_REGISTER.md`'s register table is defined in its
`## State key`. Exits non-zero on any violation.

## `check_links.py` — the link check

```
python3 factory-playbook/tools/check_links.py
```

Scans every `*.md` file in the playbook, extracts the relative
markdown links, and verifies that each target exists on disk,
resolved relative to the linking file. Absolute URLs, `mailto:`
links, and pure `#anchor` links are ignored; `#fragment` suffixes are
stripped. Exits non-zero listing every broken target.

## `check_readme_tree.py` — the tree-map check

```
python3 factory-playbook/tools/check_readme_tree.py
```

Verifies the playbook map in [the README](../README.md) against the
actual tree, in both directions: every path named in the "## The tree"
code block exists on disk, and every file in the tree is
accounted for — named in the block itself, or inside a directory
whose block line describes its contents collectively (the `floors/`
line describes every floor pack; each `rules/` directory line
describes that directory's rule files). Exits non-zero listing every
disagreement. When you add, move, or remove a file in the playbook,
update the map and run this check.

## `check_stale_census.py` — stale-record detector

```
python3 factory-playbook/tools/check_stale_census.py path/to/census.json
python3 factory-playbook/tools/check_stale_census.py --self-test
```

Validates factory census JSON against
[CENSUS_INPUT_CONTRACT.md](CENSUS_INPUT_CONTRACT.md). Exits non-zero when
the census is older than one hourly cycle (default `stale_after_seconds`
3600, from ACTION_PLAN Q5), a box is classified two ways, a status
record's header is newer than its body, or a blocker is reported again
with no unblock outcome. `--self-test` runs the fixtures under
`fixtures/stale_census/`.

## `reconcile_rules.py` — registry reconciliation

```
python3 factory-playbook/tools/reconcile_rules.py --registry <path-to-registry-checkout>
```

The playbook is the published form of the factory's rules; a subset
of them also lives in an internal rule registry, which is their
source of record. This check proves the two have not drifted: for
every registry rule it compares presence, state, scope, the operative
sentence, and a hash of the normative body (the rule text after the
frontmatter, excluding any trailing verification-record section,
with the internal wording converted to the published public form by
the substitution table documented in the script's header). Rules
that exist only in the playbook are listed as published-only —
informational, not failures; the registry is a growing subset.

The registry is not part of this repository, so its path is always
given explicitly with `--registry`; the playbook side defaults to
the tree this copy of the script lives in. The same script also
lives in the registry's own tools directory, where the defaults are
reversed. Exits non-zero if any shared rule has drifted.

## `check_all.sh` — the whole suite

```
factory-playbook/tools/check_all.sh
```

Runs the checks in order — `rule_lint`, `brief_lint --self-test`,
`brief_lint` (against the whole playbook tree), `check_links`,
`check_readme_tree`, `check_stale_census --self-test`, and
`loop_lint` — prints a verdict per check, and exits non-zero if any
check fails. Run it before committing any change to the playbook.
