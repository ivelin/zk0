# Tools

Two small tools support the rule files in this playbook. Both are
self-contained Python 3, standard library only, and both are run
from the repository root.

## rule_lint.py — the lint

```
python3 factory-playbook/tools/rule_lint.py
```

Validates every rule file in the playbook — any `*.md` file under a
`rules/` directory — against the rule format described in the
[playbook map](../README.md):

- every required frontmatter field is present and non-empty;
- `kind`, `state`, and `source` are legal values;
- `scope` is an inline list;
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

## rules_for.py — the delivery tool

```
python3 factory-playbook/tools/rules_for.py <scope>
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
your lane coordinator before acting.

Use this tool — not memory, not a summary, not a search — to find
what binds a decision before you make it.
