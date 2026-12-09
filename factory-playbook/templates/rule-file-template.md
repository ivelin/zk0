# Rule File Template

Copy this file into the `rules/` directory of the floor or area the
rule governs, name the copy after its `id` (for example
`CERTIFIED-DATA-GATE.md`), replace every placeholder, and delete the
guidance comments and this heading before committing. Run the lint
before committing:

```
python3 factory-playbook/tools/rule_lint.py
```

---

```yaml
---
# id: the rule's permanent identifier, UPPER-CASE-HYPHENATED.
# It never changes, even if the rule's wording does; other files
# refer to the rule by this id.
id: REPLACE-WITH-RULE-ID

# kind: one of ruling | outcome-policy | procedure | contract | waiver
kind: ruling

# state: one of proposed | ruled | implemented | verified-standing | superseded
# A new proposal starts at "proposed". "Ruled" is not "implemented",
# and "implemented" is not "standing": only "verified-standing" is
# standing. When state is "superseded", add a successor field below.
state: proposed

# source: one of founder-ruling | measurement | agent-inference
# Only founder-ruling binds as doctrine. A new proposal written by a
# worker starts as agent-inference unless it records a founder ruling
# or a measurement that already exists.
source: agent-inference

# source_ref: a checkable pointer in public-safe words, for example
# "founder ruling, 2026-11-18" or "measurement: <what was measured>,
# <date>". Required at state ruled or beyond. Write "none" only
# while the rule is still proposed.
source_ref: none

# scope: [bracketed, list, of, decision-points]
# The decision points this rule governs. The delivery tool
# (tools/rules_for.py) matches on these exact strings, so use the
# scope names already in use in the playbook where they fit.
scope: [replace-with-scope]

# owner: the accountable role (a role, never a person's name).
owner: replace with the accountable role

# implementation: "none" while the rule is proposed or only ruled.
# At state implemented or beyond, a path relative to the repository
# root that exists in the repository — the script, procedure, or
# document that carries the rule out.
implementation: none

# successor: required only when state is superseded — the id of the
# rule that replaces this one. Delete this line otherwise.
# successor: REPLACE-WITH-SUCCESSOR-ID

# operative: one plain sentence stating what the rule requires.
# This is the line the delivery tool prints; write it so a reader
# who sees only this sentence knows what to do.
operative: Replace with one plain sentence stating what the rule requires.
---
```

## Body outline

The body states the rule in plain language, in this order:

### The rule

What the rule requires, in full sentences. Spell out every acronym
on first use. Every number carries its source — a founder ruling
with its date, or a measurement. Where the record gives no number,
write "not yet ruled"; never invent a threshold.

### Why

The reason the rule exists: the ruling, incident, or measurement
behind it, in public-safe words. Refer to people by role, never by
name, and never include private paths, addresses, or identifiers.

### What it governs, and what it does not

The decisions inside the scope, and the nearby decisions the rule
deliberately does not reach, so a reader does not over-apply it.

### Evidence and records

How compliance is shown: which record, ledger, or verdict file proves
the rule was followed, and where that record lives in this
repository's terms.
