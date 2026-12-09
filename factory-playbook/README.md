# zk0 Factory Playbook

This playbook is the published operating manual for the zk0 factory: an
agentic factory that produces certified robot-learning assets for the
SO-101 robot arm. It is written for a new worker joining the factory —
a human, or an agent working under a lane coordinator — who needs to
understand how the factory is organised, what rules bind the work, and
where to find the manual for their floor before they touch anything.

Everything here is plain language and self-descriptive. Product names
that are already public (SO-101, MuJoCo, LeRobot, Hugging Face, the
public organisation `zk0bot`) are used as-is; people are referred to by
role ("the founder", "the maintainer", "the lane coordinator"), never
by name.

## The six floors

Work is organised into six floors. Each floor produces one kind of
asset and hands it to the next floor across a conveyor belt with a
quality gate at the boundary.

| Floor | Name | What it produces |
|---|---|---|
| Floor 1 | Data sourcing | Real-world episodes, individually certified |
| Floor 2 | Real-to-sim | Simulation twins, task-only specification scenes, judged simulation solutions, the annotated scene and solution library |
| Floor 3 | Training | Trained models, from certified data only |
| Floor 4 | Evaluation | Governed holdout readouts, repetition batteries, chained end-to-end results |
| Floor 5 | Inference | The Planner → Navigator → Driver runtime, deployed to nodes |
| Floor 6 | Quality and operations | Routine quality control, drift audits, stop-risk watch, waste observation, independent verification and the seal registry |

The full description is in the [factory blueprint](factory/blueprint.md).
New workers start with [onboarding](factory/onboarding.md).

## The tree

```
factory-playbook/
├── README.md                     — this map
├── factory/
│   ├── blueprint.md              — what the factory is and how it fits together
│   ├── onboarding.md             — how any new worker starts, in any role
│   ├── rules/                    — the 22 factory-wide rule files
│   └── procedures/
│       ├── quality-end-to-end.md     — quality across the whole pipeline
│       ├── safety-end-to-end.md      — safety across machines, data, and the physical arm
│       ├── utilization-end-to-end.md — keeping the shared fleet usefully busy
│       ├── judge-capacity-check.md   — the executable check behind the judge fallback rule
│       └── standing-chains-and-markers.md — standing cross-lane returns consumed by marker contracts
├── floors/                       — one pack per floor (floor-1-data-sourcing, floor-2-real-to-sim, floor-3-training, floor-4-evaluation, floor-5-inference, floor-6-quality-and-operations): blueprint, onboarding, metrics, handover, rules
├── handovers/                    — the conveyor-belt manuals for each floor boundary
├── escalation/                   — unblocking and escalation: the unblock loop, the idle-capacity ladder, the escalation ladder
├── loops/                        — blueprints for the recurring loops that run the factory
├── tools/
│   ├── README.md                 — what the tools do and how to run them
│   ├── rule_lint.py              — validates every rule file against the rule format
│   ├── rules_for.py              — prints the rules in force for a given scope
│   ├── brief_lint.py             — gates a brief's constraints against the provenance rule
│   ├── check_links.py            — verifies every relative link in the playbook resolves
│   ├── check_readme_tree.py      — verifies this map against the actual tree
│   ├── reconcile_rules.py        — reconciles the playbook against the internal rule registry, given its path
│   └── check_all.sh              — runs the whole check suite (rule lint, brief lint, links, tree map)
└── templates/
    ├── rule-file-template.md     — skeleton for proposing a new rule
    ├── loop-blueprint-template.md — skeleton for documenting a recurring loop
    ├── floor-pack-template.md    — skeleton for documenting a floor the same way as the others
    └── tranche-record-template.md — skeleton for recording one tranche boundary
```

Sections that belong to individual floors, handovers, and loops are
documented in their own directories; this map links to the factory-wide
core that every worker needs first.

## How rules work

Binding decisions live in rule files, one rule per file, under a
`rules/` directory (for example `floors/<floor>/rules/`). Every rule
file is markdown with YAML frontmatter:

```yaml
---
id: UPPER-CASE-HYPHENATED
kind: ruling | outcome-policy | procedure | contract | waiver
state: proposed | ruled | implemented | verified-standing | superseded
source: founder-ruling | measurement | agent-inference
source_ref: a checkable pointer in public-safe words (for example "founder ruling, 2026-11-18")
scope: [bracketed, list, of, decision-points]
owner: the accountable role
implementation: none — or a path relative to the repository root that exists in the repository
operative: One plain sentence stating what the rule requires.
---
```

The body states the rule in plain language.

Three distinctions matter, and the playbook never blurs them:

- **Provenance.** Only a rule whose source is a founder ruling binds
  as doctrine. A rule sourced from a measurement binds to what the
  measurement showed; a rule sourced from agent inference is a working
  hypothesis until it is ruled. Every number in a rule carries its
  source — a founder ruling with its date, or a measurement. Where
  the record gives no number, the rule says "not yet ruled" rather
  than inventing a threshold.
- **Lifecycle.** A rule moves `proposed` → `ruled` → `implemented` →
  `verified-standing`, or is `superseded` by a named successor.
  "Ruled" is not "implemented", and "implemented" is not "standing":
  a rule is only standing once it has been verified in operation and
  reaches `verified-standing`.
- **Scope.** The `scope` list names the decision points the rule
  governs. To find what binds a decision, ask the delivery tool (see
  below) rather than searching by hand.

## How to use the tools

Small tools, standard-library Python 3 (plus one shell entry point),
run from the repository root. See [tools/README.md](tools/README.md)
for detail.

- Lint every rule file before a rule change is committed:

  ```
  python3 factory-playbook/tools/rule_lint.py
  ```

  It exits non-zero and lists every violation if any rule file breaks
  the format.

- Print the rules in force for a scope:

  ```
  python3 factory-playbook/tools/rules_for.py <scope>
  ```

  It prints one line per rule at state `ruled` or beyond that is not
  superseded, and says so explicitly when no rule is in force.

- Run the whole check suite — the rule lint, the brief lint (every
  brief's constraints checked against the provenance rule), the link
  check, and this map's agreement with the actual tree:

  ```
  factory-playbook/tools/check_all.sh
  ```

  It prints a verdict per check and exits non-zero if any check
  fails.

## Publication convention

This repository is the canonical published home of the rules. The
states recorded here track this playbook's own lifecycle: a rule
copied or summarised anywhere else is not the rule. A rule counts as
standing in this playbook only at `verified-standing`; anything below
that state is work in progress, however often it is quoted.

## Proposing a new rule

Copy [templates/rule-file-template.md](templates/rule-file-template.md),
fill in every field, put the file in the `rules/` directory of the
floor or area it governs, name the file after its `id`, and run the
lint before committing. A proposal starts at state `proposed` with
source `agent-inference` unless it records a founder ruling or a
measurement that already exists.
