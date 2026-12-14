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

## Who runs this playbook, and who edits it

This playbook is written to be **run by long-running coding agents**
— for example Antigravity, Grok Build, OpenCode, Claude Code, or
ChatGPT Codex — working sustainably and nonstop in long, resumed
sessions, in their own worktrees, on schedules and looping goals. It
is not written to be run by a chat agent in short prompts.

It is **supervised, steered, and edited by human supervisors — the
founder and every contributor across the network — each working in
collaboration with a knowledge-work agent** — for example Muse,
Grok, or OpenClaw. The supervisors and their knowledge-work
agents improve the playbook; the coding agents run it. Improving this
playbook is part of what contributing to the network means.

Founder rulings (2026-12-11, including 20:06 CT and 20:18 CT):

- **Main runtime vs. oversight runtime.** One coding agent is
  designated the factory's **main runtime** — it runs the factory. A
  second coding agent serves as the **oversight runtime** — it oversees
  and advises alongside the main runtime, proactively: reviewing the
  main runtime's published record, convening independent panels, and
  filing assessments and advice in the record, without acting as a
  second executor.
- **Role assignment is switchable.** The two roles can be switched
  around at any time: whichever agent runs and whichever oversees is an
  assignment, not a property of the agents, and the record (see the
  cardinal rule below) is what makes switching cheap. Which agent
  currently holds which role is recorded in the handover register
  (`loops/HANDOVER_REGISTER.md`), not in this playbook, so a switch
  changes the register and no playbook text.
- **Supervisor scope.** The knowledge-work agent does not run the
  factory: its job is helping the founder edit this playbook and manage
  the runtimes — and supervising both runtimes, the main runtime and
  its oversight advisor alike, to make sure they are running as this
  playbook expects. Supervision means reading their published record
  against the playbook's expectations — loops alive as seated, status
  current, playbook edits applied and acknowledged — and acting on
  divergence, by playbook edit first and by direct contact only rarely.
  The supervisor's picture of the factory — utilization and every other
  metric — comes from the main runtime's published record, never from
  the supervisor running the playbook to produce them.

## Tooling is the runtime's choice

The runtimes may use whatever long-running agentic tools they need,
where appropriate — an agent-graph framework such as LangGraph or
anything similar, plain Python scripts, or any other systems and
subsystems — to balance the factory's two kinds of flow
(founder instruction, 2026-12-11 20:22 CT):

- **Deterministic, reliably repeatable flows** — scheduling, file
  movement, counting, checksum and state verification, queue
  mechanics — belong in code and scripts wherever code can carry
  them, so they run the same way every time and cost no model
  judgment.
- **Intelligent judgment flows** — certification panels, assessments,
  drift judgment, design and research calls — belong with models,
  seated and verified as the floors prescribe.

The mix is the runtime's engineering judgment, made per loop and
recorded in its seating plan, so the choice is visible in the record
and a successor runtime can see why the factory is built the way it
is. The test of any tooling choice is the outcome: the factory runs
smooth, sustainably, and efficiently over long periods of time.

## Supervision runs through the record, not through the runtime

Any supervisor or knowledge-work agent can interrogate and
introspect factory status at any time from the system of record
alone, and steers the factory by editing this playbook — the record
is the control plane (founder instruction, 2026-12-11). To make
that true, the runtimes carry three standing duties, stated in full
in the handover register (`loops/HANDOVER_REGISTER.md`,
"Interrogation and steering"): the main runtime keeps its
live-loop inventory, seating plan, and per-floor status current in
the record, so a status question is answered by reading, never by
probing a live session; the main runtime re-reads this playbook on
a stated cadence and at the start of every loop cycle, applies an
edit from the affected routine's next cycle, and acknowledges each
applied edit in its published inventory, which the oversight
runtime verifies; and any direct touch of a runtime — the rare
exception, a crash or a safety stop — is logged in the record the
same day, with its reason.

## Cardinal rule: nothing is hogged by the runtime

All data, all decision traces, and all important artifacts are stored
in an independent system of record suited to the artifact — GitHub,
Hugging Face, or a database of our choice — never kept withheld in a
runtime's private state. A runtime is interchangeable: switching the
factory's runtime from one long-running coding agent to another must
be trivial, because everything the factory knows lives in the
record, not in the runtime.

Together, the systems of record form a **single source of truth for
everything important** — complete enough that any contributor in the
network can reproduce the whole factory from the record alone: this
playbook, the data, the decision traces, the artifacts, and the
configuration, with nothing held back by whoever ran it last.
(Founder ruling, 2026-12-11.)

The record is kept current, not eventual (founder instruction,
2026-12-11 20:24 CT): all decision traces, all code, and all other
artifacts are synced to the systems of record frequently, as part of
the loops that produce them — Hugging Face, GitHub, and the other
record homes each artifact belongs to. The record is **public by
default**: the factory's work is published openly, and the only
material held back is what belongs in the **private system of
record** — details specific to a local contributor or a node
operator (their machines, accounts, local configuration, and
personal details). Anything else that seems to need withholding is
named, with its reason, in the record itself; silent withholding is
hogging by another name.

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
│   ├── rules/                    — factory-wide rule files
│   └── procedures/
│       ├── quality-end-to-end.md     — quality across the whole pipeline
│       ├── safety-end-to-end.md      — safety across machines, data, and the physical arm
│       ├── utilization-end-to-end.md — keeping the shared fleet usefully busy
│       └── judge-capacity-check.md   — the executable check behind the judge fallback rule
├── floors/                       — one pack per floor (floor-1-data-sourcing, floor-2-real-to-sim, floor-3-training, floor-4-evaluation, floor-5-inference, floor-6-quality-and-operations): blueprint, onboarding, metrics, handover, rules
├── handovers/                    — the conveyor-belt manuals for each floor boundary
├── escalation/                   — unblocking and escalation: the unblock loop, the idle-capacity ladder, the escalation ladder
├── loops/                        — blueprints for the recurring loops that run the factory
├── tools/
│   ├── README.md                 — what the tools do and how to run them
│   ├── _rule_lib.py              — shared rule constants and frontmatter parser
│   ├── rule_lint.py              — validates every rule file against the rule format
│   ├── rules_for.py              — prints the rules in force for a given scope
│   ├── brief_lint.py             — gates a brief's constraints against the provenance rule
│   ├── loop_lint.py              — validates loop blueprints, index, and handover register
│   ├── check_links.py            — verifies every relative link in the playbook resolves
│   ├── check_readme_tree.py      — verifies this map against the actual tree
│   ├── check_stale_census.py     — stale-record detector on factory census JSON
│   ├── CENSUS_INPUT_CONTRACT.md  — census JSON contract for the stale-record check
│   ├── reconcile_rules.py        — reconciles the playbook against the internal rule registry, given its path
│   ├── fixtures/                 — fixtures for automated playbook checks
│   └── check_all.sh              — runs the whole check suite
└── templates/
    ├── rule-file-template.md     — skeleton for proposing a new rule
    ├── loop-blueprint-template.md — skeleton for documenting a recurring loop
    └── floor-pack-template.md    — skeleton for documenting a floor the same way as the others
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

The playbook tools are standard-library Python 3 scripts plus
`check_all.sh`, run from the repository root. See
[tools/README.md](tools/README.md) for detail.

- Run the full suite before any playbook commit:

  ```
  factory-playbook/tools/check_all.sh
  ```

- Lint every rule file before a rule change is committed:

  ```
  python3 factory-playbook/tools/rule_lint.py
  ```

- Print the rules in force for a scope (or list all active scopes):

  ```
  python3 factory-playbook/tools/rules_for.py <scope>
  python3 factory-playbook/tools/rules_for.py --list-scopes
  ```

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