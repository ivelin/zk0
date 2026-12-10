---
id: CONSTRAINT-PROVENANCE
kind: ruling
state: verified-standing
source: founder-ruling
source_ref: founder ruling, 2026-12-08 (constraint provenance in briefs, after a brief-writer's caution was fenced as a founder constraint)
scope: [brief-writing]
owner: main agent
implementation: factory-playbook/tools/brief_lint.py
operative: Every constraint in a commission or steering brief cites a founder ruling with its date, or is labelled the brief-writer's own caution — never an uncited fence.
---

# Constraint provenance in briefs

Every constraint written into a commission or steering brief carries its
provenance on its face. A constraint is one of exactly two things, and the
brief must say which:

1. **A founder ruling** — cited as the ruling plus its date (in this
   playbook: a `[rule: <ID>]` citation to the rule file that records it).
2. **The brief-writer's own caution** — labelled literally
   `writer's caution`.

An uncited fence is forbidden. The failure this repairs (2026-12-08,
federated-lock blocking postmortem): a brief-writer's own caution was
written into a brief as if it were a founder constraint, and it fenced off
work the founder had never ruled on. Provenance is what keeps a caution
from masquerading as a ruling.

This applies to every constraint in a brief, including constraints copied
forward from an earlier brief: copying does not launder provenance. When a
constraint's source cannot be established, it is labelled
`writer's caution` or struck — it is never upgraded by silence.

## Implementation

`factory-playbook/tools/brief_lint.py` (2026-12-09) mechanizes this rule for any
brief that follows the playbook's constraints-section convention: every
bullet in the brief's `## Constraints` section must carry a
`[rule: <ID>]` citation resolving to a founder-ruling rule at state
`ruled` or beyond, or the literal label `writer's caution`. Anything else
fails the lint, and a brief with no constraints section fails closed. The
gate step lives in the brief templates' footer and the launcher procedure;
it is not yet wired into the job-launch path.
