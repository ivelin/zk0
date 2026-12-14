# Loop Blueprint: Postmortem Cycles

## Purpose

Convert every run, day, and week — and above all every disappointment — into filed, owned, burned-down lessons that change how the factory works. Postmortems are blameless: they audit pipelines, records, and rules, never people. The loop's core conviction: **a lesson that stays as prose in a chat is a lesson that will be re-learned at full price.** Lessons end as rules in this playbook, checks in a gate, or action items with owners — or they are not finished.

## Trigger and cadence

Three cadences, plus an event trigger:

- **End-of-run:** every training run, evaluation battery, publish, and migration, at its completion — success or failure.
- **End-of-day:** daily — the day's decisions appended to the record of decisions the day they are made; incidents logged; nothing left only in chat.
- **End-of-week:** weekly — action-item burn-down, audit status, and hygiene, run as a scheduled cycle.
- **Event trigger — major disappointment:** lost work, more than one hour of compute destroyed, a wrong claim delivered, a gate or preregistration failure, or a user-visible shipped defect. Any one of these triggers a **full independent audit** of the affected pipeline, in a separate context, in addition to the end-of-run postmortem — not just a fix.

## Inputs

- Run records, logs, manifests, and timelines from the work under review — read at the source, not from the builder's summary.
- The drift ledger and routine quality control reports for the period.
- The seal registry, where a claim under review was sealed.
- The previous cycles' action-item register, for the weekly burn-down.

## State it persists (and where)

- **The postmortem record set:** one file per postmortem, in the project's single canonical operating-procedure home — decisions, audits, and specs are referenced by link, never duplicated.
- **The action-item register:** per project — every action item with its owner (a role), its due condition, and its state, carried across cycles until closed.
- **The rules pipeline:** lessons ruled into standing practice, tracked from postmortem finding to filed playbook rule.

## Checkpoint and resume procedure

- Each postmortem is written incrementally: timeline from logs first, then outcome-versus-plan, deviations, and action items — each section filed as it is completed.
- **Kill-and-resume expectation:** a killed postmortem cycle resumes from its last filed section; the register's state at the start of the cycle is the checkpoint for the burn-down, so a killed weekly cycle re-runs its burn-down from the same register state without double-counting closures. The weekly cycle is idempotent over an unchanged register: running it twice produces the same burn-down, or the difference is itself an action item.
- A full independent audit triggered by a major disappointment is a bounded engagement with its own filed report; if interrupted, it restarts from its filed evidence set, which is append-only — evidence gathered is never re-gathered or lost.

## Sandbox bounds

- Postmortem work is read-mostly: it reads logs and records across floors but writes only its own record set, the action-item register, and — once a lesson is ruled — the playbook amendment that encodes it.
- The independent audit runs in a **separate context** from the pipeline's builders, briefed with the raw artifacts and the acceptance criteria, never with the builders' conclusions. The builder of a pipeline never writes its audit.
- Playbook amendments follow the normal change discipline for shared documents: check current state first, never overwrite another contributor's amendment, and file the amendment in the same pass as the postmortem that produced it.

## Quality gate

- **Completeness, per postmortem:** outcome versus plan; timeline reconstructed from logs; deviations named; action items each carrying an owner and a due condition. A postmortem missing any element is incomplete and stays open.
- **Evidence rule:** every factual claim in a postmortem carries its source — the log, record, or manifest it rests on. A postmortem built on a participant's recollection alone fails the gate; memory is a lead, not evidence.
- **Lesson-disposition rule:** every lesson is dispositioned in exactly one of three ways — (a) encoded as a rule, gate, check, or script, and filed in this playbook or the relevant procedure; (b) filed as an action item with an owner; or (c) explicitly recorded as considered and not adopted, with the reason. A lesson with no disposition is an open item and ages in the register.
- **Blamelessness check:** a postmortem that assigns personal blame instead of a pipeline cause is returned for rewrite. Causes live in procedures, gates, and records — that is what makes them fixable.

## Escalation exits

- A full independent audit whose findings are founder-domain (a ruling change, money, publication, ratification, conflicting rulings): exits as one decision with the audit report as evidence.
- An action item that sits unclosed across two weekly burn-downs with no progress recorded: exits to the escalation ladder at the owning coordinator's rung, with its age — the same teeth as blockers and markers.
- A lesson that requires changing a founder ruling to encode: the encoding waits for the ruling; the postmortem files the proposed rule as pending, and the ask exits as one decision. The postmortem itself never silently encodes a rule the founder has not ruled.
- Everything else — procedure fixes, gate additions, record corrections inside standing approvals — is done in line, in the same cycle, not escalated.

## Records it writes

- End-of-run, end-of-day, and end-of-week postmortem records.
- Full independent audit reports for major disappointments, with their evidence sets.
- The action-item register, updated every cycle, with closures evidenced and ages shown for open items.
- Playbook amendments encoding ruled lessons, each citing the postmortem it came from — so any rule in this playbook can be traced to the disappointment or success that taught it.
