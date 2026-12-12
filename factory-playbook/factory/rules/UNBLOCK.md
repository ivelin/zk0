---
id: UNBLOCK
kind: ruling
state: implemented
source: founder-ruling
source_ref: founder ruling, 2026-12-09 (standing unblock doctrine, restated with force); founder ruling, 2026-12-08; founder pre-authorization, 2026-12-07
scope: [status-reports, job-launch, sourcing, judging, certification, brief-writing, panel-seating, spend]
owner: main agent
implementation: factory-playbook/escalation/unblocking-and-escalation.md
operative: A blocker is attacked by the agent that detects it, in the same cycle; it reaches the founder only with an expert panel's no-consensus record attached, and it may never be reported a second time without a remedy attempt or a panel record.
---

# Unblock doctrine — the escalation ladder is an obligation, with a clock

A blocker is never a founder item by default. The agent or routine that
detects a blocker owns its resolution, on this ladder:

1. **Same cycle — resolve it yourself.** On detecting a blocker, the
   detecting agent attempts resolution within its authority in the SAME
   cycle that detects it. Reporting the blocker is not the remedy and
   never substitutes for the attempt. Remedies are dispatched through
   the owning lane coordinator (the no-bypass rule binds: fix or seat
   through the coordinator, never around it). Where the vacancy IS the
   coordinator, seating the coordinator is the remedy — it is rung 1,
   not an escalation.
2. **Within one cycle — panel it.** If the remedy is contested, or
   beyond one agent's authority or competence, convene an expert panel
   (three model families, separate contexts, engines named) within one
   cycle of the detection. The panel's record is the evidence that the
   remedy was genuinely contested and what it concluded.
3. **Founder — only on no consensus.** Escalate to the founder ONLY
   when a panel has been convened and reached no consistent consensus,
   and attach the panel's no-consensus record to the escalation. An
   escalation without that record is not an escalation; it is a report,
   and it is governed by the one-report rule below.

## The one-report rule

A blocker may be **reported at most once** without an attached remedy
attempt (rung 1) or panel record (rung 2). A second report of the same
blocker with neither attached is a **violation of this rule, and is
named as such** in the report that commits it. Standing blockers are
still re-reported with their age (the drift audit's reporting-age rule
stands) — but every re-report after the first must carry its unblock
record: a remedy dispatched and its outcome, or the panel record, or
the lawful escalation. A remedy line with no outcome is not an unblock
record. Age is never a substitute for action.

**An escalation comment is not an unblock outcome.** A comment that asks
the founder to confirm work the standing rulings already authorize does
not clear a blocker. A quality-control order with no uptake does not clear
it. The pre-authorized act is performed through the owning lane
coordinator's channel in the detecting cycle. Source: ACTION_PLAN.md
step 2 and INNER_LOOPS_RECOMMENDATION.md step 2 (2026-12-12).

A report that states only that work has stopped, and that carries no
unblock record, is a stoppage-only report. It is a defect. It is never
a deliverable.

Provenance for the stoppage-only sentence and the outcome requirement:
ruling date 2026-12-09; decider the founder; source the founder ruling
of that date restating the unblock doctrine. Last verified: not yet
independently verified (entry recorded 2026-12-09; the builder does
not certify this entry).

## Why this rule exists

On 2026-12-09 the corpus-build coordinator chair was found to have sat
empty while its EXTEND_NEEDED marker aged 24 drift-audit cycles: every
routine that saw the vacancy reported it, none seated the coordinator,
and the reports framed the vacancy as a parked item awaiting the
founder. Nothing in any ruling made it a founder item. The founder
restated the doctrine the same morning (source_ref above) and ordered
its mechanical form: this rule, plus a forcing step in the routines
that report blockers, so that a report without an unblock record is
incomplete by construction rather than by someone's memory.

## Implementation

Two parts (built 2026-12-09; stale census check added 2026-12-12):

1. **The forcing step in the reporting routines.** The routine quality-control job carries step **2H** and the factory drift audit carries an **UNBLOCK RECORD** section:
   for every blocker, stalled marker, or idle-with-backlog condition the
   run reports, its report must carry one `UNBLOCK RECORD:` line —
   blocker · remedy dispatched this cycle and its outcome (or panel
   convened, with its record path) · or the escalation with the
   no-consensus record. A line that names a remedy and omits the
   outcome does not satisfy the check. A run
   whose draft reports a blocker with none of the three is instructed to
   treat its own report as incomplete and dispatch the remedy before
   closing — through the owning coordinator per the no-bypass rule;
   where the vacancy is the coordinator, seating the coordinator is the
   remedy.
2. **The gate.** The stale-record check (`tools/check_stale_census.py`)
   scans factory census JSON and exits non-zero when the census is stale,
   a box is classified two ways, a record header is newer than its body,
   or a blocker is reported again with no unblock outcome (ACTION_PLAN
   step 2, 2026-12-12). The escalation manual still governs draft
   reports: a draft that reports a blocker without an unblock outcome
   exits non-zero. Cron steps execute `check_stale_census` on the
   census artifact each cycle and treat an incomplete draft as blocking
   closure when the draft reports a blocker.

## Limits

This rule does not widen anyone's authority: remedies stay inside
standing approvals, the certified-data gate, the job guard, the
whole-box ceiling, and the no-bypass rule. Founder-domain acts (money,
publication, ratification, launch-as-claim) remain the founder's — but
an item is founder-domain because a ruling says so, never because an
agent found it hard or a seat was empty.