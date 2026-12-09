# Floor 6 — Quality and Operations: Handover

This floor produces no factory output of its own, so its handovers are oversight handovers: corrections, decisions, alerts, and certifications.

## Receives

| From | What | How it is checked |
|---|---|---|
| Every floor | Records, counts, and state claims | Read at the primary source, never from a summary |
| Every floor | "More work needed" markers | Each marker must have a named consumer; an unconsumed marker older than one cycle becomes a dispatch duty |
| The fleet | Launch ledgers and job-guard run directories | These are the utilisation census; load samples are supporting evidence only |
| Builders on any floor | Claims, changes, and results for verification | Verified in a separate context by the Verification Desk |
| Any floor | Notice of a completed job | Chain completion is checked: the recorded successor must actually have fired |

## Delivers

| To | What | Form |
|---|---|---|
| Owning floor | In-line drift corrections, verified | Corrected in the same run, inside standing approvals |
| Founder | Drift that needs a founder decision | One decision, with evidence — never a stream of separate asks |
| All floors | Stop-risk alerts | From the hourly stop-risk watch, as soon as a stoppage danger is seen |
| Floor-managers round-up | Ōno Circle waste findings | Daily findings, feeding the round-up when utilisation drops below the ideal |
| Requesting floor | Verification certifications and seal-registry entries | Certification from a separate context; the seal records the exact input set |
| Floor 1 | The metrics ledger, kept current | Routine quality control owns the ledger |

## Gates

- **Verification gate:** Nothing is delivered or shipped on the strength of its builder's own context. Independent verification in a separate context comes first.
- **Seal gate:** A sealed claim is reused without re-verification only while its seal is intact and only inside its sealed input set. Outside that set, it is a new claim and goes through verification again.
- **Escalation gate:** Drift inside standing approvals is corrected in line. Drift outside them is escalated as one founder decision with evidence. Nothing in between: no silent fixes beyond approval, and no escalation of what standing approvals already cover.
- **Independence gate:** The Verification Desk never reports to a floor it certifies. A handover that would route a certification through the certified floor is refused and rerouted.
- **Postmortem gate:** A major disappointment — lost work, a wrong claim delivered, a gate failure, or a user-visible defect — triggers a full independent audit of the affected pipeline, not just a fix. Source: founder rule, 2026-11-18. Routine postmortems run at end-of-run, end-of-day, and end-of-week cadences, blameless, with findings filed and the playbook updated with the resulting rules.
