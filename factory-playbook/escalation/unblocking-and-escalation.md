# Unblocking and Escalation Manual

A factory that reports blockers without clearing them is not blocked — it is idle by choice. This manual defines how blockers are inventoried, worked around, and, only when they truly belong to the founder, escalated. Its governing principle: gates judge what may be called certified; they never stop work. Everything runs as a closed loop — first approximation, test, feedback, improve — and idle capacity beside dispatchable work is a defect, not a state.

## The unblock loop

### One census

All blockers are inventoried in **one census**, maintained by routine quality control. A blocker that lives only in a lane's chat, a worker's context, or a verbal report does not exist for the factory — and a blocker in the census is owned: every entry names the blocker, the work it blocks, the owning lane coordinator, and what has been tried.

### The teeth rule

**No blocker sits unchanged across three hourly cycles without a workaround attempt on record.**

Source: the factory's standing unblock discipline (adopted 2026-11-29; sharpened 2026-12-04, after a stall in which a blocked claim was carried for cycles without being verified at the source), itself hardened after a utilisation failure in which a blocker was reported every cycle for hours while no order to fix it was ever issued. A quality fix that sits for more than one cycle becomes a direct order through the owning coordinator, not another report. At the third cycle, the census entry must show either a workaround attempt or an escalation that meets the escalation standard below. "Still blocked" is not an entry state; it is a failure of the loop.

A report whose only content is that work has stopped, and which carries no unblock record, is a stoppage-only report. It is a defect, never a deliverable. The unblock record is one of three: a remedy dispatched and its outcome; a panel record; or a lawful escalation. A blocker reported a second time without a remedy record is a named violation of rule `UNBLOCK`.

Provenance for this paragraph: ruling date 2026-12-09; decider the founder; source the founder ruling of that date restating the unblock doctrine. Last verified: not yet independently verified (entry recorded 2026-12-09; the builder does not certify this entry).

### Verify the blocked claim at the source

A blocked claim — "the key is missing", "the quota is exhausted", "the access was denied", "the file is not there" — is a **state-of-world claim**, and it is verified at the primary source before it is accepted.

- A lane's framing of its own blocker is never accepted at face value.
- The verifier checks the authoritative field at the source: the actual credential store, the actual quota record for every pool, the actual file, the actual log.
- When the source contradicts the claim, **the correction itself is the workaround**: the census records what the source actually showed, the false blocker is cleared, and the work resumes in the same cycle.
- When the source confirms the claim, the census records the source, the field checked, and the time — so the next cycle does not re-litigate a verified fact, and a later cycle can re-check it cheaply.

## Parked items

An item is parked only under a ruling. Every parked item carries:

- **Its governing ruling** — the decision that parked it, with its date.
- **Its trigger** — the observable condition that ends the park.

Rules:

1. **When the trigger fires, the item converts to execution inside standing approvals.** It does not wait for a fresh decision, a fresh ask, or a convenient moment. The trigger firing *is* the decision, made in advance by the ruling that parked the item.
2. **Items are re-checked against standing rulings every cycle.** A ruling made after the park may already govern the item, lift the park, or change its trigger. Before any parked item is presented as an open question, the record is checked for whether it was already decided.
3. A parked item whose trigger cannot be observed — because the signal lives somewhere no seat reads — is a defect of the same kind as a handover trigger the receiver cannot access. Fix the observability; do not accept the park as stable.

## The idle-capacity ladder

Utilisation is read from the launch ledger and the job-guard run directories first, and from live load samples second — short jobs of one to three minutes vanish between load samples, so a load census alone will call a working box idle and an idle box's history invisible.

When capacity is idle beside dispatchable work, the ladder runs by consecutive hourly cycles:

- **First idle cycle:** dispatch the work through the owning coordinator — or name the exact gate that prevents dispatch. "Waiting" without a named gate is not a dispatch outcome.
- **Second consecutive idle cycle:** attempt a workaround inside standing approvals — re-seat the work, split it, move it to another box — and record the attempt.
- **Third consecutive idle cycle:** dispatch under standing approvals without waiting, and report it as done. Idle-capacity use is pre-authorised. Source: founder ruling, 2026-12-07 — *"You don't need to wait for me to utilise idling capacity. Just do it."*

### Gated idleness does not count

Idleness is **gated**, and does not advance the ladder, only when the gate is one of:

- A named founder ruling that holds the specific work.
- A live-verified quota wall on **all** judge pools — verified at the source for each pool, not inferred from one pool's failure. A quota wall on one judging route is never a judging stop while another authorised route stands.
- The certified-data gate: the work's input has no individually certified data to consume.

A plan preference, a sequencing habit, or "the coordinator has not got to it" is **not** a gate. Gated idleness is reported as gated, with the gate named and its evidence cited, every cycle it persists.

## Chain completion

Work in the factory runs in chains: one job's completion is the next job's trigger.

- When a job completes, **its recorded successor must actually fire**.
- A silent chain end — a completed job, a successor on record, and no successor running — is a defect. It is found by audit (the drift audit's chains class, and routine quality control's chain check), not by waiting for someone to notice missing output.
- The fix is made in the same cycle the defect is found: the successor is ordered **through the owning coordinator**. The finder does not run the successor around the coordinator, however urgent the gap looks.

## Markers

A "more work needed" marker — more data needed, bench extension needed, re-judging needed — is a work order, not a note.

- **Every marker has a named consumer.** The default consumer is the owning lane coordinator. Routine quality control is the guarantor: if the named consumer does not consume, quality control dispatches consumption.
- A marker unconsumed for **more than one cycle** is a dispatch duty, not a status.
- **The marker's age is reported every cycle until it is consumed.** A marker that stops being reported has not been resolved; it has been lost. The founding failure for this rule: a bench-extension marker sat unconsumed for roughly twenty-one cycles while tranches were seated by hand around it — the fix was never more relays, it was the consumer doing its job.

## The escalation ladder

Escalation climbs one rung at a time, and each rung has exactly one job.

1. **Worker.** Attempts the work; on a blocker, records it in the census with evidence and hands it to the lane coordinator. A worker does not sit on a blocker.
2. **Lane coordinator.** Owns the lane's blockers, chains, and markers. The remedies for a failing coordinator are, in order: **fix it** (steer it through its own channel), **fire it**, or **replace it** (close it and respawn with a full state handover). **Never bypass a coordinator** — a parallel direct dispatch around a coordinator recreates duplicate ownership, the factory's recorded failure mode for lane work.
3. **Routine quality control / drift audit.** Corrects drift **in line, inside standing approvals**, in the same run it is found. This rung does not merely report founder-domain drift either — it assembles it into the single decision the next rung needs.
4. **The founder.** Receives **one decision, with evidence**, and only for founder-domain items:
   - A ruling change.
   - Money.
   - Publication.
   - A ratification.
   - Two rulings in conflict.

### The escalation standard

Every escalation, at every rung, states four things:

1. **The finding** — what is wrong, in plain language.
2. **The evidence at the source** — the field, record, or log that shows it, not a summary of a summary.
3. **What was already tried** — the workaround attempts on record, per the teeth rule.
4. **The decision needed** — the exact choice being asked, stated so it can be answered in one reply.

An escalation missing any of the four is returned to its author, not forwarded upward.

### Re-raising

An unresolved escalation is **re-raised every cycle, with its age**. Silence is never assent, and an escalation that disappears from the report is treated as lost, not resolved — the same rule as for markers.

## What never escalates as a question

The following are never put to the founder, or to any higher rung, as open questions:

- **Anything a standing ruling already governs.** Check the record first. Re-asking a settled decision is a defect, and presenting a settled item as open misleads the decision-maker.
- **Anything inside standing approvals.** Do it, and report it as done.
- **Idle-capacity use.** Pre-authorised by the founder ruling of 2026-12-07 quoted above. Dispatch it; report it; do not ask.

Escalation is for genuine founder-domain decisions. Everything else is work, and work is done, not asked about.
