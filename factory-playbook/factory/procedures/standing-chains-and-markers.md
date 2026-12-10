# Standing chains and markers

Cross-lane returns are consumed by standing routine steps keyed on
marker contracts. They are not consumed by whichever chair happens to
be occupied. Every promotion or reconciliation step belongs to a named
section of a named procedure and names the consumer role that runs it.

Registry of marker contracts:
`~/workspace/sop-registry/markers/`.

SOP rules that sit beside those contracts:
`~/workspace/sop-registry/rules/`.

Owner of this procedure: the factory operations lead. Guarantor that
the steps actually run: routine quality control, every cycle of the
routine quality-control loop.

## The pattern

1. The producer writes the return as a marker file in the registry.
   The file carries the contract fields below. A return that exists
   only in a chat is not a marker.
2. The consumer named on the marker performs the named procedure
   section on that section's cadence. The step runs when the routine
   runs. An empty chair does not pause it. If the consumer seat is
   empty, seating the consumer is the remedy, through that lane's
   coordinator (rules `UNBLOCK` and `NO-BYPASS`).
3. Routine quality control reads the registry every run and checks
   each open marker against its consumer, its max-age, and its
   consumption record.
4. A marker past its max-age with no consumption record is a dispatch
   duty in that same run. The quality-control report lists the
   marker, the consumer role, the age, and either the consumption
   record or an unblock record.

Check: every open marker in a quality-control report has a consumer
role, an age, and either a consumption record or an unblock record. A
marker with none of those is a defect in the report itself.

## Contract fields a marker file carries

The ruling names these fields. Do not treat a marker file that omits
one of them as a complete contract.

1. **Producer.** The role that writes the marker.
2. **Consumer.** The role that consumes it. The consumer is a role in
   a standing step, not a named person and not "whoever is here".
3. **Max-age / escalation.** The age at which an unconsumed marker
   escalates, as that marker's own ruling sets it. When the marker
   file does not set a tighter max-age, the standing marker rule in
   the escalation manual applies: unconsumed for more than one
   routine cycle is a dispatch duty, and routine quality control is
   the guarantor.

Provenance for the pattern and the fields: ruling date 2026-12-09;
decider the founder; source the founder ruling of that date on
standing chains. Last verified: not yet independently verified (entry
recorded 2026-12-09; the builder does not certify this entry).

## Worked example — QC step 2D, scene-fix return

Source: factory practice on 2026-12-09, recorded with this procedure.

- **Producer:** the twin-build lane, when it returns a scene fix.
- **Consumer:** the tier-2 panel lane.
- **Procedure section:** this section. The consumer re-panels the
  package whole. Re-paneling only the repaired piece does not consume
  the marker.
- **Cadence:** every routine quality-control run checks the step.
- **Max-age:** the marker file's own max-age, or one routine cycle
  when the file does not set one.

Steps:

1. The twin-build lane writes the scene-fix marker with the three
   contract fields and the package identity.
2. The tier-2 panel lane re-panels the whole package and writes the
   re-panel record against that package.
3. The quality-control run matches the marker to the re-panel record.
   A match consumes the marker. No match, and the marker is at or
   past max-age: the run dispatches consumption through the tier-2
   panel lane's coordinator and files the age.

Check: a scene-fix marker at or past max-age appears in the
quality-control report with a whole-package re-panel record or with
an unblock record. A re-panel of only the repaired piece does not
clear the check.

## Worked example — QC step 2E, UNPROMOTED_CERTIFIED

Source: factory practice on 2026-12-09, recorded with this procedure.

- **Marker name:** `UNPROMOTED_CERTIFIED`.
- **Producer:** the role that files the certified-but-unpromoted
  state.
- **Consumer:** the coordinator who is filing the reconciliation.
- **Guarantor:** routine quality control.
- **Procedure section:** section 4 of the belt procedure. The
  promotion steps are that section's. This playbook does not restate
  them. The published belt manual beside it is the segmentation belt
  loop ([segmentation-belt-loop.md](../../loops/segmentation-belt-loop.md)).
- **Cadence:** every routine quality-control run.

Steps:

1. The producer writes `UNPROMOTED_CERTIFIED` with the three contract
   fields and the package identity.
2. The coordinator filing the reconciliation performs the promotion
   specified in belt procedure section 4 and writes the promotion
   record.
3. The quality-control run checks every open
   `UNPROMOTED_CERTIFIED` marker. A promotion record from that
   coordinator consumes it. Otherwise the run reports the marker's
   age and dispatches through that coordinator.

Check: every quality-control report accounts for each open
`UNPROMOTED_CERTIFIED` marker with a promotion record or with the
marker's age and an unblock record. Quality control guarantees the
check. It does not perform the promotion in the coordinator's place.

Provenance for steps 2D and 2E: ruling date 2026-12-09; decider the
founder; source the founder ruling of that date naming these two
returns as standing QC steps. Last verified: not yet independently
verified (entry recorded 2026-12-09; the builder does not certify
this entry).
