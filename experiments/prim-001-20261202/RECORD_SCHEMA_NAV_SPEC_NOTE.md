# PRIM-001 — Record schema note: Navigator decision spec coverage (append-only input note)

Filed 2026-12-02 ~17:06 CT, alongside the adoption of the Navigator decision spec
(founder spec 2026-12-02 ~16:57–17:06 CT; canonical text: the "Navigator decision
state machine" subsection of `~/workspace/custom-skills/solution_finding_harness/SKILL.md`).

Purpose: check RECORD_SCHEMA_V1's existing fields against the spec's states and
transitions, and list what a future schema revision would need. **Nothing in this
note amends the schema.** Proposed additions are marked PROPOSED; adopting them is
the PRIM-001 lane's call at its next schema revision. This note is the input.

## What schema v1 already captures

- `decision_trace[]` (chained runs): every navigator decision (proceed / replan /
  substitute) with its trajectory point. This is the skeleton the spec's transition
  log hangs on — decisions are recorded, in order, at trajectory points.
- `attempts[]`: per-attempt `subgoal_fed` (exact string), `attempt_index`,
  `steps_used` / `frames_used` / `wall_s` (per-attempt consumption, added by the
  §13 revision), `outcome` (completion / §6 failure class), and `end_state`
  telemetry observables. Attempt-level cost and outcome accounting exists.
- `verdicts`, `pin_id`, `version_tuple`, `artifacts` (trace/replay/manifest
  hashes): provenance and reproducibility fields the spec's evidence requirement
  relies on.

## Gaps against the spec (PROPOSED additions, not adopted)

1. **State identity.** `decision_trace[]` entries carry a decision verb
   (proceed / replan / substitute) but no spec state ID. PROPOSED: a `nav_state`
   field on each decision-trace entry, valued from the spec's state set
   (FEED_FIRST / MONITOR / VERIFY_AND_ADVANCE / REPLAN / STUCK), plus explicit
   `from_state` → `to_state` on each transition so the machine's path through a
   run is reconstructible from the record alone.
2. **State-3 verification outcome.** The spec's load-bearing distinction —
   subgoal verified complete vs actions-ended-but-not-achieved — has no dedicated
   field; today it would have to be inferred from `attempts[].outcome` +
   `end_state`. PROPOSED: a per-attempt `verification` block: success condition
   checked, verification outcome (verified_complete /
   actions_ended_not_achieved), and which navigator gear made the call
   (fast / deliberative).
3. **Stuck vs veering diagnosis.** The spec requires STUCK (no progress within
   the window) recorded distinctly from veering. The §6 failure taxonomy may or
   may not separate them; the decision trace does not carry the diagnosis.
   PROPOSED: a `diagnosis` field on replan-triggering trace entries
   (veering / stuck), with the progress evidence (window, observed change) cited.
4. **Replan payload.** State 4 requires the plan-update request to carry the
   currently observed state. No field records what was sent. PROPOSED:
   `replan_request` on the trace entry: observed-state summary or artifact hash
   of the state snapshot carried, plus the revised subgoal when it is fed.
5. **Budget counters.** D5/D6 bounds exist as rulings, and per-attempt
   consumption is recorded, but no counters tie a run's consumption to its
   budgets. PROPOSED: run-level `budgets` block: replans used, retries used,
   per-attempt budget basis (D5 formula reference), explore-budget consumption,
   and an `exhausted` flag — the evidence the PIPELINE_FAILURE terminal cites.
6. **Terminal type.** A run's ending is implicit in outcomes. PROPOSED: a
   run-level `terminal` block: `terminal_type` (SUCCESS / NO_PLAN / TIMEOUT /
   PIPELINE_FAILURE / SAFETY_STOP) and, for the failure terminals, the report
   text or its record reference (the D6 wording of record where applicable).
7. **Safety events.** No field records a safety stop's trigger. PROPOSED:
   `safety_event` (collision / joint_limit / unexpected_contact + telemetry
   reference) on the terminal block when terminal_type is SAFETY_STOP.
8. **Transition timing.** Decision-trace entries carry a trajectory point;
   PROPOSED: also record physics-time position (step index) per transition,
   consistent with the harness's trajectory-recording practice (trace time is
   physics time), so flag latency and gate latency are measurable from records.

## Training-data framing (why these fields matter beyond audit)

Per the founder's 2026-12-02 ruling, decision traces are training data for the
shared Planner/Navigator harness and FL weights — an RL dataset. Fields 1–6 above
are exactly the state / action / outcome structure an RL record needs: state ID,
transition, verification outcome, diagnosis, budget state, terminal. A schema
that captures them makes every chained run training-data-usable by construction;
a schema that doesn't leaves the trace as audit prose. This is the design intent
the next revision should be judged against.
