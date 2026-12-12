# Loop Blueprint: Engine Capacity Reset Check Loop

## Purpose

Know, every day, whether the factory's judging-engine capacity has reset or has usable headroom — on each capacity pool the factory draws from, and for the second judging engine whose balance is checked the same way — so lanes waiting on capacity learn it from the record the moment it returns. Serves Floor 6 (quality and operations) and every floor that seats judges.

## Ownership

The oversight runtime runs this loop: it watches the main runtime's fuel, so the check sits outside the runtime it measures. The main runtime's role is to supply its pools' quota state on request and to receive the filed record. The executing runtime chooses its own long-running mechanism for the loop, in its own native terms — this blueprint prescribes the routine, its cadence, its inputs and outputs, and its done conditions, never the mechanism.

## Trigger and cadence

- Daily, mid-morning (founder's timezone).
- One check at a time; checks are short and never overlap.

## Inputs

- The previous state, read from the state file (below) before probing, so change is measured against the last recorded state.
- Each pool's native quota readout, taken directly on the machine that hosts the pool: per model group, the remaining fraction in each window (weekly and five-hour) and each window's reset time. A pool's remaining fraction above zero on the primary model group means capacity is available on that pool.
- One minimal end-to-end confirmation call per pool under test — a trivial prompt by the cheapest route — made once, from a scratch directory. A substantive response means capacity is available; a quota or rate-limit refusal means still walled, and the exact refusal language is recorded.
- The second engine's state on its host machine: its own account or usage readout if it offers one, otherwise one minimal probe call the same way. A balance refusal means exhausted.

## State it persists (and where)

- The engine state file in the factory's research records (`AGY_STATE.md` in the new-scenes research folder): dated state lines per pool — remaining fractions per window, reset times, probe results, and exact refusal language when walled — plus a separately labelled dated line for the second engine.

## Checkpoint and resume procedure

- Each run is self-contained and idempotent: it reads the state file, probes, and appends new dated lines. A killed run leaves the last complete state lines standing.
- **Kill-and-resume expectation:** resume is proven by the state file — a fresh run can state the last recorded state per pool before probing.

## Sandbox bounds

- One probe only per pool or engine per run: never retry-loop a refusal, and never run a real task as the probe.
- A third capacity pool that exists only on paper (an application-programming-interface key mode locked until the founder claims its credits) is not read and never blocks this check.
- The check changes no assignments and seats no work; it only measures and records.

## Quality gate

- A state counts as available only on the native readout plus, where the procedure requires it, the end-to-end probe's substantive response — never on the readout of a different pool or a stale line.
- Refusal language is recorded verbatim; a walled state is never paraphrased into a guess about when it clears beyond the readout's own reset times.

## Escalation exits

- Report to the zk0 chat only on a state change: for the pools, walled to available, one line per pool that changed with the probe or read time; for the second engine, both directions (exhausted to available, available to exhausted, with the refusal language).
- No change means silence; the state lines are the record.
- If a read or probe route itself is broken for a non-quota reason (the tool missing or unreachable), record that exactly in the state file and report it once as a blocker with the error.

## Records it writes

- Dated state lines per pool and for the second engine, in the engine state file.
- Change reports to the zk0 chat, only as above.

## Gaps and ambiguities

- The routine definition names the pools by the accounts and machines that host them today; this blueprint describes them by role (each capacity pool, the second judging engine) so a change of account or host does not rewrite the loop — the current pool-to-account mapping lives in the state file's own record.
