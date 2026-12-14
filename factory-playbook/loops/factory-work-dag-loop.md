# Loop Blueprint: Factory Work Diagram Loop

## Purpose

Keep a single living diagram of all factory work — every lane's tasks as nodes, their dependencies as edges — that is always current, always derived from the lane records, and always shows two things at a glance: the **ready frontier** (work that could start now) and the **bottleneck of the moment** (the node or gate the factory's throughput currently waits on). Allocation of compute and attention follows the bottleneck of the moment. Without this loop, allocation follows whoever reported last, and idle capacity beside ready work goes unseen.

## Trigger and cadence

- **Cadence:** refreshed hourly.
- **Trigger:** the hourly schedule; also refreshed on demand when a lane completes a node, a new node is registered, or routine quality control finds the diagram disagreeing with a lane record.

## Inputs

- Lane records from every floor: task registers, run records, entry logs, belt counts, census records, and chain records.
- The blocker census and the marker register maintained by routine quality control.
- Standing rulings that hold, gate, or trigger nodes — read from the ruling record, not from a lane's summary of it.

All inputs are read at their source records. The loop never accepts a lane's verbal state as a node state.

## State it persists (and where)

- **The diagram record:** the current node and edge set, each node carrying its state, its owning lane and coordinator, and its evidence pointer.
- **Per-node evidence pointers:** for every node, a pointer to the source record that establishes its state — so any reader can re-verify a node's state in one step, and no node's state rests on this loop's own assertion.
- **The bottleneck and ready-frontier record** for each refresh, kept as a history so drift in allocation can be audited over time.

The diagram is **never hand-edited state**. Node states change only by re-derivation from lane records. A hand edit to the diagram is drift by definition, and the next refresh must overwrite it.

## Checkpoint and resume procedure

- A refresh is a pure re-derivation: read the source records, compute the diagram, write the diagram record.
- **Kill-and-resume expectation:** a refresh killed at any point loses nothing. The previous complete diagram record stands until the next refresh writes a new one atomically (write to a temporary record, then rename). Resume is simply running the refresh again; there is no partial state to repair.
- Because re-derivation is the resume procedure, this loop's resume is demonstrated by construction on every cycle — but the atomic-write rule is mandatory: a half-written diagram record must never be the record a reader finds.

## Sandbox bounds

- Read-only against every lane record. The loop writes only its own diagram record and its refresh history, in its own working directory.
- Runs under the job guard with a small resource cap: a refresh is a reading and computation task, not a compute job, and must never compete with the work it diagrams.
- It dispatches nothing itself. Dispatch belongs to lane coordinators acting on the ready frontier; this loop's output is the shared picture they dispatch from.

## Quality gate

- **Consistency check, every refresh:** every node state in the new diagram must carry an evidence pointer to a source record that, read now, shows that state. A node whose evidence does not check out is marked unverified in the diagram — never silently carried at its previous state.
- **Completeness check:** every task present in a lane record appears as a node. A lane record with no node, or a node with no lane record, is reported to the drift audit as a records-drift candidate in the same cycle.

## Escalation exits

- A node blocked with no named gate, beside idle capacity: exits to the idle-capacity ladder in the unblocking and escalation manual, through the owning coordinator.
- A bottleneck that is a founder-domain item (a ruling change, money, publication, ratification, or conflicting rulings): exits as one decision with evidence, assembled by routine quality control.
- Everything else — stale nodes, missing evidence, diagram/record disagreement — is corrected in line or handed to the drift audit; it does not escalate.

## Records it writes

- The diagram record, replaced atomically each refresh.
- A refresh history entry per cycle: time, nodes added / removed / changed, the bottleneck named, the ready frontier listed, and any unverified nodes with their reasons.
