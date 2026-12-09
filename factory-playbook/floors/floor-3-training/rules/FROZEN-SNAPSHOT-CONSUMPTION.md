---
id: FROZEN-SNAPSHOT-CONSUMPTION
kind: contract
state: ruled
source: measurement
source_ref: "Floor practice of record: corpus freeze, 2026-12-06"
scope: [floor-3-training, floor-2-packaging, corpus-snapshots]
owner: floor-3-training
implementation: none
operative: "Training consumes only frozen, hash-pinned corpus snapshots, every run cites the freeze record it consumed, and a corrupt staged copy is restored from the pinned canonical copy before use."
---

# Frozen-Snapshot Consumption

Training consumes a frozen, hash-pinned corpus snapshot — nothing else.

- **The freeze record** is the package list plus the manifest hash,
  recorded when the snapshot was frozen. Every run cites the freeze
  record it consumed, so any result can be traced to the exact data the
  run trained on.
- **No quiet edits.** Consuming a snapshot never changes it. A needed
  change produces a new snapshot with a new freeze record, cited by any
  run that uses it.
- **Verify before use.** A staged copy of a dataset or checkpoint is
  hash-verified against the pinned copy before a run or a scoring pass
  uses it.
- **Corruption handling.** A staged copy found corrupt is restored from
  the canonical store's pinned copy before use, and the corruption is
  reported. It is never worked around silently, and scoring or training
  never proceeds on the corrupt copy.

This contract is what makes run records comparable: two runs citing
different freeze records trained on different data, whatever their other
settings say.
