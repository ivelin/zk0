# Floor 3 — Training: Handover

## Receives

### From Floor 1 (data sourcing and certification), via Floor 2 (packaging)

- **What:** a frozen, hash-pinned corpus snapshot: the package list plus
  the manifest hash that together form the freeze record.
- **Gate:** the frozen-snapshot consumption contract
  (`rules/FROZEN-SNAPSHOT-CONSUMPTION.md`). Floor 3 verifies the hash
  before consuming; a snapshot that does not verify is not consumed, and
  the mismatch is reported to the delivering floor.
- **Note:** Floor 3 receives data only in this form. Uncertified or
  unfrozen data is not a training input.

### From Floor 4 (evaluation)

- **What:** registered readouts for checkpoints this floor delivered,
  including interim readouts during a run sequence.
- **Gate:** the readout follows Floor 4's preregistered design. Floor 3
  acts on readouts — adjust data, fidelity, or recipe first; federate
  last — and does not re-score or reinterpret them as its own
  measurements.

## Delivers

### To Floor 4 (evaluation)

- **What:** trained checkpoints for scoring, each with its run record:
  the freeze record cited, full configuration, budget accounting
  (steps × batch size × views = total images seen), and checkpoint
  verification entries.
- **Gate:** the checkpoint must verify as full state (hash plus reload)
  before handover, and any staged copy Floor 4 receives is the pinned
  canonical copy or is hash-verified against it. A checkpoint found
  corrupt in staging is restored from the canonical store's pinned copy
  before scoring, and the corruption is reported.

### To the factory record

- **What:** run records, smoke manifests, and pre-flight records for
  every run, filed with the run.
- **Gate:** a run without its records is treated as incomplete, however
  it ended.

### Back to Floor 1 and Floor 2

- **What:** upstream requests when the loop's adjust step points there:
  more data, different data, fidelity or packaging fixes.
- **Gate:** requests name the readout that motivated them, so the
  receiving floor can judge priority against its own queue.
