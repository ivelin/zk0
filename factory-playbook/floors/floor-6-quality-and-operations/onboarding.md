# Floor 6 — Quality and Operations: First Shift

## Read order

1. This floor's blueprint — the six things this floor owns, and its one hard structural rule: the Verification Desk never reports to a floor it certifies.
2. The rule that the builder is not the verifier.
3. The rule on claim sealing.
4. The procedure for the standing drift audit.
5. This floor's key metrics and handover.

## First tasks

1. Run one utilisation census the correct way: from launch ledgers and job-guard run directories first. Note what a load sample alone would have missed — short jobs vanish between samples.
2. Pick one open marker — a "more work needed" note from any floor — and confirm it has a named consumer. A marker without a consumer, older than one cycle, is a dispatch duty, not a note.
3. Pick one sealed claim from the seal registry and check it against its recorded input set. Confirm the claim, as currently quoted, stays inside that set. A claim quoted outside its set is a new claim.

## Known traps

- **Never accept a blocked claim from a summary.** Verify blocked claims at the primary source before accepting them. A blocker reported second-hand is a claim, and claims are checked.
- **Never judge utilisation from load samples alone.** One-to-three-minute jobs vanish between samples. The launch ledger and the job-guard run directories are the census; load is supporting evidence only.
- **A completed job is not a completed chain.** Check that a completed job's recorded successor actually fired. Chains break silently at the handoff.
- **Silence is the correct output of a clean audit run.** The drift audit stays silent on clean runs. Do not manufacture a report to prove the run happened; the ledger is the proof.
- **Unresolved drift is re-reported with its age.** Every run, until it clears. Dropping an item because it was reported before is how drift becomes permanent.
- **Never let a builder certify its own work — including this floor.** If you built it, someone in a separate context verifies it. No exceptions for small changes.
