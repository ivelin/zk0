# Floor 5 — Inference: First Shift

## Read order

1. This floor's blueprint — what the floor owns and what it does not.
2. The rule on external termination.
3. The rule on the subgoal contract.
4. This floor's key metrics — especially which targets are ruled and which are not yet ruled.
5. This floor's handover — what the floor receives, what it delivers, and to whom.

## First tasks

1. Read a complete decision trace from a recent chained run, start to finish. Note where the bridge confirmed, where the Safety Guard acted or stayed silent, and how the runtime ended the episode.
2. Check one subgoal against the subgoal contract. Confirm it carries a verb, a referent, a destination, and a release or completion condition. If any part is missing, the subgoal is not usable.
3. Confirm trace completeness on the most recent runs: every chained run should have a decision trace. A run without a trace is a defect to report, not a run to summarise from memory.

## Known traps

- **Component health is not chain health.** The first chained end-to-end run failed inside the chain, not in any component. Every component worked. The driver veered on the first subgoal and never recovered. Test the chain as a chain.
- **A video that "looks shown" is not evidence.** Outcomes are judged from logged state plus a full-video reading. Do not report an outcome from a thumbnail, a still, or a claim that a video was displayed.
- **The model does not decide when to stop.** Termination is external. If a run design expects the driver model to emit a stop signal, the design is wrong.
- **A certified verb is not a usable subgoal.** A panel certifies only the verb. A subgoal without its referent, destination, and release or completion condition cannot be acted on, however good the verb is.
- **Do not train or certify from this floor.** If a run reveals a training gap or a certification question, record it and hand it to the owning floor. Do not fix it in place.
