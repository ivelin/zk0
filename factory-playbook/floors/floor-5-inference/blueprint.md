# Floor 5 — Inference

## Charter

Floor 5 is where a model acts.

It owns the chained runtime that turns a task into action: Planner, then Navigator, then Driver, with a confirmation-gated bridge between planning and acting, and the Safety Guard operating alongside the bridge at inference time.

It also owns:

- Decision traces from every chained run
- The node harness that carries trained models onto real arms
- Real-arm deployment

This floor trains nothing and certifies nothing. Its performance records flow to Floor 4 for measurement.

## Inputs

- A task statement and a Planner map for the scene
- Trained models delivered from Floor 3, through Floor 4 measurement
- Certified scenes and task definitions from earlier floors
- Subgoals that meet the subgoal contract: a verb plus its referent, its destination, and its release or completion condition

## Outputs

- Chained end-to-end runs, executed by the runtime
- A complete decision trace for every chained run
- Safety Guard intervention and silence traces for every run
- Real-arm deployment records from the node harness
- Run records delivered to Floor 4 for measurement

## Workstreams

### 1. Chained runtime

Planner, Navigator, and Driver run as one chain. The bridge between planning and acting is confirmation-gated: a plan does not become action without passing the gate.

Termination is external. No driver model emits a stop signal. The runtime, not the model, ends an episode. Source: founder ruling, 2026-12-02.

### 2. Safety Guard in operation

The Safety Guard operates at inference time alongside the bridge. Whether it intervenes or stays silent, that outcome is part of the run record.

### 3. Decision traces

Every chained run logs its decisions. This is a standing instruction: log everything. When a chain fails, Floor 4 attributes the failure back to components through these traces.

### 4. Node harness and real-arm deployment

The node harness carries trained models onto real arms. Deployment is an inference act: the model acts in the physical world under the same bridge, guard, and tracing discipline as in simulation.

## Assets

- The Planner / Navigator / Driver runtime
- The confirmation-gated bridge
- The Safety Guard, in its inference-time role
- The node harness for real arms
- Decision-trace logs for every chained run

## Boundaries

- This floor trains nothing. Training belongs to Floor 3.
- This floor certifies nothing. Certification belongs to the panel process and to Floor 6 oversight.
- This floor does not set its own success bar. Chained end-to-end whole-task performance is measured by Floor 4 against the registered bar.
- Driver responsibility follows measured confidence, never enthusiasm. The factory's own driver runs first. Per-family Driver responsibility migrates gradually as measured chained-holdout confidence grows. Source: sequencing of record, 2026-12-02.
- A video that appears in a report is not evidence of an outcome. Outcomes are judged from logged state plus a full-video reading.
