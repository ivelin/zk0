# Finding — Termination is external: no current driver model can say "done"

Filed 2026-12-02, at the founder's direction ("Let's document that", 2026-12-02 ~19:21 CT), after the question was raised in this session ("I thought SmolVLA has a done token", ~18:44 CT) and checked layer by layer — our stack first, then each current model family at its published source. This document is the citable record for the F50 narrative and for zk0 design work.

## 1. The claim

**No current driver model — vision-language-action (VLA) policy or world-action model — emits a task-completion or stop signal.** Every such model's output is actions (and, in the newest generation, imagined future video alongside the actions). Whether a task or primitive is *done*, and the instruction to *stop*, always come from outside the model: a fixed time/frame budget, an environment or benchmark success condition, a human operator, or a watcher layer built around the policy.

This is not a defect of one model or one release. It is an industry-accepted practice that has survived multiple generations of driver models (SmolVLA; GR00T N1 → N1.5 → N1.7 → GR00T 2; π0 → π0.5 → π*0.6 → π0.7). The consequence for any system built on these models: **a completion-detecting, stop-issuing watcher layer — in our architecture, the Navigator — is a stable architectural necessity, not a patch for one weak driver.** Engineering energy belongs in that layer and in the stable, generalizable primitives it supervises, not in waiting for a driver generation that announces its own completion. None is announced.

## 2. Evidence, per model

Each claim below carries its claims-evidence line (source · field · date checked).

### 2.1 SmolVLA (Hugging Face LeRobot) — verified in our own stack

- In our pinned LeRobot 0.7.0 install, a search for `done|terminat|episode_end|end_of_episode` across the entire `policies/smolvla/` directory returns zero matches; `select_action` returns one action tensor and `predict_action_chunk` returns the action-chunk tensor — there is no other output pathway in the policy.
  *Evidence: DGX LeRobot 0.7.0 source, `policies/smolvla/modeling_smolvla.py` (`select_action` line 256, `predict_action_chunk` line 240) · full-text search + return statements · checked 2026-12-02.*
- Both of our trained checkpoints declare exactly one output feature: `"action"`, shape [6]. No done-related field exists in either config.
  *Evidence: CKPT-C (S1-K25-QA) and CKPT-B (centralized) `config.json` · `output_features` field · checked 2026-12-02.*
- Our 300-episode closed-loop eval harness ran its fixed frame budget (1,200 frames; 1,400 for cable) unconditionally — the policy server's reply is read as `resp["chunk"]` and nothing else, so no done signal existed for the runner to read even in principle. The only "done" in the file is the runner's own post-loop stdout bookkeeping line.
  *Evidence: `closed_loop_driver_v2.py` (line 225 `n_frames = args.budget`; `query_policy` line 58; stdout marker line 376) · checked 2026-12-02.*
- Published SmolVLA matches: the paper's architecture (VLM features → flow-matching action expert → a chunk of low-level actions) describes no termination head, done token, or success output.
  *Evidence: "SmolVLA: A vision-language-action model for affordable and efficient robotics", arXiv 2506.01844 · §3 / Fig. 1 architecture description · checked 2026-12-02.*
- The nearest mechanism is **training-time only**: `action_is_pad` masks the tail of a training action chunk that runs past its demonstration's episode end, removing it from the loss (`modeling_smolvla.py` lines 319–354). The training pipeline knows where episodes end; the policy never predicts it. Full detail, including the other nearby-but-different mechanisms (backbone EOS, environment-side flags), is in the companion verdict: [`smolvla-done-token-20261202/VERDICT.md`](../smolvla-done-token-20261202/VERDICT.md).

### 2.2 NVIDIA GR00T N1.5 and N1.7

- GR00T N1.5's model card lists its output as one type: actions, in continuous-value vectors. Its successor N1.7's cards say the same in concrete terms — e.g. the G1-Factory fine-tune's output is "a chunk of 40 actions", each a continuous floating-point vector.
  *Evidence: Hugging Face model cards, GR00T-N1.5-3B and nvidia/G1-Factory-GR00T-1.7 · "Output(s)" sections · checked 2026-12-02.*
- N1.7's headline advance is task- and subtask-level *reasoning* for long-horizon coherence — internal scaffolding in front of the same action-only output. No termination output is described.
  *Evidence: NVIDIA developer forum, "Isaac GR00T N1.7 — Open Reasoning VLA model" early-access announcement (2026-04-17) · "What's new" list · checked 2026-12-02.*
- Benchmark success for these models is defined externally: "an episode succeeds when the task's success condition fires within the 20-second episode" — the environment's condition, on the environment's clock.
  *Evidence: nvidia/G1-Factory-GR00T-1.7 model card · evaluation description · checked 2026-12-02.*

### 2.3 The π family (Physical Intelligence)

- π0.5 introduced generating intermediate high-level semantic subtask plans before decoding low-level actions — the model chooses *which subtask comes next*, which is planning, not termination.
  *Evidence: Physical Intelligence π0.5 release description, as summarised in the robotics model survey at primo.ai/wiki/Robotics · π0.5 entry · checked 2026-12-02.*
- π*0.6 (Nov 2025) adds a VLM value function used for reinforcement-learning post-training on the model's own experience — a *training-time* critic. It is not exposed as a runtime stop output. π0.7 (Apr 2026) extends compositional generalisation on the same pattern. Trials across the family remain externally bounded and externally scored (e.g. π0.5's published results are task-progress scores over fixed trials).
  *Evidence: primo.ai/wiki/Robotics · Physical Intelligence entries (π*0.6, π0.7) · checked 2026-12-02; π0.5 performance record, b2atoms.com model page (arXiv 2504.16054) · trial structure · checked 2026-12-02.*
- Net: the π line is the closest any family comes to the watcher layer — subtask selection and a learned progress estimator — and both still live on the planning/training side of the line. The deployed policy does not announce completion.

### 2.4 GR00T 2 (world action model) — announced, not yet released

- GR00T 2 was previewed as "GR00T N2" at NVIDIA's GTC keynote (March 2026) and formally introduced at CoRL 2026 in Austin on 2026-11-09. Built on Cosmos, it is a world action model: one diffusion transformer jointly predicts the next few frames of video together with a chunk of robot actions, then executes the actions it has just imagined. Its outputs, as published, are imagined video + actions — no termination output is described.
  *Evidence: humanoidsdaily.com, "NVIDIA Unveils GR00T 2 and Open-Sources the Stack Behind It" (2026-11-09) · architecture description · checked 2026-12-02; ctrltechdaily.com CoRL announcement analysis (2026-11) · naming/status corrections · checked 2026-12-02.*
- NVIDIA's own positioning keeps the watcher outside the model: GR00T 2 is described as "a skill model that a separate reasoning model can direct" through its API.
  *Evidence: zeniteq.com, "NVIDIA Announces GR00T 2, Code Due in December" · summary of NVIDIA's research page · checked 2026-12-02.*
- **Status flag: TO-VERIFY.** GR00T 2's weights and code are scheduled for December 2026 and were not publicly inspectable at filing. The claim above is "no termination output is described in NVIDIA's published material", not yet the code-level proof we hold for SmolVLA. Re-verify against the released code/config when it lands.

### 2.5 World models proper (Cosmos 3, Genie 4)

- World models predict worlds, not actions: Cosmos 3 generates physics-aware, action-conditioned video; Genie 4 generates steerable interactive worlds. Holding no controls, they cannot stop a robot — the termination question does not arise inside them.
  *Evidence: tbrain.ai, "World Models & Game Data: Teaching Robots to Imagine (2026)" · 2026 landscape table · checked 2026-12-02; indminds.com, "World Models Explained (2026): Genie 4, NVIDIA Cosmos 3" · system descriptions · checked 2026-12-02.*
- Where world models meet real robots, the watcher pattern reappears: DeepMind's Genie 4 robotics material puts a Gemini model in the loop watching the scene, breaking goals into steps and checking frames to verify each step.
  *Evidence: indminds.com (above) · "Gemini in the loop" passage · checked 2026-12-02.*
- The one partial exception in this space proves the rule by placement: Cosmos Policy (a Cosmos-Predict2 fine-tune for control, ICLR 2026) predicts an action chunk, a future state, **and a value** (expected rewards-to-go), and uses the value for best-of-N test-time planning. A progress signal exists there — but it feeds a planner loop that still owns the episode; it is not a stop output emitted by the policy.
  *Evidence: Cosmos Policy paper, Proc. ICLR 2026 (proceedings.iclr.cc) · abstract + Figure 1 description · checked 2026-12-02.*

### 2.6 Third-party corroboration — the referee pattern, built independently

- Automatika Robotics' EMOS framework wraps a GR00T policy for deployment and states the general rule in its own documentation: "Most VLA policies are open-loop about task completion: they run for a fixed number of steps and then stop, whether the task succeeded or not." Their remedy is a second model — a VLM "referee" that watches the camera and judges whether the task is done; an event on the referee's verdict stops the player.
  *Evidence: EMOS 0.8.0 documentation, "Event-Driven VLA" recipe (emos.automatikarobotics.com) · introduction + referee sections · checked 2026-12-02.*
- In the same framework's VLA component API, goal termination is something the *wrapper* configures — `set_termination_trigger` with modes: after a number of timesteps, on a key press, or on an external event. Termination is a property of the harness, never an output of the policy.
  *Evidence: EMOS 0.8.0 API docs, `agents.components.vla` · `set_termination_trigger` signature · checked 2026-12-02.*

## 3. Why it is this way — our synthesis (labelled as interpretation, not vendor statement)

1. **The training data cannot teach stopping.** Demonstrations end at success, but nothing in the data labels "you are done — stop now" as a decision to imitate. Episode boundaries exist only as bookkeeping (e.g. SmolVLA's `action_is_pad` mask). Imitation learning reproduces what is supervised; termination is not.
2. **Benchmarks do not pay for it.** Success is scored by external checkers inside fixed horizons. A done output would move no leaderboard number, so no lab spends model capacity on it.
3. **Stopping is a different problem class.** Emitting actions is regression over continuous vectors. Declaring completion is verification under uncertainty — and a premature stop directly costs measured success rate, so vendors rationally leave the judgment to the system integrator.
4. **Heritage.** These policies descend from motor controllers, which have always been wrapped by supervisors. The assumption carried over unchanged when the "controller" became a foundation model marketed in agent language.

## 4. Consequences for zk0

Founder-confirmed 2026-12-02 ~19:11 CT, in his words: "our navigator really has to be able to determine timely when a task or primitive is done and instruct stoppage." Filed consequences:

- **The Navigator owns completion.** Timely determination that a task or primitive is done, and the stop instruction, are Navigator responsibilities by design (its fast gear watches for the completion signature; its deliberative gear confirms before the stop or the next subgoal is released). The twin failure modes are already named: idle-arm stall (confirmation too slow) and unchecked continuation (the post-completion drift visible in our own eval recordings, where policies kept acting for the remainder of a fixed budget after the task was already complete).
- **Fast judges for completion.** The direction of travel is fast, cheap completion judges serving the Navigator's fast gear — the same role EMOS fills with its referee and DeepMind with its Gemini watcher, here specced as a component with decision states and logged evidence rather than an ad-hoc appendage.
- **Energy goes to stable, generalizable primitives.** Because the watcher layer is stable across driver generations, the durable investment is the primitive set it supervises: small, reliable, driver-agnostic — measured per (model, task family) and re-probed as drivers improve (PRIM-001).
- **Stop latency is a reported quantity.** PRIM-001's P2 pilot reports STOP LATENCY — frames from a primitive's actual completion to the Navigator's stop — so "timely" is a number the Navigator is held to, not an adjective. (Filed in the PRIM-001 progress log, 2026-12-02 ~19:11 CT.)
- **The overall-task time limit is already in the spec — with one open item.** The founder asked (~19:21 CT) whether the loop design includes an overall task time limit for the case where no solution exists and neither driver nor planner realises it. It does, at three levels: the Navigator decision spec (adopted 2026-12-02) carries terminal state (6) — out of time for the total task → stop, report timeout + incompletion; PRIM-001 D5 bounds each primitive attempt (certified duration ×1.2 plus an early-measurement allowance, hard ceiling 1 min/primitive, total-task time reported on every result); PRIM-001 D6 bounds exploration itself (explore budget exhausted + two-judge panel certification → the pipeline-failure terminal, worded "the pipeline (plan–navigator–driver loop) did not find a solution"). What is **not yet derived** is the per-task *value* of the total-task limit — how it is set for a given task rather than inherited from a generic budget. That derivation is an open item for the P2 ratification package, alongside the other pilot-derived quantities (lockbox size, D7 margins). No number is asserted here, per the no-underived-constants rule.

## 5. Provenance and limits of this finding

- SmolVLA (§2.1) is verified at code level in our own pinned stack and is the strongest leg. GR00T N1.5/N1.7 and the π family are verified at their published model cards / release descriptions. GR00T 2 is verified only to announcement level and is flagged TO-VERIFY on its December 2026 code release. World-model claims rest on published system descriptions.
- Companion records: [`smolvla-done-token-20261202/VERDICT.md`](../smolvla-done-token-20261202/VERDICT.md) (SmolVLA layer-by-layer proof); PRIM-001 records (primitive design, D5/D6 bounds); Navigator decision spec in the solution_finding_harness skill and the 2026-12-02 assessments addendum.
- Founder framing, 2026-12-02 ~19:21 CT: "I did not realize it's an industry accepted practice that survives multiple generations of driver models. Very important." — recorded because it is the reason this finding is filed as a standing design input rather than a session observation.
