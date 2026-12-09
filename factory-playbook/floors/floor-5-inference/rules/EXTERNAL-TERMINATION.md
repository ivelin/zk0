---
id: EXTERNAL-TERMINATION
kind: ruling
state: ruled
source: founder-ruling
source_ref: "Founder ruling, 2026-12-02"
scope: [floor-5-inference, driver, runtime]
owner: floor-5-inference
implementation: none
operative: "No driver model emits a stop signal; termination of an episode is external to the model and belongs to the runtime."
---

# External Termination

No driver model emits a stop signal.

Termination is external to the model. The runtime, not the model, ends an episode.

## What this means in practice

- Do not design a run, a training target, or an evaluation that expects the driver model to decide when an episode is over.
- The runtime owns episode boundaries. It starts the episode, it ends the episode, and that ending is part of the run record.
- If a model appears to "stop on its own," treat that as model behaviour inside the episode — for example, ceasing to move — not as termination. The episode ends when the runtime ends it.

## Why

A model that controls its own termination can hide failure by ending early, and a model that never signals a stop can run past the point where its actions are useful. Keeping termination outside the model keeps episode length, success judgement, and safety under the runtime's control, where they can be logged and measured consistently across every run.
