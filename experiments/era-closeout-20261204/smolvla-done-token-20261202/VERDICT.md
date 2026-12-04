> Sanitized for publication (2026-12-04): private local paths replaced with `<run-home>` placeholders, following the FL-grid records pattern. No finding, number, or date was altered.

# Verdict — does SmolVLA have a done token?

**Muse was right: SmolVLA has no done token and no termination prediction of any kind — not in the published model, not in our LeRobot install, not in our checkpoints; its only output is action chunks, and our closed-loop eval ran a fixed frame budget unconditionally.**

Settled 2026-12-02. Founder's recollection checked layer by layer, ours first.

## 1. Our stack — LeRobot 0.7.0 SmolVLA code (authoritative)

Install of record: DGX `<run-home>/zk0-bench-20261117/venv/lib/python3.12/site-packages/lerobot/` (version 0.7.0, the P1-pinned stack).

- A search for `done|terminat|episode_end|end_of_episode` across the whole `policies/smolvla/` directory returns **zero matches**.
- `modeling_smolvla.py`, `select_action` (line 256): ends `return self._queues[ACTION].popleft()` — one action tensor, nothing else. `predict_action_chunk` (line 240): `return actions` — the chunk tensor only. Training `forward` (line 293) returns `(loss, loss_dict)`. There is no other output pathway in the policy.
- `configuration_smolvla.py`: the config declares `chunk_size`, `n_action_steps`, `max_action_dim`, tokenizer and training settings — no done-related field exists to turn on.

## 2. Our checkpoints — CKPT-B and CKPT-C

- CKPT-C (S1-K25-QA, `<run-home>/zk0-flgrid-20261128/configs/S1-K25-QA/outputs/2026-11-29_22-18-24/models/checkpoint_round_120/config.json`): `"output_features": {"action": {"type": "ACTION", "shape": [6]}}` — **action is the only declared output feature**.
- CKPT-B (centralized, `<run-home>/zk0-qa-resume-20261126/runs/centralized/out/checkpoints/015000/pretrained_model/config.json`): identical — `output_features` = action [6] only.
- `grep -i "done|terminat"` on both config files: no matches.

## 3. Our eval harness — the 300-episode closed-loop eval

Runner: DGX `<run-home>/zk0-sim-seat-20261127/closed-loop-eval/closed_loop_driver_v2.py`.

- Line 143: `--budget` is a required argument; line 225: `n_frames = args.budget`; the main loop is `for f in range(n_frames):` — it runs the **full budget unconditionally** (1,200 frames; 1,400 for cable), with no early-exit branch of any kind.
- `query_policy` (line 58): the policy server's reply is read as `resp["chunk"]` and only that — the wire protocol carries an action chunk and nothing else, so there is no done signal the runner *could* have read.
- The single occurrence of the word "done" in the file is line 376: after the loop ends, the runner prints `{"done": True, "outcome_features": feats}` to stdout — its own job-completion marker for the orchestrator, emitted *because* the budget ran out, not a policy output.

## 4. SmolVLA as published

Paper: "SmolVLA: A vision-language-action model for affordable and efficient robotics" (arXiv 2506.01844). Architecture (§3, Fig. 1): a compact pretrained VLM (SmolVLM2, last L−N layers discarded) embeds language + images + state; an action expert trained with flow matching consumes those features and outputs a chunk of n low-level actions a_t…a_{t+n}. The paper describes no termination head, done token, success output, or episode-end prediction anywhere in the architecture or the inference stack.

## What the founder may be thinking of — nearby mechanisms, named precisely

1. **`action_is_pad` — training-side episode-end masking.** When a training sample's 50-step action chunk extends past the end of its demonstration episode, the tail is padded and masked out of the loss: `modeling_smolvla.py` lines 319–354 (`in_episode_bound = ~actions_is_pad`). The *training pipeline* knows where episodes end; the *policy* never predicts it. This is the closest real mechanism to a "done" concept inside SmolVLA's code.
2. **The SmolVLM2 backbone's EOS token.** It exists in the VLM's tokenizer vocabulary, but in SmolVLA the VLM runs as a feature extractor (first N layers only) and never generates text at inference. The instruction enters as input tokens via `TokenizerProcessorStep` (`processor_smolvla.py` line 69). No EOS is ever emitted or read as a signal.
3. **Our own runner's `{"done": true}` stdout line** (see §3) — harness bookkeeping printed after the budget expires; easy to mistake for a policy output if encountered in eval logs.
4. **Environment-side done flags.** Gymnasium-style APIs return `terminated/truncated` from `env.step`, and robot data recorders log episode ends — properties of the environment/recorder, not of any policy. Our driver calls `mujoco.mj_step` directly and SmolVLA training makes no use of a done field.
5. **Other model families that do have an end signal.** LLM planners (SayCan-style) literally emit the word "done" as text; autoregressive token VLAs (OpenVLA, RT-2) generate a fixed count of action tokens per step. SmolVLA is neither — it is a flow-matching continuous-action model, so there is no token stream in its output pathway for an end token to live in.

## Bottom line for the architecture discussion

The statement made to the founder stands as written: the driver cannot say "done," in our stack or in SmolVLA generally. Completion detection has to come from outside the policy — in the eval it was the judges reading the recorded episode; in the zk0 architecture it is the Navigator's verification step.
