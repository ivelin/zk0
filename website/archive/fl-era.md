---
layout: custom
title: The first network — the FL era | zk0
description: The preserved first zk0 network — SmolVLA federated learning with Flower on SO-100 arms, release v0.8.1, from the Austin Robotics meetup era.
permalink: /archive/fl-era/
---

# The first network — the FL era

This page preserves zk0's first network exactly as it was: a federated-learning system for robot arms, built on SmolVLA and the Flower framework, for SO-100 and SO-101 arms. It is the version presented in the talk **“Decentralized Robotics AI”** at the Austin Robotics meetup at HICAM on January 28, 2026.

- [The talk's event page — Meetup](https://www.meetup.com/austin-robotics/events/310607798/)
- [The founder's write-up of the talk — Pirin.ai](https://www.pirin.ai/insights/decentralized-robotics-ai-zk0)

## The code — release v0.8.1

The last stable release of the first network, tagged December 18, 2025:

- [Release v0.8.1](https://github.com/zk0bot/zk0/releases/tag/v0.8.1)
- [The code tree at the v0.8.1 tag](https://github.com/zk0bot/zk0/tree/v0.8.1)
- The node (client) code: [`src/client_app.py`](https://github.com/zk0bot/zk0/blob/v0.8.1/src/client_app.py)
- The server code: [`src/server_app.py`](https://github.com/zk0bot/zk0/blob/v0.8.1/src/server_app.py)

## The checkpoint

The talk-era checkpoint is live on Hugging Face: [ivelin/zk0-smolvla-fl](https://huggingface.co/ivelin/zk0-smolvla-fl). It is described here only by what its own card records (the card's figures come from the run's `metrics.json`):

- A fine-tuned SmolVLA checkpoint (base: `lerobot/smolvla_base`), trained with federated learning using the Flower framework and FedProx; the card states version 0.8.0.
- Recorded run: 1 server round, with client metrics recorded for round 0; 2 clients recorded; 2 local epochs; batch size 16; initial learning rate 0.0001.
- Composite eval loss 0.154 on the evaluation dataset Hupy440/Two_Cubes_and_Two_Buckets_v2 (256 examples).
- Trained on community SO-100/SO-101 LeRobot datasets, used from their owners' own repositories — the card lists them and their licenses.
- Weights released under Apache License 2.0.

An earlier version of the card carried larger figures (250 rounds, 4 clients, a final policy loss) that appear in no artifact in the repository; they were removed from the card, and they are not repeated here.

## The paper

[The zk0 white paper (PDF, December 2025)](https://zk0.bot/docs/zk0-white-paper-Dec-2025.pdf)

## Honest scope

The talk-era run was a local simulation federation — the meetup deck's screenshot shows 10 simulated clients on one machine — and the preserved checkpoint's own recorded run is smaller still: one recorded round, two clients. No live network of external operators is claimed for this era. The network of real desks is what the current zk0 is being built to become — see the [front page](/) for where that stands, stated just as plainly.
