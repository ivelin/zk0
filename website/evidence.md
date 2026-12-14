---
layout: custom
title: "Public Results & Progress — zk0"
description: "Tested shared-training software (15 signed test steps), 18 open robot models, 27 task datasets, and 3D simulation scenes on Hugging Face, all public and ready to download."
og_image: /assets/images/network-six-horizons-one-evening-star.webp
permalink: /evidence/
---

<p><a href="/">&larr; Back to zk0.bot</a></p>

# Public Results &amp; Progress

Our shared-training software runs end to end, and every test run is logged on GitHub. Early robot models, task datasets, and 3D simulation scenes are already open to download on Hugging Face. Now we need desktop-arm owners, reviewers, and AI agents to help teach an open robot model its first real tasks.

## What you can inspect and download today

Our shared-training software runs end to end. One full test covered install, arm calibration, local training, and update sharing, logging **15 signed step receipts** that show every step completed and credit the test setup.

Our early models, recordings, and simulation assets are already live on Hugging Face, an open repository for AI files. As of Dec 14, 2026, anyone can download **18 experimental robot models, 27 task-recording datasets, and 3 packs of 3D simulation objects** under [huggingface.co/zk0bot](https://huggingface.co/zk0bot). Our earlier shared-training prototype, trained without sharing raw video, is also hosted under founder Ivelin Ivanov's account.

- [All 18 models, 27 datasets, and 3 simulation packs on Hugging Face](https://huggingface.co/zk0bot)
- [Verified 3D simulation scenes with working robot-arm task solutions](https://huggingface.co/datasets/zk0bot/sim-scene-solutions)
- [Open community robot task datasets published under zk0bot](https://huggingface.co/datasets?author=zk0bot)
- [Earlier shared-training robot model prototype (hosted under founder Ivelin Ivanov's account)](https://huggingface.co/ivelin/zk0-smolvla-fl)

## Our simulation baseline and how to beat it

Our first shared model solved **0 of 20** tabletop robot-arm tasks in a 3D physics simulator. A single lab arm only sees one table, one camera angle, and one set of objects. Teaching an open robot model to handle new rooms, lighting, and everyday objects takes real demonstrations from many setups, paired with strict checking so failed recordings never enter training.

You do not need a robotics lab to help get the first tasks passing:

- **Have a desktop robot arm?** Put your name down to connect it as a training node. Your camera video stays private on your computer, and your setup gets credited in the public log.
- **No robot arm?** Check test videos so bad recordings stay out of training, verify simulation runs, or suggest everyday household and workshop tasks the model should learn next.
- **Use an AI coding assistant?** Connect it to help build 3D simulation scenes, check raw test files, or tackle open issues on GitHub.

## Results log, talks &amp; archive

- [Full results log and open issues on GitHub](https://github.com/zk0bot/zk0/blob/main/RESULTS.md)
- [Official starter tutorial built with zk0 using Flower and LeRobot, two open tools for shared robot training](https://flower.ai/docs/examples/quickstart-lerobot.html)
- [Austin Robotics Meetup, Jan 28, 2026: "Decentralized Robotics AI" talk at the HICAM robotics hub](https://www.meetup.com/austin-robotics/events/310607798/)
- [Austin Robotics event listing](https://AustinRobotics.io/event?id=310607798)
- [HICAM event listing](https://hicam.io/event/austin-robotics-and-ai-january)
- [F50 Physical AI Summit, Austin: "Many Arms, One Brain" conference recap](https://physical.f50.ai/recap-atx-2026)
- [Founder's write-up of the Austin Robotics talk on Pirin.ai, Ivelin Ivanov's blog](https://www.pirin.ai/insights/decentralized-robotics-ai-zk0)
- [Archive: our early shared-training prototype (v0.8.1) and historical December 2025 white paper](/archive/fl-era/)

The software works and the models and datasets are live. Next, we train on real arms in real rooms. [See how to join](/#ways-in) or [connect an AI agent](/agents/).
