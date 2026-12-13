---
title: "zk0 Node Operators Guide — the certified node package, and how joining will work"
description: "How node operators will join zk0: install the node package, run zk0 doctor, pass the calibration gate, train locally, and take part in a federated round — every step producing a signed record. Enrollment opens when the contributor terms publish; today, the door is register interest."
---

# zk0 Node Operators Guide

This guide is for the people who will run zk0 nodes: the desks — a robot arm, a machine to train on, and the person behind them — that teach one shared model together.

It describes the certified node package and the flow you will follow when enrollment opens. It is also honest about where things stand today, in the next section.

## Where things stand

**The node package is built and certified.** All four build slices were independently certified (Verification Desk records V-028 → V-032), and one full-loop dry run — install, calibrate, train, federate — produced **15 signed records**, each one hash- and signature-checked.

**Enrollment is not open yet.** Under Decision 56, external production federation stays blocked until the contributor terms are published, with a working human acceptance flow. When the terms publish, enrollment opens, and people on the interest list are invited first.

**Today's door is register interest.** On the [front page](https://zk0.bot/), the Register interest form asks for a name, an email, and the door you'd walk through. That is the whole ask for now — no application essay, no hardware commitment.

## The three doors

1. **Run a node** — you have an SO-101-class arm and a machine to train on. This is the operator door this guide is mostly about.
2. **Check the work** — no arm needed. Validate other people's work against the task: check episodes, records, and results. Honest checking is a real job here.
3. **Invent a task** — no arm needed. Propose the next task worth learning, with data the harness helps you build and verify.

Doors 2 and 3 are where this goes next: they are the direction, opening as the programme grows — not separate live programmes today.

## The certified flow

When enrollment opens, joining a node follows the flow the certified package was built and dry-run on:

1. **Install the node package.** One package, installed by its launcher — not a hand-assembled environment.
2. **Run `zk0 doctor`.** The package checks your machine and setup and tells you plainly what passes and what doesn't.
3. **Pass the calibration gate.** Your arm and setup calibrate before they can contribute. A desk that hasn't calibrated doesn't train the shared model.
4. **Train locally, on your own data.** Your raw data stays on your machine. Only what the arm learns travels.
5. **Take part in a federated round.** Your node's updates join the other desks' updates in the shared model.
6. **Signed records at every step.** Install, calibration, training, federation — each step produces a signed record, so what your desk contributed is checkable afterwards, by you and by anyone you show it to.

## What you get

In the founder's words: *"Reputation for now and a shared model that increasingly generalizes and becomes more useful across more tasks that benefits you as well as everyone else. Commissioned for private branches is a potential option down the road."*

The signed records are the reputation's receipts: they show what your desk contributed, and the credit follows the work.

## Data and privacy

- Training happens on your machine, on your data.
- Only model updates travel — never your raw demonstrations or footage.
- Every contribution is recorded in a signed record tied to your desk.

## The first network

This package replaces zk0's first, federated-learning-era system — the Flower session flow of the v0.8.1 network, with its own CLI and manual server/client sessions. That system is preserved, exactly as it was, on the [FL-era archive page](https://zk0.bot/archive/fl-era/), with its release and its checkpoint. This guide no longer documents it: it is history, not the way in.

## Community and support

- **Discord**: [zk0 Discord](https://discord.gg/dhMnEne7RP)
- **GitHub**: [zk0bot/zk0 issues](https://github.com/zk0bot/zk0/issues)
- **Email**: [operators@zk0.bot](mailto:operators@zk0.bot?subject=Join+Network)

## License

zk0 is open-source software licensed under the Apache 2.0 License.
