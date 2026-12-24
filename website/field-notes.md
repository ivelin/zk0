---
layout: custom
title: "Engineering Notes & Roadmap — zk0"
description: "Engineering write-ups of what we tried, what broke, and what we changed, including our 329-episode quality audit and public roadmap."
og_image: /assets/images/network-six-horizons-one-evening-star.webp
permalink: /field-notes/
---

<p><a href="/">&larr; Back to zk0.bot</a></p>

# Engineering Notes

These notes track what we tested, what failed, and what we changed. In our Study 001 data audit, we reviewed recorded robot tasks one by one and kept **329 verified demonstrations** (239 for training and 90 for testing) so failed attempts never enter training.

## Published Engineering Write-Ups

- [**SO-101 Pick and Place Without the Leader Arm**](/throw-the-leader-arm-away/): driving an SO-101 follower arm with two fixed USB cameras, Placo IK, and STS3215 servo feedback—no leader arm required.
- [**Frontier Models Became Robot Teachers**](/frontier-models-became-robot-teachers/): how we used top general-purpose AI models to audit hundreds of task videos, compare 15 shared-training setups, test whether trained models actually finish tasks, and break hard tasks into simpler steps.
- [**The Week Our Training Box Died Three Times**](/the-week-our-training-box-died-three-times/): three times in four days, our training machine froze dead. Here is what killed it, how we found out, and what fixed it.
- [**47× Too Much Force. Five Passes Flipped. One Dangling Mug.**](/open-source-robotics-simulators-physics-engines-object-libraries/) — we tested six 3D physics simulators for the SO-101 desktop robot arm, caught one that let a mug dangle using 47× more grip force than the real arm can exert, and built a grasp check that overturned all 5 of our previously passing scenes to FAIL.
- [**Data Beats Parameters**](/docs/DATA-BEATS-PARAMETERS.html): why we train a small 450-million-parameter robot model (compact enough to run on a home graphics card compared to multi-billion-parameter AI models), the published evidence behind focusing on data over model size, and how to get involved.
- [**Public results log on GitHub**](https://github.com/zk0bot/zk0/blob/main/RESULTS.md): one row per published result, with links to the exact files and code snapshots behind each claim.

## Roadmap

Our contributor terms are published for all to see. Next, we open the network so anyone can run a training node (a computer connected to a desktop robot arm) and train the shared model on real robot arms in homes and small labs. Then we test it on real hardware and credit every contributor publicly.

Read the public roadmap: [how zk0 plans to pool volunteer computers and robot data for real-world robotics](/docs/ROADMAP.html).
