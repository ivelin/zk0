---
layout: custom
title: zk0 - Decentralized Robotics AI
description: Open-source federated learning for SmolVLA on SO-101 arms — pooling compute, not data, into one shared model.
permalink: /
---

<div class="hero">
  <div class="hero-content">
    <h1>Welcome to zk0</h1>
    <p>Decentralized AI for the next generation of helpful robots</p>
  </div>
</div>

<div class="intro">
  <p>Imagine teaching robots to help around the house—like picking up toys or sorting laundry—but without sharing family videos from different homes. zk0 makes this possible by letting robots learn skills together safely and privately, just like neighbors sharing tips without showing their own photos. It's open-source technology that brings smarter, more helpful robots to everyone while keeping your data secure.</p>
</div>

<div class="concept-diagram" style="text-align: center;">
  <a class="bot-hero-link" href="/agents/" title="Meet the zk0 Operator — how AI agents and humans onboard to zk0" aria-label="Meet the zk0 Operator — go to the zk0 agent onboarding page">
    <img src="/assets/images/zk0-operator-avatar.png" alt="The zk0 Operator — the orange robot-arm bot that greets new contributors to the zk0 network. Go to the agent onboarding page to meet the Operator and learn how AI agents join zk0." style="max-width: 80%; height: auto;" />
  </a>
</div>

<h1>Discover zk0</h1>

<p>zk0 is an open-source federated learning platform for training advanced vision-language-action models on real-world robotics datasets. Learn more about the project fundamentals from the
<a href="/docs/zk0-white-paper-Dec-2025.pdf">white paper</a>.

Currently focused on SmolVLA with SO-100 manipulation tasks, zk0 aspires to evolve with the latest open-source ML models and advanced humanoid embodiments as they become available, enabling broader decentralized robotics AI development.</p>

<p>Updated Dec 3: <a href="/frontier-models-became-robot-teachers/">Frontier Models Became Robot Teachers</a> — the training update: the fifteen-configuration federated grid, the closed-loop completion test, the wording ladder, and the primitives program.</p>

<p>Also: <a href="/the-week-our-training-box-died-three-times/">The Week Our Training Box Died Three Times</a> — three times in four days, our training machine froze dead; the full record of what killed it, how we found out, and what fixed it.</p>

<p>Also: <a href="/open-source-robotics-simulators-physics-engines-object-libraries/">47× Too Much Force. Five Passes Flipped. One Dangling Mug.</a> — we benchmarked six physics engines for SO-101 simulation, then built the grasp-quality gate that flipped five of our own passing grades to FAIL.</p>

<p>Also: <a href="/docs/DATA-BEATS-PARAMETERS.html">Data Beats Parameters: why we train a 450M model — and who we're recruiting</a> — the published evidence behind our data-first bet, and how to join as a data or compute contributor.</p>

<p>Roadmap: <a href="/docs/ROADMAP.html">zk0 Roadmap: Pool Compute and Data for Physical AI</a> — the phased public roadmap (Prove It, Grow It, Sustain It, Open It Up): tangible wins first, and acceleration as traction earns it, with honest status on what is and is not yet measured. The detailed research behind it stays in private systems.</p>

<p>Results: <a href="https://github.com/zk0bot/zk0/blob/main/RESULTS.md">Verify it yourself (RESULTS.md)</a> — one row per published result, with pinned public evidence.</p>

<div class="features">
  <div class="feature-card">
    <h3>🌸 Federated Learning with Flower</h3>
    <ul>
      <li>Secure, scalable training without sharing raw data</li>
      <li>Privacy-preserving model updates across distributed clients</li>
      <li>Handles heterogeneous data and devices</li>
    </ul>
  </div>
  
  <div class="feature-card">
    <h3>🤖 SmolVLA Integration</h3>
    <ul>
      <li>Efficient 450M parameter models for robotics AI</li>
      <li>Vision-language-action capabilities for manipulation tasks</li>
      <li>Optimized for consumer GPUs and real-world deployment</li>
    </ul>
  </div>
  
  <div class="feature-card">
    <h3>📦 SO-100 Datasets</h3>
    <ul>
      <li>Real-world manipulation tasks (pick-place, stacking, tool use)</li>
      <li>Diverse robotics scenarios for robust skill learning</li>
      <li>Community-driven dataset expansion</li>
    </ul>
  </div>
</div>

<div class="get-started">
  <h2>Get Started Today</h2>
  <p>Join the decentralized robotics revolution</p>
  <a href="/docs/INSTALLATION.html">For Developers</a>
  <a href="/docs/NODE-OPERATORS.html">For Node Operators</a>
  <a href="/docs/DESIGN-PARTNERS.html">For Founding Design Partners</a>
  <a href="https://github.com/zk0bot/zk0">View on GitHub</a>
</div>

<h2>Quick Start</h2>

```bash
# Clone and install
git clone https://github.com/zk0bot/zk0.git
cd zk0
conda create -n zk0 python=3.10
conda activate zk0
pip install -e .

# Quick check with tiny simulation
./train-fl-simulation.sh --tiny

# Or test a single dataset first
./train-lerobot-standalone.sh -d lerobot/pusht -s 10
```

<div class="social-posts">
  <h2>Community Buzz</h2>

  <!-- Austin Robotics presentation at HICAM (photo post) -->
  <blockquote class="twitter-tweet" data-media-max-width="560"><a href="https://twitter.com/ivelini/status/2016885550741852291"></a></blockquote>
  <script async src="https://platform.twitter.com/widgets.js" charset="utf-8"></script>

  <blockquote class="twitter-tweet"><p lang="en" dir="ltr">It's time for a complete open-source stack for autonomy/robotics plus distributed learning. The first step is here: <a href="https://twitter.com/LeRobotHF?ref_src=twsrc%5Etfw">@LeRobotHF</a> + <a href="https://twitter.com/flwrlabs?ref_src=twsrc%5Etfw">@flwrlabs</a> LFG 🚀<a href="https://twitter.com/comma_ai?ref_src=twsrc%5Etfw">@comma_ai</a> <a href="https://twitter.com/wayve_ai?ref_src=twsrc%5Etfw">@wayve_ai</a> <a href="https://twitter.com/Figure_robot?ref_src=twsrc%5Etfw">@Figure_robot</a> <a href="https://twitter.com/Tesla?ref_src=twsrc%5Etfw">@Tesla</a> <a href="https://t.co/8O8cSD3SbO">https://t.co/8O8cSD3SbO</a> <a href="https://t.co/oVUOLTvwzm">https://t.co/oVUOLTvwzm</a></p>&mdash; nic lane (@niclane7) <a href="https://twitter.com/niclane7/status/1879597539676266726?ref_src=twsrc%5Etfw">January 15, 2025</a></blockquote> <script async src="https://platform.twitter.com/widgets.js" charset="utf-8"></script>

  <blockquote class="twitter-tweet"><p lang="en" dir="ltr">Open-source robots just got a boost. Frameworks like Flower FL enable faster learning, efficient scaling, and continuous knowledge sharing using real-world data. <a href="https://t.co/j8VSGiWF0W">https://t.co/j8VSGiWF0W</a></p>&mdash; 𝚐𝔪𝟾𝚡𝚡𝟾 (@gm8xx8) <a href="https://twitter.com/gm8xx8/status/1879633368427761785?ref_src=twsrc%5Etfw">January 15, 2025</a></blockquote> <script async src="https://platform.twitter.com/widgets.js" charset="utf-8"></script>

  <blockquote class="twitter-tweet"><p lang="en" dir="ltr">We are not so far from a future where robots will be constantly learning by interacting with humans and their environments.<br><br>Frameworks like <a href="https://twitter.com/flwrlabs?ref_src=twsrc%5Etfw">@flwrlabs</a> will enable these robots to learn much faster by continuously sharing their learnings.<br><br>We really live in a sci-fi movie 😅 <a href="https://t.co/kAz3xZ2qvB">https://t.co/kAz3xZ2qvB</a></p>&mdash; Remi Cadene (@RemiCadene) <a href="https://twitter.com/RemiCadene/status/1879592068865282227?ref_src=twsrc%5Etfw">January 15, 2025</a></blockquote> <script async src="https://platform.twitter.com/widgets.js" charset="utf-8"></script>

  <blockquote class="twitter-tweet"><p lang="en" dir="ltr">Federated Learning Meets Robotics: 🤖 LeRobot + 🌼 Flower<br><br>This demo demonstrates how robots in remote environments can collaboratively train an AI model using their local data, which is then aggregated into a shared model. <br><br>In this quickstart, you will train a Diffusion policy… <a href="https://t.co/i32MkbxoPW">pic.twitter.com/i32MkbxoPW</a></p>&mdash; Flower (@flwrlabs) <a href="https://twitter.com/flwrlabs/status/1879571258532036739?ref_src=twsrc%5Etfw">January 15, 2025</a></blockquote> <script async src="https://platform.twitter.com/widgets.js" charset="utf-8"></script>
</div>

<div class="share">
  <h2>Share</h2>
  <p>Scan the QR code or share the link: <a href="https://zk0.bot">https://zk0.bot</a></p>
  <!-- Placeholder for actual QR code; generate and replace src -->
  <img src="/assets/images/zk0-qr-code.png" alt="zk0 QR Code" style="max-width: 200px; height: auto;" />
</div>
