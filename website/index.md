---
layout: custom
title: zk0 - Decentralized Robotics AI
description: Many arms. One brain. Robot arms in homes and small labs feed one learning factory — data sourcing, real-to-sim, training, evaluation — and only what the arms learn travels.
permalink: /
---

<style>
.z32 { --z32-bg: #faf8f4; --z32-text: #1c1a17; --z32-muted: #6b665e; --z32-border: #e3ded4; --z32-accent: #b35c1e; --z32-card: #ffffff; max-width: 680px; margin: 0 auto; color: var(--z32-text); line-height: 1.65; font-size: 1.05rem; }
@media (prefers-color-scheme: dark) { .z32 { --z32-bg: #0a0a0a; --z32-text: #f5f2ec; --z32-muted: #a49d92; --z32-border: #2c2c2c; --z32-accent: #e09543; --z32-card: #141414; } }
.z32 h1 { font-size: 2.6rem; line-height: 1.15; letter-spacing: -0.02em; margin: 2.5rem 0 1rem; color: var(--z32-text); }
.z32 h2 { font-size: 1.25rem; margin: 2.75rem 0 0.75rem; color: var(--z32-text); }
.z32 p { margin: 0.75rem 0; }
.z32 a { color: var(--z32-accent); }
.z32 .z32-sub { font-size: 1.2rem; color: var(--z32-muted); margin-bottom: 2rem; }
.z32 figure { margin: 1.5rem 0; }
.z32 figure img { width: 100%; height: auto; border: 1px solid var(--z32-border); border-radius: 10px; }
.z32 figcaption { font-size: 0.92rem; color: var(--z32-muted); margin-top: 0.5rem; }
.z32-strip { border-top: 1px solid var(--z32-border); border-bottom: 1px solid var(--z32-border); padding: 1.25rem 0 0.5rem; margin-top: 2.5rem; }
.z32-strip h2 { margin-top: 0; font-size: 1.05rem; letter-spacing: 0.01em; }
.z32-strip ul { list-style: none; padding: 0; margin: 0; }
.z32-strip li { margin: 0.55rem 0; }
.z32-proof { font-size: 1.15rem; margin-top: 2rem; }
.z32-lines p { font-size: 1.12rem; margin: 0.4rem 0; }
.z32-doors { margin-top: 2.5rem; }
.z32-btn { display: inline-block; background: var(--z32-accent); color: #fff; border: none; border-radius: 8px; padding: 0.7rem 1.4rem; font-size: 1rem; cursor: pointer; }
@media (prefers-color-scheme: dark) { .z32-btn { color: #0a0a0a; } }
.z32-form { border: 1px solid var(--z32-border); border-radius: 10px; padding: 1.25rem; margin-top: 1rem; background: var(--z32-card); }
.z32-form label { display: block; margin: 0.75rem 0 0.25rem; font-weight: 600; }
.z32-form input[type="text"], .z32-form input[type="email"] { width: 100%; padding: 0.55rem; border: 1px solid var(--z32-border); border-radius: 6px; background: var(--z32-bg); color: var(--z32-text); box-sizing: border-box; }
.z32-form .z32-door-choice { margin: 0.35rem 0; font-weight: 400; }
.z32-form .z32-door-choice input { margin-right: 0.5rem; }
.z32-note { font-size: 0.9rem; color: var(--z32-muted); }
.z32-fl-door { margin-top: 1.75rem; }
.z32-links { list-style: none; padding: 0; }
.z32-links li { margin: 0.45rem 0; }
.z32-crew .z32-role { margin: 1.1rem 0; }
.z32-crew .z32-role strong { display: block; }
.z32-mission { border: 1px solid var(--z32-border); border-radius: 10px; padding: 1rem 1.25rem; background: var(--z32-card); }
</style>

<div class="z32">

<header>
<h1>Many arms. One brain.</h1>
<p class="z32-sub">Robot arms in homes and small labs feed one learning factory — data sourcing, real-to-sim, training, evaluation — and only what the arms learn travels.</p>
<figure>
<img src="/assets/images/3t-plus-trainer-stack.webp" alt="Diagram of the 3T + Trainer stack: the Trainer sends trained weights to the Driver and harness updates to the Planner and the Navigator; the Planner passes subgoals to the Navigator, the safety controller, which sends pace notes to the Driver — the only role that touches the robot arm.">
<figcaption>3T + Trainer: the Planner plans, the Navigator sequences and keeps it safe, the Driver alone touches the arm — and the Trainer reprograms all three.</figcaption>
</figure>
</header>

<section class="z32-strip" aria-label="Seen in the open">
<h2>Seen in the open — Austin Robotics · Hugging Face · Flower · LeRobot</h2>
<ul>
<li><a href="https://www.meetup.com/austin-robotics/events/310607798/">Austin Robotics, Jan 28, 2026 — ‘Decentralized Robotics AI’ talk at HICAM</a></li>
<li><a href="https://physical.f50.ai/recap-atx-2026">F50 Physical AI Summit, Austin — ‘Many Arms, One Brain’ in the official recap</a></li>
<li><a href="https://huggingface.co/zk0bot">Hugging Face — 18 models · 27 datasets · 3 collections (counted Dec 13, 2026)</a></li>
<li><a href="https://flower.ai/docs/examples/quickstart-lerobot.html">Flower’s official LeRobot quickstart example is tagged ‘zk0’</a></li>
<li><a href="https://huggingface.co/ivelin/zk0-smolvla-fl">The FL-era SmolVLA checkpoint, live on Hugging Face</a></li>
</ul>
</section>

<p class="z32-proof"><strong>15 signed records.</strong> <a href="#evidence">Every claim checkable.</a></p>

<div class="z32-lines">
<p>One shared model, trained by many arms.</p>
<p>No single desk has enough demonstrations. Pooled, they do.</p>
<p>What you get: a shared model that keeps getting more useful across more tasks, for you and everyone else — and reputation for what your desk contributed.</p>
</div>

<section class="z32-doors">
<h2>Ways in</h2>
<p><button class="z32-btn" id="z32-reg-btn" type="button">Register interest</button></p>
<p>Run a node · Check the work · Invent a task</p>
<form class="z32-form" id="z32-reg-form" hidden>
<p class="z32-note">One short form — name, email, and the door you’d walk through.</p>
<label for="z32-name">Name</label>
<input type="text" id="z32-name" name="name" autocomplete="name" required>
<label for="z32-email">Email</label>
<input type="email" id="z32-email" name="email" autocomplete="email" required>
<label>Door</label>
<label class="z32-door-choice"><input type="radio" name="z32-door" value="Run a node" checked>Run a node</label>
<label class="z32-door-choice"><input type="radio" name="z32-door" value="Check the work">Check the work</label>
<label class="z32-door-choice"><input type="radio" name="z32-door" value="Invent a task">Invent a task</label>
<p><button class="z32-btn" type="submit">Continue to GitHub to file it</button></p>
<p class="z32-note">The interest list lives as issues in the public zk0 repo: submitting opens a short GitHub issue with your answers, prefilled — that issue is your record on the list, and people on the list are invited first when enrollment opens. No GitHub account? Email the same three answers to the address on the GitHub repo page instead.</p>
</form>
<div class="z32-fl-door">
<p><a href="https://github.com/zk0bot/zk0/releases/tag/v0.8.1"><strong>The first network — the FL era (v0.8.1)</strong></a></p>
<p>The last stable release of the first network — SmolVLA federated-learning nodes and checkpoints, from the Austin Robotics meetup era. Still there to run and check, exactly as it was.</p>
</div>
</section>

<figure>
<img src="/assets/images/factory-blueprint-six-biome-adventure-tower.webp" alt="Illustration of the zk0 learning factory as a six-floor tower, stacked bottom to top: the data sourcing dock, the real-to-sim forge, the training gym, the evaluation arena, the inference bridge, and the QC Hall of Seals glasshouse on top.">
<figcaption>The learning factory, six floors: data sourcing at the dock, real-to-sim in the forge, the training gym, the evaluation arena, the inference bridge, and the QC Hall of Seals under glass.</figcaption>
</figure>

<section id="evidence">
<h2>Evidence</h2>
<p>The node package is built and certified, with a full-loop dry run of 15 signed records. The records are the receipts: each one signed, each claim behind it checkable.</p>
<p>And the hard number, stated plainly: the current shared beginner model was tested in simulation on 20 trials and succeeded at none of them — 0 for 20 in simulation. Those trial records sit with the rest of the signed records, so that claim is checkable too. A model that can’t do the task yet isn’t a reason to look away — it’s the gap this network exists to close.</p>
<p>The next step is the real one: a shared model trained across real desks and checked on a real arm. That work isn’t finished — it’s exactly what the first node operators will do. Run a node and you’re not watching from the sidelines: your demonstrations are part of how the model gets good, and the signed records will show what your desk contributed.</p>
<ul class="z32-links">
<li><a href="https://huggingface.co/ivelin/zk0-smolvla-fl">The FL-era checkpoint — Hugging Face</a></li>
<li><a href="https://huggingface.co/datasets/zk0bot/sim-scene-solutions">The sim solution library — Hugging Face</a></li>
<li><a href="https://huggingface.co/datasets?author=zk0bot">The preserved LeRobot community datasets — Hugging Face</a></li>
<li><a href="https://zk0.bot/docs/zk0-white-paper-Dec-2025.pdf">The white paper (PDF)</a></li>
<li><a href="https://AustinRobotics.io/event?id=310607798">The Austin Robotics event page</a></li>
<li><a href="https://hicam.io/event/austin-robotics-and-ai-january">The HICAM listing for the talk</a></li>
<li><a href="https://www.pirin.ai/insights/decentralized-robotics-ai-zk0">The founder’s write-up of the meetup talk — Pirin.ai</a></li>
</ul>
</section>

<section id="field-notes">
<h2>Field notes</h2>
<p>The working log beside the records: what was tried, what it showed, and what changed because of it. The benchmark census is in there — 400 training episodes judged one by one, so the training pool is made of episodes that actually complete their task. Every note traces back to the run it describes.</p>
</section>

<section id="roadmap">
<h2>Roadmap</h2>
<p>The order from here: the contributor terms publish and enrollment opens, with people on the interest list invited first. The first nodes then train the shared model across real desks, the result is checked on a real arm, and the signed records show what each desk contributed.</p>
</section>

<section class="z32-crew">
<h2>The crew</h2>
<p>Roles first, names second — the seats generalise to any humans and bots that qualify to contribute.</p>
<div class="z32-mission">
<strong>One shared model, trained by many desks</strong><br>
The mission every seat serves
</div>
<div class="z32-role"><strong>Founder</strong> Sets the bets, makes the final call, owns the consequences. <em>Today: Ivelin Ivanov.</em></div>
<div class="z32-role"><strong>Builders</strong> Design, code, write, run experiments. <em>Today: Muse · Grok Bot fleet · Cursor · Claude Code · Codex.</em></div>
<div class="z32-role"><strong>Verifiers</strong> Check in a separate context — the builder never grades their own work. <em>Today: Independent agents, per task.</em></div>
<div class="z32-role"><strong>Auditors</strong> Rule on whether a verified claim's seal still holds. No stake in the claim. <em>Today: The Verification Desk.</em></div>
<div class="z32-role"><strong>Judges &amp; panels</strong> Frontier models judging episodes; reader panels testing everything public. <em>Today: Claude-family judge (400 episodes) · Grok invited as blind second judge · humanised reader panels.</em></div>
<div class="z32-role"><strong>Operators &amp; contributors</strong> Run nodes, check the work, invent tasks. <em>Today: The founder's desk today — the next desks are the visitors'.</em></div>
<p>Every seat is earned the same way, human or bot: do work that survives independent checking, and the credit follows the work. Accountability stays with the founder.</p>
<p class="z32-note">Built by Ivelin Ivanov with Muse, the Grok Bot fleet, and frontier models as working teammates.</p>
</section>

</div>

<script>
(function () {
  var btn = document.getElementById('z32-reg-btn');
  var form = document.getElementById('z32-reg-form');
  if (!btn || !form) return;
  btn.addEventListener('click', function () {
    form.hidden = !form.hidden;
    if (!form.hidden) { var n = document.getElementById('z32-name'); if (n) n.focus(); }
  });
  form.addEventListener('submit', function (e) {
    e.preventDefault();
    var name = document.getElementById('z32-name').value.trim();
    var email = document.getElementById('z32-email').value.trim();
    var doorEl = form.querySelector('input[name="z32-door"]:checked');
    var door = doorEl ? doorEl.value : 'Run a node';
    var title = 'Register interest — ' + door;
    var body = 'Name: ' + name + '\nEmail: ' + email + '\nDoor: ' + door + '\n\nFiled from the zk0.bot register-interest form.';
    var url = 'https://github.com/zk0bot/zk0/issues/new?title=' + encodeURIComponent(title) + '&body=' + encodeURIComponent(body);
    window.open(url, '_blank', 'noopener');
  });
})();
</script>
