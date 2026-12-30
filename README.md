<p align="center">
  <img src=".github/assets/banner.png" alt="zk0 — Federated learning for robot arms: one shared model, trained on data that never leaves the operator’s disk" width="100%">
</p>

<p align="center"><em>The bet: many operators, one shared model — only model updates move; data never leaves the operator’s disk.</em></p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License: Apache-2.0"></a>
  <a href="https://huggingface.co/collections/zk0bot/zk0-simulation-assets"><img src="https://img.shields.io/badge/Hugging%20Face-simulation%20assets-yellow" alt="Hugging Face: zk0 Simulation Assets collection"></a>
  <a href="https://discord.gg/dhMnEne7RP"><img src="https://img.shields.io/badge/Discord-join%20the%20community-5865F2" alt="Discord: join the community"></a>
  <a href="#quick-start"><img src="https://img.shields.io/badge/python-3.10%2B-green" alt="Python 3.10+"></a>
</p>

# zk0: Federated Learning for Robotics AI

Open-source federated learning platform for SmolVLA models on SO-100 datasets using Flower framework.

## Start here

| What | Where |
| --- | --- |
| 📦 **Simulation assets** | [zk0 Simulation Assets collection](https://huggingface.co/collections/zk0bot/zk0-simulation-assets) — sim-only; see each card for license and evidence |
| 🗂️ **Public asset homes** | Code and config live in this GitHub repo (including 3T OODA tooling under `ooda/` and `docs/3t-ooda/`); sim-only assets in the [zk0 Simulation Assets collection](https://huggingface.co/collections/zk0bot/zk0-simulation-assets); active 3T OODA assets, 16-view embeddings & 2×/day `internal-bench` live status in [zk0bot/3t-ooda-assets](https://huggingface.co/datasets/zk0bot/3t-ooda-assets); sim-only scenes and solutions in [zk0bot/sim-scene-solutions](https://huggingface.co/datasets/zk0bot/sim-scene-solutions); historical SO-101 archive in [zk0bot/so101-popos-community-v3](https://huggingface.co/datasets/zk0bot/so101-popos-community-v3); episode annotations in [zk0bot/certification-annotations](https://huggingface.co/datasets/zk0bot/certification-annotations); significant checkpoints in [zk0bot model repositories](https://huggingface.co/zk0bot/models); and the shipped model at [ivelin/zk0-smolvla-fl](https://huggingface.co/ivelin/zk0-smolvla-fl) |
| 🤖 **Model checkpoint** | [ivelin/zk0-smolvla-fl](https://huggingface.co/ivelin/zk0-smolvla-fl) |
| 🗺️ **Roadmap** | [zk0.bot/docs/ROADMAP.html](https://zk0.bot/docs/ROADMAP.html) |
| 💬 **Community** | [Discord](https://discord.gg/dhMnEne7RP) · [GitHub Discussions](https://github.com/zk0bot/zk0/discussions) |
| 🦾 **Node operators** | [Become a node operator](#node-operators) |
| ✅ **Results (verify it yourself)** | [RESULTS.md](RESULTS.md) — one row per published result, with pinned evidence |
| 🛠️ **For AI assistants** | [AGENTS.md](AGENTS.md) — the operating contract for assistants working on this repo |

## Repository map — what lives where

**For the full cross-org map across every `zk0bot` GitHub repo and Hugging Face dataset/collection (plus how humans and AI agents locate assets), see [`docs/REPO_MAP.md`](docs/REPO_MAP.md).**

| Path | What it is |
| --- | --- |
| `src/` | The zk0 Python package: the node software, federated training (Flower), and evaluation code that operators run. |
| `sim/` | The simulation workbench: MuJoCo scenes and arm models for the SO-101, reproduction notes (`REPRODUCE.md`), and staging for simulation assets before they are published to Hugging Face. |
| `ooda/` | Reusable 3-tier (`Planner` / `Navigator` / `Driver`) OODA loop tooling, bump guard, tool-selection gate, planner harness, and thin `asset_registry.py` CLI shim (binary assets live on [`zk0bot/3t-ooda-assets`](https://huggingface.co/datasets/zk0bot/3t-ooda-assets)). |
| `plugins/` | Agent operator plugins & skills (`zk0-operator`), including `scripts/asset_registry.py`, `references/robot_embodiment_schema.json`, and `references/COMMUNITY_ASSET_COLLAB_GUIDE.md`. |
| `tools/` | Operator and maintenance scripts used to run nodes, training jobs, and fleet chores. |
| `tests/` | The test suite for the package and the harness. |
| `docs/` | The written record: **`REPO_MAP.md`** (cross-org GitHub + HF navigation map), `3t-ooda/` (community spec & status notes), `ARCHITECTURE.md`, `ROADMAP.md`, `INSTALLATION.md`, `NODE-OPERATORS.md`, `RUNNING.md`, the white paper, and long-form write-ups. |
| `factory-playbook/` | The published operating manual for the six-floor factory: blueprints, rules, handover gates, escalation procedures, loop specifications, and playbook lint tools (`factory-playbook/tools/check_all.sh`). |
| Website | The zk0.bot website lives in [zk0bot/zk0-web](https://github.com/zk0bot/zk0-web). |
| `ci/` | Continuous-integration guards: the guard audit, leak scan, and self-check scripts, plus the pinned dependency constraints they enforce. |
| `docker/` | Container definitions for running zk0 components. |
| `RESULTS.md` | Every published result, one row each, with pinned evidence. |
| `AGENTS.md` | The operating contract for AI assistants working in this repo. |
| `datasets.yaml` | The dataset registry the training configs resolve against. |

Experiment records do not live on `main`: each experiment publishes on its
own `experiment/<name>` branch (for example `experiment/prim-001-20261202`,
`experiment/fl-grid-20261128`), one experiment per branch, with its
preregistration, records, and results in `experiments/<name>/`.

## See it

<p align="center">
  <img src=".github/assets/arm-motion.gif" alt="The SO-101 model sweeping its joints through their range of motion — wide and gripper close-up views" width="640">
</p>

*The motion above is the SO-101 model’s joint range-of-motion sweep from the asset package — wide and gripper close-up views of the same recorded trajectory, rendered from the [zk0bot/so101-realistic](https://huggingface.co/zk0bot/so101-realistic) model files.*

<p align="center">
  <img src=".github/assets/arm-hero.png" alt="The SO-101 arm model in reach pose" width="480">
</p>

*The SO-101 arm model in reach pose — hero still from the same asset package.*

**Contents:** [The factory](#the-factory) · [Latest Model Release](#latest-model-release) · [Direction](#direction) · [Latest findings (Nov 2026)](#latest-findings-we-caught-our-own-simulator-lying-nov-2026) · [Simulation assets](#simulation-assets-on-hugging-face) · [Quick Start](#quick-start) · [Production Deployment](#production-deployment) · [Project Status](#project-status) · [Contributing](#contributing) · [Get involved](#get-involved)

## The factory

zk0 is built by a federation: independent operators run workshops on their own machines, and one shared model learns from all of them. The workshops differ — a desk in a city apartment, a cabin, a greenhouse, a kitchen, a studio, a boathouse — but they all train toward the same core, and only model updates travel between them.

<p align="center">
  <img src="docs/images/network-six-horizons-one-evening-star.webp" alt="Six distinct operator workshops — a city desk, a cabin, a greenhouse, a kitchen, a studio, a boathouse — each with its own robot, linked by threads of light to one shared glowing core under an evening sky" width="100%">
</p>

*Six horizons, one evening star: the federation of workshops around one shared core. Each workshop keeps its own data; what moves is the learning.*

On each arm, the work runs through a three-tier control stack we call **3T + Trainer**, after NASA's three-tier (3T) robot architecture. The **Planner** holds the map and hands subgoals down; the **Navigator** sequences them into pace notes, doubles as safety controller, and asks the Planner for corrections when the Driver drifts off plan; the **Driver** is the only tier that touches the arm. The **Trainer** sits outside the runtime loop and reprograms the tiers — trained weights to the Driver, harness updates to the Planner and the Navigator. The Planner and Navigator reason deliberately, on the System 2 side; the Driver reacts at speed, on the System 1 side.

<p align="center">
  <img src="docs/images/3t-plus-trainer-stack.webp" alt="The 3T + Trainer stack: the Trainer sends trained weights to the Driver and harness updates to the Planner and Navigator; the Planner sends subgoals to the Navigator; the Navigator, also safety controller, sends pace notes to the Driver and correction requests back to the Planner; only the Driver connects to the robot arm" width="100%">
</p>

*The 3T + Trainer stack. Only the Driver touches the arm; every other tier plans, checks, or teaches.*

Inside each workshop sits the factory itself: six floors that turn raw robot experience into certified skill. Episodes are sourced on the first floor and rebuilt as simulation twins on the second; the third floor trains, the fourth evaluates, the fifth runs inference on real arms, and the sixth - quality control - certifies what may ship.

<p align="center">
  <img src="docs/images/factory-blueprint-six-biome-adventure-tower.webp" alt="The zk0 factory blueprint: a six-floor tower under an evening sky - 1 Data Sourcing at the dock, 2 Real-to-Sim at the forge, 3 Training in the gym, 4 Evaluation in the arena, 5 Inference on the bridge, 6 Quality Control in the glasshouse lab at the top" width="100%">
</p>

*The factory blueprint: six floors, from data sourcing at the dock to quality control at the top.*

## Latest Model Release

- **Model**: [ivelin/zk0-smolvla-fl](https://huggingface.co/ivelin/zk0-smolvla-fl)
- **Training**: Federated learning (Flower, FedProx) with the SmolVLA policy on SO-100 datasets. The run recorded in the model repository's own `metrics.json` (revision `b400eea`) covers **1 server round with 2 clients**.
- **Composite Eval Loss**: 0.15414857491850853 (1 evaluation dataset, 256 examples — from `metrics.json` in the model repository)
- **Framework**: Flower + SmolVLA + SO-100 datasets
- **Maintenance (2026-11-16)**: the checkpoint was repaired so it loads cleanly with current LeRobot. The published weights are unchanged — verified tensor-for-tensor against the original.

Load it with LeRobot (the checkpoint's `config.json` declares `"type": "smolvla"`; it is not a `transformers` `AutoModel` checkpoint):

```python
from lerobot.policies.smolvla import SmolVLAPolicy
from lerobot.policies.factory import make_pre_post_processors

policy = SmolVLAPolicy.from_pretrained("ivelin/zk0-smolvla-fl")
preprocessor, postprocessor = make_pre_post_processors(
    policy.config, pretrained_path="ivelin/zk0-smolvla-fl"
)
```

## Direction

zk0 trains **one shared model** across many independent robot-arm operators:

- Distributed operators train a shared SmolVLA-class model on their **private** LeRobot datasets. Only model updates move — training data never leaves the operator's machine.
- **Sim-first, with measured physics.** Simulation is our proving ground, but only when the physics is honest (see the audit below).
- **Provenance is never blurred.** Every result is marked for what it actually is: *sim-trained*, *sim-validated*, or *real-validated*.
- The current goal is concrete: the **first external node** running zk0 on data that never leaves its operator's disk.
- All node software is open source (Apache-2.0).

<p align="center">
  <img src=".github/assets/fl-diagram.png" alt="Schematic of the zk0 bet: independent operators train at home on private data and send only model updates to one shared model, which comes back to every operator" width="880">
</p>

*The bet, as a diagram: many operators, one shared model — only model updates move; training data never leaves the operator’s disk.*

Public roadmap: [zk0.bot/docs/ROADMAP.html](https://zk0.bot/docs/ROADMAP.html)

## Latest findings: we caught our own simulator lying (Nov 2026)

In November 2026 we audited the standard SO-101 simulation stack end-to-end — engines, arm model, object assets, and our own scoring code. The scoring code was the weakest link:

- **Final position is not grasp quality.** Our task scorer only checked where objects ended up. We built a grasp-quality gate that also measures the carry itself — object tilt, in-gripper slip, grip force relative to object weight, and actuator saturation. Re-scoring our recorded results under the gate **flipped 5 previously "passing" verdicts to FAIL**.
- **One "pass" was a physics exploit.** A mug grasp that scored as a success was being held by a ~47× body-weight stall clamp, squeezed through gripper contacts that a demo-tuned arm model ships with — finger friction that overrides the grasped object's own material. The real arm cannot do that; the score was fiction.
- **Engine scorecard.** On pre-registered, weighted criteria — scored by an independent verifier from the raw logs, not by the team that ran the tests — **MuJoCo ranked first of six engine configurations (82.6/100)**. Our working stack is MuJoCo + the Newton OpenUSD bridge + an open-licensed object shelf, probe-measured asset by asset before it enters a scene. Standing qualification: **a sim score is not evidence of real-world transfer**, and we never quote it as any.
- **An honest servo changes the answers.** We added a fitted STS3215 servo model (BAM) as a switchable profile: under load it sags 24.8–65.1 mm where the stock model sags under 1 mm, and grasps that "pass" under the stock servo fail under it. That is the point — evaluation should use the servo the hardware actually has.
- **Friction belongs to the object's coating, and clearance is a budget.** The same grasp strategy holds or sheds depending on the mug's surface class (glazed vs slippery vs rubbery), and one placement task flipped from fail to complete with 20 mm more clearance — while still failing the carry-quality gate. Both effects are now first-class fields in our asset database, not footnotes.

Full write-up: linked from [zk0.bot](https://zk0.bot). The assets in the next section are the ones these findings were measured on.

## Simulation assets on Hugging Face

Sim-only assets — every asset below ships with its evaluation sheet and license card, and this project's scenes load only from the collection:

**[zk0 Simulation Assets](https://huggingface.co/collections/zk0bot/zk0-simulation-assets)** (collection)

- **[zk0bot/so101-realistic](https://huggingface.co/zk0bot/so101-realistic)** — SO-101 arm realism variant, v0.2.0: de-tuned gripper contacts so the grasped object's material governs friction, a measured elbow joint limit, and the BAM fitted-servo profile as a switchable option. Apache-2.0.
- **[zk0bot/ycb-025-mug](https://huggingface.co/datasets/zk0bot/ycb-025-mug)** — the YCB mug, converted for simulation around its *measured* mass (0.118 kg — most object libraries guess), and probe-passed against our asset battery. CC BY 4.0.
- **[zk0bot/triposg-mug](https://huggingface.co/datasets/zk0bot/triposg-mug)** — a generated mug, and the collection's one **sealed** asset: its files are hash-stamped against the exact test record that validated them, so anyone can check the proof instead of re-running it. CC BY 4.0.
- **[zk0bot/3t-ooda-assets](https://huggingface.co/datasets/zk0bot/3t-ooda-assets)** — **Active 3T OODA Assets & Live Bench Status Dashboard** (`internal-bench`; synced 2×/day on the dataset card `README.md` & [`docs/BENCH_STATUS.md`](https://huggingface.co/datasets/zk0bot/3t-ooda-assets/blob/main/docs/BENCH_STATUS.md); `SO-101 only, TX-101 parity owed` — TX-101 RC2 sim-only parity report, physical bring-up owed), leading the pinned **[zk0 3T OODA Loop & Asset Index](https://huggingface.co/collections/zk0bot/zk0-3t-ooda-loop-and-asset-index-6b343e24daaf55866fc4dfd4)** collection. Holds 10 SHA-256 `T1_ESTIMATE` bundles (`zk0-asset-index-v1`), 16-view `fp16` public embeddings, parity reports & docs; Python code & CLI live in [`ooda/`](ooda/) and [`plugins/zk0-operator/skills/zk0-certified-asset-and-privacy-gate/`](plugins/zk0-operator/skills/zk0-certified-asset-and-privacy-gate/). See each card for license and evidence details.
- **[zk0bot/so101-popos-community-v3](https://huggingface.co/datasets/zk0bot/so101-popos-community-v3)** — Frozen historical SO-101 & LeRobot v3 archive preserved for URL/SHA-256 citation continuity (active work moved to `zk0bot/3t-ooda-assets` and `ooda/`).
- **[ivelin/zk0-smolvla-fl](https://huggingface.co/ivelin/zk0-smolvla-fl)** — the federated SmolVLA checkpoint (see Latest Model Release).

## Data & models

- Hugging Face: [zk0bot](https://huggingface.co/zk0bot) · collections: [zk0 3T OODA Loop & Asset Index](https://huggingface.co/collections/zk0bot/zk0-3t-ooda-loop-and-asset-index-6b343e24daaf55866fc4dfd4) · [zk0 Simulation Assets](https://huggingface.co/collections/zk0bot/zk0-simulation-assets-6afb5ce7bfdcb6bf0503f2aa) · [zk0 Certified Real-World Episodes](https://huggingface.co/collections/zk0bot/zk0-certified-real-world-episodes-6b172171ed8b98cd7d928b92) · [zk0 Harness Records & Metadata](https://huggingface.co/collections/zk0bot/zk0-harness-records-and-metadata-6b172172607c3c0b24abd1ec)
- Active asset index and live internal-bench status: [zk0bot/3t-ooda-assets](https://huggingface.co/datasets/zk0bot/3t-ooda-assets). Models: [Shipped SmolVLA](https://huggingface.co/ivelin/zk0-smolvla-fl) · [All zk0bot models](https://huggingface.co/zk0bot/models).
- Full map: [docs/REPO_MAP.md](docs/REPO_MAP.md).
- Evidence: simulation assets and results are sim-only; bench updates are internal-bench. Neither establishes real-world validation.

## Quick Start

For detailed setup, see [docs/INSTALLATION](docs/INSTALLATION).

### Prerequisites

- Python 3.10+, Conda, Git.
- NVIDIA GPU recommended.

### Clone and Setup

```shell
git clone https://github.com/zk0bot/zk0.git
cd zk0

# Create conda env
conda create -n zk0 python=3.10 -y
conda activate zk0
conda install ffmpeg=7.1.1 -c conda-forge

# Install deps
pip install -e .

# Env vars
cp .env.example .env  # Edit as needed (e.g., HF_TOKEN)
```

### Run the Simulation

See [docs/INSTALLATION](docs/INSTALLATION) for full instructions.

```bash
# Tiny test run (1 round)
./train-fl-simulation.sh --tiny

```

## Production Deployment

For production use with multiple distributed nodes, use the zk0bot CLI tool for orchestrated federated learning:

```bash
# Server operator: Start the central coordinator
zk0bot server start

# Client operators (each with their private dataset)
zk0bot client start hf:yourusername/your-private-dataset
# or
zk0bot client start local:/path/to/your/dataset

# Monitor status
zk0bot status

# Stop services
zk0bot server stop
zk0bot client stop
```

The CLI uses Flower's Deployment Engine (SuperLink, SuperNodes, SuperExec) for stateless, insecure-mode operation. Server runs continuously, automatically managing FL sessions based on connected clients. See [docs/NODE-OPERATORS.md](docs/NODE-OPERATORS.md) for detailed setup and security notes.

For run details, outputs, experiment tracking, and model pushing, see [docs/RUNNING](docs/RUNNING). For repository branches and contributing guidelines, see [CONTRIBUTING](CONTRIBUTING).

## Project Status

### Current Stage: Beta

The project is ready for local simulation testing with multiple clients and datasets.

#### In Progress
- Preparing client and server modules for production deployment
- Recruiting the first external node operators — see Contributing below
- Simulation validation program: measured-physics assets and honest evaluation gates — see Latest findings above
- Longer-term research: selective ZK techniques (aggregator and norm proofs); transparency-log provenance

**Config**: 12 clients available (4 active); 500 rounds; policy loss metric; FedProx (μ=0.01); server-side evaluation.

For full details, see [docs/ARCHITECTURE](docs/ARCHITECTURE#project-status).


## Contributing

We welcome contributions from the community! At this Beta stage, we're particularly interested in:

### Node Operators

#### Requirements

- **Hardware**: LeRobot SO100 or SO101 robotic arm. Contributors can either:
  - Build a DIY arm using the official [LeRobot SO101 repository](https://huggingface.co/docs/lerobot/so101)
  - Or order a pre-built kit, for example [this one](https://www.ebay.com/str/ovobot) from Florin who runs the [Austin Robotics Meetup](https://austinrobotics.io/).
- **Compute**: Local machine with RTX 3090 GPU or better, compatible with LeRobot library
- **Network**: Stable internet connection for federated communication
- **Data**: Unique training data from your robotics setup

If you meet these requirements, we'd love for you to join as a node operator. Your unique training data and compute resources will help improve the federated learning system. For detailed setup instructions, see [CONTRIBUTING](CONTRIBUTING).

### Other Ways to Contribute

There are several ways you can contribute to this project:

1. **Node Operators**: Join the federated network with your hardware and data
2. **Code Contributors**: Improve the codebase, add features, fix bugs
3. **Documentation**: Help improve documentation and tutorials
4. **Testing**: Report bugs, test new features, improve test coverage
5. **Feedback**: Share your experience and suggestions

For more details on each, see [CONTRIBUTING](CONTRIBUTING).

### Working with AI assistants

Day-to-day work on this repo — setup, upkeep, deployment, issue triage, and PR preparation — is done by AI assistants working under the maintainer's supervision, the same way zk0 node operators will work with their own bots. Assistants can prepare a change end to end, but merges, releases, and public claims stay human-approved, and whoever builds a change never certifies it: every PR carries its verification evidence. The operating contract for assistants is [AGENTS.md](AGENTS.md) — humans directing an assistant should point it there first.

## Get involved

- **Try the assets** — explore the [zk0 Simulation Assets collection](https://huggingface.co/collections/zk0bot/zk0-simulation-assets) (sim-only assets; see each card for license and evidence). Download a mug, stress our physics, tell us what you find.
- **Star / watch this repo** — follow along as verified results and releases land.
- **Join the community** — [Discord](https://discord.gg/dhMnEne7RP) for operators and builders; [GitHub Discussions](https://github.com/zk0bot/zk0/discussions) for longer-form questions.
- **Own an SO-100/SO-101 arm?** zk0 is recruiting its **first external node operators** — the milestone this whole project is pointed at. Start with the [node-operator application](https://github.com/zk0bot/zk0/issues/new/choose) or say hello in Discord.
