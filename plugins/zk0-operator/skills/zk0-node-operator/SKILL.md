---
name: zk0-node-operator
description: Set up the zk0 Python development environment, run tests, and guide humans or agents through the certified zk0 node-operator flow, privacy boundaries, and current enrollment status.
---

# zk0 Node Operator & Local Setup

Use this skill when helping a contributor set up `zk0bot/zk0` locally or understand how node operation and enrollment work today.

## 1. Honest current status (state plainly)

- **Node package:** Built and independently certified (dry run produced **15 signed records**, hash- and signature-checked).
- **Enrollment:** External production federation is **not open yet** until contributor terms publish with a working human acceptance flow.
- **How to get in line today:** Use the **Register interest** form on `https://zk0.bot/#ways-in` (or file a short issue on `zk0bot/zk0` with name, email, and chosen door: `Run a node`, `Check the work`, or `Invent a task`).
- **Privacy rule:** Raw camera feeds and home demonstrations stay strictly on the operator's local machine. Only trained model updates and signed contribution records leave the node.

## 2. Certified node flow (once enrollment opens)

1. Install the certified node package via its launcher.
2. Run `zk0 doctor` to check hardware, environment, and readiness.
3. Pass the arm and camera calibration gate before contributing.
4. Train locally on private SO-100 / SO-101 demonstrations.
5. Join a federated round so learned updates aggregate into the shared SmolVLA-class model.
6. Retain signed records produced at install, calibration, training, and federation steps.

## 3. Local developer setup & tests (`zk0bot/zk0`)

```bash
git clone https://github.com/zk0bot/zk0.git
cd zk0
conda create -n zk0 python=3.10 -y
conda activate zk0
conda install ffmpeg=7.1.1 -c conda-forge
pip install -e '.[test]'
cp .env.example .env   # local only — never commit .env
```

Run the CI-equivalent unit suite and linters:

```bash
pytest tests/unit/
black --check src/ tests/
isort --check src/ tests/
flake8 src/ tests/
mypy src/
```

For site changes under `website/` or `docs/`, build with `./build-site.sh` (Ruby 3.0 + Bundler; never edit generated `_site/` or `website/docs/`).

## 4. Reference docs

- Node Operators Guide: `https://zk0.bot/docs/NODE-OPERATORS.html`
- Installation: `https://zk0.bot/docs/INSTALLATION.html`
- Architecture: `https://zk0.bot/docs/ARCHITECTURE.html`
- Founding Design Partners: `https://zk0.bot/docs/DESIGN-PARTNERS.html`
- FL-era (`v0.8.1`) historical archive: `https://zk0.bot/archive/fl-era/`
