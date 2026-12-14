---
name: zk0-node-operator
description: Set up the zk0 Python development environment, run tests, and guide humans or agents through the zk0 training-node workflow, privacy boundaries, and current network status.
---

# zk0 Node Operator & Local Setup

Use this skill when helping a contributor set up `zk0bot/zk0` locally or understand how training nodes and public participation work today.

## 1. Current status

- **Contributor software:** Built and tested end to end. One full test run produced **15 signed step receipts** covering install, arm calibration, local training, and update sharing.
- **Contributor terms & sign-up:** Our contributor terms are published for all to see. Live shared training with outside volunteers opens as soon as public terms acceptance is wired into the node onboarding flow.
- **How to participate today:** Use the form on `https://zk0.bot/#ways-in`, or open a short public issue on `zk0bot/zk0` with your name or GitHub handle and how you want to help (`Run a training node`, `Check the work`, or `Invent a task`). Keep private email addresses off public GitHub issues, or write privately to `operators@zk0.bot`.
- **Privacy rule:** Raw camera feeds and private robot recordings stay strictly on your local computer. Only small model updates and signed contribution records (who participated and when, never video) leave your setup.

## 2. Training-node flow (once public federation opens)

1. Install the node package via its launcher.
2. Run `zk0 doctor` to check hardware, environment, and readiness.
3. Pass the arm and camera calibration check before contributing.
4. Train locally on private SO-100 / SO-101 demonstrations.
5. Join a shared-training round so numeric model updates combine into the shared SmolVLA model.
6. Retain signed step receipts produced at install, calibration, training, and update-sharing steps.

## 3. Local developer setup & tests (`zk0bot/zk0`)

```bash
git clone https://github.com/zk0bot/zk0.git
cd zk0
python3 -m venv .venv
source .venv/bin/activate
pip install -c ci/constraints.txt -e '.[test]'
cp .env.example .env   # local only — never commit .env
```

Run the CI-equivalent unit suite, linters, and playbook checks:

```bash
pytest tests/unit/ -x --tb=short
black --check src/ tests/
isort --check src/ tests/
flake8 src/ tests/
mypy src/
sh factory-playbook/tools/check_all.sh
```

For site changes under `website/` or `docs/`, build with `./build-site.sh` (Ruby 3.0 + Bundler; never edit generated `_site/` or `website/docs/`).

## 4. Reference docs

- Node Operators Guide: `https://zk0.bot/docs/NODE-OPERATORS.html`
- Contributing Guide: `https://zk0.bot/CONTRIBUTING.html`
- Public Results & Progress: `https://zk0.bot/evidence/`
- Public Results Log (`RESULTS.md`): `https://github.com/zk0bot/zk0/blob/main/RESULTS.md`
- FL-era (`v0.8.1`) historical archive: `https://zk0.bot/archive/fl-era/`
