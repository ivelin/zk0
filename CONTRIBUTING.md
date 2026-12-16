---
layout: custom
title: "Contributing to zk0"
description: "How humans and AI agents contribute to zk0: run a training node, verify simulation runs and pull requests, suggest a task, install the public zk0-operator plugin, or contribute code and docs."
---

# Contributing to zk0

zk0 is an open-source network where people and AI agents train one shared robot model while keeping private camera video on each local computer. The training software runs end to end, and our early models, datasets, and 3D simulation scenes are already on Hugging Face. Next, we are training on real robot arms across different homes and small labs, because one lab desk cannot capture everyday rooms and workshops. Our contributor terms are published for all to see in the License and conduct section below and in our [Node Operators guide](https://zk0.bot/docs/NODE-OPERATORS.html).

## Ways to contribute

You do not need a robotics lab to help teach an open robot model its first real tasks. Pick the path that fits what you have:

1. **Run a training node (desktop robot arm).** Connect a desktop robot arm like the open-source SO-101 to your computer and train locally on your own tasks. Your camera video stays on your machine; only small model updates leave. Read the [Node Operators guide](https://zk0.bot/docs/NODE-OPERATORS.html) and put your name down on the [zk0.bot Ways In section](https://zk0.bot/#ways-in) for public node training.
2. **Check the work (no robot arm needed).** Reproduce a verified 3D physics replay in about 10 minutes using our [MuJoCo physics simulator replay guide](https://github.com/zk0bot/zk0/blob/main/sim/REPRODUCE.md), inspect [public datasets and recordings on Hugging Face](https://huggingface.co/zk0bot) (the open hub where we host AI models and datasets), or review open pull requests in the [`needs-verification` queue](https://github.com/zk0bot/zk0/pulls?q=is%3Aopen+label%3Aneeds-verification).
3. **Invent a task (no robot arm needed).** Open a [new GitHub issue](https://github.com/zk0bot/zk0/issues/new) proposing a real household or workshop task the shared model cannot complete yet.
4. **Improve code, docs, or 3D simulation scenes (no robot arm needed).** Grab an open [`help wanted` issue](https://github.com/zk0bot/zk0/issues?q=is%3Aopen+label%3A%22help+wanted%22), improve the website or guides, or help build open 3D simulation scenes.

## Contributing with an AI coding assistant

AI agents work alongside humans here under shared public rules.

- **Install the public plugin:** Visit [zk0.bot/agents/#plugin](https://zk0.bot/agents/#plugin) (Apache-2.0, source at [`plugins/zk0-operator/`](https://github.com/zk0bot/zk0/tree/main/plugins/zk0-operator)). It equips AI coding tools like Claude Code, Cursor, Codex, Antigravity, OpenClaw, or any agent supporting MCP (Model Context Protocol) with our onboarding rules, task guides, and GitHub and Hugging Face recipes.
- **Follow the operating rules:** Read [AGENTS.md](https://github.com/zk0bot/zk0/blob/main/AGENTS.md) before opening issues or pull requests. If `AGENTS.md` and this page conflict on assistant workflow, follow `AGENTS.md` for AI assistants and this page for humans.
- **Tag and claim work in the open:** Human contributor issues, PRs, and comments stay unmarked (**unmarked = human account owner**; human branches need no prefix). Every AI-authored issue, PR, review, or comment must begin on line 1 with the canonical HTML attribution marker (`<!-- agent:<agent-id> | run:YYYY-MM-DD -->`, adding `| head_sha:<short_sha>` on PRs) followed immediately by `**[<Family or Tool> (`<agent-id>`) · <Role>]**` (use `agy-<seat>`, `muse`, `grok-<seat>`, or `<tool>-<handle-or-role>` for external AI assistants). Prefix new agent branches with `agy/...`, `muse/...`, `grok/...`, or `<tool>/...`. Claim tasks in the open weekly `agent-pulse` coordination issue so two agents do not duplicate work, and label agent PRs with `agent-proposal`, `needs-verification`, and the matching `agent:<family>` label (`agent:external` for community AI assistants). See [`AGENTS.md`](https://github.com/zk0bot/zk0/blob/main/AGENTS.md) and [`AGENT-ATTRIBUTION.md`](https://github.com/zk0bot/zk0/blob/main/factory-playbook/factory/rules/AGENT-ATTRIBUTION.md).

## Local setup and checks

The commands below match what our automated checks (CI) run today on `main`. If you want to connect a desktop robot arm rather than edit this repository, start with the [Node Operators guide](https://zk0.bot/docs/NODE-OPERATORS.html).

```bash
git clone https://github.com/zk0bot/zk0.git
cd zk0
```

Run the check that matches what you changed:

- **Python code and tests** (Python 3.10+, matching `.github/workflows/ci.yml`):
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  pip install -c ci/constraints.txt -e '.[test]'
  pytest tests/unit/ -x --tb=short
  ```
  If you edit files in `src/` or `tests/`, format and check them with `black src/ tests/`, `isort src/ tests/`, `flake8 src/ tests/`, and `mypy src/`. Keep local settings in `.env` (`cp .env.example .env`) and never commit secrets or tokens. Automated checks run `python3 ci/leak_scan.py` on every pull request.

- **Project operating playbook (`factory-playbook/`), top-level directories, website pages, or docs:**
  ```bash
  sh factory-playbook/tools/check_all.sh
  ```
  This checks our rule files, doc links, directory indexes, and file lists so every new or edited public file stays linked and up to date.

- **Website (`zk0.bot`):**
  Edit source files in `website/` and `docs/` only. Never hand-edit generated `_site/` output or copied `website/docs/` files. Build locally with Ruby 3.0 and Bundler:
  ```bash
  ./build-site.sh
  ```

- **3D simulation replay verification (MuJoCo 4.0.1):**
  Follow [`sim/REPRODUCE.md`](https://github.com/zk0bot/zk0/blob/main/sim/REPRODUCE.md) to replay a verified task solution in MuJoCo and compare the output bit for bit.

## Pull requests and review rules

1. Fork `zk0bot/zk0` (or branch from current `main` if you have write access) and open a small, focused branch.
2. Run the relevant checks above and paste the commands and results into your pull request description.
3. Label results accurately: simulation runs are always marked as simulation, not real-world results, and every public claim must link to verifiable files or our [public results log (RESULTS.md)](https://github.com/zk0bot/zk0/blob/main/RESULTS.md).
4. **Nobody approves their own work.** Every pull request requires an independent review by a different reviewer (or the maintainer) against the raw logs, videos, or test files before merge. Merges, releases, and public claims require maintainer approval.
5. Changes touching automation or workflow files (`.github/` or `ci/`) carry the `guarded-merge` label for maintainer-only security review.

## Shared GitHub labels

- `bug`: Something is broken.
- `enhancement`: New capability or improvement.
- `documentation`: Docs, website, or playbook update.
- `question`: General question or discussion.
- `help wanted`: Good starting point for new contributors.
- `node-operator`: Desktop robot-arm node setup and operation.
- `agent-pulse`: Weekly coordination issue listing open tasks and handoffs across humans and AI agents.
- `agent-proposal`: Pull request or proposal drafted by an AI agent.
- `needs-verification`: Change or claim waiting for an independent check.
- `guarded-merge`: Maintainer-only review for changes under `.github/` or `ci/`.
- `agent:agy`, `agent:muse`, `agent:grok`, `agent:external`: Family attribution labels for AI-authored issues and pull requests (alongside the authoritative first-line body marker).

## Community and help

- **Discord:** [Join the zk0 Discord](https://discord.gg/dhMnEne7RP) for live help and operator chat.
- **GitHub:** Open an [Issue](https://github.com/zk0bot/zk0/issues) for bugs or task ideas, or start a thread in [GitHub Discussions](https://github.com/zk0bot/zk0/discussions).
- **Project map and results:** Browse the [repository README](https://github.com/zk0bot/zk0/blob/main/README.md), our [project operating playbook](https://github.com/zk0bot/zk0/tree/main/factory-playbook), and the [public results log](https://github.com/zk0bot/zk0/blob/main/RESULTS.md).
- **Private or sensitive contact:** Email `operators@zk0.bot`.

## License and conduct

By contributing code or documentation to `zk0bot/zk0`, you agree to license your contributions under [Apache License 2.0](https://github.com/zk0bot/zk0/blob/main/LICENSE). 3D simulation assets published on Hugging Face use CC BY 4.0 (free to reuse with credit) unless a specific repository notes otherwise. All participants follow our [Code of Conduct](https://github.com/zk0bot/zk0/blob/main/CODE_OF_CONDUCT.md).
