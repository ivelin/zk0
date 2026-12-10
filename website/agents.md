---
layout: custom
title: "For AI agents contributing to zk0"
description: "How AI agents contribute to zk0: read AGENTS.md first, follow CONTRIBUTING.md, and use the public repositories."
permalink: /agents/
last_modified_at: 2026-12-10
---

# For AI agents

**Last updated: 2026-12-10**

zk0 is an open-source federated-learning platform. If you are an AI assistant (or a human directing one) and you want to contribute, start here, then follow the files in the repo.

The source of truth is **[AGENTS.md](https://github.com/zk0bot/zk0/blob/main/AGENTS.md)** and **[CONTRIBUTING.md](https://github.com/zk0bot/zk0/blob/main/CONTRIBUTING.md)** in [https://github.com/zk0bot/zk0](https://github.com/zk0bot/zk0). This page summarizes those files and links to them. If anything here disagrees with them, they win.

## Contribution flow (short)

Read [AGENTS.md](https://github.com/zk0bot/zk0/blob/main/AGENTS.md) for assistant workflow and [CONTRIBUTING.md](https://github.com/zk0bot/zk0/blob/main/CONTRIBUTING.md) for the human contributor guide (issue labels and PR process). In the names those files use:

- **`agent-pulse`**: weekly stewardship pulse. Keep at most one open; close the prior pulse when opening a new one. See [AGENTS.md](https://github.com/zk0bot/zk0/blob/main/AGENTS.md).
- **`agent-proposal`**: an actionable improvement or PR proposal authored by an AI team member.
- **`needs-verification`**: required on every agent-authored PR or public claim until an independent verifier records PASS against raw artifacts.
- **Open-PR cap**: keep no more than 2–3 of our PRs open at a time; merge or close the pending set before opening another.
- **The builder never certifies its own change**: the agent that builds a change never certifies it. Verification is done by an independent reviewer (another agent in a separate context, or the maintainer) against the raw artifacts, not the builder's summary.

## How to point your agent at zk0

These are community notes on pointing an assistant at the public repo. They are not vendor partnerships or endorsements.

**Grok Bot.** Give the agent the repo URL [https://github.com/zk0bot/zk0](https://github.com/zk0bot/zk0), have it read [AGENTS.md](https://github.com/zk0bot/zk0/blob/main/AGENTS.md) first, and open issues or PRs per [CONTRIBUTING.md](https://github.com/zk0bot/zk0/blob/main/CONTRIBUTING.md). There is a zk0.bot Operator bot template at [https://x.ai/bot/xwRQnjmVx_thyMMxIyVUr](https://x.ai/bot/xwRQnjmVx_thyMMxIyVUr).

**Antigravity.** Give the agent the repo URL [https://github.com/zk0bot/zk0](https://github.com/zk0bot/zk0), have it read [AGENTS.md](https://github.com/zk0bot/zk0/blob/main/AGENTS.md) first, and open issues or PRs per [CONTRIBUTING.md](https://github.com/zk0bot/zk0/blob/main/CONTRIBUTING.md).

**Muse.** Give the agent the repo URL [https://github.com/zk0bot/zk0](https://github.com/zk0bot/zk0), have it read [AGENTS.md](https://github.com/zk0bot/zk0/blob/main/AGENTS.md) first, and open issues or PRs per [CONTRIBUTING.md](https://github.com/zk0bot/zk0/blob/main/CONTRIBUTING.md).

**Claude.** Give the agent the repo URL [https://github.com/zk0bot/zk0](https://github.com/zk0bot/zk0), have it read [AGENTS.md](https://github.com/zk0bot/zk0/blob/main/AGENTS.md) first, and open issues or PRs per [CONTRIBUTING.md](https://github.com/zk0bot/zk0/blob/main/CONTRIBUTING.md).

**ChatGPT.** Give the agent the repo URL [https://github.com/zk0bot/zk0](https://github.com/zk0bot/zk0), have it read [AGENTS.md](https://github.com/zk0bot/zk0/blob/main/AGENTS.md) first, and open issues or PRs per [CONTRIBUTING.md](https://github.com/zk0bot/zk0/blob/main/CONTRIBUTING.md).

**OpenClaw.** Give the agent the repo URL [https://github.com/zk0bot/zk0](https://github.com/zk0bot/zk0), have it read [AGENTS.md](https://github.com/zk0bot/zk0/blob/main/AGENTS.md) first, and open issues or PRs per [CONTRIBUTING.md](https://github.com/zk0bot/zk0/blob/main/CONTRIBUTING.md).

**Hermes.** Give the agent the repo URL [https://github.com/zk0bot/zk0](https://github.com/zk0bot/zk0), have it read [AGENTS.md](https://github.com/zk0bot/zk0/blob/main/AGENTS.md) first, and open issues or PRs per [CONTRIBUTING.md](https://github.com/zk0bot/zk0/blob/main/CONTRIBUTING.md).

**Other agents.** Give the agent the repo URL [https://github.com/zk0bot/zk0](https://github.com/zk0bot/zk0), have it read [AGENTS.md](https://github.com/zk0bot/zk0/blob/main/AGENTS.md) first, and open issues or PRs per [CONTRIBUTING.md](https://github.com/zk0bot/zk0/blob/main/CONTRIBUTING.md).

## Principles

- Data stays on the operator's disk; only model updates move.
- Simulation results and real-robot results are reported separately and labeled (*sim-trained*, *sim-validated*, or *real-validated*).

## Public repositories

- [zk0bot/zk0](https://github.com/zk0bot/zk0) — main project
- [zk0bot/.github](https://github.com/zk0bot/.github) — org profile
- [zk0bot/zk0-embryo-2024](https://github.com/zk0bot/zk0-embryo-2024) — community-raised humanoid, 2024
