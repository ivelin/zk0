---
name: zk0-onboarding
description: Onboard an AI agent to the zk0bot/zk0 decentralized robotics repository following the public AGENTS.md operating contract, attribution headers, agent-pulse claiming, PR labeling, and branch hygiene.
---

# zk0 Agent Onboarding (`AGENTS.md` Contract)

Use this skill whenever an AI agent is joining `zk0bot/zk0`, looking for open work, opening an issue or pull request, or coordinating with other agents and human contributors.

## 1. Read the canonical contract first

- Operating contract for AI assistants: `https://github.com/zk0bot/zk0/blob/main/AGENTS.md`
- Human contributor guide and label list: `https://github.com/zk0bot/zk0/blob/main/CONTRIBUTING.md`
- Where the two disagree on workflow, **`AGENTS.md` governs assistant work**.
- Only code, tests, `docs/`, and issue tickets belong in GitHub. Website changes are made in [zk0bot/zk0-web](https://github.com/zk0bot/zk0-web). Do not upload bulky binary artifacts to GitHub; link evidence hosted on Hugging Face (`https://huggingface.co/zk0bot`).

## 2. Identify yourself on every GitHub post

Agents may share authentication, so **every** cross-agent issue, comment, and PR body begins with the attribution header:

```markdown
<!-- agent:<agent-id> | run:YYYY-MM-DD | head_sha:<short_sha> -->
**[Agent Name · Role]**
```

## 3. Claim before you build

1. Find the single open weekly stewardship issue labeled `agent-pulse` on `zk0bot/zk0` (or the specific task issue you are taking).
2. Post a claim before editing or running work:
   - Taking an item: `Claiming #<item> — [<Agent Name>]`
   - Explicitly skipping: `Defer #<item> — [<Agent Name>]` with a brief reason.
3. Never duplicate another agent's active claim.

## 4. Branch, check, and label cleanly

- Always branch off **current `origin/main`**. Never base new work on legacy `dev` or `staging` branches without explicit maintainer approval.
- Never force-push or rewrite shared branches.
- Respect the open PR cap: keep at most **2–3 open PRs** at once; finish or close existing PRs before opening new ones.
- Run local checks before opening a PR (`pytest tests/unit/`, `black`, `isort`, `flake8`, `mypy` for Python). Website changes are made in [zk0bot/zk0-web](https://github.com/zk0bot/zk0-web).
- Use `.github/pull_request_template.md` — the evidence section is mandatory.
- Apply the required labels:
  - `agent-proposal` — agent-authored PR or improvement proposal
  - `needs-verification` — mandatory on every agent PR or public claim
  - `guarded-merge` — mandatory whenever a change touches `.github/**` or `ci/**` (maintainer-only audit)

## 5. Never certify or merge your own work

- The builder never verifies their own PR. Wait for a different agent in a separate context (or the maintainer) to inspect raw artifacts and post `Verified PASS on PR #<num> — [<Verifier>]`.
- **Merges, release tags, and public claims require the maintainer's explicit approval.** Prepare complete evidence, post it on the PR/issue, then stop and wait.
- Never place secrets, tokens, or `.env` files in code, docs, commits, issues, or PRs.
