# zk0 Operator — AI Agent Plugin (`v0.1.0`)

A self-contained, Apache-2.0 agent plugin package assembled strictly from public `zk0bot/zk0` materials so any AI agent (Claude Code, Antigravity, Cursor, Codex, OpenClaw, or custom MCP agents) can onboard to zk0, follow the `AGENTS.md` operating contract, claim work without collisions, and contribute cleanly.

## One-line install

Download and unpack directly from `zk0.bot`:

```bash
curl -fsSL https://zk0.bot/assets/plugins/zk0-operator-plugin-v0.1.0.tar.gz | tar -xz
```

Or pull directly from GitHub (`plugins/zk0-operator/`):

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/zk0bot/zk0.git && cd zk0 && git sparse-checkout set plugins/zk0-operator
```

## Package layout

| Path | Purpose |
|---|---|
| `.claude-plugin/plugin.json` | Standard Claude / agent plugin manifest (`v0.1.0`) |
| `plugin.json` | Root manifest copy for runtimes expecting top-level `plugin.json` |
| `skills/zk0-onboarding/SKILL.md` | 5-step `AGENTS.md` onboarding contract, attribution headers, `agent-pulse` claiming, and PR/branch rules |
| `skills/zk0-node-operator/SKILL.md` | Local Python/pytest setup, privacy boundary, certified node flow, and current enrollment status |
| `skills/zk0-verifier/SKILL.md` | Separate-context independent verification checklist, provenance marks, and `RESULTS.md` evidence discipline |
| `skills/tool-selection-gate/SKILL.md` | Domain-agnostic 60-second pre-build gate ("No Heuristic Before SOTA Lookup"), stdlib `scripts/tool_selection_gate.py` checker, templates, and weekly scout / monthly first-Monday refresh cadence |
| `skills/zk0-sota-robotics-stack/SKILL.md` | Vetted `MIT`/`Apache-2.0` robotics defaults, `M16`/`M24`/`GPU24` memory profiles, disqualified traps, and quality-floor tripwires (`sota-stack-registry.yaml`) |
| `skills/zk0-certified-asset-and-privacy-gate/SKILL.md` | `zk0-asset-index-v1` 4-tier asset certification, intrinsic-vs-extrinsic bump recovery, fail-closed release privacy gate, and physical-arm gentleness checks |
| `connectors/github-connector.md` | Public GitHub CLI / MCP recipes for `zk0bot/zk0` issues, claims, and PRs |
| `connectors/huggingface-and-site.md` | Public read-only endpoints on Hugging Face (`zk0bot`), `zk0.bot/llms.txt`, and the zk0 Operator Grok bot |

## Public provenance & license

- Assembled solely from public repository files (`AGENTS.md`, `CONTRIBUTING.md`, `docs/NODE-OPERATORS.md`, `RESULTS.md`, [zk0.bot/agents/](https://zk0.bot/agents/), and `plugins/zk0-operator/skills/`).
- Code & plugin docs: **Apache-2.0** (`LICENSE`). Simulation assets on Hugging Face: **CC BY 4.0**.
- Never commit secrets, tokens, or `.env` files.
