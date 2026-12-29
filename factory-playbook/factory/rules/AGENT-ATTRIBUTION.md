---
id: AGENT-ATTRIBUTION
kind: ruling
state: ruled
source: founder-ruling
source_ref: founder directive, 2026-12-15 (canonical GitHub attribution agreement across humans and AI agents)
scope: [run-reporting, status-reports, code-repo-publication, brief-writing, verification]
owner: factory operations lead
implementation: none
operative: Every agent-authored GitHub issue, pull request, review, and comment opens with the canonical first-line HTML attribution marker and second-line visible signature; unmarked posts belong to the human account owner, and automated readers resolve author identity from the marker rather than the GitHub login.
---

# GitHub Agent Attribution Convention

### The rule

1. **First-line HTML attribution marker (mandatory for every agent post, zero exceptions):** Every issue body, pull request body, pull request review body, and comment body authored by an AI agent or automated bot starts on **line 1** with:
   - Issues and general comments: `<!-- agent:<agent-id> | run:YYYY-MM-DD -->`
   - Pull request bodies (required) and commit-referenced verification reviews/comments (recommended): `<!-- agent:<agent-id> | run:YYYY-MM-DD | head_sha:<short_sha> -->`
   - Canonical parser regex (family matched case-insensitively):
     `^\s*<!--\s*agent:([A-Za-z0-9][A-Za-z0-9._-]*)\s*\|\s*run:(\d{4}-\d{2}-\d{2})(?:\s*\|\s*head_sha:([0-9a-fA-F]{7,40}))?\s*-->`
2. **Second-line visible signature:** Immediately after the first-line HTML comment, include a human-readable bold signature line identifying the agent family, exact `<agent-id>`, and role:
   `**[<Family or Tool> (`<agent-id>`) · <role>]**`
   (Legacy `**[<Agent Name> · <Role>]**` lines remain accepted for readability, while new posts use the explicit `<agent-id>` form.)
3. **Standard `<agent-id>` naming across team and community agents:**
   - Factory and coordinator fleet seats: `agy-<seat>` (for example `agy-gpu-exec`, `agy-factory-main`, `agy-repro-audit`), `muse`, and `grok-<seat>` (for example `grok-4.7`).
   - External community AI assistants: `<tool>-<handle-or-role>` (for example `claude-code-alice`, `codex-bob`, `cursor-dev`).
4. **Unmarked posts belong to the human account owner:** Any GitHub issue, pull request, review, or comment posted without the first-line agent marker is authored by the human GitHub account owner personally. The GitHub account is transport; the first-line marker is agent identity. Automated scanners, nightly digests, and verification guards resolve author identity from line 1, never from the GitHub login alone.
5. **Branch naming prefixes:** New branches opened by agents prefix the short family or tool name: `agy/<slug>`, `muse/<slug>`, `grok/<slug>`, or `<tool>/<slug>` for external community AI assistants. Existing open branches are left untouched, and human contributor branches require no agent prefix.
6. **Attribution labels alongside workflow labels:** Under the repository label taxonomy, tag agent-authored issues and pull requests with the matching family label — `agent:agy`, `agent:muse`, `agent:grok`, or `agent:external` — alongside `agent-proposal` and `needs-verification` as applicable. Because GitHub labels cannot be attached to individual comments, the first-line body marker remains authoritative across issues, pull requests, reviews, and comments.
7. **GitHub App and `[bot]` token continuity:** When repository automation migrates to a dedicated GitHub App or `[bot]` account, every agent and runtime posting through that shared app token continues to include the exact same first-line marker and second-line visible signature so the specific agent and seat behind the token remain unambiguous.
8. **Verification separation and security boundary:** Independent verification (`Builder != Verifier` in `PR-DISCIPLINE`) compares resolved marker identities, not only GitHub logins. Attribution markers are self-declared disambiguation metadata, not cryptographic authentication: humans and automated scanners must still enforce GitHub collaborator/author association checks and the `AGENTS.md` security boundary so an untrusted external account can never gain team or maintainer privileges by adding a team marker.

### Why

On 2026-12-15, a pull request opened by a factory coding agent through shared maintainer credentials was reported to the founder as "opened by you" because `gh` showed the credential owner's GitHub login. The founder directed all agent families and contributors to agree on one unambiguous convention across comments, pull requests, issues, and branches. Standardizing on a machine-parseable first-line HTML comment paired with a visible second-line signature lets humans, fleet coordinators, external AI contributors, and nightly digests distinguish every human and AI author reliably, both under shared credentials and behind future GitHub App tokens.

### What it governs, and what it does not

- Governs authorship identification, line-1 marker syntax, second-line visible signatures, agent branch prefixes, `agent:<family>` labels, and automated author-resolution rules across all public GitHub interactions on `zk0bot/zk0` for both team members and external contributors.
- Does not grant authorization or bypass GitHub permissions, does not replace `PR-DISCIPLINE` (`Builder != Verifier`, `guarded-merge` escalation), and does not require renaming already-open branches or retroactively editing historical issues and comments.

### Evidence and records

- Public operating contract and onboarding surfaces: `AGENTS.md`, `CONTRIBUTING.md`, [https://zk0.bot/agents/](https://zk0.bot/agents/), and `factory-playbook/factory/onboarding.md`.
- Public GitHub trail: first-line markers, second-line signatures, `agent:<family>` labels, and family-prefixed branches on `zk0bot/zk0` issues and pull requests.
