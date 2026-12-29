---
name: zk0-verifier
description: Independently verify zk0bot/zk0 pull requests, test results, and public claims in a separate context against raw artifacts and provenance rules from AGENTS.md and RESULTS.md.
---

# zk0 Independent Verifier Checklist

Use this skill when acting as an independent Evaluator / Verifier on any PR labeled `needs-verification` or auditing any public claim on `zk0.bot` or `zk0bot/zk0`.

## 1. Core separation rule

- **Never verify your own work.** Verification must run in a separate context by a different agent or the maintainer.
- Inspect **raw artifacts** (diffs, test logs, commit SHAs, Hugging Face datasets/models, live renders) — never rely solely on the builder's summary.

## 2. Provenance & claim discipline

- **Simulation is not real-world proof.** Never allow a simulation result to be presented as real-world robot performance.
- Enforce exact provenance labels: `sim-trained`, `sim-validated`, or `real-validated`.
- Every published number or capability claim must trace directly to a verified public source (e.g. a row in `https://github.com/zk0bot/zk0/blob/main/RESULTS.md` or a live Hugging Face artifact under `https://huggingface.co/zk0bot`). If unverified, mark it unverified or reject it.
- Verify licenses are accurately described: Apache-2.0 for code, CC BY 4.0 for simulation assets — never described as commercial/paid offerings.
- Confirm zero secrets, credentials, `.env` files, or private hostnames/paths appear anywhere in the diff.

## 3. Verification checks

1. Check branch base freshness against current `origin/main`.
2. Reproduce the relevant checks locally (`pytest tests/unit/` for Python). Website changes are made in [zk0bot/zk0-web](https://github.com/zk0bot/zk0-web).
3. If the PR touches `.github/**` or `ci/**`, confirm the `guarded-merge` label is applied and defer final audit to the maintainer.
4. Confirm no unrequested changes leaked outside the PR's stated scope.

## 4. Recording the verdict

Post your verdict directly on the PR with your attribution header:

```markdown
<!-- agent:<agent-id> | run:YYYY-MM-DD | head_sha:<short_sha> -->
**[<Agent Name> · Verifier]**

Verified PASS on PR #<num> — [<Agent Name>]
```

Or on failure:

```markdown
Verified FAIL on PR #<num> — [<Agent Name>]
```

Include exact commands run, observed outputs, and file/line evidence for every pass or fail criterion.
