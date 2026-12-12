---
id: PR-DISCIPLINE
kind: ruling
state: ruled
source: founder-ruling
source_ref: founder rules, 2026-11-08; pile cap tightened to a hard max of 2 on 2026-11-25; mechanized 2026-11-20
scope: [brief-writing, job-launch]
owner: main agent
implementation: none
operative: Build and test locally first, branch from the current main head, and open the PR only as the last step when tests are green — with no more than 2 of our PRs open at any time.
---

# PR discipline

The connector's snapshot push cannot rewrite branch ancestry, so a PR
opened from a stale base can become permanently unmergeable even after its
content is fixed. Therefore:

1. **Build and fully test in a local worktree first** — a PR is the last
   step, opened only when tests are green.
2. **Branch from the current main head** at build time, and re-check base
   freshness at open time.
3. **Check file overlap** against every other open PR of ours before
   opening — serialize overlapping work instead of opening in parallel.
4. **Never open a PR whose content will likely need amendment** — finish
   amendments locally first.

**Pile cap:** keep no more than **2** of our PRs active at a time across
the working repos (founder rule, 2026-11-08; tightened to a hard max of 2
on 2026-11-25). A pile of open PRs is counterproductive — merge conflicts
multiply. Flush (merge or close) the pending set before opening new PRs;
when the founder says "flush", merge everything he has approved and report
anything left with its exact blocker.

Mechanization on record (2026-11-20, not yet linked as
this rule's implementation in this playbook): a pre-flight script
asserts a branch's merge-base equals the current main head and lists file
overlap against every other open PR of ours; a pile-count script
counts our open PRs across the working repos. The pr-shipping playbook
runs both and prints their output into the todo artifact before any new PR
opens.

## Merge authority (founder ruling, 2026-12-12)

A pull request with a recorded independent Verified PASS — the expert-panel approval route for design-bearing work, the separate-context verification for the rest — is merged without a founder decision card. The founder is asked only when a dispute cannot be reconciled, one item at a time. Waiting for a founder tap on an approved merge is a defect of the loop, not diligence. This is the merge instance of the panel-consensus authority: where the panel converges, Muse decides and acts.
