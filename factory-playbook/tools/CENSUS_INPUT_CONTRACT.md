# Factory census input contract (stale-record check)

This document is the minimal JSON contract consumed by
`check_stale_census.py`. The census probe (ACTION_PLAN step 1) should emit
a document matching this shape; the check is read-only on that artifact.

## Top-level fields

| Field | Required | Meaning |
|---|---|---|
| `probe_timestamp` | yes | ISO-8601 UTC time when the probe finished writing the census body. |
| `stale_after_seconds` | no | Maximum age before failure **(a)**. Defaults to `3600` — one hourly factory cycle (ACTION_PLAN Q5 record-freshness line). |
| `header_updated_at` | no | When the census issue header last changed. |
| `body_written_at` | no | When the probe last wrote the census body. Failure **(c)** if header is newer than body (top-level or per-record). |
| `boxes` | no | Map of box id → classification (see below). Failure **(b)** if more than one distinct classification is present for a box. |
| `records` | no | List of status records with optional `header_updated_at` / `body_written_at` pairs for **(c)**. |
| `blockers` | no | List of blocker objects for **(d)**. |

## Box classification

Each `boxes` entry may be:

- a string: single classification for that box, or
- an object: `{ "classification": "worked" }` or `{ "classifications": ["worked", "empty-idle"] }`, or
- a list of classification strings.

Allowed classification tokens are defined by the probe and ACTION_PLAN Q1/Q5
(for example `worked`, `gated-idle`, `empty-idle`, `SENSING_BROKEN`). The check
does not validate token vocabulary — only that a box is not labelled two ways at
once.

## Blocker reports

Each element of `blockers`:

```json
{
  "id": "optional-stable-id",
  "reports": [
    { "cycle": 1, "has_unblock_outcome": false },
    { "cycle": 2, "has_unblock_outcome": true }
  ]
}
```

Failure **(d)** when two consecutive reports (in list order) both have
`has_unblock_outcome` false. An unblock outcome is the act named in
ACTION_PLAN Q4 and the escalation manual — not an escalation comment.

## Example (clean)

See `tools/fixtures/stale_census/clean_pass.json`.