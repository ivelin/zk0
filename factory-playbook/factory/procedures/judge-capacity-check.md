# Judge Capacity Check — Reference Specification

> This document is the reference specification. The operating factory
> runs the script form of this check; this specification defines what
> that script must do, and a script that disagrees with this
> specification is wrong, however long it has been running.

The check implements the judge fallback rule: when one judging route
is unavailable, judging re-routes to a fallback route instead of
stopping. The purpose of the check is to make any claim that
"judging is blocked" an executable, auditable fact rather than an
impression.

## What the check probes

On every run, the check probes **every** judge route:

1. **Each judging account pool, separately** — the live quota state of every
   configured judging account pool, probed live at check time. Pools are
   independent: one pool's wall says nothing about another's.
2. **The sandboxed-model route** — the route that seats sandboxed
   frontier models as judges, probed for availability.
3. **The fallback judging route** — the route that seats judges from
   the designated fallback model family, probed for availability.

A route counts as available only on live evidence from the probe
itself, never on a cached status, a remembered quota, or another
worker's report.

## The verdict block

The check emits exactly one verdict block:

```
JUDGE CAPACITY: NOT_BLOCKED | BLOCKED
routes probed: <one line per route, with its live result>
fallback route in use: <route name, or none needed>
evidence: <what the probes returned, with timestamps>
```

## Verdict rules

- **A quota wall on any one route can only ever produce
  `NOT_BLOCKED`**, with the fallback route named in the verdict
  block. One route being down is the normal case the fallback rule
  exists for; it is never, by itself, a block.
- **`BLOCKED` is producible only with operator-supplied evidence that
  ALL routes failed**: every judging account pool, the
  sandboxed-model route, and the fallback judging route, each with
  its probe result or failure evidence attached. The check does not manufacture a `BLOCKED`
  verdict from its own probes alone.
- **The check never prints a quota reset date as a block.** A reset
  date is information about one route; printing it in place of a
  verdict turns a re-routing event into a stop, which the fallback
  rule forbids.
- A quota wall is therefore never reported as a judging stop. The
  correct report is `NOT_BLOCKED`, the fallback route named, and
  judging continuing on that route.

## Use in status reports

- Any status report that characterises judging capacity must paste
  the check's verdict block **verbatim**. Paraphrasing the verdict —
  "judging is tight", "judges are mostly unavailable" — is not
  permitted; the block is the evidence.
- A claim that judging is blocked, made without a fresh `BLOCKED`
  verdict block from this check attached, is **rejected before the
  report ships**. "Fresh" means produced for the reporting cycle the
  claim appears in, by the script form of this check.
- Where the verdict is `NOT_BLOCKED`, the report names the fallback
  route in use and the judging work continues; the verdict is not a
  reason to hold panel work.
