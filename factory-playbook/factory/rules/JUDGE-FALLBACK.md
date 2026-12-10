---
id: JUDGE-FALLBACK
kind: ruling
state: verified-standing
source: founder-ruling
source_ref: founder ruling, 2026-12-07, restated 2026-12-09 (judging is never quota-blocked); provisional-seal ruling, 2026-12-09 17:53 CT
scope: [judging, certification, status-reports]
owner: main agent
implementation: factory-playbook/factory/procedures/judge-capacity-check.md
operative: When agy is out of quota, judging continues on fallback routes (two sandboxed frontier models from the primary model family, the Grok model family as fallback) — an agy quota wall is never a judging stop and must never be reported as one; a certification issued by a panel that is not two judges from different model families is provisional, and a different-family panel confirms it before its seal is final.
---

# Judge fallback doctrine

When the agy judging tool is out of quota, certification panels do not
stop. Panels run on two sandboxed frontier models from the primary model family as the two judges
(the sandboxed-blind route; the panel composition is recorded in the
verdict), with legs from the Grok model family as the fallback behind them.

An agy quota wall is therefore **never a judging stop, and must never be
reported as one** — not as "judge capacity is walled," not with a reset
date presented as a block. Judging capacity exists at all times through
these routes, in order:

1. **agy, any pool with headroom** — Pool B on the auxiliary machine (Ultra account);
   the Ultra account on the GPU server (`agy-ultra`, added 2026-12-09); Pool A on
   the GPU server. A wall on one pool is a reason to check the others, not a stop.
2. **The two-sandboxed-frontier-model panel** — two independent sandboxed frontier models
   from the primary model family, blind to each other and to prior verdicts, composition
   recorded in the verdict. This route carries no external quota; it was
   the route that certified a corpus entry on 2026-12-07 and ran the full
   re-panel wave on 2026-12-09.
3. **Legs from the Grok model family** — the fallback behind the sandboxed pair.

A claim that judging or certification is blocked is only lawful with
evidence that **all** routes failed — see
the judge-capacity check (`factory/procedures/judge-capacity-check.md` in this playbook), which is built so that a quota wall alone
can never produce a BLOCKED verdict.

## Provisional seals on the fallback route

Founder ruling, 2026-12-09 17:53 CT. A certification issued by a panel
whose composition is not two judges from different model families —
the fallback panels above — certifies, and work proceeds on it.
Nothing blocks. But the certification carries a **provisional
stamp**: its seal becomes final only when a panel of two judges from
different model families confirms it once capacity returns.

- The verdict record carries the provisional stamp and the panel
  composition that issued it. Panel composition is part of the seal's
  verification package (rule `CLAIM-SEALING`).
- The confirmation is a different-family panel's verdict on the same
  evidence. When it lands, the seal is recorded final, with the
  confirming panel named.
- A provisional certification is cited as provisional wherever it is
  cited. It is never presented as a final seal.
