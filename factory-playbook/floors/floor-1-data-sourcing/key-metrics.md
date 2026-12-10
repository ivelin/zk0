# Floor 1 — Data Sourcing: Key Metrics

Metrics of record for the data sourcing floor (founder ruling, 2026-12-09).
Reported daily, and weekly for the week Monday–Sunday, America/Chicago.

## 1. Data hours ingested

- **What it counts:** data hours ingested from new community sources per
  day.
- **Definition:** ingested means fetched into the floor's custody.
- **How it is computed:** counted per episode from the per-episode fetch
  records. Each episode's duration comes from the source dataset's own
  frame records at the source's stated frame rate: an episode's hours are
  its frame count divided by (3,600 × the source's stated frame rate). No
  frame rate is ever assumed. For the source of record the stated rate is
  20 frames per second (measurement specification, 2026-12-09), so for
  that source one hour is 72,000 frames and an episode's hours are its
  frame count divided by 72,000. Each episode is counted once. A
  duplicate recognized at fetch (founder ruling, 2026-12-09
  18:35 CT) is not counted at all: it is linked to its original, and
  the original is the one counted — in ingested hours here and in
  certified hours below.
- **Source records:** per-episode fetch records; the source dataset's frame
  records. Counting source: no filename has been ruled for the fetch
  records — flagged not yet ruled, per rule `DEFINITIONS-LIVE-IN-SOPS`
  (panel reconciliation, 2026-12-09).
- **Target:** not yet ruled.

## 2. Certified hours

- **What it counts:** certified hours for the same period as the ingested
  figure — the same day, and the same Monday–Sunday week.
- **How it is computed:** counted from the corpus entry log, by entry date.
  An episode contributes its duration (computed as above) on the date its
  certification entry was logged.
- **Source records:** the corpus entry log. Counting source: no filename
  has been ruled for the corpus entry log — flagged not yet ruled, per
  rule `DEFINITIONS-LIVE-IN-SOPS` (panel reconciliation, 2026-12-09).
- **Target:** not yet ruled.

## Reporting rules for both metrics

- **Discovered hours are a separate indicator.** Hours of candidate datasets
  found and vetted by the scout are a prospective indicator only. They are
  never reported as ingested, because discovery and vetting come before
  fetching, compatibility clearance, and certification, and some discovered
  datasets clear none of those.
- **Episode counts and segment counts are always separate lines.** They are
  never combined into one number.
- **UNMEASURED is a valid report.** A day the records cannot support is
  written UNMEASURED, with the reason stated — for example, a period before
  any fetch channel existed. A figure is never estimated to fill a gap.
- **Zero is a valid value.** A measured zero is reported as zero, not
  omitted and not replaced with UNMEASURED.
- **No other target applies.** Apart from the reporting cadence above, no
  numeric target for either metric has been ruled; where a target is
  needed, write "target: not yet ruled".
- **Per-source duplicate rate.** The share of a source's fetched
  episodes recognized at fetch as duplicates of episodes already
  held — duplicates recognized divided by episodes fetched from
  that source in the period — is reported per source on the source
  scoreboard, beside the source's certification rate (founder
  ruling, 2026-12-09 18:35 CT). The duplicated episodes are
  excluded from the source's counted episodes and hours in both
  metrics above.

## 3. Floor 1 efficiency

- **What it counts:** the floor's certification efficiency for the same
  period as the metrics above — the same day, and the same Monday–Sunday
  week, America/Chicago.
- **Formula:** PASS ÷ (PASS + FAIL), over episodes whose certification
  closed with a decision in the period (founder ruling, 2026-12-09
  11:30 CT). PASS is an episode whose certification closed with a pass
  in the period; FAIL is an episode whose certification closed with a
  fail in the period.
- **Who stays out:** episodes whose certification has not closed with a
  decision — pending, split, or indeterminate episodes are excluded
  from both sides of the ratio. An undecided episode is not a failure.
  Episodes the intake sanity battery logged not-eligible never
  entered certification and are not closures either (founder
  rulings, 2026-12-09 20:38–20:39 CT).
- **Counting source:** the floor's certification closure records. No
  filename has been ruled for those records — flagged not yet ruled,
  per rule `DEFINITIONS-LIVE-IN-SOPS` (panel reconciliation,
  2026-12-09). Until the filename is ruled, this metric carries that
  flag wherever it is reported.
- **Closure record (founder ruling, 2026-12-09 20:02 CT):** every
  closed episode carries a closure record in the same records this
  metric counts from. A FAIL entry carries the judges (named, with
  engines and verdicts), the fail-reason class, the closure date,
  the dispute and adjudication status, and links to the evidence,
  the decision traces, and the logs — the same fields Floor 2
  package closures carry, at episode level.
- **Target:** not yet ruled.
