# Floor 1 — Data Sourcing: Key Metrics

Metrics of record for the data sourcing floor (founder ruling, 2026-12-09).
Reported daily, and weekly for the week Monday–Sunday, America/Chicago.

## 1. Data hours ingested

- **What it counts:** data hours ingested from new community sources per
  day.
- **Definition:** ingested means fetched into the floor's custody.
- **How it is computed:** counted per episode from the per-episode fetch
  records. Each episode's duration comes from the source dataset's own
  frame records at the source's stated frame rate. For the source of
  record the stated rate is 20 frames per second (measurement
  specification, 2026-12-09), so one hour is 72,000 frames and an episode's
  hours are its frame count divided by 72,000. Each episode is counted
  once.
- **Source records:** per-episode fetch records; the source dataset's frame
  records.
- **Target:** not yet ruled.

## 2. Certified hours

- **What it counts:** certified hours for the same period as the ingested
  figure — the same day, and the same Monday–Sunday week.
- **How it is computed:** counted from the corpus entry log, by entry date.
  An episode contributes its duration (computed as above) on the date its
  certification entry was logged.
- **Source records:** the corpus entry log.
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
