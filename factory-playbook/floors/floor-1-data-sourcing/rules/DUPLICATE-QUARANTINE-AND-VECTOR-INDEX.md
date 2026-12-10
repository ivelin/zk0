---
id: DUPLICATE-QUARANTINE-AND-VECTOR-INDEX
kind: ruling
state: ruled
source: founder-ruling
source_ref: "Founder ruling, 2026-12-10"
scope: [floor-1-data-sourcing]
owner: Floor 1 lead
implementation: none
operative: "A fetched episode flagged as a near-duplicate of an episode already held is quarantined — kept, linked to the original, excluded from every count and pool, never deleted — and is resolved autonomously: exact-hash matches close by measurement, a numbers-only cheap primary closes clear cases once its operating points are ruled, and the rest go to a two-judge panel whose concurrence releases or confirms; episode search runs against a vector index of all prior episodes stored on Hugging Face."
---

# Duplicate quarantine and the episode vector index

## The rule

Every episode this floor fetches is searched against every episode
already held before it flows onward. The search runs on vector
representations (embeddings) of the episode, computed once at intake:
per-camera window embeddings, a pooled per-episode vector, and a
trajectory summary vector derived from the episode's action and state
records. The embeddings of all held episodes live in one canonical
vector index stored on Hugging Face (see "The vector index" below);
the intake machine keeps a cached copy and searches locally.

When the search flags a fetched episode as a near-duplicate of a held
episode, the fetched episode is **quarantined**:

- It is kept, never deleted, with a recorded link to the episode it
  was flagged against.
- It is excluded from everything: not counted in ingested or
  certified hours, never admitted to a training or evaluation pool,
  never certified.
- Quarantine is not a failure verdict. Nobody has judged the episode;
  it is parked until the pair is resolved.

Quarantined pairs are resolved autonomously, in stages, cheapest
first — the same tiered shape the factory uses to certify task
solutions:

1. **Exact match.** If the two episodes' file hashes, or their
   decoded-frame hash sequences, are identical, the pair is a
   confirmed duplicate by measurement. No judges are involved.
2. **Cheap primary.** A numbers-only comparison of the pair's
   embedding distances and trajectory agreement. It may close a pair
   only outside a wide middle band: near-identity on both signals
   confirms a duplicate; clear separation on both signals releases
   the episode back into the intake flow. Everything in the middle
   escalates. The band edges are operating points set from the
   planted-duplicate calibration measurement and ruled by the
   founder; until that measurement exists, the cheap primary closes
   nothing and every flagged pair goes to the panel.
3. **Resolution panel.** Two judges from different model families,
   sandboxed and blind to the detector's scores and to each other,
   each see both episodes in full and answer one question: same
   capture, or different capture? Concurrence on "different" releases
   the episode; concurrence on "same" confirms the duplicate. A split
   goes to a third judge from a different family; only a pair no leg
   resolves reaches the founder — human eyes are for disputes, as
   with certification.

Release is the consequential direction — a true duplicate released
contaminates counts and pools — so release always requires the
stronger evidence, exactly as a certification pass requires
unanimity. Nothing times out into a decision: an unresolved pair
stays quarantined. The panel spot-audits a sample of cheap-primary
closures, and the cheap primary's agreement with panel outcomes is
tracked; degradation revokes its closing authority on the affected
side.

## The vector index

- One dedicated Hugging Face dataset repository holds the index: one
  row per episode carrying the episode's key, its source dataset,
  its content hashes, its embeddings, its trajectory vector, and its
  lifecycle status (held, quarantined, released, confirmed
  duplicate).
- The table format is Lance — data, embeddings, and the vector index
  stored together in one repository on the Hub, searched from the
  intake machine against its cached copy. A plain Parquet table with
  a FAISS index file is the accepted fallback if the Lance tooling
  proves unfit at the factory's scale; the choice is made by a
  prototype measurement.
- Hugging Face is the canonical home of the index, as it is for the
  episode data; local copies are cache.
- The index is derived data. It is rebuilt at any time by
  re-embedding the canonical episode datasets, so it is never a
  second canonical home for episode data.
- Episode data itself stays in the LeRobot dataset format,
  standardised on LeRobotDataset version 3.0 for new datasets;
  datasets held in the older 2.1 layout are converted with the
  official converter when they are next republished. Episode data
  never moves into the index table — the index points at episodes by
  key, it does not hold them.

## Why

The floor's intake is a growing stream of community episodes, and the
same recording can arrive twice — mirrored across datasets, renamed,
re-encoded. Counting or training on a duplicate twice silently
corrupts every downstream measurement, and a duplicate that crosses
the train/evaluation boundary destroys the meaning of a holdout
score.

The founder ruled out rejecting flagged episodes outright
(2026-12-10): a statistical detector's false alarm must never
destroy a genuine episode, and a quarantined duplicate costs nothing
but storage while an auto-rejected original is unrecoverable. The
founder also directed that resolution be autonomous and cheap-first,
on the certification pattern, rather than a human queue: the panel
is the factory's scarcest judging resource and is spent only on
pairs the cheaper stages cannot settle.

## What it governs, and what it does not

This rule governs duplicate detection, quarantine, and resolution at
Floor 1 intake, and the form and home of the episode vector index.

It does not judge task success or episode quality — that is
certification, downstream of release, under the factory
certified-data gate. It does not set the detector's flag band or the
cheap primary's operating points: those numbers come from the
planted-duplicate calibration measurement and a founder ruling on
its curves, and are recorded here when ruled. It does not govern the
train/evaluation split of released episodes (see
`DATA-BUCKET-SEALING` and the Floor 2 lineage rules).

## Evidence and records

- The intake register records, for every flagged pair: the stage that
  closed it, the judges' engine names where a panel sat, the
  verdicts, the closing rule applied, and the timestamp.
- The vector index repository on Hugging Face is itself the record
  of what was searched: every held episode has a row, and a
  quarantined or confirmed episode's status is written back to its
  row at resolution.
- The calibration measurement, when it lands, is filed with the
  similarity panel's records, and the ruled operating points are
  added to this rule by amendment.
