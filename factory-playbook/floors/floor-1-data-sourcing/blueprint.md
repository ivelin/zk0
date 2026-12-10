# Floor 1 — Data Sourcing: Blueprint

## Charter

Floor 1 finds, vets, downloads, and individually certifies real-world episodes
recorded on the SO-101 and SO-100 robot arms. It maintains the clean certified
dataset and admits nothing uncertified into any pool.

The floor never stops (founder ruling, 2026-12-09):

- On the input side, it keeps sourcing new data continuously.
- On the output side, it keeps publishing high-quality certified real-world
  episodes to the public LeRobot dataset collection.
- Bottlenecks are cleared as they arise, not parked or reported-and-left.

See rule `DATA-SOURCING-NEVER-STOPS`.

## Inputs

- Candidate community datasets discovered and vetted by the floor's scout
  (see Workstreams).
- Community recordings for the SO-101 / SO-100 arms, in the source dataset's
  own format, with the source dataset's own frame records.
- Certification verdicts returned by the floor's judging limbs and, for split
  verdicts, by its adjudication path.

## Outputs

- Certified episodes, published to the public LeRobot dataset collection
  (founder ruling, 2026-12-09).
- The clean certified dataset: the source pool from which Floor 2 draws
  originals for simulation twins and from which Floor 3 draws its partitions.
  Holdout partitions drawn from this pool are governed by Floor 4.
- The floor's daily and weekly metrics of record (see `key-metrics.md`).

## Workstreams / lanes

1. **Scout.** A standing weekly sweep discovers and vets candidate community
   datasets. Its register records discovery and vetting only. The scout does
   not download episode data wholesale and does not admit anything into a
   training pool. Vetting checks every candidate dataset against the
   named list: datasets on the base model's pretraining named list are
   permanently excluded from every training pool (founder ruling,
   2026-12-09). A named-list dataset may be used only for clearing and
   for labelled evaluation or screening use, with that caveat carried on
   every use. The register records the named-list check for each dataset
   vetted.
2. **Intake and fetch.** Downloads vetted datasets episode by episode into
   the floor's custody. Each fetch is recorded per episode; those records are
   the source for the ingested-hours metric. The named-list check is
   repeated at fetch: a dataset on the named list is never fetched into a
   training pool. Duplicate recognition runs at fetch, before any
   certification spend (founder ruling, 2026-12-09 18:35 CT): each
   fetched episode is checked against the episodes the floor already
   holds. The method of record is the similarity panel's design
   (`~/workspace/research_notes/episode-similarity-panel-20261209/SYNTHESIS.md`):
   one embedding pass per episode at fetch, a product-set
   representation, the trajectory carried as a separate non-fused
   channel, and three measured operating points. A duplicate is the
   same *capture* — the same recording re-uploaded, re-encoded,
   trimmed, or re-posted — never merely the same task: episodes of
   the same task from different sessions are variety and are never
   flagged. A found duplicate is linked to its original and
   excluded from every count (hours, episode counts, source
   totals); it is never deleted and never certified twice. No
   similarity threshold or cutoff is stated here: thresholds are
   adopted only from the panel design's calibration measurement
   and the founder's ruling on its open policy items (intake
   auto-reject vs quarantine; the false-duplicate ceiling; the
   missed-leak floor; the review load).
3. **Compatibility check.** Before any dataset is treated as usable, its
   schema is checked against the target arm. Data from a different robot
   embodiment — a different joint count or action dimension — does not
   transfer, even when the file format matches. A panel verdict of
   2026-12-09 on a bimanual dataset found it format-compatible but
   embodiment-incompatible: its two-arm joint values do not transfer to the
   single-arm target. Genuine SO-100 follower data is shape-compatible with
   SO-101, because the two share motors and schema.
4. **Intake sanity battery.** Before judging, every fetched episode
   passes a quick intake sanity battery, alongside the license and
   arm-shape checks (founder rulings, 2026-12-09 20:38–20:39 CT). An
   episode that fails the battery never enters the judging queue: it
   is logged not-eligible, with the reason, and it does not count as
   a certification FAIL — battery outcomes are intake eligibility
   outcomes, not certification outcomes. The battery's fixed floor
   is the two-camera minimum: an episode with fewer than 2 usable
   camera views is not eligible. Declared camera counts are not
   trusted — a declared view can be occluded for the whole episode
   and record nothing useful — so the battery also verifies that
   each declared view is legitimate, and it extends to the whole
   incoming package, the action set and the rest of the dataset, so
   bad data stops at intake instead of flowing downstream. The
   method for the view-legitimacy verification and the
   whole-package checks is per the intake sanity panel's design:
   an expert design is commissioned, and no specific checks,
   signals, or thresholds are stated here until that design exists.
5. **Certification.** Every episode is individually certified before it can
   be used (factory certified-data gate, founder ruling, 2026-11-23). The
   floor runs a certification closure programme in tiers, ordered by dataset
   size, with judging limbs and an adjudication path for split verdicts.
6. **Publication and tranche boundary.** Certified output is merged,
   published, verified at the source, and only then cleared locally, at
   every tranche boundary. See rule
   `TRANCHE-BOUNDARY-PUBLISH-AND-CLEAR`.
7. **Metrics ledger.** The floor's metrics of record are computed daily and
   weekly from the fetch records and the corpus entry log (see
   `key-metrics.md`).

## Evidence and inputs — founder ruling, 2026-12-09

**Dated note (founder ruling, 2026-12-09).** On this floor, certified
episode production applies the evidence and inputs doctrine. Decider:
the founder. Last verified: not yet independently verified — the
builder does not certify this entry.

- Rule `EVIDENCE-AND-INPUTS-SEPARATION`: this floor records full
  evidence for the verdict and ships training records in LeRobot
  dataset format.
- Rule `INPUT-DISTINGUISHABILITY`: this floor applies that rule to
  every training-bound label before the episode can ship.
- Rule `OBSERVATION-CONTRACT`: this floor's training records contain
  only inputs that contract admits.
- Rule `DATA-BUCKET-SEALING`: this floor places each episode into its
  bucket snapshot. Episodes on this floor are fetched, not generated,
  so the pack rule's "assigned before generation" wording does not
  apply to them as written. The assignment procedure was ruled on
  2026-12-09 19:10 CT: a stratified lottery — a seeded, recorded
  random draw within each task-and-contributor stratum, written to
  the ledger before generation, immutable after (rules
  `DATA-BUCKET-SEALING` and `TRAIN-EVAL-SPLIT`). This note
  supersedes the not-yet-ruled flag recorded here earlier the same
  day (panel reconciliation, 2026-12-09).
- Rule `ACTION-AND-TIMESTAMP`: this floor ships commanded actions as
  the training target and logs timestamps at capture.
- Certification evidence on this floor is what the community dataset
  contains — camera streams plus the action/state stream,
  timestamps, and task metadata (founder ruling, 2026-12-09
  20:20 CT). Missing physics telemetry is noted in the closure
  record and is never a bar to PASS; community datasets carry none
  to demand (rule `CERTIFIED-DATA-GATE`).
- Rule `SERVO-REGISTER-PROBE`: this floor records the arm identifier
  on each episode, and the probe runs on this floor's rig time.

## Assets maintained

- The clean certified dataset (canonical home: the public remote dataset
  collection; local copies are working cache only).
- The scout's intake register (discovery and vetting records).
- Per-episode fetch records (the custody record for ingested hours).
- The duplicate-link record: each duplicate recognized at fetch,
  linked to its original episode, with the check's evidence.
- The corpus entry log (the record for certified hours, by entry date).
- Certification registers, manifests, and verdict records — these stay as
  the local index even after local bulk data is cleared at a tranche
  boundary.

## Boundaries — what this floor does NOT do

- It does not judge simulation material. Sim scenes and sim solutions belong
  to Floor 2.
- It does not train models. Training belongs to Floor 3.
- It does not score models or episodes for evaluation. Scoring belongs to
  Floor 4; this floor certifies episodes for admission, which is a different
  act from scoring a trained model.
- It does not admit uncertified material into any pool, for any reason, on
  any deadline. There is no exception path on this floor.
- It does not report discovered hours as ingested hours. Discovered hours
  are a separate prospective indicator (see `key-metrics.md`).
