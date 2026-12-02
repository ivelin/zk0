# PRIM-001 — Record format revision + record schema v1 (run-setup output of P0-P2_SCOPING §5)

Filed 2026-12-02 ~13:57 CT by the P0 first-step lane, before the first probe run, as required by
`P0-P2_SCOPING.md` §5 (schema produced at run setup, filed with the P1 pin record) and §3 (the
per-attempt field is added **before P0 runs**). This document is the design-revision note for the
§13 record format plus the concrete schema v1 implementing the founder's logging-and-reproducibility
standing instruction (2026-12-02 ~13:45 CT): (a) complete reproducibility from the saved record
alone; (b) training-data usability (structured, machine-readable traces; decision traces first-class).

## 1. §13 record-format revision (design revision note, not a silent absorption)

DESIGN §13 is amended as follows, effective from the first P0 run:

- **Per-attempt consumption is a required field.** Every subgoal attempt record carries
  `steps_used` (sim steps executed for that attempt), `frames_used` (frames executed), and
  `wall_s` (wall seconds). In isolated/single-subgoal probe runs an attempt is the whole run;
  in chained runs an attempt is one subgoal handoff (including attempts issued under a replan).
  Without these fields backtracking/replanning effort is countable in replans but not costed
  per attempt — the gap flagged in the ~13:32 CT amendment and DESIGN §13. This revision closes it.
- Every run record carries the **P1 pin reference** (`pin_id` + pin-record hash) — a record whose
  pin is unverified is provisional (P0-P2_SCOPING §2).

No other §13 field is changed. The §13 field list otherwise stands as written in DESIGN.md.

## 2. Case record schema v1 (one JSON object per run, `case.json`)

| Field | Content |
|---|---|
| `schema_version` | `prim001-case-v1` |
| `run_id` | lane-scoped unique id, e.g. `p0t1_B_eye.spec.spec00_sg0_a1` |
| `probe` | `P0` / `P1-determinism` / `P2` / `grid` |
| `mode` | `isolated` (single-subgoal probe) or `chained` |
| `pin_id` | P1 pin identifier (see `P1_PIN_RECORD.md`) |
| `version_tuple` | checkpoint code + checkpoint model.safetensors sha256 + config.json sha256; primitive-set version (`ledger-2026-12-02`); segmentation-rule version (`none-P0` for addressability probes); memory snapshot hash or `NONE`; sim build (`MuJoCo 4.0.1`, seat venv); seat (`DGX spark-9045 / zk0-sim-seat-20261127`) |
| `scene` | scene id, staged scene path, scene sha256 as-run + canonical |
| `seed_base` | int |
| `budget_frames` | int; `budget_rule` (D5 formula / allowance note) |
| `grip_refs_deg` | `{lo, hi}` as run |
| `attempts[]` | per attempt: `subgoal_fed` (exact string), `attempt_index`, `steps_used`, `frames_used`, `wall_s`, `outcome` (completion / failure class per §6 taxonomy), `end_state` (telemetry observables: tracked-body positions at end, max object z, gripper end state, family predicate results as recorded by the harness manifest) |
| `decision_trace[]` | chained runs: every navigator decision (proceed / replan / substitute) with its trajectory point; P0 isolated runs: single handoff, recorded as one entry |
| `artifacts` | `{trace_npz_sha256, replay_grid_mp4_sha256, manifest_json_sha256}` + DGX paths |
| `guard` | guard rundir, guard mode, preflight result, mirror target |
| `verdicts` | judging panel identity + verdicts when judged (empty until judged; judges see codes only) |

The harness's own `manifest.json` + `trace.npz` + `replay_grid.mp4` remain the primary artifacts;
`case.json` is the structured index over them and carries the fields the harness does not record
(pin, version tuple, attempt accounting, decision trace).

## 3. Storage layout + index of record

- DGX run root: `~/muse-work/prim001-probes-20261202/` — `runs/<run_id>/` (harness outputs +
  `case.json`), `guard-<run_id>-a<n>/` (guard telemetry), `mirror/` (guard off-box mirror target
  is on-box per the eval precedent — the guard's mirror target of record for this lane is the
  VM-side sync below; the guard-local `mirror/` dir satisfies the wrapper's mirror gate exactly
  as the eval's did).
- Index of record (append-only, local, per DESIGN §11 step 2 discipline):
  `~/workspace/research_notes/primitive-grid-search-20261202/runs/INDEX.jsonl` — one line per
  completed run (run_id, probe, checkpoint code, scene, subgoal, outcome class, artifact hashes,
  DGX paths). Case JSONs are mirrored to the same folder as `runs/<run_id>.case.json`.
  Mirrors are snapshots; the index of record is this local file.
- A run whose records do not meet both standards of the standing instruction is not a measured
  run (P0-P2_SCOPING §5).

*Schema v1 is deliberately minimal: it covers exactly what P0/P1 produce. P2's schema needs
(chunk boundaries, merge state) are a later revision, filed the same way.*
