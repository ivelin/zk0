# PRIM-001 — P1 pin record (determinism & serving-path pin, DESIGN §3 / P0-P2_SCOPING §2)

**Pin id:** `P1-PIN-20261202-01`
**Filed:** 2026-12-02 ~13:57 CT, before the first P0 run. All hashes measured at source on the
DGX today (sha256sum, 2026-12-02 13:52–13:55 CT) — none copied from older records.

## Seat

- **DGX Spark (`spark-9045`)**, sim seat `~/muse-work/zk0-sim-seat-20261127/` — the closed-loop
  eval's seat. Rates are quoted for this seat only; probe seats are never mixed inside a cell.
- Sim engine: **MuJoCo 4.0.1** (seat venv, as recorded in every eval manifest).

## Checkpoints (the D2 set; codes per the eval's sealed mapping)

| Code | Checkpoint | model.safetensors sha256 | config.json sha256 |
|---|---|---|---|
| CKPT-A | S1-K25-INC — `zk0-flgrid-20261128/configs/S1-K25-INC/outputs/2026-11-30_12-24-54/models/checkpoint_round_120` | `387bdad896da9f1086983fd55254c10e5139c8e0f5f3197ecd8319b5cde8323e` | `1318776304ea9f6b981a6e62c9bcb1ed0426d02bead09450035f991dab3f4942` |
| CKPT-B | centralized — `zk0-qa-resume-20261126/runs/centralized/out/checkpoints/015000/pretrained_model` | `a1933bd27bf389bcc16a9ab2a4d71838c3efb55bc00a66d0ab7b67bf0d302e96` | `2049307a54e7353f640772b43f602a7e63c0c6b9c399383dc7998a22dd42154d` |
| CKPT-C | S1-K25-QA — `zk0-flgrid-20261128/configs/S1-K25-QA/outputs/2026-11-29_22-18-24/models/checkpoint_round_120` | `ab8babec67a6c87230a1475ef213e2b011e30f0eeda4bf632ee9e623cf86f09c` | `1318776304ea9f6b981a6e62c9bcb1ed0426d02bead09450035f991dab3f4942` |

(A and C share the config hash — the same config family, consistent with the FL record.)

## Serving path (exactly the eval's, unchanged)

- Harness: `closed-loop-eval/run_pair_v2.sh` sha256 `bd52c057cc4f29ac71f654a10ce4f62d402829589b4415d95aaec4aff218fd05`;
  `policy_server.py` sha256 `55b095286a68e087e35a574584998834b77c541f59a8d9dbc0fdcc4d7c97a0ce`;
  `closed_loop_driver_v2.py` sha256 `2e1be257815e5fd671b78a24e97b97696510864cfa2edf0d6946b126c049f74b`;
  `encode_grid.py` sha256 `f13d047e6c053a91c11b9fb19d55f6ae8fefc0c1e600b0ae57f2273e5b214bec`.
- Device: **CPU** (`CLEVAL_DEVICE=cpu`) — zero GPU contention with FL, per DESIGN §10.
- Policy stack: bench venv `~/muse-work/zk0-bench-20261117/venv` — torch 2.15.0+cu132,
  lerobot 0.7.0; SmolVLAPolicy loaded as the Q-A eval loaded it (pre/post processors of record,
  A5 rename-step filter, §5 camera mapping) — all inside the hashed `policy_server.py`.
- **Sampler settings:** action chunks of 50 at 20 fps; policy noise seeded per
  `(seed_base, chunk_idx)` (the server's recorded determinism convention, mirroring eval_traj's
  epi×1000+chunk scheme). No temperature/top-k surface exists in this serving path.
- **Thread caps UNSET** (binding eval smoke finding: `OMP_NUM_THREADS=2`/`MKL_NUM_THREADS=2`
  stall the policy server on chunk 1; the grid ran uncapped).
- Physics configuration: the staged certified scene files as run (per-scene sha256 recorded in
  every manifest, as-run + canonical); collisions/contact in the certified configuration is a
  property of those staged files — logged from the manifest, not asserted (DESIGN §9).

## Guard / launch configuration (eval precedent values)

`launch_dgx_job.sh` (DGX copy) · mode `active` · `JOB_LOCK=0` (CPU-only job; the fleet
`gpu-large-model` lock is **not** acquired — EXT-MATCHED's training is never contended) ·
`JOB_GUARD_MIN_MEM_AVAIL_MB=40000` · `JOB_GUARD_MEM_FLOOR_MB=16000` (founder floor, 2026-12-01) ·
`JOB_GUARD_MIRROR_TARGET=<probe root>/mirror` · breaker armed T3 per wrapper default (as eval).

## Determinism demonstration (required before any measurement counts)

Executed as the first two runs of the P0-T1 lane (2026-12-02 13:54–14:03 CT): CKPT-B ×
eye.spec.spec00 × the trained task string, seed_base 0, budget 1200, run twice identically
(`p0t1_B_eye.spec.spec00_sg0_a1`, `_a2`).

**RESULT: FAIL — the pinned serving path is NOT deterministic on this seat, at trace level or
at outcome level.**

- Parsed traces differ from **frame 0**: the first action chunk already differs between the two
  runs (e.g. action joint 2: −73.468° vs −73.602°; joint 3: −22.931° vs −22.694°) from an
  identical initial state (identical carton/basket start positions in both traces).
- The policy noise is **not** the cause: `policy_server.py` seeds it per request with a dedicated
  generator (`manual_seed(seed_base*1000 + chunk_idx)`) — identical across runs by construction.
  The divergence therefore sits in the model forward pass on CPU as configured (thread caps
  unset, per the binding eval smoke finding) — parallel-reduction ordering varying run to run,
  amplified by 1,200 frames of contact-rich dynamics.
- Outcome level: the identical pair **straddles the eval's PASS end-state predicate** —
  a1 ended with the carton on the table (contacts `world`, not in basket); a2 ended with the
  carton in the basket (contacts `basket`). Trace sha256: a1 `674beb18…`, a2 `f5bfeb7e…`.
  (For reference, the eval grid's own single run of this cell was the PASS instance.)

**Consequences (recorded, not improvised around):**
1. This pin identifies the configuration exactly, but the configuration does not reproduce —
   so under P0-P2_SCOPING §2 **no single-run rate or verdict under this pin counts**. P0 reads
   from the P0-T1 lane are provisional observations; any P0 pass/fail read per checkpoint
   requires repetitions per condition, sized at finalization.
2. The closed-loop eval's 300 verdicts were single runs under this same serving path; this
   finding measures what that means on one cell: re-running a cell can flip its end-state
   class. It does not invalidate the eval's recorded outcomes (they are the outcomes that
   occurred); it bounds what single-run outcomes can claim.
3. **P1 follow-up (for finalization, not improvised in this lane):** find a determinism
   control — e.g. a fixed torch thread count at a value that does not stall the server (the
   recorded stall was at 2 threads), or deterministic-algorithm flags — and re-run this
   two-run demonstration under the tightened pin; or formally adopt repetition-based quoting
   (rates over repeated runs) as the pin's determinism basis. Until one of those lands, the
   pin status is **PINNED-BUT-NONDETERMINISTIC**.
