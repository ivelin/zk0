# PRIM-001 — P1 pin record, popos! seat (determinism & serving-path pins, DESIGN §3 / P0-P2_SCOPING §2)

Filed 2026-12-02 (CT), before the first popos! run. Seat extension of record: founder load-balancing
directive 2026-12-02 ~15:09 CT and GPU direction ~15:37 CT — popos! is made a probe-capable seat with
its own pins; rates are quoted per seat and never mixed inside a cell (P0-P2_SCOPING §2). All hashes
measured at source on popos! today (sha256sum) — the harness and scene hashes are byte-identical to
the DGX pin `P1-PIN-20261202-01`; the checkpoint was staged from the DGX today (chunked pipe relay,
per-chunk sha256 verified, assembled-file sha256 verified against the DGX pin value before filing).

## Seat

- **popos! (Pop!_OS desktop, `pop-os`)**, sim seat `~/muse-work/zk0-sim-seat-20261127/` — the same
  seat tree as the DGX eval seat, mirrored on this box.
- Sim engine: **MuJoCo 4.0.1** (seat venv, verified by import on this box).
- GPU: NVIDIA GeForce RTX 3090, 24,576 MiB (driver desktop processes held 1,376 MiB at census).

## Checkpoint (staged for these pins)

| Code | Checkpoint | model.safetensors sha256 | config.json sha256 |
|---|---|---|---|
| CKPT-B | centralized — `zk0-qa-resume-20261126/runs/centralized/out/checkpoints/015000/pretrained_model` (popos! mirror path) | `a1933bd27bf389bcc16a9ab2a4d71838c3efb55bc00a66d0ab7b67bf0d302e96` | `2049307a54e7353f640772b43f602a7e63c0c6b9c399383dc7998a22dd42154d` |

(CKPT-A / CKPT-C are not staged on this seat; this pin covers CKPT-B only.)

## Serving path (the eval's harness, byte-identical hashes to the DGX pin)

- Harness: `closed-loop-eval/run_pair_v2.sh` sha256 `bd52c057cc4f29ac71f654a10ce4f62d402829589b4415d95aaec4aff218fd05`;
  `policy_server.py` sha256 `55b095286a68e087e35a574584998834b77c541f59a8d9dbc0fdcc4d7c97a0ce`;
  `closed_loop_driver_v2.py` sha256 `2e1be257815e5fd671b78a24e97b97696510864cfa2edf0d6946b126c049f74b`;
  `encode_grid.py` sha256 `f13d047e6c053a91c11b9fb19d55f6ae8fefc0c1e600b0ae57f2273e5b214bec`.
- Scene: `eye_drops_to_basket__spec00_v1__v4.xml` sha256 `97d1c19b97f69eafe74b6886ab34048209dd6de4f4207a8280966846f93c0636` (as-run = canonical).
- Policy stack: bench venv `~/muse-work/zk0-bench-20261117/venv` on this box — torch 2.15.0+cu132,
  lerobot 0.7.0, transformers 5.22.2, tokenizers 0.23.3, accelerate 1.16.0 (all verified by import
  on this box); SmolVLAPolicy loaded as the eval loaded it (all inside the hashed
  `policy_server.py`). Stack-completion note (2026-12-02 ~16:15 CT, before any successful run):
  the venv as first staged lacked the `lerobot[smolvla]` extras — the first CPU-lane attempt died
  at import (`transformers` required) and was stopped; transformers/tokenizers/accelerate were
  then installed at the DGX bench venv's exact versions (DGX: transformers 5.22.2, tokenizers
  0.23.3, accelerate 1.16.0; torch/lerobot unchanged). A second import failure (`num2words`,
  required by the SmolVLM processor) ended the whack-a-mole: the full DGX bench freeze (160
  packages) was diffed against this venv (81) and **all 79 missing packages were installed at the
  DGX's exact versions** (pip log `pip_fix.log` in the popos! probe root), after which the policy
  server was smoke-tested standalone on this seat and reached READY with the checkpoint loaded.
  Residual stack differences vs the DGX bench venv are 15 patch-level support libraries (e.g.
  huggingface_hub 2.5.0 here vs 2.4.0 on the DGX; certifi/filelock/pyyaml patch deltas — none in
  the forward path: torch, lerobot, transformers, tokenizers, numpy, safetensors all match the
  DGX exactly).
- **Sampler settings:** identical to the DGX pin — action chunks of 50 at 20 fps; policy noise
  seeded per `(seed_base, chunk_idx)` by the server's recorded convention. No temperature/top-k
  surface exists in this serving path.
- **Thread caps UNSET** (same binding eval smoke finding as the DGX pin).
- Physics configuration: the staged certified scene file as run (sha256 above); collisions/contact
  in the certified configuration is a property of the staged file — logged from the manifest, not
  asserted (DESIGN §9).

## Guard / launch configuration (eval precedent values, this box's guard copy)

`~/muse-work/tools/launch_dgx_job.sh` (popos! copy) · mode `active` · `JOB_LOCK=0` (no fleet lock
exists on this seat; FL runs on the DGX and is never contended) · `JOB_GUARD_MIN_MEM_AVAIL_MB=40000`
· `JOB_GUARD_MEM_FLOOR_MB=16000` (founder floor, 2026-12-01) · mirror target set per lane ·
founder is interactive on this box: total box load kept inside the ≤70%-while-active cap.

---

## Pin `P1-PIN-20261202-02` — popos! CPU serving configuration

- Device: **CPU** (`CLEVAL_DEVICE=cpu`) — the direct comparison baseline to the DGX pin
  `P1-PIN-20261202-01` (same harness, same checkpoint, same scene, same sampler; seat + CPU differ).
- Runner: `run_p1_popos.sh` (staged by the load-balancing lane; sha256 recorded in the run record).
- Determinism demonstration: CKPT-B × eye.spec.spec00 × "Put the eye drops into the basket",
  seed_base 0, budget 1200, run twice identically (`p1popos_B_eye.spec.spec00_sg0_a1`, `_a2`).
- **RESULT: PENDING — demonstration launched after this filing; result appended to this record on completion.**

## Pin `P1-PIN-20261202-03` — popos! GPU serving configuration

- Device: **GPU** (`CLEVAL_DEVICE=cuda`, RTX 3090) — policy server on CUDA; the MuJoCo driver
  remains the seat-venv CPU process with EGL rendering, exactly as `run_pair_v2.sh` wires it.
- Runner: `run_p1_popos_gpu.sh` sha256 `d398779e457bd10f124630335d10ac0fc584d75c56eeaed217f7331334f8379a`.
- Determinism demonstration: same cell/seed/budget standard, run twice identically
  (`p1poposgpu_B_eye.spec.spec00_sg0_a1`, `_a2`).
- **RESULT: PENDING — demonstration launched after this filing; result appended to this record on completion.**


---

## Completion of the two demonstrations (appended 2026-12-04)

The two demonstrations left as PENDING above were executed on 2026-12-02 and
are recorded in full in `POPOS_SEAT_RUN_RECORD.md` §4 of this folder. Both
configurations **FAIL** the determinism standard: each pair's chunk 0 is
bit-identical, and each pair diverges in chunk 1. Both pins are therefore
**PINNED-BUT-NONDETERMINISTIC** — the same defect class as the DGX pin
(seeded noise is deterministic by construction; the forward pass is not, on
CPU or CUDA as configured). No verdicts are issued from this seat.

- **Pin `P1-PIN-20261202-02` (CPU) — FAIL.** 288 s per run. Chunk 0
  bit-identical; chunk 1 actions differ from frame 50 (joint 2: −13.570° vs
  −13.616°). End states: a1 contacts [platform, world], z_max 0.1054 (no
  lift); a2 contacts [world], z_max 0.1584 (+5.6 cm).
- **Pin `P1-PIN-20261202-03` (GPU, RTX 3090) — FAIL.** 46 s per run. Chunk 0
  bit-identical; chunk 1 actions differ from frame 50 (joint 1: 5.885° vs
  5.909°). End states: a1 end (0.246, 0.031), z_max 0.1126; a2 end
  (0.115, 0.029), z_max 0.1331. The GPU configuration is 6.3× faster per
  cell than this seat's CPU configuration (46 s vs 288 s; DGX CPU was
  213 s).
