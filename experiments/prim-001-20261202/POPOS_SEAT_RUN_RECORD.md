# PRIM-001 — popos! seat placement record: P1 pins (CPU + GPU), determinism demos, parallel GPU cells

**Lane:** PRIM-001 popos! seat placement (founder directives 2026-12-02 ~15:09 CT — load-balance
FL/PRIM work across all computers, popos! first; ~15:37 CT — popos!'s GPU should run checkpoint
inferences for primitive grid cells in parallel).
**Executed:** 2026-12-02 ~15:38–16:40 CT on popos! (`pop-os`, RTX 3090). **All lanes complete:
2 pins filed, 2 determinism demos run, 12 parallel GPU repetition cells run — 16 runs total,
all case-recorded.** Pins: `P1_PIN_RECORD_POPOS.md` (`P1-PIN-20261202-02` CPU,
`P1-PIN-20261202-03` GPU). Records: `runs/INDEX.jsonl` + 16 `*.case.json` in this folder's
`runs/`; popos! run root `~/muse-work/prim001-probes-20261202/` (status logs
`P1_POPOS_STATUS.log`, `P1_POPOS_GPU_STATUS.log`, `P0_POPOS_GPU_BATCH_STATUS.log`,
`P0_POPOS_GPU_BATCH2_STATUS.log`).

## 1. Why popos! was idle, and what this lane changed

DESIGN §10 made the DGX the only probe seat; popos!/NUC held replay-verification only, and the
backfill census had exhausted that class — so no lawful PRIM-001 work existed for popos!. Under
the founder's load-balancing directive this lane made popos! a probe seat in its own right: its
own P1 pins (rates quoted per seat, never mixed inside a cell, per P0-P2_SCOPING §2), its own
determinism demonstrations, and — per the ~15:37 CT GPU direction — a GPU serving configuration
with measured parallel capacity. Nothing ran on popos! before its pins were filed.

## 2. Staging (what was missing, what it took)

Already on the box (staged by the load-balancing lane): the sim seat tree, the harness
(byte-identical sha256 to the DGX pin — all four files), the eye.spec.spec00 scene (sha256
`97d1c19b…`, as-run = canonical), a bench venv with torch 2.15.0+cu132 / lerobot 0.7.0, and the
CPU runner `run_p1_popos.sh` (sha256 `d1570f60…`).

Missing and staged by this lane:
- **CKPT-B (centralized, 907 MB).** The popos! path existed as an empty placeholder. First
  attempt — rsync relay via this VM's /tmp — **failed at 49%: the VM's /tmp is a 512 MB tmpfs**
  (ENOSPC; the partial push chain was stopped before anything incomplete was used, and the
  popos! placeholder was verified clean). Working route: the DGX file was split into 7 chunks
  of 128 MiB, each chunk sha256-recorded on the DGX, piped DGX → VM → popos! (no VM storage),
  per-chunk sha256 verified on popos! (7/7 match), assembled, and the assembled
  `model.safetensors` verified **sha256 `a1933bd2…` = the DGX pin value**; the remaining small
  files came by tar pipe, `config.json` verified `2049307a…` = DGX pin value. Transport
  scaffolding (DGX `/tmp/ckpt-parts`, `/tmp/ckpt_tail.bin`; popos! `ckpt-parts/`) was removed
  after verification. Chunk sha256 (128 MiB parts, DGX-measured, popos!-verified 7/7):
  part_00 `b52ba8bb…`, part_01 `cb545a99…`, part_02 `cfdb0a0d…`, part_03 `59f05861…`,
  part_04 `c2584789…`, part_05 `c87f22c4…`, part_06 `7b74437b…`.
- **Bench venv SmolVLA stack.** The staged venv lacked the `lerobot[smolvla]` extras: attempt 1
  died at `transformers` import, attempt 2 at `num2words`. The lane then diffed the full DGX
  bench freeze (160 packages) against popos! (81) and installed **all 79 missing packages at
  the DGX's exact versions** (`pip_fix.log` in the popos! probe root); torch 2.15.0 / lerobot
  0.7.0 / transformers 5.22.2 / numpy 2.2.6 verified unchanged afterward, and the policy server
  was smoke-tested standalone (reached READY, checkpoint loaded) before any pair ran. Full
  detail in the pin record's stack-completion note.

## 3. Guard / throttle (every run)

Every pair launched only via `~/muse-work/tools/launch_dgx_job.sh` (popos! copy), guard mode
`active`, `JOB_LOCK=0`, preflight min-avail 40,000 MB, watchdog floor 16,000 MB, per-lane mirror
targets — the eval precedent values. The founder was interactive on the box throughout; total
box load stayed inside the ≤70%-while-active cap (peak load1 ≈ 9.2 of 20 cores during the
wave-6 batch) and MemAvailable never fell below ~70 GB (floor 16 GB). No other tenant's work
was touched; DGX FL (EXT-MATCHED) was not touched at all.

## 4. Determinism demonstrations (both configurations FAIL)

Standard: CKPT-B × eye.spec.spec00 × "Put the eye drops into the basket", seed_base 0, budget
1,200, identical pair per configuration. Full evidence in `P1_PIN_RECORD_POPOS.md`.

| Config | Pin | Wall/run | Divergence | End states |
|---|---|---|---|---|
| CPU (`CLEVAL_DEVICE=cpu`) | `P1-PIN-20261202-02` | 288 s | chunk 0 bit-identical; chunk 1 actions differ from frame 50 (joint 2: −13.570° vs −13.616°) | a1 contacts [platform, world], z_max 0.1054 (no lift); a2 contacts [world], z_max 0.1584 (+5.6 cm) |
| GPU (`CLEVAL_DEVICE=cuda`, RTX 3090) | `P1-PIN-20261202-03` | **46 s** | chunk 0 bit-identical; chunk 1 actions differ from frame 50 (joint 1: 5.885° vs 5.909°) | a1 end (0.246, 0.031), z_max 0.1126; a2 end (0.115, 0.029), z_max 0.1331 |

Both pins are **PINNED-BUT-NONDETERMINISTIC** — the same defect class as the DGX pin (seeded
noise deterministic by construction; the forward pass is not, on CPU or CUDA as configured).
**No verdicts are issued from this seat.** The GPU configuration is 6.3× faster per cell than
this seat's CPU configuration (46 s vs 288 s; DGX CPU was 213 s).

## 5. Measured parallel capacity (GPU configuration)

Per-instance footprints measured live during a 3-cell wave (sampling, not assumption):
policy server **1,296 MiB VRAM**, RSS ≈ 2.94 GB, ≈ 0.65 core; sim driver RSS ≈ 0.8 GB,
≈ 0.8 core → **per cell ≈ 1,296 MiB VRAM, ≈ 3.75 GB RAM, ≈ 1.45 cores**. Bounds under the
seat's rules (70% of 20 cores = 14 cores while the founder is active; MemAvailable floor
16 GB against ~71 GB available at batch start; 24,576 MiB VRAM less 1,376 MiB desktop):
CPU-bound ≈ 9 cells, RAM-bound ≈ 14, VRAM-bound ≈ 17. **Demonstrated: 6 concurrent cells**
(batch 2, §6) completing cleanly inside every bound — the seat's staged operating capacity
is 6 concurrent GPU cells, with the CPU bound (≈9) as the recorded ceiling for future waves.

## 6. Repetition batches (the parallel work itself; provisional observations, no verdicts)

Under pin `P1-PIN-20261202-03`, CKPT-B × eye.spec.spec00, seed 0, budget 1,200 — the repetition
data the nondeterministic pins require. Batch 1 (runner sha256 `0c2b1a91…`, waves of 3, 61 s
per cell) + batch 2 (runner sha256 `30bd8ea1…`, one wave of 6, 76 s per cell): **12/12 cells
COMPLETE, rc=0.** Combined with the GPU demo pair, per-condition counts on this seat/config:
sg0 (trained string) n=6, sg1 (reach-only) n=4, sg2 (grasp-and-lift) n=4. Carton rest z = 0.1021.

| Condition | n | z_max range | End contacts |
|---|---|---|---|
| sg0 "Put the eye drops into the basket" | 6 | 0.1126–0.1333 (all lifted) | [world] ×5; [moving_jaw, shoulder, world] ×1; basket ×0 |
| sg1 "Reach to the eye drops" | 4 | 0.1412–0.1436 | [basket] ×4 |
| sg2 "Grasp and lift the eye drops" | 4 | 0.1207–0.1371 | [basket] ×4 |

Telemetry observation (stated as observation under a nondeterministic pin, n as above — the
P0 addressability read itself belongs to the ratification process, not this lane): on this
seat the two partial subgoals' repetitions all ended with the carton lifted and in contact
with the basket, while the full-task string's repetitions lifted but never ended in basket
contact; the reach-only repetitions' z_max values sit above the full-task repetitions'. This
contrasts with the DGX seat's n=1 reach run (never lifted) — cross-seat, cross-config
variance is itself the dominant measured fact until a determinism control lands.

## 7. Account note (founder ruling landed mid-lane)

At ~16:02–16:07 CT the founder created a dedicated `fleetbots` account on popos! (bots work
under one bots username everywhere; his `ivelin` account is personal-only going forward). This
lane's placement was already in flight under `ivelin` — the sanctioned route when the task
started — and the new `fleetbots` route does not yet authenticate from this VM
(`desktop_bots.sh` → Permission denied (publickey), checked 16:10 CT), so the placement was
completed under `ivelin` rather than stalled. The finished seat (probe root, staged CKPT-B,
completed bench venv) sits in `/home/ivelin/muse-work/` ready for the main lane's migration
to `/home/fleetbots/muse-work/` under the founder's rule; every artifact is hash-verified, so
the migration can verify byte-for-byte against this record and the pin record.

## 8. State at close-out

popos! is a **probe-capable seat**: two pins filed, both determinism demos executed, GPU
parallel capacity measured (6 concurrent cells demonstrated, ≈9 CPU-bound ceiling), 16 runs
case-recorded and indexed. The seat's lawful output until a determinism control lands is
repetition data and provisional observations — the same status as the DGX seat. Next steps
unchanged from the DGX record: (1) determinism control (fixed thread count that does not
stall the server, or deterministic flags) + demo re-run per seat/config; (2) P0 continuation
with repetitions — this seat now carries CKPT-B × eye repetition depth (sg0 n=6+2 CPU,
sg1/sg2 n=4); CKPT-A/CKPT-C are not staged on this seat.

*End of record. Filed 2026-12-02 ~16:40 CT.*
