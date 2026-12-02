# PRIM-001 — P0-T1 run record: throttled first step under live FL

**Lane:** PRIM-001 P0-T1 (founder request, voice, 2026-12-02 ~13:49 CT — start PRIM-001 now,
throttled, coexisting with live FL; FL absolute priority).
**Executed:** 2026-12-02 13:54–14:15 CT on the DGX Spark. **All four runs complete.**
**Records:** pin `P1_PIN_RECORD.md` (`P1-PIN-20261202-01`) · schema `RECORD_SCHEMA_V1.md` ·
index of record `runs/INDEX.jsonl` + `runs/*.case.json` · DGX run root
`~/muse-work/prim001-probes-20261202/` (runner `run_p0_t1.sh` sha256 `ad6f420e…`, status log
`P0_T1_STATUS.log`) · ledger entry in the FL `LAUNCH_LEDGER.md` (~13:58 CT, non-FL lane row).

## 1. Headroom census (measured, not assumed)

| Box | When (CT) | Load | MemAvailable | GPU | Note |
|---|---|---|---|---|---|
| DGX spark-9045 | 13:50 | load1 1.72 / 20 cores | 55,524 MB | 96% util, 56 °C (EXT-MATCHED training) | EXT-MATCHED live, round 9 banked 13:52 |
| DGX spark-9045 | 13:54 (launch) | load1 2.50 | 46,656 MB (guard preflight) | — | preflight PASS for run 1 |
| DGX spark-9045 | 14:17 (close-out) | 3.55 / 7.65 / 8.26 | 55,004 MB | — | EXT-MATCHED still live (round 10 in progress), undisturbed |
| popos! | 13:50 | load 0.26 | ~78.8 GB | idle, 0% | DESIGN §10 replay-verification seat — not a probe seat |
| Nasko NUC | 13:50 | load 0.49 / 4 cores | ~14.3 GB | — | same §10 role |

**Lawful slot:** on the DGX itself. P0's footprint is the eval harness's CPU-serving pair —
policy server + sim driver + encoder, one pair at a time (measured per-run cost below) — a few
cores and a few GB against ~46–55 GB MemAvailable: inside the 70% whole-box ceiling and the
16 GB floor at every sampled moment. No other box was needed, and per DESIGN §10 probe cells
run only on the DGX seat in any case.

**P0 footprint (measured this lane):** each 1,200-frame pair completed in **213 s guard wall**
(all four runs, identical to the second — server load + driver + encode included), vs the eval
grid's 262.7 s for this same cell under heavier contention. Peak box load during the lane
stayed in single digits except the spikes the guard refused (§3).

## 2. What ran (throttle)

Sequential single lane, one pair at a time, CKPT-B (centralized) × eye.spec.spec00
(staged scene sha256 `97d1c19b…`, as-run = canonical), seed_base 0, budget 1,200 frames,
pooled eye grip refs (0.557594 / 41.895471 — the eval's operative values), three subgoal
strings frozen for this probe (ledger vocabulary + object reference, DESIGN §5.3):

| Run | Subgoal fed | Attempts | Wall (guard) | trace.npz sha256 |
|---|---|---|---|---|
| `p0t1_B_eye.spec.spec00_sg0_a1` | "Put the eye drops into the basket" (trained string) | 1 | 213 s | `674beb18…` |
| `p0t1_B_eye.spec.spec00_sg0_a2` | same — identical repeat (P1 demo) | 2 (1 refused) | 213 s | `f5bfeb7e…` |
| `p0t1_B_eye.spec.spec00_sg1` | "Reach to the eye drops" | 2 (1 refused) | 213 s | `d140ec19…` |
| `p0t1_B_eye.spec.spec00_sg2` | "Grasp and lift the eye drops" | 2 (1 refused) | 213 s | `fbb2aa4b…` |

eye.spec.spec00 is designated a pilot/search-set scene by this use; the D4 lockbox lot draw at
finalization excludes P0-probed pilot scenes (filed in the PROGRESS_LOG launch entry).

## 3. Guard / ledger evidence

- Every pair launched **only** via `~/muse-work/tools/launch_dgx_job.sh`, guard mode `active`,
  `JOB_LOCK=0` (CPU-only documented path — the `gpu-large-model` fleet lock was **never
  acquired**; EXT-MATCHED was not contended, displaced, or delayed), `CLEVAL_DEVICE=cpu`,
  preflight min-avail 40,000 MB, watchdog floor 16,000 MB, mirror target set (mirror OK in
  guard logs), breaker armed T3 per wrapper default — the eval's exact precedent values.
- **The guard deferred the probe three times, as designed:** sg0_a2 attempt 1, sg1 attempt 1,
  and sg2 attempt 1 were each refused at preflight (`PREFLIGHT FAIL: load1 14.71 > 14`, and
  equivalents) when EXT-MATCHED's client fits spiked box load; the lane waited 120 s and
  succeeded on attempt 2 each time. A deferred probe lost time, never validity — the eval's
  own contention precedent, reproduced.
- Ledger: entry filed **before** launch in `LAUNCH_LEDGER.md` naming this lane, its throttle,
  and its subordination; PRIM-001 PROGRESS_LOG launch entry filed the same minute.

## 4. P1 pin result

Pin `P1-PIN-20261202-01` filed before the first run (all checkpoint, config, harness hashes
measured at source 13:52–13:55 CT; see the pin record). **Determinism demonstration: FAIL.**
The identical pair diverged from frame 0 in the policy's first action chunk and ended in
different end-state classes (a1: carton on table, contacts `world`; a2: carton in basket,
contacts `basket`). The seeded-noise path is deterministic by construction, so the divergence
is in the CPU forward pass as configured. Full evidence and consequences in the pin record.
**Pin status: PINNED-BUT-NONDETERMINISTIC** — every read below is a provisional observation,
not a quotable rate or verdict (P0-P2_SCOPING §2).

## 5. First P0 measurements (provisional, telemetry read; no panel judging in this lane)

Carton rest z = 0.1021 m. "In-basket (xy)" is the harness's xy-AABB test — note the carton's
*start* xy already falls inside that AABB footprint, so the operative signals are z (lift) and
end contacts, not the xy flag.

| Run | Subgoal | Carton z_max | Carton end (x, y, z) | End contacts | Grip closedness min → end |
|---|---|---|---|---|---|
| sg0_a1 | full task | 0.1047 (no real lift) | (0.344, −0.112, 0.014) — on table | world | 0.096 → 0.406 |
| sg0_a2 | full task | 0.1481 (**lifted +4.6 cm**) | (0.235, 0.084, 0.015) | **basket** | 0.095 → 0.451 |
| sg1 | reach-only | 0.1023 (never lifted) | (0.310, −0.049, 0.102) — rest height, pushed 5.5 cm xy | platform | 0.089 → 0.288 |
| sg2 | grasp-and-lift | 0.1022 (never lifted) | (0.324, 0.000, 0.102) — rest height, pushed 7.3 cm xy | platform | 0.094 → 0.267 |

**Read (n=1 per condition, under a nondeterministic pin — stated as observation, not verdict):**
- The full-task string engaged transport behaviour in both repeats (grasp, carry, one basket
  landing) — the checkpoint is behaviourally active on this scene, consistent with its eval PASS.
- Neither partial subgoal produced a lift in its single trial: both ended with the carton at
  rest height on its platform, displaced in xy (a push/nudge pattern), and reach-only vs
  grasp-and-lift are **indistinguishable** on these observables at n=1. Gripper opening
  (closedness min ≈ 0.09) occurred under every string, so grip behaviour does not separate
  the conditions either at this granularity.
- **No P0 pass/fail read is issued for CKPT-B from this step** — by the scoping's own rule the
  read requires a verified pin, and the measured run-to-run variance (the sg0 pair straddling
  the PASS end-state) means single trials cannot carry it. What this step establishes is the
  machinery end-to-end (pin filed, schema live, guard-coexisting lane, records complete) plus
  the determinism finding that now gates how P0/P2 must be sized.

## 6. What would free/extend the slot — next steps (for finalization, not improvised here)

1. **P1 determinism control:** test a fixed torch thread count that does not stall the server
   (the recorded stall was at 2) or deterministic-algorithm flags; re-run the two-run demo
   under the tightened pin. If no control reproduces, adopt repetition-based quoting formally.
2. **P0 continuation:** CKPT-B contrast with repetitions per condition, then CKPT-A / CKPT-C —
   same lane shape (CPU, guarded, ledger-entered), queueing behind FL exactly as this lane did.
   The lane consumed ~21 minutes of wall for 4 runs + 3 deferrals alongside EXT-MATCHED with
   zero FL impact — the coexistence pattern is proven and reusable at this throttle.
3. Nothing about this lane changes the FL queue: EXT-MATCHED → SC-LORA64 → S2-K100-QA-STEP
   stands; the probe lane neither holds nor needs the fleet lock.

*End of record. Filed 2026-12-02 ~14:20 CT.*
