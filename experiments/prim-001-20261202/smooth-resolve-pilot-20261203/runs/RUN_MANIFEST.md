# Run manifest — smooth re-solve pilot (2026-12-03)

Seat: popos! (fleetbots) · MuJoCo 4.0.1 venv `~/muse-work/zk0-sim-seat-20261127/venv` · every job under job_guard (active mode, JOB_GUARD_MEM_FLOOR_MB=16000, JOB_GUARD_ALLOW_NO_MIRROR=1 — records copied back to the VM by design). Seat run dir: `~/muse-work/smooth-resolve-pilot-20261203/` (guard-runs/<label>/ holds per-job guard logs + command.out). Batches: batch1.sh (baselines + A/B), batch2.sh (cable baseline), batch3.sh (B2), batch4.sh (renders, MUJOCO_GL=egl, PYTHONPATH=pilot pylibs for imageio only).

## Harness (sha256)

- `harness/author.py` 6da12f9321d83be18980ba8bdcff776eb30cf37830d3b175194a6383c413b7f4
- `harness/exec_mirror.py` 6cb5da7e5e867e77054f3a08bb9945b346d74bf7b621d0cc72c5a6e1cec131e6
- `harness/measure.py` 580ff3835a0b57ecde1205bf7bd0453997090f670d2e48a447b97c0767c12b04
- `harness/batch1.sh` 12ab9a14917bd2e376e977d2217ebad538667e85dbd5324dc14f0cf9acc253f5
- `harness/batch2.sh` cfb870f059ca0a72ddfc4f99309c04be306d7581f7744ec5765cab9298a00f42
- `harness/batch3.sh` d293c08d1128771c0e765169d24a9229962f5b0bbd810b8db3bdd25a2a6f51bd
- `harness/batch4.sh` 4294772b81d22a0c0e3a8cafbe4d44238527cb2eec3be8d2bd756b0c7d86668e
- `harness/run_replay.sh` c6d38cf904b1e3678da6e989f27c88fbf3fb4bae9e54a060688550da1fb41084

## Candidate streams (sha256)

- `block.spec.spec03.texvar1__A.npz` 4da3f3662d98070642a436d0e7e64f17f963ffe964db230223a492f0334e43a9
- `block.spec.spec03.texvar1__B.npz` 84a84b7d07ac181915065e28dd503423badf9dfe30a91c2c874141634123dc40
- `block.spec.spec03.texvar1__B2.npz` 08a89b44a08c1867758c8cad9606cf72e144f1caa3f014385de8f45880c0e288
- `block.twin.ep411.texvar2__A.npz` 95a28ffda6415f9f5ad67aea6b86eb33385ec68efd7517e739c2c4f49bc18675
- `block.twin.ep411.texvar2__B.npz` b1f355a8568a8b26db988ba3dc2fabb0adffe26e721bc6ecf81e6f1b39b2e63d
- `block.twin.ep411.texvar2__B2.npz` d1d635272a284b529c02d37bb3337ba368ae6f93f0da74d5eb0dfcaec2f725b0
- `cable.spec.spec19__A.npz` 8b5f09243879bbf067e808120d7c508c59595de4f70b5ea8a466708e054cc41a
- `cable.spec.spec19__B.npz` 532fd105a32e2228fdadaaf6ab423df6501382ebf118ab7849c8aa95964d7f26
- `cable.spec.spec19__B2.npz` 4cd8d59e53f318e2dbc460e66553187b8cf1ecd9439d618362739075746571bc
- `eye.spec.spec00.texvar1__A.npz` 419d7f179ffd61ba116ce71e31ee53028a030c651e9f5e27ae674833e5730e84
- `eye.spec.spec00.texvar1__B.npz` d7e561eda57511ce701989cedb236c68fedb60d02a188efc2e2f2691335118ff

## Guarded jobs (label → outcome)

- `smoke-block411` — baseline block ep411 via enforce_replay — PASS, exact reproduction of the certified record
- `base-eye` — baseline eye spec00 — rc 0, exact reproduction
- `base-spec03` — baseline spec03 via enforce_replay — execution completed; enforce D2 aborts at frame 441 (see RESULTS route note)
- `base-cable2 / base-cable` — cable baseline: first attempt failed at import (ik3 unstaged); rerun rc 0, seated [24, 25] reproduced
- `cand-block411-A` — rc 0 — task FAILED on the enforce success read (cube dropped)
- `cand-block411-B` — rc 0 — enforce ABORT frame 94 (shoulder x cube_b)
- `cand-block411-B2` — rc 0 — enforce ABORT frame 143 (shoulder x cube_b)
- `cand-eye-A` — rc 0 — success TRUE
- `cand-eye-B` — rc 0 — success TRUE
- `cand-spec03-A` — rc 0 — enforce ABORT frame 56 (jaw x mat, um-scale); mirror read: stack completed
- `cand-spec03-B` — rc 0 — enforce ABORT frame 84; mirror read: no stack
- `cand-spec03-B2` — rc 0 — enforce ABORT frame 348 (jaw x cube_b, um-scale); mirror read: stack completed
- `cand-cable-A` — rc 0 — seated [24, 25]
- `cand-cable-B` — rc 0 — seated [] (fail)
- `cand-cable-B2` — rc 0 — seated [] (fail)
- `mirror-spec03-hint/A/B/B2` — mirror final-state reads (see runs/out/)
- `render-eye-A/B, render-spec03-A/B2, render-cable-A` — rc 0 after MUJOCO_GL=egl + pylibs imageio (first render batch failed: no imageio, then no GL context — harness gaps, fixed and re-run)

Execution records: `runs/out/*.json` (enforce + mirror reads), `runs/cable-dirs/*/replay_verification.json`, batch logs `runs/out/batch*.log`, render records `runs/panel-renders/*.json`.

## Addendum — batch 5 (terminal dwell, founder ruling 2026-12-03 ~08:54 CT)

D-variant streams authored by `harness/author_dwell.py` (12 frames; derivation in PILOT_DESIGN.md Amendment 2). Guarded jobs, all rc=0: cand-eye-AD, cand-eye-BD (enforce: success TRUE), cand-spec03-AD, cand-spec03-B2D (enforce: known D2 aborts, frames 56 / 348), cand-cable-AD (replay19: seated [24, 25]), render-eye-AD, render-eye-BD, render-spec03-AD, render-spec03-B2D, render-cable-AD (mirror/replay19 renders; mirror records carry the dwell-drift and final-contact reads). Records: `runs/out/*{AD,BD,B2D}.json`, `runs/panel-renders/*{AD,BD,B2D}.json`, `runs/cable-dirs/AD*/replay_verification.json`, `runs/out/batch5.log`.
