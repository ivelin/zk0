# zk0.bot Open OODA & Certified Asset Collaboration Standard — Draft RFC v1.0 (Rev 4)

*Status: Draft RFC, open for comments, PRs, and replication | Date: 2026-12-29 | Spec license: CC BY 4.0 | Code license: Apache-2.0 | External counted nodes as of Dec 29: 0 | Target home: `zk0.bot/community-learning/`*

We treat OODA here as an architecture on trial (Panel #176), not settled doctrine. Every result below carries one of three labels: `sim-only`, `internal bench`, or `external real`. All work targets **Autonomous Personal Robots**. Safety stays outside any learned policy, enforced by an **external Safety Guard** (hardware torque, velocity, and thermal caps plus independent software watchdogs).

## 1. Why we're writing this down

Most open robotics projects still re-model the same tabletop objects from scratch. Dimensions go unverified, friction values sit buried in XML files, and meshes show up under licenses that block shared reuse.

We're proposing two small pieces that labs and home benches can test independently:

1. **OODA on trial (with bump recovery).** Observe the scene, pull cached priors before building anything new, score actions on safety and information gain, act through an external Safety Guard, and write back what held up or broke. When a camera, board, or arm clamp gets bumped, the loop resets only the shifted transforms and keeps everything it already learned.
2. **A shared asset index (`zk0-asset-index-v1`).** Each object becomes a versioned folder with a `SHA-256` hash, license tag, trust tier, and known caveats so `SO-101`, `TX-101`, and community arms don't keep redoing the same modeling work.

Contributed code, assets, and generation toolchains must use **`MIT`**, **`Apache-2.0`**, or **`CC-BY-4.0`**. Non-commercial (`*-NC*`), share-alike (`*-SA*`), geo/MAU-restricted weights, and outputs from banned non-commercial 3D models get rejected at intake. Adding `BSD-2/3-Clause`, `ISC`, or `CC0-1.0` stays open under RFC Q1.

We also run a **tool-selection check** (`ooda/tool_selection_gate.py`) before adding new perception code. It blocks copyleft or CUDA-only dependencies (`ultralytics` AGPL-3.0, `nvdiffrast`, `kaolin`, `spconv`) and rejects naive HSV thresholding (`cv2.inRange`) unless a vetted segmenter or logged waiver is on record.

## 2. The `zk0-asset-index-v1` trust ladder

When a robot sees a new scene, it checks in order:

1. Local certified cache (offline read plus a `revocations.json` TTL check)
2. Org public index (`zk0bot`)
3. Community permissive repositories (quarantined until checked)
4. On-demand synthesis (always lands in `T0_UNTRUSTED`)

Each asset's headline tier equals the lowest tier across its fields (`min(field_tiers)`). A clean mesh with guessed mass stays `T1_ESTIMATE`.

| Tier | Equivalent Label | Allowed Use | Entry Gate |
| --- | --- | --- | --- |
| `T0_UNTRUSTED` | `UNTRUSTED` | Quarantine only; never drives live motion | External downloads and newly generated meshes |
| `T1_ESTIMATE` | `ESTIMATE` | Offline sim rehearsal and planning drafts | Watertight mesh, `<= 64` vert convex hulls, settling gate (`max_pen <= 2.0 mm`, `mjEQ_WELD=0`), SPDX allowlist, leaf `SHA-256`, privacy scan (`0` leaks) |
| `T2_BENCH_VERIFIED` | `SEALED-VERIFIED-SINGLE-EMBODIMENT` | Single-arm bench runs with `< 1 s` pre-flight | Caliper or encoder-FK dimensions (`<= 1.0 mm`), scale-weighed mass, coupon-measured friction pairs, `>= 90%` sweep pass, real contact regression |
| `T3_CERTIFIED` | `SEALED-VERIFIED` | Intrinsic-model certified (skips re-modeling and re-weighing; still runs `< 1 s` extrinsic checks) | `>= 2` independent benches, parity resolved or scoped by embodiment supplement, signed manifest, zero open `SUPERSEDED` conflicts |

### Finding the right asset from a camera crop (4-tier lookup)

`SHA-256` only checks integrity after you pick a bundle. Changing a single pixel scrambles the digest, so it can't match a new camera frame against cached objects. Visual lookup runs first:

- **Tier 0, visual match:** We crop the foreground object (`224×224`, neutral gray background) and embed it with `DINOv2-small` (`Apache-2.0`, `~88 MB`, optional `SigLIP 2`). Cosine search runs against stored masked crops plus `8–12` STL renders. Exact NumPy dot product takes `< 5 ms` up to ~50k assets; past that, `USearch` or `FAISS` (with an optional SimHash pre-filter) takes over.
- **Tier 1, tags and rough size:** We drop anything in Top-K that fails our SPDX license list, trust tier, requested tags, or 2-camera `(W, D, H)` bounds within `±15–20%`. That clears out obvious lookalikes at the wrong scale, like a `31 mm` pawn mistaken for a `65 mm` king.
- **Tier 2, silhouette fit and hash check:** Next we project the candidate STL back into the calibrated cameras. If the silhouette matches at `IoU >= 0.85`, we run `SHA-256` verification over every declared file in the folder. If it misses, the object goes to on-demand synthesis in `T0_UNTRUSTED`.
- **Tier 3, contact reality check:** On the first gentle touch or lift, we compare the arm's measured mass proxy, jaw width, and slip against the bundle's physics fields. If a lookalike feels completely different (a weighted piece or a bottle hidden inside a koozie), we quarantine the mismatch and fork a new `T0_UNTRUSTED` entry instead of overwriting the old one.

### Reference crops, derived embeddings, and visibility modes

We don't want to lock the index to one embedding model forever. So we store real `SAM 2.1` masked crops (`224×224` WebP, neutral gray background, EXIF stripped) in an append-only `reference_samples/` folder, and keep embeddings under `embeddings/<encoder_version>/` as derived files you can throw away and rebuild. When we decide to switch encoders later, we just re-embed from those saved crops and STL renders instead of dragging objects back in front of the camera.

Three visibility modes control what leaves a bench:

- `public_sim_only`: only `8–12` STL renders and their embeddings go public. No camera pixels at all.
- `local_real_plus_public_sim` *(default for benches)*: public repos get STL renders and public-sim embeddings; masked real crops stay `local_only` on the bench disk.
- `public_real_opt_in`: real masked crops go public only when a contributor explicitly sets `contributor_crop_consent: true`, strips EXIF, and passes our privacy scan.

If someone captures a full multi-view orbit (`~15–40` views, not two fixed cameras) for a `T2` or `T3` object, they can attach a tightly cropped 3D Gaussian Splat strictly for novel-view rendering. It stays visual-only and never replaces the watertight STL or `CoACD <= 64`-vertex collision hulls in MuJoCo. We stick to `Brush` (`Apache-2.0`, Rust/`wgpu`/Metal), `gsplat` (`Apache-2.0`, Linux GPU), and `.spz` (`MIT`), leaving out non-commercial and `AGPL-3.0` splat repos.

### Certify once, check fast every run (and recover from bumps)

Intrinsic properties travel with the object: visual mesh, convex collision hulls (`base`, `waist`, `head`), measured dimensions, weighed mass, center of mass, surface-pair friction, and grasp zones.

Extrinsic properties drift whenever someone bumps a camera, nudges the board, or re-clamps the arm base. Even a `T3_CERTIFIED` asset runs a `< 1 s` pre-flight before moving the arm:

- `~0.3 s` air-close gripper tare to catch tape wear, swelling, or self-friction
- `~0.2 s` 4-corner homography check (`reproj <= 3.0 px`) and table-overhang margin
- `~0.1 s` servo health, temperature, voltage, SRAM limits, and embodiment ID poll
- `~0.5 s` three-zone drift guard (`ooda/ooda_extrinsic_guard.py`): checks background (`L1_CAMERA_BUMP`), board relative to camera (`L2_BOARD_BUMP`), and arm mount relative to camera (`L3_BASE_MOVED`). On any drift, blind open-loop motion blocks immediately and only the invalidated transforms get re-anchored. Asset hashes, actuator limits, lookup rules, and skill posteriors stay intact.

Any result measured on SO-101 carries **`"SO-101 only, TX-101 parity owed"`** until another team reproduces equal or better behavior on TX-101.

## 3. Running without CUDA (MacBook Air 16 GB / 24 GB and RTX 3090)

The core runtime can't depend on CUDA-only extensions. Every deterministic piece runs on Apple Silicon (`arm64` / MPS / CPU) and Linux `x86_64`. Model-weight memory numbers in the table below are rough sizing estimates (`~`); `166.9 MB` core RSS and `~1.0 s` SAM 2.1 CPU time were measured directly.

| Profile | Total Memory | Deterministic Core (Always Loaded) | Vision & Depth (MPS / GPU) | Local Orchestrator / Planner | On-Demand 3D Synth (Cache Miss Only) |
| --- | ---: | --- | --- | --- | --- |
| Tier M16 (MacBook Air 16 GB) | `16 GB` unified | `MuJoCo arm64` + `OpenCV/trimesh/CoACD` (`~0.3–0.5 GB`; measured `166.9 MB` peak RSS) | `SAM 2.1 Hiera Tiny` (`~0.4 GB`, `~1.0 s` CPU 1080p) + `DINOv2-small` (`~88 MB`) + `DA3 Small` (`~0.5 GB`) | `Qwen3.6-35B-A3B` MoE (`~3B` active, `IQ2_XS`/`IQ3_XXS`, `~10–12 GB`) or `Gemma-4-26B-A4B-it` / `GLM-4.7-Flash` (`MIT`) | `TripoSR` (`~4 GB`, MIT, load then unload) |
| Tier M24 (MacBook Air 24 GB) | `24 GB` unified | Same `~0.3–0.5 GB` | `SAM 2.1 Small` (`~0.8 GB`) + `DINOv2-small` (`~88 MB`) + `DA3 Small/Base` | `Muse-Glimmer-1.5-30B` (`MLX oQ4e`, `~16–18 GB`, dense multimodal) or `Qwen3.6-35B-A3B` (`Q4`) | `TripoSR` (MIT) or `InstantMesh` (Apache-2.0) |
| Tier GPU24 (Linux RTX 3090) | `24 GB` VRAM + RAM | Same `~0.3–0.5 GB` | `SAM 2.1 Base` + `DINOv2-small` + `MapAnything Apache` (`facebook/map-anything-apache`) | `Muse-Glimmer-1.5-30B` / `Qwen3.6-35B-A3B` / `Gemma-4-31B-it` (`<= 16.5 GB` cap) | `TRELLIS` (MIT, optional Linux-CUDA only) |

Dense 30B+ models take around `16–20+ GB` even quantized. Sparse MoE models with `3–4B` active parameters touch only a small slice of weights per token, so low-bit quantization or SSD-backed expert paging fits on a 16 GB laptop once the deterministic core stays under `0.5 GB`. The `20 Hz` Driver and external Safety Guard stay deterministic either way; the Planner only runs at `0.2–1 Hz`. Our live head-to-head Planner bake-off (`Muse-Glimmer-1.5-30B` vs `Qwen3.6-35B-A3B` vs `Gemma-4-26B-A4B-it`) is still pending on M24 / GPU hardware (`>= 95%` JSON tool-call accuracy, `<= 5.0 s` per plan).

## 4. What we measured so far (`internal bench`, SO-101)

*Scope: **`SO-101 only, TX-101 parity owed`** | **`scale correction pending FK tie-out`***

- **Live rook capture (`trial02_h8_to_cap_s_p1`, bare PLA, `internal bench`).** Moved the rook from `h8` to `CAP_S` upright in `56.87 s` with `0.0 deg` drop, `546.0 mA` peak body current, `34.0 C` peak temperature, and grip reading `48.4%` effort / `630.5 mA`.
- **What broke (`trial06_cap_s_to_h8_tape1`, `internal bench`).** After adding soft black grip tape, self-friction on empty close hit `16.4%` effort (`32.5 mA`), which fooled the contact check. A diagonal lift then spiked to `702.0 mA` and aborted. Fixes now live in the runner: fold-up before pan at fixed pan, `accel=6`, `body_goal_velocity=180`, `grip_goal_velocity=300`, `body_torque_limit=600`, `grip_torque_limit=450`, `transit_speed_deg_s=10.0`, `vertical_speed_deg_s=7.0`, a dedicated pan abort (`350 mA` for 2 ticks or `450 mA` instant), and a `22.0%` effort floor for taped jaws.
- **Real bump recovery (`ooda_extrinsic_guard.py`, `internal bench`).** During bench work, the side camera got bumped, the arm clamp needed re-tightening, and the board shifted slightly. Our drift guard ran in `528.1 ms`, reported `L3_BASE_MOVED`, and blocked blind open-loop motion (`blind_open_loop_motion_allowed: false`). Side camera moved `113.2 px` (`+0.94 deg`), top camera stayed at `0.0 px`, the board moved `11.4 px` relative to top (`+2.83 deg`), and the arm base shifted `148.1 px` side / `38.7 px` top. Asset hashes and safety limits stayed untouched.
- **Board pitch tie-out (`internal bench`).** Encoder FK from `a1` to `g7` read `255.4 mm / 8.485 sq = 30.10 mm/sq` (`210.7 mm` 7-square equivalent), close to the Wegiel Royal 30 published `30.0 mm/sq` spec. Our earlier single-camera PnP estimate (`25.75 mm/sq`) is marked `SUPERSEDED`. Offline IK at the `30.0 mm` grid reaches all four corners within `0.09 mm` (`a1 0.02`, `a8 0.03`, `h8 0.01`, `h1 0.09 mm`).
- **Sim Twin v2.1 (`sim-only`, `T1_ESTIMATE`, MuJoCo `3.8.1`, `mjEQ_WELD=0`).** Built `24` watertight STLs and synced `30` live objects (`40` bodies, `max_pen=1.166 mm` after `180` damped steps in `70.12 ms`). Z-datum matches Placo FK (`board_top=-0.016 m`, `table=-0.028 m`, `0.0 mm` FK error). SysID over `775` ticks of `trial02` fit `sram_vel_deg_s=30.0`, `kp=18.46`, `damping=0.5`, `rmse_deg=1.17`, `fk_z_mean_bias_mm=9.49`. Across the four regression gates (`17.99 s` total): Gate 2 (`trial01` empty grasp) passed, Gate 3a (`trial05` tape replay, `-0.1 mm` end lift, `1.8 mm` peak) passed, Gate 1 (`trial02` bare-PLA rook) scored `PARTIAL` (`83.7–86.0 mm` end lift across `0.55/0.70/0.85 g/cm^3`, `50.0–92.9 deg` end tilt), and Gate 3b (15-run tuned tape pawn sweep at `15.8 deg/s`, `open_pct=42%`) failed `0/15` (mean lift `4.0 mm`). Piece masses and friction values remain `ESTIMATE` until weighed on a scale and measured on coupons.
- **Vision v5 and Sim Twin v3 (`sim-only`, `internal bench`).** Pairing `OWLv2` (`21` boxes, `406.6 ms`) and `GroundingDINO-tiny` (`pen`, `1028.5 ms`) with `SAM 2.1 Hiera Tiny` cleared all stale projected boxes on the bumped board: `22` live masks, `16` fallen PCA yaw axes, `1` pen mask (`0.90`), `mean_iou=0.920`, and `0` empty squares masked. Under dim top exposure, `median_luma >= 112` still tagged pieces black (queued for `v5.1`). Rebuilding MuJoCo `3.8.1` with `CoACD <= 64v` hulls and checking surface height against the full `295×295 mm` slab dropped `max_pen` from `6.546 mm` to `0.199 mm` (`30` bodies, `mjEQ_WELD=0`). An analytical Gate 3b sweep points to `radial_offset=-2.0 mm`, `open_pct=52%` (`9/9`, `5.6 mm` margin), still waiting on physical replay.
- **Post-clamp high-hover re-anchor (`internal bench`).** After the base clamp shifted, we ran a gentle zero-contact sweep at `z=+105 mm` (`+108 mm` above board, `accel=6`, `body_goal_velocity=180`, `<= 10 deg/s`). Bystander check passed (`0` hits). Peak pan current was `13.0 mA`, peak temperature `41 C`, park error `1.2 deg`, and `board_diff=1.54%` (`0` pieces moved). Live gravity droop read `H1=1.6`, `H2=9.2`, `H3=24.5`, and `H4=9.2 mm`. All four jaw tips were annotated on the raw `1080p` frames (zero leave-one-out DOF; independent check-point owed after cooling).
- **Asset retrieval smoke test (`sim-only`, `DINOv2-small`, `Apache-2.0`).** We saved `6` masked `local_only` WebP crops (`2.1–2.8 KB` each) alongside `8` STL renders per chess piece. That gave `54` local hybrid vectors and `48` public-sim-only vectors (public reindex took `116.9 ms`). Query encoding averaged `3.9 ms`, and the NumPy dot product over the gallery averaged `0.884 ms`. Mismatch tests rejected bad inputs where they should. A pawn queried with king dimensions dropped out at Tier 1, and a synthetic `0.60` silhouette IoU fell back to `T0_UNTRUSTED`. A `45 g` probe against the `[1.75, 4.51] g` wood range got quarantined at Tier 3. An unconsented public real crop was blocked too, and all `8/8` bundles passed `SHA-256` verification. Same-view Top-1 matched `6/6` (`0.9806–0.9910` cosine), though we haven't measured held-out cross-viewpoint recall yet.

## 5. How to contribute and open RFC questions

We use DCO v1.1 (`Signed-off-by:`) on contributions. Try the bundle on a CPU-only laptop or Linux box, verify `SHA-256`, run `tool_selection_gate.py --self-test` (`5/5 PASS`), or open a PR with a `T0_UNTRUSTED -> T1_ESTIMATE` object package (clean-room mesh, `LICENSE`, `NOTICE`, zero privacy-scan leaks).

Seven questions are still open:

1. **Q1 (Licenses).** Keep the 3-license allowlist (`MIT`, `Apache-2.0`, `CC-BY-4.0`), or add `BSD-2/3-Clause`, `ISC`, and `CC0-1.0`?
2. **Q2 (Governance).** Stay on DCO v1.1 or require a CLA, and how should multi-hop `CC-BY-4.0` attribution roll up on remixed assets?
3. **Q3 (Friction registry).** Put surface-pair friction in one shared `materials_friction_v1.json` matrix, or keep it inline inside each `asset.json`?
4. **Q4 (Soft consumables).** Cap tape, foam, and silicone jaw wraps at `T2_BENCH_VERIFIED` with a mandatory `< 0.5 s` tare before each run?
5. **Q5 (Grid skew).** Reject scalar `square_pitch_mm` on planar grids and require 4-corner frames plus height?
6. **Q6 (Offline revocation).** Allow a `24 h` TTL on a signed `revocations.json` (`< 50 KB`), or require an online check?
7. **Q7 (Reference galleries & re-embedding).** Is `local_real_plus_public_sim` the right default for append-only masked crop galleries, how often should derived `embeddings/<encoder_version>/` rebuild on encoder upgrades, and should optional `Brush`/`.spz` companions require `T2`+ consent?

To connect a node or an AI agent, start at `https://zk0.bot/agents/#plugin`.
