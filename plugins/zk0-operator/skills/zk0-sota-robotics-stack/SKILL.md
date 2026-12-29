---
name: zk0-sota-robotics-stack
description: Select vetted permissive (MIT / Apache-2.0 / CC-BY-4.0) SOTA robotics models and libraries for detection, segmentation, tracking, depth, 3D mesh generation, convex decomposition, IK, simulation, and local planning — with MacBook Air 16 GB / 24 GB zero-CUDA profiles, disqualified license/portability traps, and pre-registered quality-floor tripwires.
---

# zk0 SOTA Robotics Stack

Use this skill before writing any new perception, geometry, tracking, simulation, or 3D-asset script inside `zk0bot/zk0` or companion node tooling.

The rule is simple: **check the vetted permissive SOTA stack before writing custom heuristics.** Do not ship naive color/HSV thresholding (`cv2.inRange`), hand-tuned edge detectors, or copyleft/non-commercial models when an `MIT` or `Apache-2.0` pretrained model fits inside the laptop memory budget.

## 1. License and Portability Hard Rules

- **Strict license allowlist:** `MIT`, `Apache-2.0`, or `CC-BY-4.0` for contributed code, model weights, and generation toolchains.
- **Hard-rejected licenses:** copyleft (`AGPL-3.0`, `GPL-*`), non-commercial (`*-NC*`), share-alike (`*-SA*`), and geo/MAU-restricted weights.
- **Zero mandatory CUDA extensions:** core runtimes must run on Apple Silicon (`arm64` / MPS / CPU) and Linux `x86_64` without `nvdiffrast`, `kaolin`, or `spconv`.

## 2. Three-Job Robotics Pipeline (Right Tool for Each Job)

| Job Stage | Subproblem | Default Tool Path | Output Asset Format |
| --- | --- | --- | --- |
| **Job 1 — Sim Twin** | 2-cam -> 3D mesh & physics | `zk0-asset-index-v1` lookup -> `RT-DETR v2`/`RF-DETR`/`Florence-2` + `SAM 2.1 Hiera Tiny` -> `Revolve r(z)` (axisymmetric) or `TripoSR` (MIT, zero-CUDA, scale-locked to 2-cam box) -> `CoACD` convex hulls -> `MuJoCo` settling gate (`mjEQ_WELD=0`) | Versioned `T1_ESTIMATE` bundle (`visual.stl`, `hull_*.stl`, `asset.json`, `SHA-256`) |
| **Job 2 — Solution Finding** | Offline planning & verification | `Placo` IK + `MuJoCo` domain-randomized sweeps across mass/friction uncertainty intervals + `Qwen` MoE (`0.2–1 Hz` Planner) + `ByteTrack` multi-frame state verification | Verified trajectory / regression gate report (`PASS` / `PARTIAL` / `FAIL`) |
| **Job 3 — Real-World Execution** | Safe execution & tactile ID | `< 1 s` extrinsic bump guard (`L0–L3`) + air-close tare + deterministic `20 Hz` Driver under external Safety Guard + gentle tactile micro-probes (contact width, lift-onset current) | Promoted `T2_BENCH_VERIFIED` bundle + sanitized traces & exploration record |

## 3. Canonical Registry

Read [sota-stack-registry.yaml](sota-stack-registry.yaml) for the exact vetted defaults, hardware profiles (`M16` MacBook Air 16 GB, `M24` MacBook Air 24 GB, `GPU24` RTX 3090 24 GB), disqualified traps, and quality-floor tripwires.

Summary of defaults:

| Subproblem | Default Vetted Tool | License | Profile | Quality Floor Tripwire |
| --- | --- | --- | --- | --- |
| 2D Detection (open-vocab) | `Florence-2-base` (`microsoft/Florence-2-base`) | MIT | M16/M24/GPU24 | `box_recall >= 0.90` |
| 2D Detection (real-time) | `RF-DETR` / `RT-DETR v2` (`PekingU/rtdetr_v2_r18vd`) | Apache-2.0 | M16/M24/GPU24 | `box_recall >= 0.90` |
| 2D Segmentation | `SAM 2.1 Hiera Tiny` (`facebook/sam2.1-hiera-tiny`) | Apache-2.0 | M16 (`~0.4 GB`) | `mask_iou >= 0.85` |
| Multi-Frame Tracking | `ByteTrack` (2-stage IoU + velocity) | MIT | M16/M24/GPU24 | `id_switches == 0` / 10 frames |
| Metric Depth / Multi-View | `DA3 Small` / `MapAnything Apache` (`facebook/map-anything-apache`) | Apache-2.0 | M16/M24/GPU24 (DA3 Small) / M24/GPU24 (MapAnything Apache) | scale verified against FK |
| 3D Mesh Synthesis | `TripoSR` (`MIT`, zero-CUDA) / `Revolve r(z)` (axisymmetric) | MIT | M16/M24/GPU24 (cache miss only) | watertight + silhouette IoU |
| Convex Decomposition | `CoACD` | MIT | CPU (`~0.2 GB`) | `<= 64` hull verts recommended |
| Inverse Kinematics | `Placo` | MIT | CPU (`~0.1 GB`) | `<= 0.5 mm` anchor parity |
| Physics Simulation | `MuJoCo` (`>= 3.0`) | Apache-2.0 | CPU (`~0.3 GB`) | `mjEQ_WELD=0`, `max_pen <= 2.0 mm` |
| Local Planner (0.2–1 Hz) | `Qwen3.6-35B-A3B` MoE (default, Apache-2.0); challengers: `Muse-Glimmer-1.5-30B` (Apache-2.0), `Gemma-4-26B-A4B-it` (Apache-2.0), `GLM-4.7-Flash` (MIT) | Apache-2.0 / MIT | M16 (`IQ2*`, vision offloaded) / M24 (`Q3–Q4`, vision offloaded) / GPU24 (`Q4`) | deterministic 20 Hz Driver |

Note on planner RAM: `approx_ram_gb_*` entries in [sota-stack-registry.yaml](sota-stack-registry.yaml) are weights-only estimates (`GGUF + KV cache + mmproj` add ~1–4 GB; unload vision models on `M16`/`M24` when running 26B–35B planners).

Note on `transformers` compatibility: `Florence-2-base` may raise `AttributeError: forced_bos_token_id` on newer `transformers` releases (`5.x`); pin a tested version or pair `RT-DETR v2` (Apache-2.0) with `SAM 2.1 Hiera Tiny` (Apache-2.0) until patched.

## 4. Quality-Floor Tripwires (No Silent Degradation)

Before shipping any perception or geometry pipeline:

1. **Run a 5-minute falsifier on real bench images** (not synthetic toys).
2. **Enforce pre-registered floors:** if a segmenter scores below `mask_iou = 0.85` on textured surfaces, escalate to the next vetted tier (`SAM 2.1 Small`/`Base+`) or refine box prompts rather than shipping a weak heuristic.
3. **Never silently fall back to naive HSV thresholding** (`cv2.inRange` / value-percentile masking). Any fallback requires an explicit logged waiver citing the benchmark ID, failure mode, and expiry date.
4. **Weekly open-source scout + monthly first-Monday deep refresh** as new permissive models land.

## 5. Disqualified Traps

Do not pull or depend on in the portable core runtime:

- `ultralytics` (`YOLOv8`/`YOLOv11`) — `AGPL-3.0` copyleft.
- Non-commercial / restricted geo-MAU 3D generators (e.g., Tencent's v2 Hunyuan 3D family) — violates permissive allowlist.
- `CC-BY-NC-SA-4.0` stereo reconstruction families (e.g., Naver's DUSt/MASt 3R line) — violates permissive allowlist.
- `VGGT` — non-commercial weight restriction.
- `TRELLIS` upstream `setup.sh` / `nvdiffrast` — although `microsoft/TRELLIS-image-large` weights are `MIT`, upstream `setup.sh` compiles `nvdiffrast` (**NVIDIA Source Code License 1-Way Commercial**, non-permissive for commercial/publicly redistributed generation toolchains) plus CUDA-only `kaolin` and `spconv`. Excluded from permissive defaults; use `TripoSR` (`MIT`) or `Revolve r(z)`.
- `nvdiffrast`, `kaolin`, `spconv` — excluded from permissive allowlisted defaults and generation toolchains (`nvdiffrast`: NVIDIA Source Code License 1-Way Commercial + CUDA-only; `kaolin`/`spconv`: CUDA-only extensions that break Apple Silicon portability).

## 6. Companion Skills

- Pair with `tool-selection-gate` for the generic 60-second pre-build gate, `TOOL_SELECTION_WAIVER:` rules, and stdlib enforcement script (`scripts/tool_selection_gate.py`).
- Pair with `zk0-certified-asset-and-privacy-gate` to certify meshes into `zk0-asset-index-v1`, recover cleanly from camera/board/base bumps, and scan outputs for leaks before opening a PR or uploading to Hugging Face.
