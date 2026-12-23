# Reproducible SO-101 Autonomous Bench Guide (`zk0.bot`)

A practical, fully reproducible recipe for running a low-cost **SO-101**
real-world manipulation bench with **local inference**, **operational safety
guards**, **zero-wear shutdown parking**, **privacy-gated open-source data
publishing**, and **LeRobot v3.0** compatibility.

- **Website:** [https://zk0.bot](https://zk0.bot)
- **Live community dataset:** [zk0bot/so101-popos-community-v3](https://huggingface.co/datasets/zk0bot/so101-popos-community-v3)
- **License:** Apache-2.0

---

## 1. Open Source First, Built for Community & Commercial Collaboration

`zk0` follows an **open-source-first commercialization model**: build genuinely
useful, reproducible robotics infrastructure in the open so individual builders,
researchers, node operators, and companies all benefit immediately — then offer
optional commercial products and services on top of that open foundation.

- **Open for everyone:** Canonical LeRobot v3.0 real-world datasets, reference
  bench scripts, hardware safety tooling, calibration/IK fixes, and the local
  3-tier (**3T**: Planner / Navigator / Driver) control architecture.
- **Commercial collaboration paths:** Turnkey calibrated personal-robot kits
  targeting PC-class pricing with locally sourceable supply chains, managed
  real-world evaluation fleets, custom task curation, and enterprise support or
  integration.

If you are building on this stack or want to collaborate on open-source or
commercial projects, start at **[https://zk0.bot](https://zk0.bot)** or open an
issue/PR in the repository.

---

## 2. Hardware & Camera Architecture

- **Arm:** Standard **SO-101** 5-DOF follower + parallel gripper (`6x` Feetech
  STS3215 serial bus servos powered by the recommended supply).
- **No wrist camera required:** Following humanoid-inspired durability
  principles, we skip fragile wrist-mounted USB cameras (snags, dirt, cable
  fatigue, occlusion) and rely on **two fixed USB webcams**:
  - `top`: overhead view of the tabletop
  - `front`: oblique front view
  Any two angles a human teleoperator can comfortably work from are sufficient;
  natural camera-placement diversity improves downstream generalization.
- **Stable device bindings:** Always reference USB devices via
  `/dev/serial/by-id/<your-arm-id>` and `/dev/v4l/by-id/<your-camera-id>` —
  never `/dev/ttyACM*` or `/dev/video*`, which Linux renumbers across restarts.
- **Cable safety:** Clamp `wrist_roll` to **`±165°` (`±2.88 rad`)** in software
  even when calibrated raw ticks span `0..4095`, preventing internal wire tear.

---

## 3. Verified Engineering Fixes (Reproducible Gotchas)

Every fix below came from real physical bench testing:

1. **8-frame UVC camera warmup (`camera_stream.py`):** Some UVC webcams emit a
   shifted/unsettled crop on the very first frame(s) after opening `640×480
   MJPG`. Discarding the first 8 frames eliminates transient `100+ px` framing
   jumps.
2. **Non-flushing threaded capture (`20 Hz`):** On-demand snapshot helpers that
   flush 4 V4L2 frames per call cap video at ~`1.5 fps`. A background daemon
   thread with `CAP_PROP_BUFFERSIZE=1` keeps frame staleness `< 1 ms` inside a
   `20 Hz` lockstep loop.
3. **Iterative `placo` IK (`< 0.5 mm` accuracy):** A single QP step from
   `RobotKinematics.inverse_kinematics()` leaves `21–203 mm` error on larger
   moves. Wrapping it in a bounded ~35-iteration loop clamped to calibrated
   EEPROM bounds brings error under `0.5 mm`.
4. **Fixed-jaw vs. moving-jaw offset (`so101_new_calib.urdf`):**
   `gripper_frame_link` sits on the **fixed jaw**, while the moving jaw swings
   `+6–8 cm` outward along the radial arm axis (`+r`). Compensating **`-2.2 cm`
   along `-r`** with `wrist_roll = 0°` centers grasps cleanly on small objects.
5. **Contiguous 15-byte STS3215 telemetry read:** Registers `56..70` deliver
   position, velocity (sign-mag bit 15), load (sign-mag bit 10), voltage,
   temperature, and current in one `GroupSyncRead`.
6. **Decoupled capture vs. LeRobot v3.0 packing:** Keep live `20 Hz` control in
   a lightweight `scservo_sdk` + `cv2` + `numpy` process (zero blocking MP4
   encoding, zero heavy ML imports during motion). Only pack into MP4 + Parquet
   via `LeRobotDataset` **after** the arm is parked with torque disabled.

---

## 4. Operational Safety & Zero-Wear Shutdown

We treat tabletop safety as the proving ground for **people-safe and pet-safe
personal robots**:

- **Keep-in table geofence & keep-out obstacles:** Every Cartesian waypoint is
  checked against interior table bounds and obstacle cylinders before solving
  IK so objects are never pushed off an edge or knocked over.
- **Smooth, bounded motion:** Cosine-ramped trajectories, elevated transit
  clearance, `<= 0.35 rad/s` transit speed, and `<= 0.18 rad/s` vertical
  descents.
- **Conjunction collision guard (`20 Hz`):** Natural gravity sag on compliant
  `5.4 V` servos reaches ~`17°` at low current (`~124 mA`). To avoid false
  positives while catching real impacts, free-space aborts trigger on:
  - Hard overload: `|effort| > 55%` or `current > 500 mA`, **or**
  - Conjunction contact: `|tracking_error| > 22°` **and** (`|effort| > 38%` or
    `current > 300 mA`) for 3 consecutive ticks (`150 ms`).
- **Thermal & failure cutoffs:** Cooldown pause at `55 °C`, immediate abort +
  park at `65 °C`, and auto-pause after 3 consecutive failed episodes.
- **Zero-wear resting & shutdown hook:** After every episode, the arm folds to
  `rest_pose` and sets `Torque_Enable = 0` (`0%` load, `0 mA`). A user-level
  `systemd --user` unit (`so101-safe-park.service`) automatically calls
  `safe_park.py --shutdown` on poweroff/reboot/logout, protected by an advisory
  `flock` lock so no two processes ever collide on the serial bus.

---

## 5. Community-Compatible Enriched LeRobot v3.0 Schema

Schema version: **`zk0-so101-v3-enriched-1.0`** (`fps = 20`, LeRobot **`v3.0`**)

| Layer | Columns | Purpose |
| :--- | :--- | :--- |
| **A. Canonical Core** *(untouched)* | `observation.state` (`float32[6]`), `action` (`float32[6]`), `observation.images.{top,front}` (MP4 `480×640×3`), `task` | Direct compatibility with SmolVLA, ACT, Diffusion Policy, Pi0.5, and GR00T (via v2 conversion) |
| **B. Additive Servo Telemetry** | `observation.effort` (`%`), `observation.current` (`mA`), `observation.velocity` (`deg/s`), `observation.tracking_error` (`action - state`), `observation.temperature` (`°C`), `observation.voltage` (`V`) | Enriched policies, compliance probing (soft sponge vs. rigid bottle), and hardware diagnostics |
| **C. Additive 3T Metadata** *(+ future tactile)* | `three_t.subgoal`, `three_t.phase`, `three_t.is_recovery` (`1` on deliberate missed-grasp recovery episodes), optional `observation.tactile.{baro,piezo}` | Local 3T Planner/Navigator/Driver training and seamless drop-in for barometric/piezo fingertip pads |

---

## 6. Privacy & Zero-Leak Gate

Every public upload passes fail-closed automated checks (`privacy_guard.py`)
before leaving the bench:

- **No secrets or PII:** Regex gate blocks tokens (`hf_*`, `gh*_*`, `sk-*`,
  `AIza*`), private keys, emails, local home paths, USB/camera serial IDs,
  private IPs, and internal infrastructure names.
- **Sanitized metadata:** Published `meta/zk0_bench_meta.json` replaces raw
  device paths with generic labels (`so101_follower_usb`, `usb_cam_top`,
  `usb_cam_front`).
- **Bystander check:** Sampled camera frames are checked with OpenCV face
  cascades; any episode with a detected bystander is held locally and skipped
  from public upload and highlight rendering.
- **Native v3.0 storage only:** No loose PNG/JPG/NPY frame dumps are uploaded —
  only `meta/`, Parquet, MP4, and `highlights/*.mp4`.

---

## 7. Quick Start (Reproduce on Your Own SO-101)

```bash
# 1. Run offline end-to-end verification (no hardware required)
python test_recorder_v3.py

# 2. Configure systemd user shutdown safe-park hook (replace paths with yours)
systemctl --user daemon-reload
systemctl --user enable --now so101-safe-park.service

# 3. Record a passive LeRobot v3.0 demo (20 Hz)
python recorder.py --mode passive \
  --dataset-root ./datasets/my_so101_v3 \
  --repo-id <your-org>/<your-dataset> \
  --fps 20 --duration-s 10 --task "Pick up the sponge" --verify
```

For environment variables:
- `ZK0_LEROBOT_V3_PYTHON`: path to a Python environment with `lerobot` v3.0
  (`CODEBASE_VERSION = "v3.0"`) for post-park MP4/Parquet packing and uploads.
