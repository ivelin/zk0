# zk0.bot Hardware Facelift — Copy Evidence Map

Every hardware claim, engineering metric, cost range, gate status, and media asset published in the Floor 7 / TX-101 section of `zk0.bot` is mapped directly below to its primary source in [`zk0bot/tx-101`](https://github.com/zk0bot/tx-101) at release tag [`rc2-physics-true-2026-12-20`](https://github.com/zk0bot/tx-101/releases/tag/rc2-physics-true-2026-12-20) (and standalone [`BOM.md`](https://github.com/zk0bot/tx-101/blob/main/BOM.md) on `main`).

No number is extrapolated, and no open physical bench gate (`G2`–`G15`) is presented as closed.

---

## 1. Headline, Positioning & Program Status

| Public Claim on `zk0.bot` | Verified Primary Source |
|---|---|
| Headline: **"The PC of robotics. Personal Autonomous Robot."** | [`README.md`](https://github.com/zk0bot/tx-101/blob/rc2-physics-true-2026-12-20/README.md) (opening header) |
| Program framing: durable, inexpensive, universally useful robot that entrepreneurs can assemble or buy at a reasonable price across many applications, positioned like the PC enabled the internet and the iPhone enabled mobile | [`README.md`](https://github.com/zk0bot/tx-101/blob/rc2-physics-true-2026-12-20/README.md) (program goal paragraph) |
| TX-101 is our **first open design** and an **RC2 design release candidate (`rc2-physics-true-2026-12-20`) — not a built or shipping robot** | [`README.md`](https://github.com/zk0bot/tx-101/blob/rc2-physics-true-2026-12-20/README.md) ("Checkpoint Status: RC2") & [`DESIGN.md`](https://github.com/zk0bot/tx-101/blob/rc2-physics-true-2026-12-20/DESIGN.md) (Status header) |
| Floor 7 name: **Hardware Design & Prototyping** alongside Floors 01–06 | Unanimous Floor 7 / Public-Web Release Lane contract; links directly to `zk0bot/tx-101` |

---

## 2. Mechanical, Drivetrain & Kinematic Numbers

| Public Claim / Figure on `zk0.bot` | Verified Primary Source |
|---|---|
| 6-DOF robot-arm station in the SO-101 kinematic class (`L1 = 116.0 mm`, `L2 = 135.0 mm`, wrist `63.7 mm`, TCP `98.4 mm`, elbow `±97°` / `194°` span, J5 roll `-157°..+163°`) | [`DESIGN.md` §1](https://github.com/zk0bot/tx-101/blob/rc2-physics-true-2026-12-20/DESIGN.md#1-kinematic-envelope--frame-architecture) |
| Three coaxial timing belts (`HTD-3M-324` class; J2 `72T` pitch `r = 34.38 mm`; J3 inner `36T` pitch `r = 17.19 mm`; coupling `c = 48T / 72T = 2/3`; exact belt center distances and 3D routing finalized at open CAD gate `G6`) | [`DESIGN.md` §1–§2](https://github.com/zk0bot/tx-101/blob/rc2-physics-true-2026-12-20/DESIGN.md#2-three-belt-coaxial-drivetrain--locked-idler) |
| Branch A default drivetrain ratio **`50.4:1`** (`N_plan = 14`, `N_total = 3.6 · N_plan`; J1 turret `42:1`) | [`DESIGN.md` §2–§3](https://github.com/zk0bot/tx-101/blob/rc2-physics-true-2026-12-20/DESIGN.md#2-three-belt-coaxial-drivetrain--locked-idler) |
| Rigid **locked jackscrew / eccentric idler** (passive spring-loaded automatic idlers explicitly excluded) | [`DESIGN.md` §2](https://github.com/zk0bot/tx-101/blob/rc2-physics-true-2026-12-20/DESIGN.md#2-three-belt-coaxial-drivetrain--locked-idler) & [`BOM.md`](https://github.com/zk0bot/tx-101/blob/main/BOM.md) |
| Primary structure: boxed `5052-H32` bent aluminum U-channels + flat `6061-T6` laser-cut turret plates | [`DESIGN.md` §1](https://github.com/zk0bot/tx-101/blob/rc2-physics-true-2026-12-20/DESIGN.md#1-kinematic-envelope--frame-architecture) |

---

## 3. Physics Verification (`MuJoCo 4.2.0`), Electronics & Safety Claims

| Public Claim / Figure on `zk0.bot` | Verified Primary Source |
|---|---|
| Whole-task pick-and-place (`H1`): **PASS** across all 5 primary criteria and 4 strict variants in both design friction (`μ = 1.2`) and dusty friction (`μ = 0.5`) worlds | [`README.md`](https://github.com/zk0bot/tx-101/blob/rc2-physics-true-2026-12-20/README.md) & [`simulation/PHYSICS_TRUE_REPORT.md`](https://github.com/zk0bot/tx-101/blob/rc2-physics-true-2026-12-20/simulation/PHYSICS_TRUE_REPORT.md) |
| ISO/TS 15066 rigid-deck impact screening (`280 N` blunt transient ceiling, default `50.4:1` drivetrain): conservative no-taper driven estimate is **`287.60 N`** (`102.7%` of `280 N` — **exceeds ceiling** and governs bumper sizing at `A_eff ≥ 1.20 cm²` until physical impact testing at gate `G9` decides); rate-tapered simulation estimates are `244.33 N` coast / `258.63 N` driven (ablation-verified in `SIM_VERIFICATION.md` §3) | [`README.md`](https://github.com/zk0bot/tx-101/blob/rc2-physics-true-2026-12-20/README.md), [`DESIGN.md` §7](https://github.com/zk0bot/tx-101/blob/rc2-physics-true-2026-12-20/DESIGN.md), & [`simulation/SIM_VERIFICATION.md` §3](https://github.com/zk0bot/tx-101/blob/rc2-physics-true-2026-12-20/simulation/SIM_VERIFICATION.md) |
| Motor driver default `DRV8873HPWPR` + protected `24 V` bus + `AMT21` joint-side absolute encoders + `LPS28DFW` / `LDT0-028K` tactile stack + backdrivable revolute jaw | [`DESIGN.md` §4–§6](https://github.com/zk0bot/tx-101/blob/rc2-physics-true-2026-12-20/DESIGN.md#4-power-electronics-motor-drivers--regenerative-bus-protection) |
| Pre-freeze BOM range: **Arm-only `≈ $750–$1,255+`**; **Complete working station `≈ $1,575–$2,245+`** (`+` load-bearing for open-quote items; open gates flagged per row in `BOM.md`) | [`DESIGN.md` §8](https://github.com/zk0bot/tx-101/blob/rc2-physics-true-2026-12-20/DESIGN.md#8-clean-bill-of-materials-summary) & [`BOM.md`](https://github.com/zk0bot/tx-101/blob/main/BOM.md) |
| Gate status: `G1` simulation `CLOSED-WITH-RIDER`; `G5` gripper architecture `DECIDED`; physical bench gates **`G2`–`G4` and `G6`–`G15` OPEN** (`G3` motor bench freeze is Critical Path #1) | [`DESIGN.md` §9](https://github.com/zk0bot/tx-101/blob/rc2-physics-true-2026-12-20/DESIGN.md#9-gates-to-build-release-g1g15) |

---

## 4. On-Site Static Viewer & Media Assets

| Asset Path on `zk0.bot` | Source & Integrity |
|---|---|
| `/assets/tx101-viewer/` (`index.html`, `poster-iso.png`, `assets/index-2hd70vjk.css`, `assets/index-knhxrdgd.js`, `assets/mujoco-eqn7tagd.wasm`, `assets/tx101-rc2-iso-e6p7xb0w.png`, `assets/tx101-rc2-belt-closeup-488hstm9.png`, `assets/tx101-rc2-xray-eg4gmfqc.mp4`) | Copied byte-identically from `zk0bot/tx-101@rc2-physics-true-2026-12-20` `viewer/` (`CHECKPOINT.md` SHA-256 verified; `~7.3 MB` JS+WASM loaded strictly on user click; zero external runtime fetches) |
| `/assets/images/tx101-rc2-iso-wm.png` (`1280×720`) | Watermarked ship copy derived from RC2 `poster-iso.png` (`sha256: fd25c8250d8fd490377f3cae66140c191353cec7899b8b5c3a02946f2b84345f`); clean master untouched |
| `/assets/images/tx101-rc2-belt-closeup-wm.png` (`1280×720`) | Watermarked ship copy derived from RC2 `tx101-rc2-belt-closeup-488hstm9.png` (`sha256: 1db59f643b1ae9baff00f9577b3ea5886752e26c0531dd1359d1af9aef108a3b`); clean master untouched |
| External media dataset link | [`https://huggingface.co/datasets/zk0bot/tx-101-media`](https://huggingface.co/datasets/zk0bot/tx-101-media) (`HTTP/2 200` verified) |
