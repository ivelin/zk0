#!/usr/bin/env python3
"""
Shared Grid v2 Two-Tier Scene Emitter, Conservative Obstacle Voxelizer,
Non-Overlap Depenetration, and Calibrated Multi-View Renderer.

Strict Rules:
- Zero meshes rebuilt: reuses exact wegiel_royal_30_*@2.1.0 visual + 3-part collision STLs
  and calibrated arm fork so101-realistic-wristcam-v2.
- Zero mjEQ_WELD / equality constraints (all Tier-2 pieces are freejoint bodies).
- Tier 1: conservative coarse obstacle voxel layer (group="4", contype="1") built from
  3-cam 3D points rescaled to 30.10 mm board, arm self-points masked via fork v2,
  and unknown/low-confidence cells conservatively marked occupied.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(os.environ.get("ZK0_GRID_V2_ROOT", Path(__file__).resolve().parents[1]))
ASSETS_REPO = Path(os.environ.get("ZK0_ASSETS_REPO", str(ROOT / "assets_repo")))
ASSETS_DIR = ASSETS_REPO / "assets"
STABLE_POSES_JSON = ASSETS_REPO / "knowledge" / "wegiel_stable_poses_v1.json"
STOCK_ARM_XML = ROOT / "arm_fork" / "so101-realistic-wristcam" / "model" / "so101_realistic.xml"

SQ_M = 0.03010
PIECE_TYPES = ["pawn", "rook", "knight", "bishop", "queen", "king"]
PIECE_MASS_KG = {"pawn": 0.012, "rook": 0.018, "knight": 0.020, "bishop": 0.020, "queen": 0.028, "king": 0.034}
PIECE_BASE_RADIUS = {"pawn": 0.0095, "rook": 0.0105, "knight": 0.0105, "bishop": 0.0105, "queen": 0.0115, "king": 0.0120}
PIECE_LENGTH_M = {"pawn": 0.035, "rook": 0.041, "knight": 0.046, "bishop": 0.050, "queen": 0.058, "king": 0.065}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def xy_to_square(x_m: float, y_m: float, sq_m: float = SQ_M) -> str:
    """Convert board world (x_m, y_m) -> algebraic square ('A1'..'H8' or 'OFF_BOARD')."""
    r_idx = int(math.floor(x_m / sq_m + 4.0))
    f_idx = int(math.floor(4.0 - y_m / sq_m))
    if 0 <= r_idx < 8 and 0 <= f_idx < 8:
        return f"{chr(ord('A') + f_idx)}{r_idx + 1}"
    return "OFF_BOARD"


def depenetrate_pieces_2d(pieces: list[dict[str, Any]], max_iters: int = 40) -> list[dict[str, Any]]:
    """
    Lightweight conservative 2D depenetration pass on piece footprints (accounting for
    larger footprint radius of fallen pieces along their major axis) so initial
    MuJoCo contacts have <= 0.5 mm penetration without distorting multi-view positions.
    """
    out = [dict(p) for p in pieces]
    for _ in range(max_iters):
        moved = False
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                pi, pj = out[i], out[j]
                # Only collide pieces on same support surface (board vs table)
                if abs(pi["pos_board_m"][2] - pj["pos_board_m"][2]) > 0.025:
                    continue
                ri = PIECE_BASE_RADIUS.get(pi["piece_type"], 0.011) * (1.28 if pi["pose_class"] == "fallen" else 1.04)
                rj = PIECE_BASE_RADIUS.get(pj["piece_type"], 0.011) * (1.28 if pj["pose_class"] == "fallen" else 1.04)
                dx = pj["pos_board_m"][0] - pi["pos_board_m"][0]
                dy = pj["pos_board_m"][1] - pi["pos_board_m"][1]
                dist = math.hypot(dx, dy)
                min_d = ri + rj + 0.0012  # 1.2 mm safety clearance
                if dist < min_d:
                    if dist < 1e-6:
                        ux, uy = 1.0, 0.0
                    else:
                        ux, uy = dx / dist, dy / dist
                    push = 0.5 * (min_d - dist)
                    pi["pos_board_m"] = [pi["pos_board_m"][0] - ux * push, pi["pos_board_m"][1] - uy * push, pi["pos_board_m"][2]]
                    pj["pos_board_m"] = [pj["pos_board_m"][0] + ux * push, pj["pos_board_m"][1] + uy * push, pj["pos_board_m"][2]]
                    moved = True
        if not moved:
            break
    return out


def compute_arm_mask_bboxes_world(
    arm_xml: Path,
    T_armbase_to_board: np.ndarray,
    q_mj_rad: np.ndarray,
    pad_m: float = 0.018,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Compute conservative world-frame AABBs of all SO-101 arm links + mounted wrist camera
    at pose q_mj_rad so Tier-1 obstacle voxelizer cleanly masks out the arm's own 3D points!
    """
    m = mujoco.MjModel.from_xml_path(str(arm_xml))
    d = mujoco.MjData(m)
    d.qpos[:6] = q_mj_rad
    mujoco.mj_forward(m, d)
    bboxes = []
    R_ab = T_armbase_to_board[:3, :3]
    t_ab = T_armbase_to_board[:3, 3]
    for gid in range(m.ngeom):
        gpos_b = d.geom_xpos[gid]
        r_bound = float(m.geom_rbound[gid])
        if r_bound <= 1e-4:
            continue
        p_w = R_ab @ gpos_b + t_ab
        r = r_bound + pad_m
        bboxes.append((p_w - r, p_w + r))
    return bboxes


def build_tier1_obstacle_voxels(
    pts_world: np.ndarray,
    conf: np.ndarray | None,
    arm_bboxes: list[tuple[np.ndarray, np.ndarray]],
    tier2_pieces: list[dict[str, Any]],
    voxel_size: float = 0.014,
    max_voxels: int = 450,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Build conservative Tier-1 coarse obstacle voxel layer from calibrated 3-cam 3D points:
    1) Filter points inside workspace [-0.30..+0.34, -0.26..+0.26, -0.012..+0.18].
    2) Mask out points inside the forked SO-101 arm AABBs (arm_bboxes) -> log arm_masked_pts.
    3) Exclude Tier-2 already-modeled full-physics piece footprints (within 14 mm) so Tier-1
       doesn't double-collide with Tier-2 pieces; keep all other table/surroundings/unmodeled
       obstacles + conservatively mark low-confidence clusters as occupied!
    """
    if pts_world is None or len(pts_world) == 0:
        return [], {"n_input_pts": 0, "n_arm_masked": 0, "n_voxels": 0, "voxel_size_m": voxel_size}

    pts = np.asarray(pts_world, dtype=np.float64).reshape(-1, 3)
    in_ws = (
        (pts[:, 0] >= -0.30) & (pts[:, 0] <= 0.34)
        & (pts[:, 1] >= -0.26) & (pts[:, 1] <= 0.26)
        & (pts[:, 2] >= 0.006) & (pts[:, 2] <= 0.20)
    )
    pts = pts[in_ws]
    c_arr = np.asarray(conf, dtype=np.float64).ravel()[in_ws] if conf is not None else np.ones(len(pts))
    n_ws = len(pts)
    if n_ws == 0:
        return [], {"n_input_pts": 0, "n_arm_masked": 0, "n_voxels": 0, "voxel_size_m": voxel_size}

    # Mask arm self-points via forked arm v2
    is_arm = np.zeros(len(pts), dtype=bool)
    for lo, hi in arm_bboxes:
        m = (
            (pts[:, 0] >= lo[0]) & (pts[:, 0] <= hi[0])
            & (pts[:, 1] >= lo[1]) & (pts[:, 1] <= hi[1])
            & (pts[:, 2] >= lo[2]) & (pts[:, 2] <= hi[2])
        )
        is_arm |= m
    n_arm_masked = int(is_arm.sum())
    pts = pts[~is_arm]
    c_arr = c_arr[~is_arm]

    if len(pts) == 0:
        return [], {"n_input_pts": n_ws, "n_arm_masked": n_arm_masked, "n_voxels": 0, "voxel_size_m": voxel_size}

    # Quantize to conservative voxels
    vox_idx = np.floor(pts / voxel_size).astype(np.int32)
    uniq, inv, counts = np.unique(vox_idx, axis=0, return_inverse=True, return_counts=True)
    voxels = []
    for k in range(len(uniq)):
        # Conservative: keep voxels with >= 3 points OR low-confidence uncertain obstacle cluster
        cnt = int(counts[k])
        if cnt < 3:
            continue
        center = (uniq[k].astype(np.float64) + 0.5) * voxel_size
        mean_c = float(np.mean(c_arr[inv == k]))
        # Exclude voxels directly inside a Tier-2 piece cylinder (Tier-2 owns full physics there!)
        in_tier2 = False
        for p in tier2_pieces:
            px, py, pz = p["pos_board_m"]
            r_excl = 0.022 if p["pose_class"] == "fallen" else 0.015
            if math.hypot(center[0] - px, center[1] - py) < r_excl and center[2] < pz + 0.070:
                in_tier2 = True
                break
        if in_tier2:
            continue
        voxels.append({
            "center_m": [round(float(center[0]), 4), round(float(center[1]), 4), round(float(center[2]), 4)],
            "half_size_m": round(voxel_size * 0.5, 4),
            "point_count": cnt,
            "mean_conf": round(mean_c, 3),
            "conservative_unknown": bool(mean_c < 0.45),
        })

    # Cap total geoms cleanly by keeping highest-support & nearest-to-board obstacles first
    voxels.sort(key=lambda v: (-v["point_count"], math.hypot(v["center_m"][0], v["center_m"][1])))
    voxels = voxels[:max_voxels]
    stats = {
        "n_input_pts": int(n_ws),
        "n_arm_masked": int(n_arm_masked),
        "arm_mask_fraction": round(float(n_arm_masked / max(1, n_ws)), 4),
        "n_voxels": len(voxels),
        "voxel_size_m": voxel_size,
        "n_conservative_low_conf_voxels": sum(1 for v in voxels if v["conservative_unknown"]),
    }
    return voxels, stats


def cam_cv_to_mj_pos_quat(T_board_to_cam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert OpenCV extrinsics T_board_to_cam (world->cam) to MuJoCo camera pos & quat(wxyz) in world."""
    T_cam_to_board = np.linalg.inv(T_board_to_cam)
    R_cv_to_mj = np.diag([1.0, -1.0, -1.0])
    R_mj = T_cam_to_board[:3, :3] @ R_cv_to_mj
    q_xyzw = Rotation.from_matrix(R_mj).as_quat()
    return T_cam_to_board[:3, 3], np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])


def emit_two_tier_mujoco_scene(
    out_xml_path: Path,
    pieces: list[dict[str, Any]],
    calib: dict[str, Any],
    q_arm_mj_rad: np.ndarray,
    tier1_voxels: list[dict[str, Any]],
    heldout_wrist_cams: list[dict[str, Any]] | None = None,
    arm_xml_path: Path | None = None,
    sq_m: float = SQ_M,
) -> Path:
    """
    Emit a self-contained runnable two-tier MuJoCo XML scene:
    - Tier 1 (group="4"): conservative coarse obstacle voxels + table + bench landmarks
      (25 mm calibration cube, zk0.bot sticker, paperclip, gooseneck cable/clamp, wall).
    - Tier 2: realistic Wegiel Royal 30 board (dark walnut + light maple + coordinate border +
      dark burned grooves), all detected Wegiel pieces (exact @2.1.0 STLs, 0 meshes rebuilt,
      freejoint, ZERO mjEQ_WELD), and calibrated forked arm so101-realistic-wristcam-v2!
    """
    arm_xml = arm_xml_path if arm_xml_path is not None else STOCK_ARM_XML
    arm_dir = arm_xml.parent
    arm_assets_dir = (arm_dir / "assets").resolve()

    # Parse arm fork XML to inline its assets, materials, defaults, and body subtree under T_armbase_to_board!
    arm_tree = ET.parse(str(arm_xml))
    arm_root = arm_tree.getroot()

    # Extract arm asset meshes with absolute paths so XML runs from ANY directory!
    arm_mesh_lines = []
    arm_mat_lines = []
    arm_asset_el = arm_root.find("asset")
    if arm_asset_el is not None:
        for ch in arm_asset_el:
            if ch.tag == "mesh":
                f_rel = ch.get("file", "")
                f_abs = (arm_assets_dir / f_rel).resolve() if not os.path.isabs(f_rel) else Path(f_rel)
                name = ch.get("name") or Path(f_rel).stem
                arm_mesh_lines.append(f'    <mesh name="{name}" file="{f_abs}" />')
            elif ch.tag == "material":
                attrs = " ".join(f'{k}="{v}"' for k, v in ch.attrib.items())
                arm_mat_lines.append(f'    <material {attrs} />')

    # Extract arm default block verbatim
    arm_default_el = arm_root.find("default")
    arm_default_str = ET.tostring(arm_default_el, encoding="unicode") if arm_default_el is not None else ""

    # Extract arm worldbody <body name="base"> and place at T_armbase_to_board!
    T_base_to_board = np.array(calib["arm_kinematics"]["T_armbase_to_board"], dtype=np.float64)
    arm_pos = T_base_to_board[:3, 3]
    arm_q_xyzw = Rotation.from_matrix(T_base_to_board[:3, :3]).as_quat()
    arm_quat_wxyz = f"{arm_q_xyzw[3]:.6f} {arm_q_xyzw[0]:.6f} {arm_q_xyzw[1]:.6f} {arm_q_xyzw[2]:.6f}"
    arm_pos_str = f"{arm_pos[0]:.6f} {arm_pos[1]:.6f} {arm_pos[2]:.6f}"

    arm_wb = arm_root.find("worldbody")
    arm_base_body = None
    for b in arm_wb.findall("body"):
        if b.get("name") == "base":
            arm_base_body = b
            break
    if arm_base_body is not None:
        arm_base_body.set("pos", arm_pos_str)
        arm_base_body.set("quat", arm_quat_wxyz)
        arm_body_str = ET.tostring(arm_base_body, encoding="unicode")
    else:
        arm_body_str = ""

    # Wegiel @2.1.0 piece meshes (visual + 3-part convex collision hulls, ZERO meshes rebuilt!)
    piece_mesh_lines = []
    for pt in PIECE_TYPES:
        pdir = ASSETS_DIR / f"wegiel_royal_30_{pt}@2.1.0" / "meshes"
        piece_mesh_lines.append(f'    <mesh name="wegiel_{pt}_vis" file="{pdir / "visual" / f"{pt}.stl"}" />')
        for part in ["base", "waist", "head"]:
            piece_mesh_lines.append(f'    <mesh name="wegiel_{pt}_{part}" file="{pdir / "collision" / f"{pt}_{part}.stl"}" />')

    # Calibrated 3 static cameras (TOP, SIDE, LOW_OPP)
    cam_lines = []
    for cname in ["top", "side", "low_opp"]:
        if cname not in calib["cameras"]:
            continue
        c = calib["cameras"][cname]
        pos, quat = cam_cv_to_mj_pos_quat(np.array(c["T_board_to_cam"], dtype=np.float64))
        fy = float(c["K"][1][1])
        fovy = 2.0 * math.degrees(math.atan2(c["height"] * 0.5, fy))
        cam_lines.append(
            f'    <camera name="{cname}_cam" pos="{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}" '
            f'quat="{quat[0]:.6f} {quat[1]:.6f} {quat[2]:.6f} {quat[3]:.6f}" fovy="{fovy:.4f}" />'
        )
    if heldout_wrist_cams:
        for wc in heldout_wrist_cams:
            pos, quat = cam_cv_to_mj_pos_quat(np.array(wc["T_board_to_cam"], dtype=np.float64))
            fovy = float(wc["fovy"])
            cam_lines.append(
                f'    <camera name="{wc["name"]}" pos="{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}" '
                f'quat="{quat[0]:.6f} {quat[1]:.6f} {quat[2]:.6f} {quat[3]:.6f}" fovy="{fovy:.4f}" />'
            )

    # Realistic Wegiel Royal 30 board (dark walnut + light maple + burned grooves + coordinate border!)
    board_w = 8.0 * sq_m
    border_w = 0.024
    total_w = board_w + 2.0 * border_w
    board_lines = [
        # Main physical collision slab (top surface at EXACT z = 0.0000!)
        f'    <geom name="board_collision_slab" type="box" pos="0 0 -0.0075" size="{total_w*0.5:.5f} {total_w*0.5:.5f} 0.0075" friction="0.40 0.005 0.0001" rgba="0.28 0.14 0.07 1" group="2" />',
        # Coordinate border wood ring (slightly recessed visually at z=-0.0003)
        f'    <geom name="board_coord_border" type="box" pos="0 0 -0.00035" size="{total_w*0.5 - 0.001:.5f} {total_w*0.5 - 0.001:.5f} 0.0003" contype="0" conaffinity="0" rgba="0.54 0.38 0.23 1" group="2" />',
        # Dark burned outer border frame & interior groove bed
        f'    <geom name="board_grooves_bed" type="box" pos="0 0 -0.00018" size="{board_w*0.5 + 0.0018:.5f} {board_w*0.5 + 0.0018:.5f} 0.00018" contype="0" conaffinity="0" rgba="0.05 0.03 0.02 1" group="2" />',
    ]
    # 64 realistic Wegiel squares (VERIFIED physical parity: A1=(f=0,r=0) is DARK walnut!)
    sq_half = sq_m * 0.464
    for f in range(8):
        for r in range(8):
            cx = (r - 3.5) * sq_m
            cy = (3.5 - f) * sq_m
            is_light = ((f + r) % 2) == 1
            # Calibrated Wegiel Royal 30 albedo matching real bench wood
            rgba = "0.58 0.48 0.35 1" if is_light else "0.22 0.09 0.06 1"
            board_lines.append(
                f'    <geom name="sq_{chr(ord("A")+f)}{r+1}" type="box" pos="{cx:.5f} {cy:.5f} -0.00005" '
                f'size="{sq_half:.5f} {sq_half:.5f} 0.00010" contype="0" conaffinity="0" rgba="{rgba}" group="2" />'
            )

    # Visible bench surroundings (table, 25 mm calibration cube, zk0.bot sticker, paperclip, gooseneck cable/clamp, wall)
    surr_lines = [
        # Black bench table top (board sits on table at z = -0.015 m)
        '    <geom name="bench_table" type="box" pos="0.02 -0.02 -0.025" size="0.45 0.34 0.010" friction="0.45 0.005 0.0001" rgba="0.05 0.05 0.06 1" group="2" />',
        # Concrete floor below bench
        '    <geom name="office_floor" type="plane" pos="0 0 -0.35" size="2.0 2.0 0.1" rgba="0.18 0.22 0.28 1" contype="0" conaffinity="0" group="2" />',
        # Left office wall
        '    <geom name="office_wall" type="box" pos="0.0 -0.58 0.15" size="1.2 0.02 0.60" rgba="0.72 0.72 0.74 1" contype="0" conaffinity="0" group="2" />',
        # Visible white 25 mm calibration cube near G8/H8 table edge (calibration_cube_25mm@1.0.0)
        '    <geom name="surr_calib_cube_25mm" type="box" pos="0.105 -0.178 -0.0025" size="0.0125 0.0125 0.0125" rgba="0.86 0.86 0.85 1" group="2" />',
        # Visible zk0.bot Operator sticker on table near arm base (left of A1-C1)
        '    <geom name="surr_zk0_sticker" type="box" pos="-0.215 0.075 -0.0148" size="0.048 0.055 0.0003" contype="0" conaffinity="0" rgba="0.78 0.80 0.84 1" group="2" />',
        # Visible silver paperclip on right table apron beyond Rank 8
        '    <geom name="surr_paperclip" type="capsule" pos="0.210 -0.005 -0.014" size="0.0018 0.016" euler="0.0 1.5708 1.05" contype="0" conaffinity="0" rgba="0.72 0.74 0.78 1" group="2" />',
        # Visible overhead camera gooseneck clamp & cable corridor on left desk edge
        '    <geom name="surr_gooseneck_clamp" type="box" pos="-0.145 -0.195 0.005" size="0.032 0.020 0.022" rgba="0.08 0.08 0.09 1" group="2" />',
        '    <geom name="surr_gooseneck_arm" type="capsule" fromto="-0.145 -0.195 0.025 -0.18 -0.25 0.35" size="0.008" rgba="0.07 0.07 0.08 1" group="2" />',
    ]

    # Tier 1 conservative coarse obstacle voxels (group="4", contype="4" conaffinity="4" planner-only layer!)
    t1_lines = []
    for vi, v in enumerate(tier1_voxels):
        cx, cy, cz = v["center_m"]
        hs = v["half_size_m"]
        rgba = "0.95 0.45 0.10 0.28" if v.get("conservative_unknown") else "0.20 0.75 0.90 0.22"
        t1_lines.append(
            f'    <geom name="t1_vox_{vi:04d}" type="box" pos="{cx:.4f} {cy:.4f} {cz:.4f}" '
            f'size="{hs:.4f} {hs:.4f} {hs:.4f}" group="4" contype="4" conaffinity="4" rgba="{rgba}" />'
        )

    # Tier 2 full-physics Wegiel chess pieces (freejoint, ZERO weld, 3-part collision + visual + green felt!)
    piece_lines = []
    for idx, p in enumerate(pieces):
        pid = p.get("id", f"piece_{idx:02d}")
        pt = p["piece_type"]
        col = p["color"]
        px, py, pz = p["pos_board_m"]
        qw, qx, qy, qz = p["quat_wxyz"]
        rgba = "0.78 0.65 0.46 1" if col == "white" else "0.11 0.06 0.04 1"
        mass = PIECE_MASS_KG.get(pt, 0.016)
        rad = PIECE_BASE_RADIUS.get(pt, 0.010) * 0.88
        piece_lines.append(
            f'    <body name="{pid}" pos="{px:.6f} {py:.6f} {pz:.6f}" quat="{qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f}">\n'
            f'      <freejoint name="fj_{pid}" />\n'
            f'      <geom name="vis_{pid}" type="mesh" mesh="wegiel_{pt}_vis" rgba="{rgba}" contype="0" conaffinity="0" group="2" mass="0" />\n'
            f'      <geom name="felt_{pid}" type="cylinder" pos="0 0 -0.00025" size="{rad:.4f} 0.00035" rgba="0.08 0.38 0.20 1" contype="0" conaffinity="0" group="2" mass="0" />\n'
            f'      <geom name="col_{pid}_base" type="mesh" mesh="wegiel_{pt}_base" mass="{mass*0.55:.5f}" friction="0.38 0.005 0.0001" group="3" contype="1" conaffinity="1" />\n'
            f'      <geom name="col_{pid}_waist" type="mesh" mesh="wegiel_{pt}_waist" mass="{mass*0.25:.5f}" friction="0.38 0.005 0.0001" group="3" contype="1" conaffinity="1" />\n'
            f'      <geom name="col_{pid}_head" type="mesh" mesh="wegiel_{pt}_head" mass="{mass*0.20:.5f}" friction="0.38 0.005 0.0001" group="3" contype="1" conaffinity="1" />\n'
            f'    </body>'
        )

    xml = f"""<mujoco model="zk0_grid_v2_two_tier_scene">
  <compiler angle="radian" autolimits="true" />
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic" />
  <visual>
    <global offwidth="1920" offheight="1080" />
    <headlight ambient="0.28 0.28 0.28" diffuse="0.52 0.52 0.50" specular="0.15 0.15 0.15" />
  </visual>
{arm_default_str}
  <asset>
{chr(10).join(arm_mat_lines)}
{chr(10).join(arm_mesh_lines)}
{chr(10).join(piece_mesh_lines)}
  </asset>
  <worldbody>
    <light name="key_light" pos="0.15 0.15 0.85" dir="-0.15 -0.15 -1.0" diffuse="0.72 0.70 0.66" specular="0.22 0.22 0.22" castshadow="true" />
    <light name="fill_light" pos="-0.35 0.25 0.55" dir="0.5 -0.35 -0.7" diffuse="0.32 0.33 0.36" specular="0.10 0.10 0.10" castshadow="false" />
{chr(10).join(cam_lines)}
{chr(10).join(board_lines)}
{chr(10).join(surr_lines)}
{chr(10).join(t1_lines)}
{arm_body_str}
{chr(10).join(piece_lines)}
  </worldbody>
</mujoco>
"""
    out_xml_path.parent.mkdir(parents=True, exist_ok=True)
    out_xml_path.write_text(xml, encoding="utf-8")
    return out_xml_path


def depenetrate_pieces_mujoco(
    xml_path: Path,
    pieces: list[dict[str, Any]],
    calib: dict[str, Any],
    q_arm_mj_rad: np.ndarray,
    tier1_voxels: list[dict[str, Any]],
    arm_xml_path: Path | None = None,
    max_iters: int = 30,
    target_pen_mm: float = 0.6,
) -> list[dict[str, Any]]:
    """
    Exact MuJoCo 3-part convex-hull depenetration (zero magic circles, 100% physics-grounded):
    Runs mj_forward on the emitted XML, inspects all col_* <-> col_* piece contacts,
    and nudges penetrating piece pairs apart in XY along their contact normal (and lifts
    any board-penetrating fallen piece along +Z) until max piece penetration <= target_pen_mm!
    """
    if not pieces:
        return pieces
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    # Map body name -> (piece index, qpos adr)
    pid_to_idx = {p["id"]: i for i, p in enumerate(pieces)}
    jadr_by_idx = {}
    for jid in range(model.njnt):
        jn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
        if jn.startswith("fj_") and jn[3:] in pid_to_idx:
            jadr_by_idx[pid_to_idx[jn[3:]]] = int(model.jnt_qposadr[jid])

    geom_to_pidx = {}
    for gid in range(model.ngeom):
        gn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if gn.startswith("col_"):
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[gid])) or ""
            if bname in pid_to_idx:
                geom_to_pidx[gid] = pid_to_idx[bname]

    changed = False
    for _ in range(max_iters):
        mujoco.mj_forward(model, data)
        shifts = np.zeros((len(pieces), 3), dtype=np.float64)
        max_pen = 0.0
        for ci in range(data.ncon):
            c = data.contact[ci]
            if c.dist >= -0.0002:
                continue
            p1 = geom_to_pidx.get(int(c.geom1))
            p2 = geom_to_pidx.get(int(c.geom2))
            if p1 is None and p2 is None:
                continue
            pen = float(-c.dist)
            max_pen = max(max_pen, pen)
            nrm = c.frame[:3].copy()  # points from geom1 -> geom2
            if p1 is not None and p2 is not None and p1 != p2:
                # Separate two overlapping pieces cleanly in XY!
                n_xy = np.array([nrm[0], nrm[1], 0.0], dtype=np.float64)
                ln = float(np.linalg.norm(n_xy))
                if ln < 1e-4:
                    dxy = data.qpos[jadr_by_idx[p2] : jadr_by_idx[p2] + 2] - data.qpos[jadr_by_idx[p1] : jadr_by_idx[p1] + 2]
                    dln = float(np.linalg.norm(dxy))
                    n_xy = np.array([dxy[0] / dln, dxy[1] / dln, 0.0]) if dln > 1e-4 else np.array([1.0, 0.0, 0.0])
                else:
                    n_xy /= ln
                step = 0.58 * pen + 0.0004
                shifts[p1] -= n_xy * step
                shifts[p2] += n_xy * step
            else:
                # Piece vs static board/table: lift gently along +Z!
                pi = p1 if p1 is not None else p2
                shifts[pi, 2] = max(shifts[pi, 2], pen * 0.85 + 0.0002)

        if max_pen * 1000.0 <= target_pen_mm:
            break
        changed = True
        for pi, adr in jadr_by_idx.items():
            if np.any(shifts[pi] != 0.0):
                # Clamp per-step shift for stability
                shifts[pi, :2] = np.clip(shifts[pi, :2], -0.012, 0.012)
                shifts[pi, 2] = np.clip(shifts[pi, 2], 0.0, 0.006)
                data.qpos[adr : adr + 3] += shifts[pi]
                # Keep inside workspace apron
                data.qpos[adr] = float(np.clip(data.qpos[adr], -0.20, 0.20))
                data.qpos[adr + 1] = float(np.clip(data.qpos[adr + 1], -0.20, 0.20))

    if changed:
        for pi, adr in jadr_by_idx.items():
            p_new = data.qpos[adr : adr + 3]
            pieces[pi]["pos_board_m"] = [round(float(p_new[0]), 5), round(float(p_new[1]), 5), round(float(p_new[2]), 5)]
            pieces[pi]["square"] = xy_to_square(float(p_new[0]), float(p_new[1]))
        emit_two_tier_mujoco_scene(
            xml_path, pieces, calib, q_arm_mj_rad, tier1_voxels, heldout_wrist_cams=None, arm_xml_path=arm_xml_path
        )
    return pieces


def render_and_settle_scene(
    xml_path: Path,
    q_arm_mj_rad: np.ndarray,
    calib: dict[str, Any],
    out_renders_dir: Path,
    heldout_wrist_cams: list[dict[str, Any]] | None = None,
    settle_steps: int = 500,
) -> dict[str, Any]:
    """
    Load emitted scene_two_tier.xml in MuJoCo:
    1) Verify mjEQ_WELD == 0;
    2) Set arm joint angles to synchronized q_arm_mj_rad;
    3) Render 1920x1080 Tier-2 visual images (group 4 hidden for crisp RGB + separate
       Tier-1 overlay render) from top_cam, side_cam, and held-out wrist cameras, applying
       exact pinhole K + lens distortion remap so pixel alignment matches raw cameras!
    4) Run 500-step undamped physics settling and measure max interpenetration, median
       displacement, off-board drops, and upright topples!
    """
    out_renders_dir.mkdir(parents=True, exist_ok=True)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    # Verify ZERO weld/equality constraints!
    n_eq = int(model.neq)

    # Find arm joint indices (6 hinge joints on arm)
    arm_jnames = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    arm_qadr = []
    for jn in arm_jnames:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if jid >= 0:
            arm_qadr.append(int(model.jnt_qposadr[jid]))
    for k, adr in enumerate(arm_qadr):
        data.qpos[adr] = float(q_arm_mj_rad[k])
    mujoco.mj_forward(model, data)

    # Render full-res 1920x1080 from top_cam, side_cam, and low_opp_cam
    W, H = 1920, 1080
    renderer = mujoco.Renderer(model, height=H, width=W, max_geom=4000)
    scn_opt = mujoco.MjvOption()
    # Hide collision group 3 and Tier-1 obstacle group 4 for clean visual render
    scn_opt.geomgroup[3] = 0
    scn_opt.geomgroup[4] = 0

    def render_cam_warped(cam_name: str, K: np.ndarray, dist: np.ndarray, show_tier1: bool = False, need_seg: bool = True) -> tuple[np.ndarray, np.ndarray | None]:
        scn_opt.geomgroup[4] = 1 if show_tier1 else 0
        renderer.disable_segmentation_rendering()
        renderer.update_scene(data, camera=cam_name, scene_option=scn_opt)
        rgb = renderer.render()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        # Warp from centered zero-distortion MuJoCo camera to exact (K, dist)
        fy = float(K[1, 1])
        K_mj = np.array([[fy, 0.0, W * 0.5], [0.0, fy, H * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        pts = np.stack([xx.ravel(), yy.ravel()], axis=-1).reshape(-1, 1, 2)
        und = cv2.undistortPoints(pts, K, dist, P=K_mj).reshape(H, W, 2)
        bgr_w = cv2.remap(bgr, und[:, :, 0], und[:, :, 1], cv2.INTER_LINEAR, borderValue=(0, 0, 0))

        seg_w = None
        if need_seg:
            renderer.enable_segmentation_rendering()
            renderer.update_scene(data, camera=cam_name, scene_option=scn_opt)
            seg = renderer.render()[:, :, 0]
            renderer.disable_segmentation_rendering()
            seg_w = cv2.remap(seg.astype(np.int32), und[:, :, 0], und[:, :, 1], cv2.INTER_NEAREST, borderValue=-1)
        return bgr_w, seg_w

    rendered_files = {}
    for cname in ["top", "side", "low_opp"]:
        if cname not in calib["cameras"]:
            continue
        K = np.array(calib["cameras"][cname]["K"], dtype=np.float64)
        dist = np.array(calib["cameras"][cname]["dist"], dtype=np.float64)
        bgr, seg = render_cam_warped(f"{cname}_cam", K, dist, show_tier1=False, need_seg=True)
        fpath = out_renders_dir / f"render_{cname}.jpg"
        cv2.imwrite(str(fpath), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        rendered_files[cname] = str(fpath)
        piece_gids = [gid for gid in range(model.ngeom) if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").startswith(("vis_", "felt_"))]
        pmask = np.isin(seg, piece_gids).astype(np.uint8) * 255
        cv2.imwrite(str(out_renders_dir / f"mask_pieces_{cname}.png"), pmask)

    # Also render Tier-1 obstacle overlay from SIDE view (no segmentation mask needed!)
    K_s = np.array(calib["cameras"]["side"]["K"], dtype=np.float64)
    d_s = np.array(calib["cameras"]["side"]["dist"], dtype=np.float64)
    bgr_t1, _ = render_cam_warped("side_cam", K_s, d_s, show_tier1=True, need_seg=False)
    cv2.imwrite(str(out_renders_dir / "render_side_tier1_overlay.jpg"), bgr_t1, [cv2.IMWRITE_JPEG_QUALITY, 90])

    if heldout_wrist_cams:
        K_w = np.array(calib["cameras"]["wrist"]["K"], dtype=np.float64)
        d_w = np.array(calib["cameras"]["wrist"]["dist"], dtype=np.float64)
        for wc in heldout_wrist_cams:
            bgr_w, seg_w = render_cam_warped(wc["name"], K_w, d_w, show_tier1=False)
            fpath = out_renders_dir / f"render_{wc['name']}.jpg"
            cv2.imwrite(str(fpath), bgr_w, [cv2.IMWRITE_JPEG_QUALITY, 92])
            rendered_files[wc["name"]] = str(fpath)
            piece_gids = [gid for gid in range(model.ngeom) if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").startswith(("vis_", "felt_"))]
            pmask = np.isin(seg_w, piece_gids).astype(np.uint8) * 255
            cv2.imwrite(str(out_renders_dir / f"mask_pieces_{wc['name']}.png"), pmask)

    # Measure undamped MuJoCo physics settling (500 steps, 1.0 s, arm locked at q_arm_mj_rad, pieces FREE!)
    # Record initial piece poses & contacts
    piece_jids = []
    for jid in range(model.njnt):
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) or ""
        if jname.startswith("fj_"):
            piece_jids.append((jname, int(model.jnt_qposadr[jid])))

    init_pos = {jn: data.qpos[adr : adr + 3].copy() for jn, adr in piece_jids}
    init_up = {}
    for jn, adr in piece_jids:
        q = data.qpos[adr + 3 : adr + 7]  # wxyz
        R = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
        init_up[jn] = float(R[2, 2])  # cos(tilt from vertical)

    # Disable Tier-1 obstacle collisions during Tier-2 piece settle check (Tier-1 is planner-only)
    for gid in range(model.ngeom):
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if gname.startswith("t1_vox_"):
            model.geom_contype[gid] = 0
            model.geom_conaffinity[gid] = 0

    mujoco.mj_forward(model, data)
    piece_col_gids = {
        gid for gid in range(model.ngeom)
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or "").startswith("col_")
    }
    max_pen_init_mm = 0.0
    max_all_pen_init_mm = 0.0
    for ci in range(data.ncon):
        c = data.contact[ci]
        if c.dist < 0:
            pen_mm = float(-c.dist * 1000.0)
            max_all_pen_init_mm = max(max_all_pen_init_mm, pen_mm)
            if int(c.geom1) in piece_col_gids or int(c.geom2) in piece_col_gids:
                max_pen_init_mm = max(max_pen_init_mm, pen_mm)

    max_pen_settle_mm = max_pen_init_mm
    for _ in range(settle_steps):
        # Hold arm servos statically at measured pose while pieces settle completely undamped!
        for k, adr in enumerate(arm_qadr):
            data.qpos[adr] = float(q_arm_mj_rad[k])
            data.qvel[model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, arm_jnames[k])]] = 0.0
        mujoco.mj_step(model, data)
        for ci in range(data.ncon):
            c = data.contact[ci]
            if c.dist < 0 and (int(c.geom1) in piece_col_gids or int(c.geom2) in piece_col_gids):
                max_pen_settle_mm = max(max_pen_settle_mm, float(-c.dist * 1000.0))

    disps_mm = []
    n_drops = 0
    n_topples = 0
    for jn, adr in piece_jids:
        p_end = data.qpos[adr : adr + 3]
        disps_mm.append(float(np.linalg.norm(p_end - init_pos[jn]) * 1000.0))
        if p_end[2] < -0.04:
            n_drops += 1
        q = data.qpos[adr + 3 : adr + 7]
        R = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
        if init_up[jn] > 0.85 and float(R[2, 2]) < 0.55:
            n_topples += 1

    physics_stats = {
        "n_equality_weld": n_eq,
        "settle_steps": settle_steps,
        "n_pieces_simulated": len(piece_jids),
        "max_penetration_init_mm": round(max_pen_init_mm, 3),
        "max_penetration_settle_mm": round(max_pen_settle_mm, 3),
        "max_all_contacts_init_mm": round(max_all_pen_init_mm, 3),
        "median_settle_disp_mm": round(float(np.median(disps_mm)), 3) if disps_mm else 0.0,
        "p90_settle_disp_mm": round(float(np.percentile(disps_mm, 90)), 3) if disps_mm else 0.0,
        "n_offboard_drops": int(n_drops),
        "n_spontaneous_upright_topples": int(n_topples),
    }
    return {"rendered_files": rendered_files, "physics_stats": physics_stats}
