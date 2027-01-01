#!/usr/bin/env python3
"""
Generate 100% synthetic domain-randomized MuJoCo Wegiel Royal 30 scenes (reusing exact
wegiel_royal_30_*@2.1.0 STL meshes and wegiel_stable_poses_v1.json; 0 meshes rebuilt,
0 real bench photos used!) and fine-tune Apache-2.0 RFDETRSegSmall on 4 classes:
  0: white_upright
  1: white_fallen
  2: black_upright
  3: black_fallen
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(os.environ.get("ZK0_GRID_V2_ROOT", Path(__file__).resolve().parents[1]))
ASSETS_REPO = Path(os.environ.get("ZK0_ASSETS_REPO", str(ROOT / "assets_repo")))
ASSETS_DIR = ASSETS_REPO / "assets"
STABLE_POSES_JSON = ASSETS_REPO / "knowledge" / "wegiel_stable_poses_v1.json"
DATASET_DIR = ROOT / "synth_rfdetr_dataset"
MODEL_OUT_DIR = ROOT / "models" / "rfdetr_seg_wegiel_synth"
ART_DIR = Path(os.environ.get("ZK0_GRID_V2_ART_DIR", str(ROOT / "artifacts")))

SQ_M = 0.03010
PIECE_TYPES = ["pawn", "rook", "knight", "bishop", "queen", "king"]
# Approximate base radii (m) for realistic green felt base discs & non-overlap placement
BASE_RADII = {"pawn": 0.0095, "rook": 0.0105, "knight": 0.0105, "bishop": 0.0105, "queen": 0.0115, "king": 0.0120}
PIECE_HEIGHTS = {"pawn": 0.035, "rook": 0.041, "knight": 0.046, "bishop": 0.050, "queen": 0.058, "king": 0.065}
CLASS_NAMES = ["white_upright", "white_fallen", "black_upright", "black_fallen"]


def build_base_synth_xml(n_slots: int = 32) -> str:
    """Build reusable MuJoCo XML with Wegiel board, randomized table, movable camera, and 32 piece slots."""
    mesh_lines = []
    for pt in PIECE_TYPES:
        stl = ASSETS_DIR / f"wegiel_royal_30_{pt}@2.1.0" / "meshes" / "visual" / f"{pt}.stl"
        mesh_lines.append(f'    <mesh name="m_{pt}" file="{stl}" />')

    # Build 8x8 board geoms + burned dark groove grid + border
    board_geoms = []
    board_w = 8 * SQ_M
    border_w = 0.025
    total_w = board_w + 2 * border_w
    # Main wood base slab (top at z = -0.0005)
    board_geoms.append(
        f'    <geom name="board_slab" type="box" pos="0 0 -0.008" size="{total_w*0.5:.4f} {total_w*0.5:.4f} 0.0075" rgba="0.34 0.19 0.10 1" />'
    )
    # Border ring frame
    board_geoms.append(
        f'    <geom name="board_border_top" type="box" pos="0 0 -0.0004" size="{total_w*0.5:.4f} {total_w*0.5:.4f} 0.0004" rgba="0.52 0.36 0.22 1" />'
    )
    # Dark burned grooves background
    board_geoms.append(
        f'    <geom name="board_grooves" type="box" pos="0 0 -0.0002" size="{board_w*0.5 + 0.002:.4f} {board_w*0.5 + 0.002:.4f} 0.00025" rgba="0.06 0.04 0.03 1" />'
    )
    # 64 individual squares (slightly inset to show dark burned grooves!)
    sq_half = SQ_M * 0.465
    for f in range(8):
        for r in range(8):
            cx = (r - 3.5) * SQ_M
            cy = (3.5 - f) * SQ_M
            is_light = ((f + r) % 2) == 1  # verified real Wegiel A1=DARK
            mat_cls = "sq_light" if is_light else "sq_dark"
            rgba = "0.74 0.59 0.42 1" if is_light else "0.21 0.09 0.05 1"
            board_geoms.append(
                f'    <geom name="sq_{f}_{r}" type="box" pos="{cx:.5f} {cy:.5f} 0.0" size="{sq_half:.5f} {sq_half:.5f} 0.0003" rgba="{rgba}" />'
            )

    # 32 piece bodies (mocap=true so we can place & hide them cleanly at 1000 Hz!)
    # Each body has all 6 visual meshes + green felt disc, toggled via geom_rgba alpha/size or one body per piece-type pool!
    # Cleaner & faster: create 32 mocap bodies with exact type distribution (16 pawns, 4 rooks, 4 knights, 4 bishops, 2 queens, 2 kings)!
    slot_types = (
        ["pawn"] * 8 + ["rook"] * 2 + ["knight"] * 2 + ["bishop"] * 2 + ["queen"] + ["king"]
    ) * 2
    slot_colors = ["white"] * 16 + ["black"] * 16

    piece_bodies = []
    for idx, (pt, col) in enumerate(zip(slot_types, slot_colors)):
        rgba = "0.80 0.67 0.49 1" if col == "white" else "0.14 0.08 0.06 1"
        rad = BASE_RADII[pt] * 0.88
        piece_bodies.append(
            f'    <body name="p_{idx:02d}_{col}_{pt}" mocap="true" pos="2.0 2.0 -1.0">\n'
            f'      <geom name="g_{idx:02d}_mesh" type="mesh" mesh="m_{pt}" rgba="{rgba}" contype="0" conaffinity="0" />\n'
            f'      <geom name="g_{idx:02d}_felt" type="cylinder" pos="0 0 0.0006" size="{rad:.4f} 0.0006" rgba="0.10 0.36 0.22 1" contype="0" conaffinity="0" />\n'
            f'    </body>'
        )

    xml = f"""<mujoco model="wegiel_synth_gen">
  <visual>
    <global offwidth="640" offheight="480" />
    <headlight ambient="0.30 0.30 0.30" diffuse="0.50 0.50 0.50" specular="0.15 0.15 0.15" />
  </visual>
  <asset>
{chr(10).join(mesh_lines)}
  </asset>
  <worldbody>
    <light name="l0" pos="0.1 0.1 0.8" dir="-0.1 -0.1 -1" diffuse="0.7 0.7 0.68" specular="0.25 0.25 0.25" castshadow="true" />
    <light name="l1" pos="-0.4 0.3 0.5" dir="0.5 -0.4 -0.7" diffuse="0.35 0.35 0.38" specular="0.1 0.1 0.1" castshadow="false" />
    <camera name="cam" pos="0 0 0.6" quat="1 0 0 0" fovy="52" />
    <geom name="table" type="box" pos="0 0 -0.025" size="0.80 0.60 0.010" rgba="0.06 0.06 0.07 1" />
    <geom name="floor" type="plane" pos="0 0 -0.40" size="2 2 0.1" rgba="0.22 0.25 0.30 1" />
{chr(10).join(board_geoms)}
{chr(10).join(piece_bodies)}
  </worldbody>
</mujoco>
"""
    return xml


def mask_to_coco_polygons(bin_mask: np.ndarray) -> tuple[list[list[float]], list[float], float]:
    """Convert binary uint8 mask to COCO polygon segmentation, [x,y,w,h] bbox, and area."""
    cnts, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    segs = []
    area = float(bin_mask.sum() > 0)
    if area == 0:
        return [], [0, 0, 0, 0], 0.0
    ys, xs = np.where(bin_mask > 0)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    bbox = [float(x0), float(y0), float(x1 - x0 + 1), float(y1 - y0 + 1)]
    area = float(len(xs))
    for c in cnts:
        if cv2.contourArea(c) < 12.0:
            continue
        eps = 0.008 * cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        if len(approx) >= 3:
            segs.append(approx.astype(float).ravel().tolist())
    return segs, bbox, area


def generate_dataset(n_train: int = 240, n_val: int = 40, seed: int = 42):
    rng = np.random.default_rng(seed)
    random.seed(seed)
    with open(STABLE_POSES_JSON) as f:
        stable = json.load(f)["pieces"]

    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)
    for split in ["train", "valid", "test"]:
        (DATASET_DIR / split).mkdir(parents=True, exist_ok=True)

    xml_str = build_base_synth_xml()
    model = mujoco.MjModel.from_xml_string(xml_str)
    data = mujoco.MjData(model)
    W, H = 640, 480
    renderer = mujoco.Renderer(model, height=H, width=W)

    # Index piece mocap slots and geom IDs
    slot_types = (["pawn"] * 8 + ["rook"] * 2 + ["knight"] * 2 + ["bishop"] * 2 + ["queen"] + ["king"]) * 2
    slot_colors = ["white"] * 16 + ["black"] * 16
    slots = []
    for idx, (pt, col) in enumerate(zip(slot_types, slot_colors)):
        bname = f"p_{idx:02d}_{col}_{pt}"
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
        mid = model.body_mocapid[bid]
        g_mesh = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"g_{idx:02d}_mesh")
        g_felt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"g_{idx:02d}_felt")
        slots.append({"idx": idx, "type": pt, "color": col, "bid": bid, "mid": mid, "g_mesh": g_mesh, "g_felt": g_felt})

    light_sq_gids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"sq_{f}_{r}") for f in range(8) for r in range(8) if ((f + r) % 2) == 1]
    dark_sq_gids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"sq_{f}_{r}") for f in range(8) for r in range(8) if ((f + r) % 2) == 0]
    table_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table")
    border_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "board_border_top")

    categories = [{"id": i, "name": n, "supercategory": "chess_piece"} for i, n in enumerate(CLASS_NAMES)]

    def render_split(split_name: str, count: int, start_img_id: int) -> tuple[dict, list[np.ndarray]]:
        coco = {"info": {"description": "Wegiel Royal 30 Synthetic MuJoCo"}, "categories": categories, "images": [], "annotations": []}
        ann_id = start_img_id * 100 + 1
        previews = []

        for i in range(count):
            img_id = start_img_id + i
            # Domain randomize colors (realistic Wegiel wood + lighting variation!)
            light_rgb = np.clip(np.array([0.74, 0.59, 0.42]) + rng.uniform(-0.14, 0.14, 3), 0.35, 0.95)
            dark_rgb = np.clip(np.array([0.20, 0.09, 0.05]) + rng.uniform(-0.07, 0.09, 3), 0.04, 0.42)
            for gid in light_sq_gids:
                model.geom_rgba[gid, :3] = np.clip(light_rgb + rng.uniform(-0.02, 0.02, 3), 0.2, 0.98)
            for gid in dark_sq_gids:
                model.geom_rgba[gid, :3] = np.clip(dark_rgb + rng.uniform(-0.015, 0.015, 3), 0.02, 0.45)
            model.geom_rgba[table_gid, :3] = np.clip(np.array([0.06, 0.06, 0.07]) + rng.uniform(-0.03, 0.08, 3), 0.01, 0.25)
            model.geom_rgba[border_gid, :3] = np.clip(np.array([0.50, 0.35, 0.21]) + rng.uniform(-0.10, 0.10, 3), 0.15, 0.80)

            white_piece_rgb = np.clip(np.array([0.82, 0.70, 0.52]) + rng.uniform(-0.12, 0.12, 3), 0.45, 0.96)
            black_piece_rgb = np.clip(np.array([0.12, 0.07, 0.05]) + rng.uniform(-0.06, 0.08, 3), 0.02, 0.30)

            # Randomize lights
            model.light_pos[0] = np.array([rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), rng.uniform(0.5, 1.2)])
            model.light_diffuse[0] = rng.uniform(0.45, 0.95) * np.clip(np.array([1.0, 0.98, 0.95]) + rng.uniform(-0.12, 0.12, 3), 0.6, 1.2)
            model.light_pos[1] = np.array([rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), rng.uniform(0.3, 0.9)])
            model.light_diffuse[1] = rng.uniform(0.15, 0.55) * np.ones(3)

            # Hide all pieces first
            for s in slots:
                data.mocap_pos[s["mid"]] = np.array([3.0, 3.0, -2.0])
                data.mocap_quat[s["mid"]] = np.array([1.0, 0.0, 0.0, 0.0])

            # Pick random number of active pieces (14..32) and random fallen fraction (20%..65%)
            n_active = int(rng.integers(14, 33))
            fallen_prob = float(rng.uniform(0.20, 0.65))
            active_slots = random.sample(slots, n_active)
            placed_xy = []
            active_meta = {}

            for s in active_slots:
                is_fallen = bool(rng.random() < fallen_prob)
                pt = s["type"]
                st_entry = stable[pt]["fallen" if is_fallen else "upright"]
                # Sample position: 92% on board, 8% off-board apron
                for _attempt in range(35):
                    if rng.random() < 0.92:
                        px = float(rng.uniform(-3.8 * SQ_M, 3.8 * SQ_M))
                        py = float(rng.uniform(-3.8 * SQ_M, 3.8 * SQ_M))
                        z_surf = 0.0
                    else:
                        side_sel = int(rng.integers(0, 4))
                        if side_sel == 0:
                            px, py = float(rng.uniform(4.4 * SQ_M, 5.4 * SQ_M)), float(rng.uniform(-3.8 * SQ_M, 3.8 * SQ_M))
                        elif side_sel == 1:
                            px, py = float(rng.uniform(-5.4 * SQ_M, -4.4 * SQ_M)), float(rng.uniform(-3.8 * SQ_M, 3.8 * SQ_M))
                        elif side_sel == 2:
                            px, py = float(rng.uniform(-3.8 * SQ_M, 3.8 * SQ_M)), float(rng.uniform(4.4 * SQ_M, 5.4 * SQ_M))
                        else:
                            px, py = float(rng.uniform(-3.8 * SQ_M, 3.8 * SQ_M)), float(rng.uniform(-5.4 * SQ_M, -4.4 * SQ_M))
                        z_surf = -0.0155
                    # Allow realistic tight clusters while preventing exact overlap
                    min_sep = 0.022 if not is_fallen else 0.028
                    if all(math.hypot(px - ox, py - oy) >= min_sep for ox, oy in placed_xy):
                        placed_xy.append((px, py))
                        break
                else:
                    continue

                yaw = float(rng.uniform(0.0, 2.0 * math.pi))
                q_base = st_entry["quat_wxyz"]  # w,x,y,z
                R_base = Rotation.from_quat([q_base[1], q_base[2], q_base[3], q_base[0]])
                R_tot = Rotation.from_euler("z", yaw) * R_base
                q_xyzw = R_tot.as_quat()
                data.mocap_pos[s["mid"]] = np.array([px, py, z_surf + float(st_entry["z_above_board_m"])])
                data.mocap_quat[s["mid"]] = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]])

                p_rgb = white_piece_rgb if s["color"] == "white" else black_piece_rgb
                model.geom_rgba[s["g_mesh"], :3] = np.clip(p_rgb + rng.uniform(-0.025, 0.025, 3), 0.02, 0.98)
                cat_id = (0 if s["color"] == "white" else 2) + (1 if is_fallen else 0)
                active_meta[s["g_mesh"]] = (s["idx"], cat_id)
                active_meta[s["g_felt"]] = (s["idx"], cat_id)

            # Sample camera viewpoint spanning TOP, SIDE, and close-up WRIST regimes!
            mode = float(rng.random())
            if mode < 0.42:
                # TOP-like overhead
                cx, cy = float(rng.uniform(-0.07, 0.07)), float(rng.uniform(-0.07, 0.07))
                cz = float(rng.uniform(0.36, 0.56))
                target = np.array([float(rng.uniform(-0.03, 0.03)), float(rng.uniform(-0.03, 0.03)), 0.0])
                cam_pos = np.array([cx, cy, cz])
                roll = float(rng.uniform(-0.25, 0.25)) + float(rng.choice([0.0, math.pi * 0.5, math.pi, -math.pi * 0.5]))
                fovy = float(rng.uniform(44.0, 56.0))
            elif mode < 0.76:
                # SIDE-like oblique
                az = float(rng.uniform(0.0, 2.0 * math.pi))
                elev = float(rng.uniform(math.radians(22), math.radians(52)))
                dist = float(rng.uniform(0.36, 0.62))
                target = np.array([float(rng.uniform(-0.04, 0.04)), float(rng.uniform(-0.04, 0.04)), 0.015])
                cam_pos = target + dist * np.array([math.cos(elev) * math.cos(az), math.cos(elev) * math.sin(az), math.sin(elev)])
                roll = float(rng.uniform(-0.12, 0.12))
                fovy = float(rng.uniform(42.0, 58.0))
            else:
                # WRIST-like close-up + strong roll
                az = float(rng.uniform(0.0, 2.0 * math.pi))
                elev = float(rng.uniform(math.radians(38), math.radians(82)))
                dist = float(rng.uniform(0.18, 0.34))
                target = np.array([float(rng.uniform(-0.09, 0.09)), float(rng.uniform(-0.09, 0.09)), 0.01])
                cam_pos = target + dist * np.array([math.cos(elev) * math.cos(az), math.cos(elev) * math.sin(az), math.sin(elev)])
                roll = float(rng.uniform(-1.1, 1.1))
                fovy = float(rng.uniform(48.0, 66.0))

            # Construct camera rotation (MuJoCo camera looks along -Z, +Y up, +X right)
            fwd = target - cam_pos
            fwd /= (np.linalg.norm(fwd) + 1e-9)
            z_cam = -fwd
            up_ref = np.array([0.0, 0.0, 1.0])
            if abs(np.dot(z_cam, up_ref)) > 0.98:
                up_ref = np.array([0.0, 1.0, 0.0])
            x_cam = np.cross(up_ref, z_cam)
            x_cam /= (np.linalg.norm(x_cam) + 1e-9)
            y_cam = np.cross(z_cam, x_cam)
            R_cam = np.column_stack([x_cam, y_cam, z_cam])
            R_cam = R_cam @ Rotation.from_euler("z", roll).as_matrix()
            q_cam = Rotation.from_matrix(R_cam).as_quat()
            model.cam_pos[0] = cam_pos
            model.cam_quat[0] = np.array([q_cam[3], q_cam[0], q_cam[1], q_cam[2]])
            model.cam_fovy[0] = fovy

            mujoco.mj_forward(model, data)

            # Render RGB
            renderer.disable_segmentation_rendering()
            renderer.update_scene(data, camera=0)
            rgb = renderer.render()

            # Photometric domain randomization (exposure, contrast, shadow gradient, noise, JPEG)
            img_f = rgb.astype(np.float32) / 255.0
            # Optional directional lighting gradient
            if rng.random() < 0.7:
                gx = np.linspace(rng.uniform(0.75, 1.15), rng.uniform(0.75, 1.15), W, dtype=np.float32)[None, :, None]
                gy = np.linspace(rng.uniform(0.80, 1.12), rng.uniform(0.80, 1.12), H, dtype=np.float32)[:, None, None]
                img_f = img_f * gx * gy
            gamma = float(rng.uniform(0.68, 1.45))
            img_f = np.power(np.clip(img_f, 0.0, 1.0), gamma)
            tint = rng.uniform(0.90, 1.10, size=(1, 1, 3)).astype(np.float32)
            img_f = np.clip(img_f * tint, 0.0, 1.0)
            if rng.random() < 0.45:
                img_f = cv2.GaussianBlur(img_f, (3, 3), float(rng.uniform(0.3, 0.9)))
            noise = rng.normal(0.0, float(rng.uniform(0.005, 0.025)), img_f.shape).astype(np.float32)
            img_u8 = np.clip((img_f + noise) * 255.0, 0, 255).astype(np.uint8)
            bgr = cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR)

            # Render exact per-geom segmentation mask
            renderer.enable_segmentation_rendering()
            renderer.update_scene(data, camera=0)
            seg = renderer.render()  # seg[:,:,0] is geom id when seg[:,:,1] == mjOBJ_GEOM
            renderer.disable_segmentation_rendering()
            seg_id = seg[:, :, 0]

            fname = f"{split_name}_{img_id:05d}.jpg"
            fpath = DATASET_DIR / split_name / fname
            cv2.imwrite(str(fpath), bgr, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(72, 95))])

            coco["images"].append({"id": img_id, "file_name": fname, "width": W, "height": H})

            # Group geom IDs by piece slot index (combining mesh + green felt disc!)
            slot_to_cat = {}
            slot_to_gids = {}
            for gid, (s_idx, cat_id) in active_meta.items():
                slot_to_cat[s_idx] = cat_id
                slot_to_gids.setdefault(s_idx, []).append(gid)

            vis_im = bgr.copy() if len(previews) < 4 else None
            colors_vis = [(0, 255, 0), (0, 255, 255), (255, 100, 0), (255, 0, 255)]
            for s_idx, gids in slot_to_gids.items():
                m = np.isin(seg_id, gids).astype(np.uint8) * 255
                if int((m > 0).sum()) < 45:  # skip tiny occluded fragments
                    continue
                segs, bbox, area = mask_to_coco_polygons(m)
                if not segs or bbox[2] < 5 or bbox[3] < 5:
                    continue
                cat_id = slot_to_cat[s_idx]
                coco["annotations"].append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cat_id,
                    "segmentation": segs,
                    "area": area,
                    "bbox": bbox,
                    "iscrowd": 0,
                })
                ann_id += 1
                if vis_im is not None:
                    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(vis_im, cnts, -1, colors_vis[cat_id], 2)
                    cv2.putText(vis_im, CLASS_NAMES[cat_id][:7], (int(bbox[0]), max(14, int(bbox[1]) - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, colors_vis[cat_id], 1)

            if vis_im is not None:
                previews.append(vis_im)

        with open(DATASET_DIR / split_name / "_annotations.coco.json", "w") as f:
            json.dump(coco, f)
        print(f"[SYNTH] Generated {split_name}: {len(coco['images'])} images, {len(coco['annotations'])} piece instances")
        return coco, previews

    t0 = time.time()
    _, prev_tr = render_split("train", n_train, 1)
    _, _ = render_split("valid", n_val, 10001)
    # Mirror valid into test so RF-DETR COCO loader finds test/_annotations.coco.json cleanly
    shutil.copytree(DATASET_DIR / "valid", DATASET_DIR / "test", dirs_exist_ok=True)
    if len(prev_tr) >= 4:
        ART_DIR.mkdir(parents=True, exist_ok=True)
        grid = np.vstack([np.hstack([prev_tr[0], prev_tr[1]]), np.hstack([prev_tr[2], prev_tr[3]])])
        cv2.imwrite(str(ART_DIR / "synth_rfdetr_samples.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"[SYNTH] Dataset ready in {time.time() - t0:.1f}s -> {DATASET_DIR}")


def train_model(epochs: int = 12):
    # Bypass Triton gcc compilation in torch_linear_assignment using exact SciPy Hungarian solver
    import torch
    from scipy.optimize import linear_sum_assignment
    import rfdetr.models._assignment as _rf_asgn

    def _scipy_solve_to_indices(stacked: torch.Tensor):
        arr = stacked.detach().float().cpu().numpy()
        rows_l, cols_l = [], []
        for b in range(arr.shape[0]):
            r, c = linear_sum_assignment(arr[b])
            rows_l.append(torch.as_tensor(r, dtype=torch.int64, device="cpu"))
            cols_l.append(torch.as_tensor(c, dtype=torch.int64, device="cpu"))
        return torch.stack(rows_l, dim=0), torch.stack(cols_l, dim=0)

    _rf_asgn._solve_to_indices = _scipy_solve_to_indices

    from rfdetr import RFDETRSegSmall

    MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model = RFDETRSegSmall()
    model.train(
        dataset_dir=str(DATASET_DIR),
        output_dir=str(MODEL_OUT_DIR),
        epochs=epochs,
        batch_size=8,
        grad_accum_steps=2,
        lr=2e-4,
        lr_encoder=5e-5,
        num_workers=4,
        use_ema=True,
        run_test=False,
        checkpoint_interval=6,
        seed=42,
        progress_bar=False,
        compact_train_metrics=True,
    )
    print(f"[RF-DETR-Seg-Small] Training complete in {time.time() - t0:.1f}s -> {MODEL_OUT_DIR}")


if __name__ == "__main__":
    generate_dataset(n_train=240, n_val=40, seed=42)
    train_model(epochs=12)
