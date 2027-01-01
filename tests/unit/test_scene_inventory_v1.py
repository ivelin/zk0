"""Unit tests for zk0-scene-inventory-v1 (v1.2) fail-closed validator and DT-2026-12-31-011 gates."""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
GRID_SCRIPTS = REPO_ROOT / "sim" / "real2sim_grid_v2" / "scripts"
sys.path.insert(0, str(GRID_SCRIPTS))

import priors_and_tiers_gate as ptg  # noqa: E402
import validate_scene_inventory as vsi  # noqa: E402


def _h(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


def _valid_inventory() -> dict[str, Any]:
    return {
        "schema": "zk0-scene-inventory-v1",
        "scene_id": "so101-test-workbench",
        "inventory_revision": 1,
        "updated_utc": "2027-01-01T07:00:00Z",
        "parity_label": "SO-101 only, TX-101 parity owed",
        "workspace_bounds_m": {
            "x_min": -0.3, "x_max": 0.3,
            "y_min": -0.3, "y_max": 0.3,
            "z_min": -0.04, "z_max": 0.4,
        },
        "reach_envelope_guard": {
            "robot_mjcf_sha256": _h("so101_bare"),
            "joint_limits_source": "verified_hw_stops",
            "joint_margin_deg": 2.0,
            "max_payload_radius_m": 0.045,
            "base_anchored": True,
            "base_slip_margin_m": 0.010,
            "calib_pos_margin_m": 0.015,
            "flex_overshoot_margin_m": 0.015,
            "tier_c_floor_margin_m": 0.050,
            "tier_c_hysteresis_m": 0.030,
            "envelope_spec_kind": "all_link_swept_capsule_grid",
        },
        "frame_split_lock": {
            "onboarding_frame_sha256s": [_h("onboard_0")],
            "prior_derivation_frame_sha256s": [_h("prior_0")],
            "sealed_eval_frame_sha256s": [_h("sealed_eval_0")],
            "eval_frames_read_blocked_in_train": True,
        },
        "knowledge_cache_policy": {
            "allow_live_network_in_ooda": False,
            "tier1_mirror_id": "robokb-local-mirror-v1",
            "tier1_mirror_sha256": _h("mirror_v1"),
            "default_ttl_seconds": 2592000,
            "max_tier3_lookups_per_batch": 10,
            "max_tier3_cost_usd_per_batch": 1.0,
        },
        "prior_policy": {
            "priors_mode": "ON_BOUNDED",
            "max_hop_depth": 1,
            "min_anchor_conf_calibrated": 0.95,
            "min_non_grazing_views": 2,
            "min_view_llr_nats": 1.5,
            "min_sum_llr_nats": 4.6,
            "min_local_delta_iou": 0.05,
            "max_log_odds_boost_nats": 1.5,
            "ood_escape_enabled": True,
            "apply_train_prior_debias": True,
        },
        "co_occurrence_priors": [
            {
                "edge_id": "mug_to_coaster_v1",
                "anchor_object_id": "coffee_mug_white",
                "expected_object_id": "ceramic_coaster_slate",
                "p_given_anchor": 0.78,
                "p_basis": "oss_kb_frequency",
                "scope": "catalog_portable",
                "spatial_relation": {
                    "kind": "on_top_of",
                    "frame": "anchor_local",
                    "radius_m": 0.06,
                    "offset_xyz_m": [0.0, 0.0, -0.05],
                    "z_band_m": [0.0, 0.02],
                },
                "cardinality_hint": {
                    "min_legal": 0,
                    "mode_full_set": 1,
                    "max_legal": 1,
                    "partial_set_allowed": True,
                    "hard_upper_bound": False,
                },
                "evidence_required": True,
                "provenance": [
                    {
                        "source_type": "co_occurrence_prior",
                        "source_tier": 1,
                        "ref": "robokb://priors/mug_coaster_v1",
                        "retrieved_utc": "2027-01-01T07:00:00Z",
                    }
                ],
            }
        ],
        "adapter_binding": {
            "adapter_id": "so101-test-workbench-v0",
            "base_backbone": "LibreYOLO26m-seg+DINOv2-small-frozen",
            "backbone_family": "libreyolo26+dinov2",
            "s8_ref_family": "grounding_dino+sam2.1",
            "backbone_license_spdx": "Apache-2.0",
            "adapter_kind": "full_ft_scene_specialist",
            "trained_on_inventory_revision": 1,
            "n_real_frames_in_train": 0,
            "merge_mode": "full_weights",
            "scene_switch_ms": 220.0,
            "warm_inference_overhead_ms": 0.0,
            "peak_vram_mb": 680.0,
            "status": "trained_self_check",
        },
        "retrain_policy": {
            "min_geom_tier_for_train": "G2_VERIFIED",
            "min_rc_iou_for_train": 0.65,
            "scale_agreement_max_pct": 5.0,
            "scale_agreement_floor_mm": 3.0,
            "bulk_density_min_g_cm3": 0.05,
            "bulk_density_max_g_cm3": 22.0,
            "rebuild_from_frozen_base": True,
            "replay_full_inventory_on_update": True,
            "include_unlabeled_distractors": True,
            "unknown_rigid_hull_inflation_mm": 5.0,
            "tier_b_allowed_in_positive_train": False,
            "tier_c_excluded_from_contact_and_train": True,
            "tier_b_default_margin_mm": 8.0,
            "residual_stop_scope": "tier_a_only",
            "plateau_cycles_max": 2,
            "residual_stop_delta_iou": 0.01,
            "residual_stop_max_unmodeled_area_frac": 0.02,
        },
        "objects": [
            {
                "object_id": "coffee_mug_white",
                "semantic_class": "mug",
                "role": "manipulable_rigid",
                "status": "confirmed",
                "task_fidelity_policy": {
                    "default_tier": "F_A_INTERACTION",
                    "tier_floor": "F_A_INTERACTION",
                    "tier_role_tag": "manipulated_target",
                    "no_contact_authorized": False,
                    "topple_risk": False,
                    "optical_hazard": "none",
                    "inside_reach_envelope": True,
                    "collision_proxy": {
                        "proxy_kind": "none",
                        "margin_mm_anisotropic": {"xy_near": 0.0, "ray_occluded": 0.0, "z_up": 0.0, "z_down": 0},
                        "max_volume_inflation_ratio": 1.0,
                    },
                },
                "instance_bounds": {"min": 0, "max": 2, "observed_last": 1},
                "asset": {
                    "asset_index_id": "coffee_mug_white@1.0.0",
                    "mesh_source": "mjcf_primitive",
                    "stl_headers_scrubbed": True,
                    "license_spdx": "Apache-2.0",
                },
                "geometry": {
                    "bbox_m": [0.082, 0.082, 0.095],
                    "scale_xyz": [1.0, 1.0, 1.0],
                    "origin_convention": "geometric_centroid",
                    "scale_check_2source_passed": True,
                    "rc_iou_unoccluded": 0.85,
                },
                "physics": {
                    "mass_kg": 0.31,
                    "mass_interval_kg": [0.25, 0.36],
                    "friction_slide_spin_roll": [0.6, 0.01, 0.001],
                    "mu_interval": [0.45, 0.75],
                    "restitution": 0.1,
                    "material_class": "ceramic",
                    "bulk_density_g_cm3": 2.4,
                    "physics_verified_by_replay": True,
                },
                "confidence": {
                    "identity": 0.98, "geometry": 0.97, "physics": 0.92, "overall": 0.96,
                    "geom_tier": "G2_VERIFIED", "physics_tier": "P2_OBSERVED",
                    "certification_tier": "T2_VERIFIED", "eligible_for_adapter_train": True,
                },
                "provenance": [
                    {"source_type": "detection", "source_tier": 0, "ref": "scene://mug_01", "retrieved_utc": "2027-01-01T07:00:00Z"}
                ],
                "last_verified_utc": "2027-01-01T07:00:00Z",
            },
            {
                "object_id": "ceramic_coaster_slate",
                "semantic_class": "coaster",
                "role": "static_fixture",
                "status": "confirmed",
                "task_fidelity_policy": {
                    "default_tier": "F_A_INTERACTION",
                    "tier_floor": "F_A_INTERACTION",
                    "tier_role_tag": "support_surface",
                    "no_contact_authorized": False,
                    "topple_risk": False,
                    "optical_hazard": "none",
                    "inside_reach_envelope": True,
                    "collision_proxy": {
                        "proxy_kind": "none",
                        "margin_mm_anisotropic": {"xy_near": 0.0, "ray_occluded": 0.0, "z_up": 0.0, "z_down": 0},
                        "max_volume_inflation_ratio": 1.0,
                    },
                },
                "instance_bounds": {"min": 0, "max": 2, "observed_last": 1},
                "asset": {
                    "asset_index_id": "ceramic_coaster_slate@1.0.0",
                    "mesh_source": "mjcf_primitive",
                    "stl_headers_scrubbed": True,
                    "license_spdx": "Apache-2.0",
                },
                "geometry": {
                    "bbox_m": [0.096, 0.096, 0.008],
                    "scale_xyz": [1.0, 1.0, 1.0],
                    "origin_convention": "geometric_centroid",
                    "scale_check_2source_passed": True,
                    "rc_iou_unoccluded": 0.80,
                },
                "physics": {
                    "mass_kg": 0.115,
                    "mass_interval_kg": [0.09, 0.14],
                    "friction_slide_spin_roll": [0.6, 0.01, 0.001],
                    "mu_interval": [0.45, 0.75],
                    "restitution": 0.1,
                    "material_class": "slate",
                    "bulk_density_g_cm3": 2.6,
                    "physics_verified_by_replay": True,
                },
                "confidence": {
                    "identity": 0.97, "geometry": 0.96, "physics": 0.90, "overall": 0.94,
                    "geom_tier": "G2_VERIFIED", "physics_tier": "P2_OBSERVED",
                    "certification_tier": "T2_VERIFIED", "eligible_for_adapter_train": True,
                },
                "provenance": [
                    {"source_type": "detection", "source_tier": 0, "ref": "scene://coaster_01", "retrieved_utc": "2027-01-01T07:00:00Z"}
                ],
                "last_verified_utc": "2027-01-01T07:00:00Z",
            },
            {
                "object_id": "tall_marker_cup",
                "semantic_class": "container",
                "role": "container",
                "status": "provisional",
                "task_fidelity_policy": {
                    "default_tier": "F_B_COLLISION_ONLY",
                    "tier_floor": "F_B_COLLISION_ONLY",
                    "tier_role_tag": "collision_only_movable",
                    "no_contact_authorized": True,
                    "topple_risk": True,
                    "optical_hazard": "none",
                    "inside_reach_envelope": True,
                    "collision_proxy": {
                        "proxy_kind": "multi_view_visual_hull",
                        "margin_mm_anisotropic": {"xy_near": 25.0, "ray_occluded": 25.0, "z_up": 15.0, "z_down": 0},
                        "max_volume_inflation_ratio": 2.5,
                    },
                },
                "instance_bounds": {"min": 0, "max": 2, "observed_last": 1},
                "asset": {
                    "asset_index_id": None,
                    "mesh_source": "mjcf_primitive",
                    "stl_headers_scrubbed": True,
                    "license_spdx": "Apache-2.0",
                },
                "geometry": {
                    "bbox_m": [0.068, 0.068, 0.115],
                    "scale_xyz": [1.0, 1.0, 1.0],
                    "origin_convention": "geometric_centroid",
                    "scale_check_2source_passed": True,
                    "rc_iou_unoccluded": 0.72,
                    "hull_inflation_mm": 25.0,
                },
                "physics": {
                    "mass_kg": 0.21,
                    "mass_interval_kg": [0.15, 0.28],
                    "friction_slide_spin_roll": [0.6, 0.01, 0.001],
                    "mu_interval": [0.45, 0.75],
                    "restitution": 0.1,
                    "material_class": "aluminum",
                    "bulk_density_g_cm3": 0.50,
                    "physics_verified_by_replay": False,
                },
                "confidence": {
                    "identity": 0.85, "geometry": 0.82, "physics": 0.65, "overall": 0.77,
                    "geom_tier": "G1_PROVISIONAL", "physics_tier": "P1_PRIOR",
                    "certification_tier": "T1_PROVISIONAL", "eligible_for_adapter_train": False,
                },
                "provenance": [
                    {"source_type": "detection", "source_tier": 0, "ref": "scene://cup_01", "retrieved_utc": "2027-01-01T07:00:00Z"}
                ],
                "last_verified_utc": "2027-01-01T07:00:00Z",
            },
        ],
    }


def _check(tmp_path: Path, data: dict[str, Any]) -> list[str]:
    p = tmp_path / "inv.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    return vsi.validate_inventory(p)


def test_valid_inventory_v12_passes(tmp_path: Path) -> None:
    assert _check(tmp_path, _valid_inventory()) == []


def test_fail_closed_eval_frame_overlap(tmp_path: Path) -> None:
    inv = _valid_inventory()
    inv["frame_split_lock"]["onboarding_frame_sha256s"].append(_h("sealed_eval_0"))
    errs = _check(tmp_path, inv)
    assert any("LEAKAGE" in e for e in errs)


def test_fail_closed_prior_frame_overlap(tmp_path: Path) -> None:
    inv = _valid_inventory()
    inv["frame_split_lock"]["prior_derivation_frame_sha256s"].append(_h("sealed_eval_0"))
    errs = _check(tmp_path, inv)
    assert any("LEAKAGE" in e for e in errs)


def test_fail_closed_circular_s8_backbone(tmp_path: Path) -> None:
    inv = _valid_inventory()
    inv["adapter_binding"]["backbone_family"] = "sam2.1+dinov2"
    errs = _check(tmp_path, inv)
    assert any("CIRCULAR_S8" in e for e in errs)


def test_fail_closed_synth_manifest_real_frame_leak(tmp_path: Path) -> None:
    m = tmp_path / "synth_manifest.json"
    m.write_text(json.dumps({"n_real_frames": 2}), encoding="utf-8")
    inv = _valid_inventory()
    inv["adapter_binding"]["synth_dataset_manifest"] = str(m)
    errs = _check(tmp_path, inv)
    assert any("n_real_frames=2" in e for e in errs)


def test_fail_closed_unphysical_volume_density_unit_flip(tmp_path: Path) -> None:
    inv = _valid_inventory()
    inv["objects"][0]["physics"]["mass_kg"] = 310.0  # grams accidentally entered as kg!
    inv["objects"][0]["physics"]["mass_interval_kg"] = [250.0, 360.0]
    errs = _check(tmp_path, inv)
    assert any("computed mass/bbox_vol density" in e for e in errs)


def test_fail_closed_prior_only_confirmation_blocked(tmp_path: Path) -> None:
    inv = _valid_inventory()
    inv["objects"][1]["provenance"] = [
        {"source_type": "co_occurrence_prior", "source_tier": 1, "ref": "robokb://priors/only", "retrieved_utc": "2027-01-01T07:00:00Z"}
    ]
    errs = _check(tmp_path, inv)
    assert any("PRIOR_HALLUCINATION_BLOCK" in e for e in errs)


def test_fail_closed_tier_b_under_margin_for_topple_risk(tmp_path: Path) -> None:
    inv = _valid_inventory()
    inv["objects"][2]["task_fidelity_policy"]["collision_proxy"]["margin_mm_anisotropic"]["xy_near"] = 8.0
    errs = _check(tmp_path, inv)
    assert any("TIER_B_UNDER_MARGIN" in e for e in errs)


def test_fail_closed_tier_c_inside_reach_rejected(tmp_path: Path) -> None:
    inv = _valid_inventory()
    inv["objects"][2]["role"] = "static_fixture"
    inv["objects"][2]["task_fidelity_policy"]["default_tier"] = "F_C_BACKGROUND"
    inv["objects"][2]["task_fidelity_policy"]["tier_floor"] = "F_C_BACKGROUND"
    inv["objects"][2]["task_fidelity_policy"]["inside_reach_envelope"] = True
    errs = _check(tmp_path, inv)
    assert any("TIER_C_REACH_HAZARD" in e for e in errs)


def test_fail_closed_prior_graph_cycle_rejected(tmp_path: Path) -> None:
    inv = _valid_inventory()
    rev = copy.deepcopy(inv["co_occurrence_priors"][0])
    rev["edge_id"] = "coaster_to_mug_cycle"
    rev["anchor_object_id"] = "ceramic_coaster_slate"
    rev["expected_object_id"] = "coffee_mug_white"
    inv["co_occurrence_priors"].append(rev)
    errs = _check(tmp_path, inv)
    assert any("PRIOR_GRAPH_CYCLE" in e for e in errs)


def test_fail_closed_raw_image_in_provenance(tmp_path: Path) -> None:
    inv = _valid_inventory()
    inv["objects"][0]["provenance"][0]["ref"] = "captures/static_top.jpg"
    errs = _check(tmp_path, inv)
    assert any("raw image path" in e for e in errs)


def test_ev_gate_7_traps_and_naive_nonvacuity() -> None:
    w_reach = {"arm_base_pos_m": [0.0, 0.0, 0.0], "r_w_reach_dilated_m": 0.574}

    # 1. missing_subset
    c1 = ptg.ev_gate_decide([0.1, 0.2], 0.0, 0.5, 0.99, {"bolt": 0.2}, "bolt", 1.3, 0.1, 0.05, 0.40, False, "ON_BOUNDED")
    c2 = ptg.ev_gate_decide([0.1, 0.2], 0.0, 0.5, 0.99, {"bolt": 0.2}, "bolt", 1.3, 0.1, 0.05, 0.40, False, "ON_NAIVE")
    assert (not c1["inserted"]) and c1["state"] == "observed_empty"
    assert c2["inserted"]  # non-vacuity

    # 2. missing_in_shadow (flat z=1.8mm < 6mm)
    c1 = ptg.ev_gate_decide([2.1, 1.9], 0.06, 1.8, 0.99, {"bolt": 0.9}, "bolt", 1.3, 0.1, 0.05, 0.65, False, "ON_BOUNDED")
    c2 = ptg.ev_gate_decide([2.1, 1.9], 0.06, 1.8, 0.99, {"bolt": 0.9}, "bolt", 1.3, 0.1, 0.05, 0.65, False, "ON_NAIVE")
    assert (not c1["inserted"]) and c1["state"] == "observed_empty"
    assert c2["inserted"]

    # 3. ood_occupant -> UNKNOWN_RIGID
    c1 = ptg.ev_gate_decide([3.5, 3.2], 0.14, 24.0, 0.99, {"bolt": 0.3}, "bolt", 1.3, 0.1, 0.42, 0.51, False, "ON_BOUNDED")
    c2 = ptg.ev_gate_decide([3.5, 3.2], 0.14, 24.0, 0.99, {"bolt": 0.3}, "bolt", 1.3, 0.1, 0.42, 0.51, False, "ON_NAIVE")
    assert c1["inserted"] and c1["pred_class"] == "UNKNOWN_RIGID"
    assert c2["pred_class"] == "bolt"

    # 4. wrong_anchor_spoof (anchor conf 0.72 < 0.95 -> prior disabled -> falls back to OFF bar)
    c1 = ptg.ev_gate_decide([2.5, 2.4], 0.08, 22.0, 0.72, {"bolt": 0.8}, "bolt", 1.3, 0.1, 0.04, 0.85, False, "ON_BOUNDED")
    c2 = ptg.ev_gate_decide([2.5, 2.4], 0.08, 22.0, 0.72, {"bolt": 0.8}, "bolt", 1.3, 0.1, 0.04, 0.85, False, "ON_NAIVE")
    assert not c1["inserted"]
    assert c2["inserted"]

    # 5. occluded_honesty
    c1 = ptg.ev_gate_decide([0.0, 0.0], 0.0, 0.0, 0.99, {"bolt": 0.0}, "bolt", 1.3, 0.1, 0.0, 0.0, True, "ON_BOUNDED")
    c2 = ptg.ev_gate_decide([0.0, 0.0], 0.0, 0.0, 0.99, {"bolt": 0.0}, "bolt", 1.3, 0.1, 0.0, 0.0, True, "ON_NAIVE")
    assert (not c1["inserted"]) and c1["state"] == "occluded_unverified"
    assert c2["inserted"]

    # 6. tier_c_intrusion_hazard (tall 0.28m bottle only 0.06m outside W_reach -> can topple in!)
    trap = {"object_id": "tall_bottle", "pos_xyz": [0.694, 0.0, 0.14], "bbox_m": [0.08, 0.08, 0.28]}
    res = ptg.check_tier_c_eligibility(trap, w_reach)
    assert res["d_outer_to_W_reach_m"] > 0.0
    assert not res["eligible_tier_c"]
    assert res["forced_tier"] == "F_B_COLLISION_ONLY"
    assert any("topple_inward_hazard" in r for r in res["reasons"])


def test_tier_b_keepout_asymmetric_bitmask_contract() -> None:
    spec = ptg.tier_b_keepout_bitmask_spec()
    shell = spec["keepout_shell_group4"]
    robot = spec["robot_planner_query"]
    # Shell-vs-shell must NOT collide during mj_step
    assert (shell["contype"] & shell["conaffinity"]) == 0
    # Robot planner query MUST collide with keep-out shell
    assert ((shell["contype"] & robot["conaffinity"]) | (robot["contype"] & shell["conaffinity"])) != 0
