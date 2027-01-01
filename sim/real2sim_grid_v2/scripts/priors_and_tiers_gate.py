#!/usr/bin/env python3
"""
Existence-Firewalled Co-Occurrence Priors (`EvGate`) & Dynamic Task Fidelity Tiers
Reference Gate (`DT-2026-12-31-011`).

Zero external dependencies (stdlib only) so both offline 3T OODA runtimes (`unshare -rn`)
and CI unit suites can enforce identical invariants:
  1. Existence Firewall (`ev_gate_decide`): priors narrow attention inside a calibrated
     1-hop G2 anchor (conf >= 0.95) and break fine identity ties (<= 1.5 nats, Bayes
     debiased), NEVER entering the existence gate (>= 2 non-grazing views LLR >= 1.5,
     sum >= 4.6, delta_iou >= 0.05, 3D height >= 6.0 mm). Unmatched slots emit explicit
     absence states (`observed_empty`, `occluded_unverified`, `evidence_insufficient`);
     open-set occupants route to `UNKNOWN_RIGID` rather than coercing into expected classes.
  2. Deterministic Tier C Kinematic & Topple-Inward Guard (`check_tier_c_eligibility`):
     forbids `F_C_BACKGROUND` if an object lies within dilated all-link `W_reach`, can
     topple inward into `W_reach` (`d_outer <= H_obj`), is a bump-guard anchor, or lies
     in a workspace roll basin.
  3. Asymmetric MuJoCo Tier B Keep-Out Bitmask Contract (`tier_b_keepout_bitmask_spec`):
     enforces `contype=2, conaffinity=0` on Tier B keep-out shells so adjacent shells
     never repel each other during `mj_step` while robot planner query geoms
     (`conaffinity=2`) detect every keep-out shell deterministically.
"""
from __future__ import annotations

import math
from typing import Any


def tier_b_keepout_bitmask_spec() -> dict[str, dict[str, int]]:
    """Canonical MuJoCo collision bitmasks for triple-geometry Tier B obstacles."""
    return {
        "occlusion_hull_group0": {"group": 0, "contype": 0, "conaffinity": 0},
        "nominal_collider_group3": {"group": 3, "contype": 1, "conaffinity": 1},
        "keepout_shell_group4": {"group": 4, "contype": 2, "conaffinity": 0},
        "robot_planner_query": {"contype": 0, "conaffinity": 2},
    }


def check_tier_c_eligibility(
    obj: dict[str, Any], w_reach: dict[str, Any]
) -> dict[str, Any]:
    """Deterministic DT-2026-12-31-011 Tier C reach + topple-inward + roll-basin guard."""
    bx, by = float(w_reach["arm_base_pos_m"][0]), float(w_reach["arm_base_pos_m"][1])
    ox, oy = float(obj["pos_xyz"][0]), float(obj["pos_xyz"][1])
    dx, dy, dz = [float(v) for v in obj["bbox_m"]]
    r_obj = 0.5 * math.hypot(dx, dy)
    dist_center = math.hypot(ox - bx, oy - by)
    d_outer = (dist_center - r_obj) - float(w_reach["r_w_reach_dilated_m"])
    topple_margin_m = d_outer - dz
    is_bump_anchor = bool(obj.get("is_bump_guard_anchor", False))
    in_roll_basin = bool(obj.get("rollable_towards_basin", False))

    reasons: list[str] = []
    if d_outer <= 0.0:
        reasons.append(f"inside_W_reach (d_outer={d_outer * 1000.0:.1f}mm<=0)")
    if topple_margin_m <= 0.0:
        reasons.append(
            f"topple_inward_hazard (d_outer={d_outer * 1000.0:.1f}mm <= H={dz * 1000.0:.1f}mm)"
        )
    if is_bump_anchor:
        reasons.append("bump_guard_anchor_protected")
    if in_roll_basin:
        reasons.append("roll_basin_intrusion_risk")

    eligible_c = len(reasons) == 0
    return {
        "object_id": obj["object_id"],
        "dist_to_base_m": round(dist_center, 4),
        "d_outer_to_W_reach_m": round(d_outer, 4),
        "height_m": dz,
        "topple_margin_m": round(topple_margin_m, 4),
        "eligible_tier_c": eligible_c,
        "forced_tier": "F_C_BACKGROUND" if eligible_c else "F_B_COLLISION_ONLY",
        "reasons": reasons,
    }


def ev_gate_decide(
    view_llrs: list[float],
    delta_iou: float,
    height_mm: float,
    anchor_g2_conf: float,
    base_class_logits: dict[str, float],
    prior_child_class: str,
    prior_log_odds_boost: float,
    train_prior_log_odds: float,
    bbox_rel_err: float,
    dino_cos_best: float,
    occluded_by_foreground: bool,
    mode: str = "ON_BOUNDED",
) -> dict[str, Any]:
    """
    Existence-firewalled decision rule (`DT-2026-12-31-011`):
      - `OFF`: standard full-scene threshold (`>= 2` views `>= 2.0`, `sum >= 5.8`), no prior.
      - `ON_BOUNDED`: requires calibrated 1-hop G2 anchor (`>= 0.95`); lowers ROI proposal
        bar to `EvGate` floor (`>= 2` views `>= 1.5`, `sum >= 4.6`, `delta_iou >= 0.05`,
        `height >= 6.0 mm`); priors NEVER enter existence; open-set slack routes poor
        geometry/appearance fit to `UNKNOWN_RIGID`; identity tie-break bounded to
        `[-1.5, +1.5]` nats after train-prior debiasing.
      - `ON_NAIVE`: un-firewalled negative control (for non-vacuity testing only).
    """
    if mode not in ("OFF", "ON_BOUNDED", "ON_NAIVE"):
        raise ValueError(f"Unsupported priors mode: {mode!r}")

    if mode == "OFF":
        exists = (
            sum(1 for v in view_llrs if v >= 2.0) >= 2
            and sum(view_llrs) >= 5.8
            and delta_iou >= 0.05
            and height_mm >= 6.0
        )
        if not exists:
            return {
                "inserted": False,
                "state": "occluded_unverified" if occluded_by_foreground else "observed_empty",
                "pred_class": None,
                "prob": 0.05,
            }
        if bbox_rel_err > 0.15 or dino_cos_best < 0.72:
            return {
                "inserted": True,
                "state": "confirmed_unknown",
                "pred_class": "UNKNOWN_RIGID",
                "prob": 0.85,
            }
        best_c = max(base_class_logits, key=base_class_logits.get)
        exps = {k: math.exp(v) for k, v in base_class_logits.items()}
        return {
            "inserted": True,
            "state": "confirmed",
            "pred_class": best_c,
            "prob": exps[best_c] / sum(exps.values()),
        }

    if mode == "ON_BOUNDED":
        if anchor_g2_conf < 0.95:
            return ev_gate_decide(
                view_llrs, delta_iou, height_mm, anchor_g2_conf, base_class_logits,
                prior_child_class, 0.0, 0.0, bbox_rel_err, dino_cos_best,
                occluded_by_foreground, mode="OFF",
            )
        ev_pass = (
            sum(1 for v in view_llrs if v >= 1.5) >= 2
            and sum(view_llrs) >= 4.6
            and delta_iou >= 0.05
            and height_mm >= 6.0
        )
        if not ev_pass:
            if occluded_by_foreground:
                state = "occluded_unverified"
            elif sum(view_llrs) < 2.5 or height_mm < 6.0:
                state = "observed_empty"
            else:
                state = "evidence_insufficient"
            return {"inserted": False, "state": state, "pred_class": None, "prob": 0.04}
        if bbox_rel_err > 0.15 or dino_cos_best < 0.72:
            return {
                "inserted": True,
                "state": "confirmed_unknown",
                "pred_class": "UNKNOWN_RIGID",
                "prob": 0.90,
            }
        net_boost = max(-1.5, min(1.5, prior_log_odds_boost - train_prior_log_odds))
        adj = dict(base_class_logits)
        adj[prior_child_class] = adj.get(prior_child_class, 0.0) + net_boost
        best_c = max(adj, key=adj.get)
        exps = {k: math.exp(v) for k, v in adj.items()}
        return {
            "inserted": True,
            "state": "confirmed",
            "pred_class": best_c,
            "prob": exps[best_c] / sum(exps.values()),
        }

    # ON_NAIVE: un-firewalled control for non-vacuity unit testing
    if sum(view_llrs) + 4.0 >= 3.5:
        return {
            "inserted": True,
            "state": "confirmed",
            "pred_class": prior_child_class,
            "prob": 0.96,
        }
    return {"inserted": False, "state": "observed_empty", "pred_class": None, "prob": 0.10}
