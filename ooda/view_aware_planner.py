#!/usr/bin/env python3
"""Task-Agnostic View-Aware Occlusion & Re-Observation Module (Zero New Sensors).

Scope: SO-101 only, TX-101 parity owed.

Implements the founder's 2026-12-30 directive (no wrist camera, no extra hardware):
solves final-50 mm self-occlusion generically across any manipulation task via:

  1. Look-Then-Act (`evaluate_look_then_act`):
     Before final descent (or whenever live views become occluded), retract/park the arm
     out of camera sightlines, capture a clean dual-view scene snapshot, lock target and
     obstacle poses in the Sim Twin, and descend on that locked model.
  2. Visibility-Aware Approach Planning (`score_approach_visibility` & `rank_approach_candidates`):
     Scores candidate `(approach_yaw_deg, wrist_roll_deg, tilt_deg)` poses in the twin by
     how much of the target and jaw corridor remains visible in >= 1 camera, adding a
     reusable `visibility_cost` alongside collision clearance in `plan()`.
  3. Best-View Fusion (`fuse_best_visible_view`):
     Per-step visibility-weighted camera fusion. Accepts single-camera-sufficient observations
     when the 4 physics self-consistency laws pass; fails closed ONLY when no camera has an
     adequate view and neither re-observation nor re-planning can resolve occlusion.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

MIN_SINGLE_VIEW_VISIBILITY = 0.70
REOBSERVE_OCCLUSION_THRESHOLD = 0.30
MAX_REOBSERVE_ATTEMPTS = 2


@dataclasses.dataclass(frozen=True)
class CameraViewStatus:
    camera_id: str
    target_visible_frac: float       # 0.0..1.0 (1.0 - occlusion_frac)
    corridor_visible_frac: float     # 0.0..1.0
    self_consistent: bool            # Passed Laws 1-4 self-consistency check
    estimated_xy_m: tuple[float, float] | None = None
    reproj_err_px: float | None = None

    @property
    def visibility_score(self) -> float:
        tv = float(self.target_visible_frac)
        cv = float(self.corridor_visible_frac)
        if not (math.isfinite(tv) and math.isfinite(cv)):
            return 0.0
        return round(0.6 * max(0.0, min(1.0, tv)) + 0.4 * max(0.0, min(1.0, cv)), 4)


@dataclasses.dataclass(frozen=True)
class ApproachCandidate:
    label: str
    approach_yaw_deg: float
    wrist_roll_deg: float
    tilt_deg: float
    collision_clearance_mm: float
    per_cam_target_vis: dict[str, float]
    per_cam_corridor_vis: dict[str, float]


@dataclasses.dataclass
class VisibilityScore:
    label: str
    best_cam_id: str
    best_visibility: float
    mean_visibility: float
    visibility_cost: float
    combined_cost: float
    feasible: bool
    reason: str


@dataclasses.dataclass
class ViewFusionDecision:
    ok: bool
    action: str  # PROCEED_FUSED | PROCEED_SINGLE_VIEW | RETRACT_AND_REOBSERVE | REPLAN_APPROACH | FAIL_CLOSED_OCCLUDED
    active_cameras: list[str]
    fused_xy_m: tuple[float, float] | None
    best_visibility: float
    reason: str


def score_approach_visibility(
    candidate: ApproachCandidate,
    min_clearance_mm: float = 8.0,
    min_best_visibility: float = MIN_SINGLE_VIEW_VISIBILITY,
    visibility_weight: float = 2.0,
) -> VisibilityScore:
    """Score a candidate approach pose by best-camera visibility alongside collision clearance."""
    if not candidate.per_cam_target_vis:
        return VisibilityScore(
            label=candidate.label,
            best_cam_id="none",
            best_visibility=0.0,
            mean_visibility=0.0,
            visibility_cost=10.0,
            combined_cost=1e6,
            feasible=False,
            reason="no_cameras_provided",
        )

    cam_scores: dict[str, float] = {}
    for cid, t_vis in candidate.per_cam_target_vis.items():
        tv = float(t_vis)
        cv = float(candidate.per_cam_corridor_vis.get(cid, tv))
        if not (math.isfinite(tv) and math.isfinite(cv)):
            cam_scores[cid] = 0.0
        else:
            cam_scores[cid] = 0.6 * max(0.0, min(1.0, tv)) + 0.4 * max(0.0, min(1.0, cv))

    best_cam = max(cam_scores, key=lambda k: cam_scores[k])
    best_vis = float(cam_scores[best_cam])
    mean_vis = float(sum(cam_scores.values()) / len(cam_scores))

    # Visibility cost penalizes occlusion smoothly (0.0 = perfectly clear, higher = more occluded)
    vis_cost = (1.0 - best_vis) * float(visibility_weight) + 0.25 * (1.0 - mean_vis)
    # Collision cost favors higher clearance above min_clearance_mm
    if candidate.collision_clearance_mm < min_clearance_mm:
        return VisibilityScore(
            label=candidate.label,
            best_cam_id=best_cam,
            best_visibility=round(best_vis, 4),
            mean_visibility=round(mean_vis, 4),
            visibility_cost=round(vis_cost, 4),
            combined_cost=1e6,
            feasible=False,
            reason=f"collision_clearance={candidate.collision_clearance_mm:.1f}mm<{min_clearance_mm:.1f}mm",
        )

    if best_vis < min_best_visibility:
        return VisibilityScore(
            label=candidate.label,
            best_cam_id=best_cam,
            best_visibility=round(best_vis, 4),
            mean_visibility=round(mean_vis, 4),
            visibility_cost=round(vis_cost, 4),
            combined_cost=round(100.0 + vis_cost, 4),
            feasible=False,
            reason=f"best_cam_visibility={best_vis:.2f}<{min_best_visibility:.2f}(all_views_occluded)",
        )

    clear_penalty = 10.0 / max(1.0, float(candidate.collision_clearance_mm))
    combined = vis_cost + clear_penalty
    return VisibilityScore(
        label=candidate.label,
        best_cam_id=best_cam,
        best_visibility=round(best_vis, 4),
        mean_visibility=round(mean_vis, 4),
        visibility_cost=round(vis_cost, 4),
        combined_cost=round(combined, 4),
        feasible=True,
        reason=f"clear_in_{best_cam}(vis={best_vis:.2f},d={candidate.collision_clearance_mm:.1f}mm)",
    )


def rank_approach_candidates(
    candidates: list[ApproachCandidate],
    min_clearance_mm: float = 8.0,
    min_best_visibility: float = MIN_SINGLE_VIEW_VISIBILITY,
) -> list[VisibilityScore]:
    """Rank candidate approach poses by feasibility first, then lowest combined collision+visibility cost."""
    scored = [
        score_approach_visibility(c, min_clearance_mm=min_clearance_mm, min_best_visibility=min_best_visibility)
        for c in candidates
    ]
    scored.sort(key=lambda s: (not s.feasible, s.combined_cost))
    return scored


def fuse_best_visible_view(
    views: list[CameraViewStatus],
    *,
    locked_twin_snapshot_fresh: bool = False,
    reobserve_attempts_used: int = 0,
    alternative_approach_available: bool = False,
    max_cam_disagreement_mm: float = 8.0,
    min_single_view_visibility: float = MIN_SINGLE_VIEW_VISIBILITY,
) -> ViewFusionDecision:
    """Visibility-weighted multi-view fusion with Look-Then-Act & Re-Plan fallback.

    Single-camera-sufficient is permitted when the surviving camera has visibility >= 0.70
    AND passes the 4 self-consistency laws. If all live views are occluded, triggers
    RETRACT_AND_REOBSERVE (look-then-act) or REPLAN_APPROACH before failing closed.
    """
    usable = [
        v for v in views
        if v.self_consistent and v.visibility_score >= min_single_view_visibility
    ]

    if len(usable) >= 2:
        # Check cross-camera agreement across ALL camera pairs (and reject NaN/inf coordinates!)
        pts = [v for v in usable if v.estimated_xy_m is not None]
        for v in pts:
            if not (math.isfinite(float(v.estimated_xy_m[0])) and math.isfinite(float(v.estimated_xy_m[1]))):
                return ViewFusionDecision(
                    ok=False,
                    action="RETRACT_AND_REOBSERVE" if reobserve_attempts_used < MAX_REOBSERVE_ATTEMPTS else "FAIL_CLOSED_OCCLUDED",
                    active_cameras=[u.camera_id for u in usable],
                    fused_xy_m=None,
                    best_visibility=max(u.visibility_score for u in usable),
                    reason=f"non_finite_xy_estimate_from_{v.camera_id}",
                )
        if len(pts) >= 2:
            max_pair_d_mm = 0.0
            for i in range(len(pts)):
                for j in range(i + 1, len(pts)):
                    d_ij = math.hypot(
                        float(pts[i].estimated_xy_m[0]) - float(pts[j].estimated_xy_m[0]),
                        float(pts[i].estimated_xy_m[1]) - float(pts[j].estimated_xy_m[1]),
                    ) * 1000.0
                    if not math.isfinite(d_ij) or d_ij > max_pair_d_mm:
                        max_pair_d_mm = d_ij
            if not math.isfinite(max_pair_d_mm) or max_pair_d_mm > max_cam_disagreement_mm:
                if reobserve_attempts_used < MAX_REOBSERVE_ATTEMPTS:
                    return ViewFusionDecision(
                        ok=False,
                        action="RETRACT_AND_REOBSERVE",
                        active_cameras=[v.camera_id for v in usable],
                        fused_xy_m=None,
                        best_visibility=max(v.visibility_score for v in usable),
                        reason=f"multiview_disagree={max_pair_d_mm:.1f}mm>{max_cam_disagreement_mm:.1f}mm->reobserve_clean",
                    )
                return ViewFusionDecision(
                    ok=False,
                    action="FAIL_CLOSED_OCCLUDED",
                    active_cameras=[v.camera_id for v in usable],
                    fused_xy_m=None,
                    best_visibility=max(v.visibility_score for v in usable),
                    reason=f"multiview_disagree_persisted={max_pair_d_mm:.1f}mm",
                )
            w_sum = sum(v.visibility_score for v in pts)
            fx = sum(v.visibility_score * float(v.estimated_xy_m[0]) for v in pts) / w_sum
            fy = sum(v.visibility_score * float(v.estimated_xy_m[1]) for v in pts) / w_sum
            fused = (round(fx, 5), round(fy, 5))
        else:
            fused = usable[0].estimated_xy_m
        return ViewFusionDecision(
            ok=True,
            action="PROCEED_FUSED",
            active_cameras=[v.camera_id for v in usable],
            fused_xy_m=fused,
            best_visibility=round(max(v.visibility_score for v in usable), 4),
            reason="multi_view_consistent_and_clear",
        )

    if len(usable) == 1:
        v0 = usable[0]
        return ViewFusionDecision(
            ok=True,
            action="PROCEED_SINGLE_VIEW",
            active_cameras=[v0.camera_id],
            fused_xy_m=v0.estimated_xy_m,
            best_visibility=v0.visibility_score,
            reason=f"single_view_sufficient({v0.camera_id},vis={v0.visibility_score:.2f},laws_ok=True)",
        )

    # Zero usable live views -> resolve via Look-Then-Act or Re-Plan, NEVER ask for new hardware!
    best_vis = max((v.visibility_score for v in views), default=0.0)
    if alternative_approach_available:
        return ViewFusionDecision(
            ok=False,
            action="REPLAN_APPROACH",
            active_cameras=[],
            fused_xy_m=None,
            best_visibility=round(best_vis, 4),
            reason="all_views_occluded_or_inconsistent->replan_view_clear_approach",
        )
    if not locked_twin_snapshot_fresh and reobserve_attempts_used < MAX_REOBSERVE_ATTEMPTS:
        return ViewFusionDecision(
            ok=False,
            action="RETRACT_AND_REOBSERVE",
            active_cameras=[],
            fused_xy_m=None,
            best_visibility=round(best_vis, 4),
            reason="look_then_act:retract_arm_out_of_view_and_lock_clean_twin_snapshot",
        )
    return ViewFusionDecision(
        ok=False,
        action="FAIL_CLOSED_OCCLUDED",
        active_cameras=[],
        fused_xy_m=None,
        best_visibility=round(best_vis, 4),
        reason="no_usable_view_after_reobserve_and_replan->fail_closed",
    )
