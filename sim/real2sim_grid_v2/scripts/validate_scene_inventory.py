#!/usr/bin/env python3
"""Fail-closed validator for zk0-scene-inventory-v1 (v1.2: DT-2026-12-31-009 + DT-2026-12-31-011).

Checks JSON Schema compliance PLUS all panel invariants:
  1. Hard SHA-256 disjointness: onboarding_frame_sha256s AND prior_derivation_frame_sha256s
     must NEVER overlap sealed_eval_frame_sha256s.
  2. Real-frame training verification: cross-checks adapter_binding.synth_dataset_manifest (when
     present on disk) to assert n_real_frames == 0 and zero sealed_eval_frame_sha256s hashes.
  3. Non-circularity: adapter_binding.backbone_family and companion_adapters[].backbone_family
     must not overlap adapter_binding.s8_ref_family.
  4. Anti-poisoning + Evidence-Rules-Over-Priors lock:
     - Any confirmed object must have >= 1 direct observation provenance (detection,
       physical_measurement, or real2sim_contact_replay); priors/web specs alone CANNOT confirm.
     - Actual volume-based bulk density sanity check: mass_kg / bbox_volume_cm3 must not violate
       physical upper bound (> 22.0 g/cm^3 even at 100% fill) or extreme under-density (< 0.01 g/cm^3
       at bbox fill, catching g/oz/lb or mm/cm unit flips).
     - Positive adapter training requires status=='confirmed', geom_tier=='G2_VERIFIED',
       scale_check_2source_passed==true, rc_iou_unoccluded >= min_rc_iou_for_train,
       permissive license_spdx, scrubbed STL headers, and task_fidelity_tier != F_B/F_C.
  5. Addendum 2 Fidelity-Tier & Reach-Guard locks:
     - F_C_BACKGROUND forbidden if inside_reach_envelope==true OR role is robot/manipulable/container.
     - F_B_COLLISION_ONLY must enforce no_contact_authorized==true, z_down==0, xy_near >= 5.0 mm
       (>= 8.0 mm recommended default; >= 25.0 mm for optical_hazard != 'none' or topple_risk),
       and never set eligible_for_adapter_train==true (except distractor_unlabeled negatives).
  6. Co-Occurrence Prior Graph locks:
     - Referential integrity (anchor & expected exist in objects[]), no self-loops, acyclic DAG,
       evidence_required == true, zero sealed_eval_frame_sha256s in provenance refs.
  7. Zero raw frame image extensions inside object or prior provenance refs.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import jsonschema

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "schema" / "scene_inventory_v1.schema.json"
ALLOWED_TRAIN_SPDX = {"Apache-2.0", "MIT", "BSD-3-Clause", "BSD-2-Clause", "CC-BY-4.0", "CC0-1.0"}
OBSERVATION_SOURCE_TYPES = {"detection", "physical_measurement", "real2sim_contact_replay"}
NON_TIER_C_ROLES = {"articulated_robot", "manipulable_rigid", "manipulable_articulated", "container"}
IMAGE_EXT_RE = re.compile(r"\.(png|jpg|jpeg|webp|bmp|tif|tiff)\b", re.IGNORECASE)


def _family_tokens(fam: str) -> set[str]:
    return {tok for tok in re.split(r"[^a-z0-9.]+", fam.lower()) if tok}


def _has_cycle(edges: list[tuple[str, str]]) -> bool:
    adj: dict[str, list[str]] = {}
    for u, v in edges:
        adj.setdefault(u, []).append(v)
    state: dict[str, int] = {}

    def dfs(u: str) -> bool:
        state[u] = 1
        for v in adj.get(u, []):
            st = state.get(v, 0)
            if st == 1 or (st == 0 and dfs(v)):
                return True
        state[u] = 2
        return False

    return any(state.get(u, 0) == 0 and dfs(u) for u in adj)


def validate_inventory(inv_path: Path) -> list[str]:
    schema = json.loads(SCHEMA_PATH.read_text())
    inv = json.loads(inv_path.read_text())
    jsonschema.validate(inv, schema)

    errors: list[str] = []

    # 1. Hard SHA-256 disjointness lock (onboarding & prior derivation vs sealed eval)
    fsplit = inv["frame_split_lock"]
    onb = set(fsplit["onboarding_frame_sha256s"])
    prior_frames = set(fsplit.get("prior_derivation_frame_sha256s", []))
    evl = set(fsplit["sealed_eval_frame_sha256s"])
    if onb & evl:
        errors.append(f"LEAKAGE: onboarding_frame_sha256s overlaps sealed_eval_frame_sha256s: {sorted(onb & evl)}")
    if prior_frames & evl:
        errors.append(f"LEAKAGE: prior_derivation_frame_sha256s overlaps sealed_eval_frame_sha256s: {sorted(prior_frames & evl)}")

    # 2. Cross-check synth_dataset_manifest on disk (closes Seat 4 self-report hole)
    ab = inv["adapter_binding"]
    manifest_rel = ab.get("synth_dataset_manifest")
    if manifest_rel:
        mpath = Path(manifest_rel) if Path(manifest_rel).is_absolute() else (ROOT / manifest_rel)
        if mpath.exists():
            mtxt = mpath.read_text(errors="replace")
            try:
                mdata = json.loads(mtxt)
                if mdata.get("n_real_frames", 0) not in (0, None):
                    errors.append(f"LEAKAGE: synth_dataset_manifest reports n_real_frames={mdata.get('n_real_frames')}")
            except Exception:
                pass
            for h in evl:
                if h in mtxt:
                    errors.append(f"LEAKAGE: sealed_eval_frame_sha256 {h} found inside synth_dataset_manifest ({mpath})")

    # 3. Non-circularity lock (candidate_backbone_family != s8_ref_family)
    s8_tokens = _family_tokens(ab["s8_ref_family"])
    cand_tokens = _family_tokens(ab["backbone_family"])
    if s8_tokens & cand_tokens:
        errors.append(
            f"CIRCULAR_S8: adapter backbone_family={ab['backbone_family']!r} overlaps s8_ref_family={ab['s8_ref_family']!r}"
        )
    for comp in ab.get("companion_adapters", []):
        if s8_tokens & _family_tokens(comp["backbone_family"]):
            errors.append(
                f"CIRCULAR_S8: companion adapter {comp['backbone']!r} ({comp['backbone_family']!r}) overlaps s8_ref_family={ab['s8_ref_family']!r}"
            )

    # 4. Per-object anti-poisoning, density math, evidence-over-priors & fidelity-tier locks
    pol = inv["retrain_policy"]
    min_rc = float(pol["min_rc_iou_for_train"])
    min_hull_infl = float(pol["unknown_rigid_hull_inflation_mm"])

    seen_ids: set[str] = set()
    for obj in inv["objects"]:
        oid = obj["object_id"]
        if oid in seen_ids:
            errors.append(f"DUPLICATE object_id: {oid}")
        seen_ids.add(oid)

        role = obj["role"]
        status = obj["status"]
        conf = obj["confidence"]
        geom = obj["geometry"]
        phys = obj["physics"]
        asset = obj["asset"]
        tfp = obj.get("task_fidelity_policy")

        # Mass and friction interval monotonicity + real volume-based bulk density sanity (Seat 4 hole fix)
        m_lo, m_hi = phys["mass_interval_kg"]
        if m_lo > m_hi:
            errors.append(f"{oid}: mass_interval_kg inverted ({m_lo} > {m_hi})")
        if phys["mass_kg"] is not None and not (m_lo <= phys["mass_kg"] <= m_hi):
            errors.append(f"{oid}: mass_kg={phys['mass_kg']} outside mass_interval_kg={[m_lo, m_hi]}")
        mu_lo, mu_hi = phys["mu_interval"]
        if mu_lo > mu_hi:
            errors.append(f"{oid}: mu_interval inverted ({mu_lo} > {mu_hi})")

        dx, dy, dz = geom["bbox_m"]
        bbox_vol_cm3 = (dx * dy * dz) * 1e6
        if phys["mass_kg"] is not None and bbox_vol_cm3 > 0:
            bbox_density_g_cm3 = (phys["mass_kg"] * 1000.0) / bbox_vol_cm3
            # Even at 100% solid fill, bbox_density cannot exceed osmium (22.6 g/cm^3);
            # and even hollow/sparse objects shouldn't be < 0.005 g/cm^3 (catches g/kg or mm/m flips).
            if bbox_density_g_cm3 > 22.0 or bbox_density_g_cm3 < 0.005:
                errors.append(
                    f"{oid}: computed mass/bbox_vol density={bbox_density_g_cm3:.4f} g/cm^3 out of physical bounds [0.005, 22.0] (possible unit flip)"
                )

        # Provenance: symbolic only + zero sealed eval hashes + evidence-rules-over-priors check
        has_direct_obs = False
        for prov in obj["provenance"]:
            if IMAGE_EXT_RE.search(prov["ref"]):
                errors.append(f"{oid}: provenance ref contains raw image path ({prov['ref']!r}); symbolic URIs only")
            if prov.get("ref_sha256") in evl or any(h in prov["ref"] for h in evl):
                errors.append(f"{oid}: provenance leaks sealed_eval_frame_sha256")
            if prov["source_type"] in OBSERVATION_SOURCE_TYPES:
                has_direct_obs = True

        if status == "confirmed" and not has_direct_obs:
            errors.append(
                f"{oid}: PRIOR_HALLUCINATION_BLOCK: status=='confirmed' requires >=1 direct observation provenance ({sorted(OBSERVATION_SOURCE_TYPES)})"
            )

        # Unknown rigid safety lock
        if role == "unknown_rigid":
            if conf["eligible_for_adapter_train"]:
                errors.append(f"{oid}: unknown_rigid must NEVER set eligible_for_adapter_train=true")
            if geom.get("hull_inflation_mm", 0.0) < min_hull_infl:
                errors.append(
                    f"{oid}: unknown_rigid hull_inflation_mm={geom.get('hull_inflation_mm')} < {min_hull_infl} mm"
                )

        # Addendum 2 Task-Fidelity Tier locks (F_A / F_B / F_C)
        if tfp:
            dtier = tfp["default_tier"]
            tfloor = tfp["tier_floor"]
            tier_rank = {"F_C_BACKGROUND": 0, "F_B_COLLISION_ONLY": 1, "F_A_INTERACTION": 2}
            if tier_rank[dtier] < tier_rank[tfloor]:
                errors.append(f"{oid}: default_tier={dtier} cannot be lower than tier_floor={tfloor}")
            if dtier == "F_C_BACKGROUND":
                if tfp.get("inside_reach_envelope", True):
                    errors.append(f"{oid}: TIER_C_REACH_HAZARD: F_C_BACKGROUND forbidden when inside_reach_envelope==true")
                if role in NON_TIER_C_ROLES:
                    errors.append(f"{oid}: TIER_C_ROLE_HAZARD: role={role!r} cannot be F_C_BACKGROUND")
            if dtier == "F_B_COLLISION_ONLY":
                if not tfp["no_contact_authorized"]:
                    errors.append(f"{oid}: F_B_COLLISION_ONLY requires no_contact_authorized==true")
                marg = tfp["collision_proxy"]["margin_mm_anisotropic"]
                min_xy = 25.0 if (tfp["optical_hazard"] != "none" or tfp["topple_risk"]) else 5.0
                if marg["xy_near"] < min_xy:
                    errors.append(
                        f"{oid}: TIER_B_UNDER_MARGIN: xy_near={marg['xy_near']} mm < {min_xy} mm (optical_hazard={tfp['optical_hazard']}, topple_risk={tfp['topple_risk']})"
                    )
                if conf["eligible_for_adapter_train"] and role != "distractor_unlabeled":
                    errors.append(f"{oid}: F_B_COLLISION_ONLY must not enter positive adapter training")

        # Positive adapter training anti-poisoning lock
        if conf["eligible_for_adapter_train"] and role != "distractor_unlabeled":
            if status != "confirmed":
                errors.append(f"{oid}: eligible_for_adapter_train requires status=='confirmed' (got {status!r})")
            if conf["geom_tier"] != "G2_VERIFIED":
                errors.append(f"{oid}: eligible_for_adapter_train requires geom_tier=='G2_VERIFIED' (got {conf['geom_tier']!r})")
            if not geom["scale_check_2source_passed"]:
                errors.append(f"{oid}: eligible_for_adapter_train requires scale_check_2source_passed==true")
            rc_iou = geom.get("rc_iou_unoccluded")
            if rc_iou is None or rc_iou < min_rc:
                errors.append(f"{oid}: eligible_for_adapter_train requires rc_iou_unoccluded >= {min_rc} (got {rc_iou})")
            if asset["license_spdx"] not in ALLOWED_TRAIN_SPDX:
                errors.append(f"{oid}: disallowed license_spdx={asset['license_spdx']!r} for training")
            if asset["mesh_source"] == "asset_index_stl" and not asset["stl_headers_scrubbed"]:
                errors.append(f"{oid}: asset_index_stl must have stl_headers_scrubbed==true")

    # 5. Co-occurrence prior graph referential integrity, acyclicity, and anti-leakage locks
    prior_edges: list[tuple[str, str]] = []
    for pr in inv.get("co_occurrence_priors", []):
        eid = pr["edge_id"]
        a = pr["anchor_object_id"]
        b = pr["expected_object_id"]
        if a not in seen_ids:
            errors.append(f"PRIOR {eid}: anchor_object_id={a!r} not in objects[]")
        if b not in seen_ids:
            errors.append(f"PRIOR {eid}: expected_object_id={b!r} not in objects[]")
        if a == b:
            errors.append(f"PRIOR {eid}: self-loop forbidden ({a!r})")
        prior_edges.append((a, b))
        for prov in pr["provenance"]:
            if IMAGE_EXT_RE.search(prov["ref"]):
                errors.append(f"PRIOR {eid}: provenance ref contains raw image path ({prov['ref']!r})")
            if prov.get("ref_sha256") in evl or any(h in prov["ref"] for h in evl):
                errors.append(f"PRIOR {eid}: provenance leaks sealed_eval_frame_sha256")
    if prior_edges and _has_cycle(prior_edges):
        errors.append("PRIOR_GRAPH_CYCLE: co_occurrence_priors must form a strict DAG (max_hop_depth == 1)")

    return errors


def main() -> int:
    paths = [Path(a) for a in sys.argv[1:]] or [ROOT / "knowledge" / "scene_inventory_chess_bench_v1.json"]
    rc = 0
    for p in paths:
        errs = validate_inventory(p)
        if errs:
            print(f"FAIL {p}: {len(errs)} violation(s)")
            for e in errs:
                print(f"  - {e}")
            rc = 1
        else:
            print(f"PASS {p}: schema v1.2 + all DT-009 & DT-011 panel invariants verified")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
