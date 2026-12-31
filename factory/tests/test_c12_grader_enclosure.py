"""Tests for the C12 grader enclosure (infrastructure-only; no metric logic)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
GRADER_DIR = REPO_ROOT / "factory" / "grader"
if str(GRADER_DIR) not in sys.path:
    sys.path.insert(0, str(GRADER_DIR))

import enclosure_check as ec  # noqa: E402

SAMPLE_SHA = "a" * 64
OTHER_SHA = "b" * 64


def _valid_verdict(**overrides):
    doc = {
        "schema_version": "1.0.0",
        "claim_id": "claim-001",
        "scene_id": "scene-alpha",
        "arm_scope": "SO-101",
        "input_bundle_sha256": SAMPLE_SHA,
        "metric_registry_version": "1.0.0",
        "metric_definitions_used": ["rigid_3d_pinhole_reprojection_px"],
        "held_out_pose_count": 3,
        "builder": {"family": "gemini", "seat": "bench-seat", "host": "bench-host"},
        "signer": {
            "family": "claude",
            "model": "opus-5.5-high",
            "seat": "grader-seat",
            "host": "grader-host",
            "signature_ref": "commit:deadbeef",
        },
        "independent_raw_frame_code": True,
        "known_answer_negative_controls_passed": True,
        "disqualifying_flaws": [],
        "binding_status": "BINDING",
        "all_pass": True,
        "grader_commit_sha": "deadbeef1234",
        "created_utc": "2026-12-31T05:15:00Z",
    }
    doc.update(overrides)
    return doc


def test_repo_enclosure_lock_and_firewall_pass():
    assert ec.verify_lock(GRADER_DIR, GRADER_DIR / "LOCK.json") == []
    assert ec.scan_import_firewall(GRADER_DIR) == []


def test_schemas_enforce_both_distinct_negative_controls_and_binding_rule():
    verdict_schema = json.loads((GRADER_DIR / "schemas" / "verdict.schema.json").read_text())
    registry_schema = json.loads((GRADER_DIR / "schemas" / "metric_registry.schema.json").read_text())
    assert verdict_schema["additionalProperties"] is False
    assert "if" in verdict_schema and "then" in verdict_schema
    assert verdict_schema["then"]["properties"]["disqualifying_flaws"]["maxItems"] == 0
    assert registry_schema["additionalProperties"] is False
    req_neg = registry_schema["properties"]["required_negative_controls"]
    assert req_neg["uniqueItems"] is True
    consts = {c["contains"]["const"] for c in req_neg["allOf"]}
    assert consts == {"epipolar_1dof_proxy_rejected", "whole_frame_masks_object_region_rejected"}


def test_lock_detects_tampering_unlisted_symlink_and_edge_cases(tmp_path: Path):
    (tmp_path / "README.md").write_text("original", encoding="utf-8")
    lock = {
        "schema_version": "1.0.0",
        "files": {"README.md": ec.sha256_file(tmp_path / "README.md")},
    }
    lock_p = tmp_path / "LOCK.json"
    lock_p.write_text(json.dumps(lock), encoding="utf-8")
    assert ec.verify_lock(tmp_path, lock_p) == []

    # Missing lock / unreadable / non-dict root
    assert any("Missing lock" in e for e in ec.verify_lock(tmp_path, tmp_path / "NOPE.json"))
    bad_p = tmp_path / "bad.json"
    bad_p.write_text("[]", encoding="utf-8")
    assert any("JSON object" in e for e in ec.verify_lock(tmp_path, bad_p))
    bad_p.write_text("{not-json", encoding="utf-8")
    assert any("Unreadable" in e for e in ec.verify_lock(tmp_path, bad_p))

    # Illegal paths / malformed SHA in lock
    bad_lock = tmp_path / "bad_lock.json"
    bad_lock.write_text(
        json.dumps(
            {
                "schema_version": "0.0.1",
                "files": {
                    "../escape.py": SAMPLE_SHA,
                    "README.md": SAMPLE_SHA + "\n",
                    "missing.py": SAMPLE_SHA,
                },
            }
        ),
        encoding="utf-8",
    )
    errs = ec.verify_lock(tmp_path, bad_lock)
    assert any("schema_version" in e for e in errs)
    assert any("Illegal path" in e for e in errs)
    assert any("Invalid SHA-256" in e for e in errs)
    assert any("missing" in e for e in errs)

    # Tamper
    (tmp_path / "README.md").write_text("tampered", encoding="utf-8")
    assert any("SHA-256 mismatch" in e for e in ec.verify_lock(tmp_path, lock_p))

    # Restore and test nested unlisted LOCK.json + symlink escape
    (tmp_path / "README.md").write_text("original", encoding="utf-8")
    ref_dir = tmp_path / "referee"
    ref_dir.mkdir()
    (ref_dir / "LOCK.json").write_text("{}", encoding="utf-8")
    errs = ec.verify_lock(tmp_path, lock_p)
    assert any("Unlisted file" in e and "referee/LOCK.json" in e for e in errs)
    (ref_dir / "LOCK.json").unlink()
    (ref_dir / "link.py").symlink_to(tmp_path / "NO_TARGET")
    errs = ec.verify_lock(tmp_path, lock_p)
    assert any("Symlink forbidden" in e for e in errs)


def test_import_firewall_blocks_direct_submodule_relative_and_dynamic_imports(tmp_path: Path):
    ref_dir = tmp_path / "referee"
    ref_dir.mkdir()
    (ref_dir / "bad_direct.py").write_text("import ooda.visual_clearance_gate\n", encoding="utf-8")
    (ref_dir / "bad_from.py").write_text("from factory.loaders import canonical_v56_loader\n", encoding="utf-8")
    (ref_dir / "bad_submod.py").write_text("from factory import loaders\n", encoding="utf-8")
    (ref_dir / "bad_rel_escape.py").write_text("from ...loaders import canonical_v56_loader\n", encoding="utf-8")
    (ref_dir / "bad_dyn1.py").write_text("import importlib\nimportlib.import_module('ooda')\n", encoding="utf-8")
    (ref_dir / "bad_dyn2.py").write_text("__import__('lerobot')\n", encoding="utf-8")
    (ref_dir / "clean.py").write_text("import math\nimport json\n", encoding="utf-8")

    violations = ec.scan_import_firewall(tmp_path)
    joined = "\n".join(violations)
    assert "bad_direct.py" in joined
    assert "bad_from.py" in joined
    assert "bad_submod.py" in joined
    assert "bad_rel_escape.py" in joined
    assert "bad_dyn1.py" in joined
    assert "bad_dyn2.py" in joined
    assert "clean.py" not in joined


def test_fail_closed_when_verdict_missing_or_non_dict():
    res = ec.resolve_status_label("claim-001", SAMPLE_SHA, None)
    assert res["display_label"] == ec.FAIL_CLOSED_LABEL
    assert res["verified"] is False
    assert ec.validate_verdict_doc([], expected_claim_id="claim-001", expected_bundle_sha256=SAMPLE_SHA)


@pytest.mark.parametrize(
    "override",
    [
        {"input_bundle_sha256": OTHER_SHA},
        {"input_bundle_sha256": SAMPLE_SHA + "\n"},
        {"claim_id": "other-claim"},
        {"grader_commit_sha": "deadbeef\n"},
        {"metric_registry_version": "v1"},
        {"held_out_pose_count": 1},
        {"held_out_pose_count": True},
        {"independent_raw_frame_code": False},
        {"known_answer_negative_controls_passed": False},
        {"extra_unlisted": "not_allowed"},
        {"arm_scope": "UNKNOWN_ARM"},
        {"disqualifying_flaws": [123]},
        {
            "signer": {
                "family": "  GEMINI ",
                "model": "other-gemini",
                "seat": "grader-seat",
                "host": "grader-host",
                "signature_ref": "commit:deadbeef",
            }
        },
        {
            "signer": {
                "family": "claude",
                "model": "opus-5.5-high",
                "seat": "bench-seat",
                "host": "grader-host",
                "signature_ref": "commit:deadbeef",
            }
        },
        {
            "signer": {
                "family": "claude",
                "model": "opus-5.5-high",
                "seat": "grader-seat",
                "host": "bench-host",
                "signature_ref": "commit:deadbeef",
            }
        },
        {"disqualifying_flaws": ["epipolar_1dof_proxy_used"]},
    ],
)
def test_fail_closed_rejects_invalid_or_same_family_verdicts(override):
    res = ec.resolve_status_label("claim-001", SAMPLE_SHA, _valid_verdict(**override))
    assert res["display_label"] == ec.FAIL_CLOSED_LABEL
    assert res["verified"] is False
    assert res["binding_status"] is None


def test_valid_verdict_branches_and_cli(capsys):
    res_pass = ec.resolve_status_label("claim-001", SAMPLE_SHA, _valid_verdict(all_pass=True))
    assert res_pass["display_label"] == "VERIFIED PASS (BINDING)"

    res_fail = ec.resolve_status_label("claim-001", SAMPLE_SHA, _valid_verdict(all_pass=False))
    assert res_fail["display_label"] == "VERIFIED FAIL (BINDING)"

    res_disq = ec.resolve_status_label(
        "claim-001",
        SAMPLE_SHA,
        _valid_verdict(all_pass=False, disqualifying_flaws=["proxy_metric"]),
    )
    assert res_disq["display_label"] == "DISQUALIFIED (GRADER-VERIFIED)"

    res_diag = ec.resolve_status_label(
        "claim-001",
        SAMPLE_SHA,
        _valid_verdict(binding_status="DIAGNOSTIC_ONLY", all_pass=False),
    )
    assert res_diag["display_label"] == "DIAGNOSTIC_ONLY (GRADER-VERIFIED)"

    assert ec.main(["--verify-lock"]) == 0
    out = capsys.readouterr().out
    assert "lock verified" in out and "AST import firewall" not in out
    assert ec.main(["--scan-imports"]) == 0
    out2 = capsys.readouterr().out
    assert "AST import firewall verified" in out2 and "lock" not in out2
