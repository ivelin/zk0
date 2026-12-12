#!/usr/bin/env python3
"""Stale-record detector for the Factory census JSON artifact.

Consumes the minimal census input contract documented in
``factory-playbook/tools/CENSUS_INPUT_CONTRACT.md``. Exits non-zero when:

  (a) the census is older than one hourly cycle (stale_after_seconds),
  (b) a box is classified two ways,
  (c) a record's header is newer than its body, or
  (d) a blocker is reported again with no unblock outcome.

Source intervals: ACTION_PLAN.md Q4/Q5/Q6 and playbook step 2 (2026-12-12);
``stale_after_seconds`` defaults to 3600, the factory's adopted hourly cycle
(ACTION_PLAN Q5 — record freshness older than one hourly cycle).

Run from the repository root::

    python3 factory-playbook/tools/check_stale_census.py path/to/census.json

Or run bundled fixtures (expects repo layout)::

    python3 factory-playbook/tools/check_stale_census.py --self-test

Standard library only.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Default stale window: one hourly factory cycle (ACTION_PLAN Q5).
DEFAULT_STALE_AFTER_SECONDS = 3600


def _parse_ts(value: str) -> datetime:
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _errors_for_document(doc: dict[str, Any], now: datetime) -> list[str]:
    errors: list[str] = []

    stale_after = int(doc.get("stale_after_seconds", DEFAULT_STALE_AFTER_SECONDS))
    probe_raw = doc.get("probe_timestamp")
    if not probe_raw:
        errors.append("missing probe_timestamp")
    else:
        try:
            probe_ts = _parse_ts(str(probe_raw))
        except ValueError:
            errors.append(f"invalid probe_timestamp: {probe_raw!r}")
        else:
            age = (now - probe_ts).total_seconds()
            if age > stale_after:
                errors.append(
                    f"stale census: age {age:.0f}s exceeds stale_after_seconds "
                    f"{stale_after}"
                )

    boxes = doc.get("boxes")
    if boxes is not None:
        if not isinstance(boxes, dict):
            errors.append("boxes must be an object mapping box id -> classification")
        else:
            for box_id, entry in boxes.items():
                if isinstance(entry, str):
                    labels = [entry]
                elif isinstance(entry, dict):
                    if "classifications" in entry:
                        labels = entry["classifications"]
                    elif "classification" in entry:
                        labels = [entry["classification"]]
                    else:
                        errors.append(f"box {box_id!r}: missing classification field")
                        continue
                elif isinstance(entry, list):
                    labels = entry
                else:
                    errors.append(f"box {box_id!r}: invalid entry type")
                    continue
                if not isinstance(labels, list) or not labels:
                    errors.append(f"box {box_id!r}: empty classification")
                    continue
                uniq = {str(x).strip() for x in labels if str(x).strip()}
                if len(uniq) > 1:
                    errors.append(
                        f"dual classification on box {box_id!r}: {sorted(uniq)}"
                    )

    records = doc.get("records")
    if records is not None:
        if not isinstance(records, list):
            errors.append("records must be a list")
        else:
            for idx, rec in enumerate(records):
                if not isinstance(rec, dict):
                    errors.append(f"records[{idx}]: must be an object")
                    continue
                header = rec.get("header_updated_at")
                body = rec.get("body_written_at")
                if header and body:
                    try:
                        h = _parse_ts(str(header))
                        b = _parse_ts(str(body))
                    except ValueError:
                        errors.append(f"records[{idx}]: invalid header/body timestamps")
                    else:
                        if h > b:
                            errors.append(
                                f"records[{idx}]: header newer than body "
                                f"({header} > {body})"
                            )

    if "header_updated_at" in doc and "body_written_at" in doc:
        try:
            h = _parse_ts(str(doc["header_updated_at"]))
            b = _parse_ts(str(doc["body_written_at"]))
        except ValueError:
            errors.append("invalid top-level header_updated_at/body_written_at")
        else:
            if h > b:
                errors.append(
                    "top-level header newer than body "
                    f"({doc['header_updated_at']} > {doc['body_written_at']})"
                )

    blockers = doc.get("blockers")
    if blockers is not None:
        if not isinstance(blockers, list):
            errors.append("blockers must be a list")
        else:
            for idx, blocker in enumerate(blockers):
                if not isinstance(blocker, dict):
                    errors.append(f"blockers[{idx}]: must be an object")
                    continue
                reports = blocker.get("reports")
                if reports is None:
                    continue
                if not isinstance(reports, list):
                    errors.append(f"blockers[{idx}]: reports must be a list")
                    continue
                seen_without_outcome = 0
                for ridx, report in enumerate(reports):
                    if not isinstance(report, dict):
                        errors.append(
                            f"blockers[{idx}].reports[{ridx}]: must be an object"
                        )
                        continue
                    if report.get("has_unblock_outcome") is True:
                        seen_without_outcome = 0
                        continue
                    seen_without_outcome += 1
                    if seen_without_outcome >= 2:
                        bid = blocker.get("id", f"index-{idx}")
                        errors.append(
                            f"blocker {bid!r}: repeated report without unblock "
                            "outcome"
                        )
                        break

    return errors


def check_document(doc: dict[str, Any], now: datetime | None = None) -> list[str]:
    now = now or datetime.now(timezone.utc)
    return _errors_for_document(doc, now)


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError("census JSON must be a single object")
    return data


def run_self_test() -> int:
    here = Path(__file__).resolve().parent
    fixtures = here / "fixtures" / "stale_census"
    cases = [
        ("clean_pass.json", True),
        ("fail_stale.json", False),
        ("fail_dual_classification.json", False),
        ("fail_header_newer_than_body.json", False),
        ("fail_repeat_blocker_no_outcome.json", False),
    ]
    fixed_now = datetime(2026, 12, 12, 16, 0, 0, tzinfo=timezone.utc)
    failures = 0
    for name, should_pass in cases:
        path = fixtures / name
        if not path.is_file():
            print(f"SELF-TEST MISSING FIXTURE: {path}", file=sys.stderr)
            failures += 1
            continue
        doc = load_json(path)
        errs = check_document(doc, now=fixed_now)
        ok = len(errs) == 0
        if ok != should_pass:
            print(
                f"SELF-TEST FAIL {name}: expected pass={should_pass}, "
                f"errors={errs!r}",
                file=sys.stderr,
            )
            failures += 1
        else:
            print(f"SELF-TEST OK {name}")
    if failures:
        print(f"check_stale_census self-test: {failures} failure(s)", file=sys.stderr)
        return 1
    print("check_stale_census self-test: ALL PASS")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "census_json",
        nargs="?",
        help="Path to census JSON (omit with --self-test)",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run fixture suite under tools/fixtures/stale_census/",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if not args.census_json:
        parser.error("census_json path required unless --self-test")

    path = Path(args.census_json)
    try:
        doc = load_json(path)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"check_stale_census: cannot read census: {exc}", file=sys.stderr)
        return 1

    errors = check_document(doc)
    if errors:
        for err in errors:
            print(f"check_stale_census: {err}", file=sys.stderr)
        return 1
    print("check_stale_census: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())