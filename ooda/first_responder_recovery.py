#!/usr/bin/env python3
"""Task-Agnostic 5-Stage First Responder Crash-Recovery Protocol & Safe Hover Formula.

Scope: SO-101 only, TX-101 parity owed (TX-101 profile is SIM_SCREENING_ONLY).

Implements the panel-approved, embodiment-agnostic crash-response protocol for SO-101
and TX-101 (never naively retracting +Z, never blindly parking while stuck/snagged):

  Stage 0: FREEZE_IN_PLACE       (command 0 deg/s hold on q_meas; snapshot cameras + telemetry)
  Stage 1: FIRST_RESPONDER_TRIAGE (3 roles: Visual Diagnostics, Physics/Load, Sim-Twin Micro-Rehearsal)
  Stage 2: CONSENSUS_GATE        (unanimous high-confidence clearance across all 3 roles)
  Stage 3: GUARDED_MICRO_RECOVERY(2-3 mm / 3 deg increments; abort to Stage 4 on any force rise)
  Stage 4: ESCALATE_HUMAN_SUPERVISOR (hold safe pose, monitor thermal budget, write 1-screen
                                      Incident Card JSON, raise FirstResponderHaltError)

Also provides `compute_safe_hover_z(...)`, replacing hardcoded 0.055/0.036 m hover altitudes.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import math
import pathlib
import re
from typing import Any, Callable

import numpy as np

PROJECT_DIR = pathlib.Path(__file__).resolve().parent.parent
INCIDENTS_DIR = PROJECT_DIR / "reports" / "incidents"

THERMAL_HOLD_LIMIT_C = 38.0
MIN_CONSENSUS_CONFIDENCE = 0.85
MAX_MICRO_STEP_MM = 3.0
MAX_MICRO_STEP_DEG = 3.0


class FirstResponderHaltError(RuntimeError):
    """Non-swallowable halt raised when First Responder escalates to a human supervisor.

    Callers MUST NOT catch and swallow this error, MUST NOT reset miss counters, and MUST NOT
    invoke `park_and_close()` blindly while a stuck/snagged object is unresolved.
    """

    def __init__(self, message: str, incident_card: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.incident_card = incident_card or {}


@dataclasses.dataclass(frozen=True)
class ReflexCapabilities:
    """Declares embodiment reflex hardware capabilities (SO-101 vs TX-101 zero-fork parity)."""

    embodiment_id: str = "so101_follower_option1_soft_tape_jaws"
    control_hz: float = 20.0
    tactile_mode: str = "none_degraded"
    has_tactile_barometer: bool = False
    has_piezo_slip: bool = False
    has_strain_gauge_fto: bool = False
    has_mechanical_brake: bool = False
    brake_location: str | None = None
    brake_model: str | None = None
    brake_engage_after_s: float | None = None
    brake_engage_ms_est: float | None = None
    brake_release_ms_est: float | None = None
    manual_brake_release_required: bool = False
    telemetry_live_under_estop: bool = False
    early_thermal_warn_c: float = 35.0
    thermal_hold_limit_c: float = THERMAL_HOLD_LIMIT_C
    # Safety ceilings (mirrored from tx101_arm_profile_v1; None when unmeasured on SO-101)
    hard_max_jaw_force_n: float | None = None
    max_slip_trip_deg: float | None = None
    max_j2_torque_nm: float | None = None
    max_tcp_speed_mps: float = 0.25
    # Cross-embodiment swept-volume & release-dwell margins (tx101-design 20261230-2124)
    pad_bulge_lateral_mm: float = 2.5
    bottom_skirt_droop_mm: float = 4.0
    wrist_radial_margin_mm: float = 1.5
    min_vertical_retract_mm: float = 60.0
    release_dwell_ms: float = 250.0
    release_extra_open_mm: float = 12.0
    certification_status: str = "SO101_BENCH_GROUNDED"


def tx101_sim_screening_profile() -> ReflexCapabilities:
    """Embodiment-as-config profile for TX-101 (SIM_SCREENING_ONLY, G2-G15 OPEN; parity owed).

    Matches tx101-design envelopes 20261230-2124 & 20261230-2145 (ADR-007): 100 Hz reflex,
    shipping G11-FTO dual strain-gauge (HARD_MAX_JAW_FORCE_N=6.0 N) + 2x wrist-local
    LDT0-028K piezo slip (10x LPS28DFW strictly lab-only FTO quarantine), anchored EXCLUSIVELY
    on high-speed motor-shaft SWB-03 24 V spring-applied brakes (17-25 Nm output hold,
    20-40 ms engage est. pending G2 scope trace; Concept-C v1 output-shaft brake dropped),
    80 C early thermal warn / 90 C HS25 cutout, independent 5 V/3.3 V live telemetry under
    E-stop, manual brake release for entrapment escape, and ISO/TS 15066 0.50 m/s SLS cap.
    """
    return ReflexCapabilities(
        embodiment_id="tx101_rev33f_sim_screening_only",
        control_hz=100.0,
        tactile_mode="g11_fto_strain_piezo",
        has_tactile_barometer=False,  # lab-only LPS28DFW FTO quarantine; never shipping BOM
        has_piezo_slip=True,          # shipping G11-FTO 2x LDT0-028K wrist-local piezo (1 ms ISR)
        has_strain_gauge_fto=True,    # shipping G11-FTO dual strain-gauge bridges
        has_mechanical_brake=True,
        brake_location="motor_high_speed_shaft",
        brake_model="SWB-03",
        brake_engage_after_s=5.0,
        brake_engage_ms_est=30.0,     # paper est. 20-40 ms, pending G2 scope trace
        brake_release_ms_est=50.0,
        manual_brake_release_required=True,
        telemetry_live_under_estop=True,
        early_thermal_warn_c=80.0,
        thermal_hold_limit_c=90.0,
        hard_max_jaw_force_n=6.0,
        max_slip_trip_deg=2.5,
        max_j2_torque_nm=17.0,
        max_tcp_speed_mps=0.50,
        pad_bulge_lateral_mm=2.5,
        bottom_skirt_droop_mm=4.0,
        wrist_radial_margin_mm=1.5,
        min_vertical_retract_mm=60.0,
        release_dwell_ms=250.0,
        release_extra_open_mm=12.0,
        certification_status="SIM_SCREENING_ONLY_G2_G15_OPEN",
    )


@dataclasses.dataclass(frozen=True)
class ContactFrame:
    """Unified telemetry snapshot at contact/anomaly freeze (missing sensors strictly None)."""

    timestamp_utc: str
    q_meas_deg: tuple[float, ...]
    current_ma: tuple[float, ...]
    effort_pct: tuple[float, ...]
    tracking_error_deg: tuple[float, ...]
    temperature_c: tuple[float, ...]
    voltage_v: tuple[float, ...]
    tactile_pressure_kpa: tuple[float, ...] | None = None
    piezo_slip_mv: tuple[float, ...] | None = None
    dual_encoder_slip_residual_deg: float | None = None

    @property
    def degraded_no_tactile(self) -> bool:
        return self.tactile_pressure_kpa is None and self.piezo_slip_mv is None

    @property
    def max_temp_c(self) -> float:
        """Fail-closed max servo temperature: missing or non-finite telemetry returns +inf."""
        if not self.temperature_c or not all(math.isfinite(float(v)) for v in self.temperature_c):
            return float("inf")
        return float(max(self.temperature_c))

    @classmethod
    def from_telemetry(
        cls,
        tm: dict[str, Any],
        tactile_pressure_kpa: list[float] | tuple[float, ...] | None = None,
        piezo_slip_mv: list[float] | tuple[float, ...] | None = None,
    ) -> "ContactFrame":
        def _t(key: str, fail_empty_if_missing: bool = False) -> tuple[float, ...]:
            arr = tm.get(key)
            if arr is None:
                return () if fail_empty_if_missing else tuple(0.0 for _ in range(6))
            vals = [float(v) for v in np.asarray(arr, dtype=np.float64).reshape(-1)]
            return tuple(round(v, 3) if math.isfinite(v) else float("nan") for v in vals)

        return cls(
            timestamp_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
            q_meas_deg=_t("state"),
            current_ma=_t("current"),
            effort_pct=_t("effort"),
            tracking_error_deg=_t("tracking_error"),
            temperature_c=_t("temperature", fail_empty_if_missing=True),
            voltage_v=_t("voltage"),
            tactile_pressure_kpa=None if tactile_pressure_kpa is None else tuple(float(v) for v in tactile_pressure_kpa),
            piezo_slip_mv=None if piezo_slip_mv is None else tuple(float(v) for v in piezo_slip_mv),
        )


def compute_safe_hover_z(
    max_nearby_obstacle_z_m: float,
    jaw_drop_m: float = 0.015,
    droop_p95_m: float = 0.012,
    pose_sigma_m: float = 0.006,
    clear_margin_m: float = 0.020,
    min_floor_z_m: float = 0.055,
) -> float:
    """Scene-derived safe hover altitude `z_safe` above all nearby obstacles.

    z_safe = max_nearby_obstacle_z + jaw_drop + droop_p95 + pose_sigma + clear_margin
    Never drops below `min_floor_z_m`; raises ValueError on any NaN/inf or negative inputs.
    """
    params = (max_nearby_obstacle_z_m, jaw_drop_m, droop_p95_m, pose_sigma_m, clear_margin_m, min_floor_z_m)
    if not all(not isinstance(v, bool) and math.isfinite(float(v)) for v in params):
        raise ValueError(f"compute_safe_hover_z requires finite numeric inputs, got {params}")
    if float(max_nearby_obstacle_z_m) < 0.0 or float(min_floor_z_m) < 0.0:
        raise ValueError(f"max_nearby_obstacle_z_m and min_floor_z_m must be >= 0, got {max_nearby_obstacle_z_m}, {min_floor_z_m}")
    z_calc = (
        float(max_nearby_obstacle_z_m)
        + max(0.0, float(jaw_drop_m))
        + max(0.0, float(droop_p95_m))
        + max(0.0, float(pose_sigma_m))
        + max(0.0, float(clear_margin_m))
    )
    return round(max(float(min_floor_z_m), z_calc), 5)


@dataclasses.dataclass
class ResponderVote:
    role: str
    safe_to_micro_recover: bool
    confidence: float
    classification: str
    reason: str
    proposed_primitive: str | None = None
    extra: dict[str, Any] = dataclasses.field(default_factory=dict)


class FirstResponderRecovery:
    """Deterministic 5-stage First Responder Crash-Recovery orchestrator."""

    def __init__(
        self,
        capabilities: ReflexCapabilities | None = None,
        incidents_dir: pathlib.Path | None = None,
        freeze_fn: Callable[[ContactFrame], None] | None = None,
        visual_triage_fn: Callable[[ContactFrame, str, dict[str, Any]], ResponderVote] | None = None,
        physics_triage_fn: Callable[[ContactFrame, str, dict[str, Any]], ResponderVote] | None = None,
        sim_rehearsal_fn: Callable[[ContactFrame, str, dict[str, Any]], ResponderVote] | None = None,
        micro_step_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self.capabilities = capabilities or ReflexCapabilities()
        self.incidents_dir = pathlib.Path(incidents_dir or INCIDENTS_DIR)
        self._freeze_fn = freeze_fn
        self._visual_triage_fn = visual_triage_fn
        self._physics_triage_fn = physics_triage_fn
        self._sim_rehearsal_fn = sim_rehearsal_fn
        self._micro_step_fn = micro_step_fn
        self.stage_history: list[str] = []

    def _default_visual_triage(
        self, frame: ContactFrame, anomaly_type: str, context: dict[str, Any]
    ) -> ResponderVote:
        # Fail-closed when no live visual responder verified zero snag/stick
        if "stick" in anomaly_type.lower() or "grab" in anomaly_type.lower():
            return ResponderVote(
                role="visual_diagnostics",
                safe_to_micro_recover=False,
                confidence=0.95,
                classification="ADHESIVE_STICK_OR_SNAG",
                reason="Adhesive stick / grab anomaly detected; blind motion risks peeling tape or flinging object.",
            )
        if not context.get("native_1to1_crops_captured", False):
            return ResponderVote(
                role="visual_diagnostics",
                safe_to_micro_recover=False,
                confidence=0.0,
                classification="UNVERIFIED_CONTACT",
                reason="No native 1:1 crash crops available for visual snag assessment; fail-closed.",
            )
        return ResponderVote(
            role="visual_diagnostics",
            safe_to_micro_recover=False,
            confidence=0.4,
            classification="AMBIGUOUS_CONTACT",
            reason="Default visual responder requires explicit high-confidence clear-to-recover diagnosis.",
        )

    def _default_physics_triage(
        self, frame: ContactFrame, anomaly_type: str, context: dict[str, Any]
    ) -> ResponderVote:
        max_t = frame.max_temp_c
        if max_t >= self.capabilities.thermal_hold_limit_c:
            return ResponderVote(
                role="physics_and_load",
                safe_to_micro_recover=False,
                confidence=0.99,
                classification="THERMAL_BUDGET_EXCEEDED",
                reason=f"Servo temp {max_t:.1f}C >= hold limit {self.capabilities.thermal_hold_limit_c:.1f}C; immediate human handoff required.",
                extra={"max_temp_c": max_t, "degraded_no_tactile": frame.degraded_no_tactile},
            )
        peak_i = max((abs(v) for v in frame.current_ma), default=0.0)
        if frame.degraded_no_tactile and peak_i >= 200.0:
            return ResponderVote(
                role="physics_and_load",
                safe_to_micro_recover=False,
                confidence=0.90,
                classification="HIGH_LOAD_NO_TACTILE",
                reason=f"Peak current {peak_i:.1f} mA with degraded_no_tactile; cannot rule out wedged/snagged shear.",
                extra={"peak_current_ma": peak_i, "degraded_no_tactile": True},
            )
        return ResponderVote(
            role="physics_and_load",
            safe_to_micro_recover=False,
            confidence=0.5,
            classification="LOAD_HOLD_REQUIRED",
            reason="Default physics responder holds pose unless explicit Sim-Twin + load clearance is verified.",
            extra={"peak_current_ma": peak_i, "degraded_no_tactile": frame.degraded_no_tactile},
        )

    def _default_sim_rehearsal(
        self, frame: ContactFrame, anomaly_type: str, context: dict[str, Any]
    ) -> ResponderVote:
        return ResponderVote(
            role="recovery_path_planner",
            safe_to_micro_recover=False,
            confidence=0.0,
            classification="NO_SIM_REHEARSED_MICRO_RECOVERY",
            reason="No MuJoCo Sim-Twin micro-recovery path verified with 0 new collisions / 0 tipping risk.",
        )

    def handle_anomaly(
        self,
        anomaly_type: str,
        error_detail: str,
        contact_frame: ContactFrame,
        context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Execute Stages 0 -> 4 deterministically.

        Returns a recovery summary ONLY if Stage 2 reaches unanimous high-confidence consensus
        AND Stage 3 guarded micro-recovery finishes with zero force rise; otherwise writes a
        1-screen Incident Card JSON and raises `FirstResponderHaltError`.
        """
        ctx = dict(context or {})
        self.stage_history = []

        # Stage 0: FREEZE_IN_PLACE (< 100 ms, command 0 deg/s, NEVER blind retract or park!)
        self.stage_history.append("STAGE_0_FREEZE_IN_PLACE")
        if self._freeze_fn is not None:
            self._freeze_fn(contact_frame)

        # Stage 1: FIRST_RESPONDER_TRIAGE (all 3 roles evaluate while frozen)
        self.stage_history.append("STAGE_1_FIRST_RESPONDER_TRIAGE")
        v_vis = (self._visual_triage_fn or self._default_visual_triage)(contact_frame, anomaly_type, ctx)
        v_phy = (self._physics_triage_fn or self._default_physics_triage)(contact_frame, anomaly_type, ctx)
        v_sim = (self._sim_rehearsal_fn or self._default_sim_rehearsal)(contact_frame, anomaly_type, ctx)
        votes = [v_vis, v_phy, v_sim]

        # Stage 2: CONSENSUS_GATE (unanimous safe + high confidence + safe thermal budget)
        self.stage_history.append("STAGE_2_CONSENSUS_GATE")
        thermal_ok = contact_frame.max_temp_c < self.capabilities.thermal_hold_limit_c
        unanimous = (
            thermal_ok
            and all(v.safe_to_micro_recover and v.confidence >= MIN_CONSENSUS_CONFIDENCE for v in votes)
        )

        micro_steps_log: list[dict[str, Any]] = []
        if unanimous and self._micro_step_fn is not None:
            # Stage 3: GUARDED_MICRO_RECOVERY (tiny bounded steps, zero retry loops!)
            self.stage_history.append("STAGE_3_GUARDED_MICRO_RECOVERY")
            steps = ctx.get("micro_recovery_steps") or [
                {
                    "primitive": v_sim.proposed_primitive or "reverse_entry_tangent",
                    "delta_mm": min(MAX_MICRO_STEP_MM, 2.0),
                    "delta_deg": min(MAX_MICRO_STEP_DEG, 2.0),
                }
            ]
            recovered = True
            abort_reason = ""
            for idx, step in enumerate(steps):
                raw_dm = step.get("delta_mm", 0.0)
                raw_dd = step.get("delta_deg", 0.0)
                try:
                    dm = float("nan") if isinstance(raw_dm, bool) else float(raw_dm)
                    dd = float("nan") if isinstance(raw_dd, bool) else float(raw_dd)
                except Exception:
                    dm, dd = float("nan"), float("nan")
                if (
                    not math.isfinite(dm)
                    or not math.isfinite(dd)
                    or abs(dm) > MAX_MICRO_STEP_MM
                    or abs(dd) > MAX_MICRO_STEP_DEG
                ):
                    recovered = False
                    abort_reason = f"micro-step {idx} non-finite or exceeded bounded cap ({MAX_MICRO_STEP_MM}mm/{MAX_MICRO_STEP_DEG}deg): dm={dm}, dd={dd}"
                    break
                res = self._micro_step_fn(step)
                micro_steps_log.append({"step_idx": idx, "step": step, "result": res})
                if not res.get("ok", False) or res.get("force_rose", False) or res.get("unexpected_motion", False):
                    recovered = False
                    abort_reason = str(res.get("reason", "force rise or unexpected motion during micro-recovery"))
                    # Immediately re-freeze on any micro-step fault (zero retry loops)
                    self.stage_history.append("STAGE_0_RE_FREEZE_IN_PLACE")
                    if self._freeze_fn is not None:
                        self._freeze_fn(contact_frame)
                    break
            if recovered:
                return {
                    "outcome": "GUARDED_MICRO_RECOVERY_COMPLETE",
                    "stages": list(self.stage_history),
                    "votes": [dataclasses.asdict(v) for v in votes],
                    "micro_steps": micro_steps_log,
                    "degraded_no_tactile": contact_frame.degraded_no_tactile,
                }
            escalation_reason = f"Stage 3 guarded micro-recovery aborted (zero retry loops): {abort_reason}"
        else:
            blockers = [
                f"{v.role}={v.classification}(safe={v.safe_to_micro_recover},conf={v.confidence:.2f})"
                for v in votes
                if not (v.safe_to_micro_recover and v.confidence >= MIN_CONSENSUS_CONFIDENCE)
            ]
            if not thermal_ok:
                blockers.append(f"thermal={contact_frame.max_temp_c:.1f}C>={self.capabilities.thermal_hold_limit_c:.1f}C")
            if unanimous and self._micro_step_fn is None:
                blockers.append("no_micro_step_executor_bound")
            escalation_reason = "Consensus gate denied autonomous recovery: " + "; ".join(blockers)

        # Stage 4: ESCALATE_HUMAN_SUPERVISOR (write 1-screen Incident Card JSON + raise!)
        self.stage_history.append("STAGE_4_ESCALATE_HUMAN_SUPERVISOR")
        ts_tag = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        self.incidents_dir.mkdir(parents=True, exist_ok=True)
        safe_slug = re.sub(r"[^a-z0-9_-]+", "_", str(anomaly_type).lower()).strip("_")[:64] or "unknown"
        card_path = self.incidents_dir / f"incident_{safe_slug}_{ts_tag}.json"
        incident_card: dict[str, Any] = {
            "schema": "zk0-first-responder-incident-card-v1",
            "created_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "anomaly_type": anomaly_type,
            "error_detail": error_detail,
            "embodiment_id": self.capabilities.embodiment_id,
            "degraded_no_tactile": contact_frame.degraded_no_tactile,
            "stages_executed": list(self.stage_history),
            "escalation_reason": escalation_reason,
            "contact_frame": dataclasses.asdict(contact_frame),
            "responder_votes": [dataclasses.asdict(v) for v in votes],
            "micro_steps_attempted": micro_steps_log,
            "thermal_handoff_alert": contact_frame.max_temp_c >= (self.capabilities.thermal_hold_limit_c - 3.0),
            "manual_release_instructions": [
                "1. Support the arm wrist gently by hand before disabling torque if elevated.",
                "2. Inspect jaws and neighboring objects visually (check for peeled tape, snagged cables, or wedged pieces).",
                "3. Gently clear the stuck/colliding object without forcing servo gears.",
                "4. Confirm Torque_Enable=0 and inspect calibration/board anchor before any re-run.",
            ],
            "incident_card_path": str(card_path),
        }
        card_path.write_text(json.dumps(incident_card, indent=2) + "\n", encoding="utf-8")
        raise FirstResponderHaltError(
            f"FIRST_RESPONDER_HALT ({anomaly_type}): {escalation_reason} | "
            f"Incident Card written to {card_path} | DO NOT blind-retract or park_and_close.",
            incident_card=incident_card,
        )
