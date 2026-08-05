"""Deterministic vehicle occlusion measurement and target-band decisions."""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np

from .seed_v31.projection import extract_visible_polyline_segments, polyline_length


OCCLUSION_CONTROLLER_VERSION = "vehicle_occlusion/v1"
SUPPORTED_OCCLUSION_TARGETS = (0.0, 0.10, 0.30, 0.50)


@dataclass(frozen=True)
class OcclusionTarget:
    requested_ratio: float
    minimum_ratio: float
    maximum_ratio: float
    sample_kind: str

    def __post_init__(self) -> None:
        for name, value in (
            ("requested_ratio", self.requested_ratio),
            ("minimum_ratio", self.minimum_ratio),
            ("maximum_ratio", self.maximum_ratio),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be a finite number")
        if not 0.0 <= self.minimum_ratio <= self.maximum_ratio <= 1.0:
            raise ValueError("occlusion target range must be within 0.0..1.0")
        if not self.minimum_ratio <= self.requested_ratio <= self.maximum_ratio:
            raise ValueError("requested_ratio must be inside the target range")
        if self.sample_kind not in {"trainable", "diagnostic"}:
            raise ValueError("sample_kind must be trainable or diagnostic")


@dataclass(frozen=True)
class OcclusionMeasurement:
    vehicle_floorline_occlusion_ratio: float
    vehicle_facade_occlusion_ratio: float
    baseline_floorline_length: float
    visible_floorline_length: float
    per_vehicle: tuple[Mapping[str, Any], ...]

    def __post_init__(self) -> None:
        for name, value in (
            ("vehicle_floorline_occlusion_ratio", self.vehicle_floorline_occlusion_ratio),
            ("vehicle_facade_occlusion_ratio", self.vehicle_facade_occlusion_ratio),
        ):
            ratio = _finite(value, name)
            if not 0.0 <= ratio <= 1.0:
                raise ValueError(f"{name} must be between 0.0 and 1.0")
            object.__setattr__(self, name, ratio)
        baseline = _finite(self.baseline_floorline_length, "baseline_floorline_length")
        visible = _finite(self.visible_floorline_length, "visible_floorline_length")
        if baseline < 0.0 or visible < 0.0 or visible > baseline + 1e-6:
            raise ValueError("floorline lengths must satisfy 0 <= visible <= baseline")
        normalized: list[Mapping[str, Any]] = []
        seen: set[str] = set()
        for index, item in enumerate(self.per_vehicle):
            if not isinstance(item, Mapping):
                raise ValueError(f"per_vehicle[{index}] must be an object")
            record = dict(item)
            vehicle_id = record.get("vehicle_id")
            if not isinstance(vehicle_id, str) or not vehicle_id.strip() or vehicle_id in seen:
                raise ValueError("per_vehicle vehicle_id values must be unique and non-empty")
            seen.add(vehicle_id)
            for key in ("facade_occlusion_contribution", "floorline_occlusion_contribution"):
                value = _finite(record.get(key), f"per_vehicle[{index}].{key}")
                if not 0.0 <= value <= 1.0:
                    raise ValueError(f"per_vehicle[{index}].{key} must be between 0.0 and 1.0")
                record[key] = value
            normalized.append(MappingProxyType(record))
        object.__setattr__(self, "baseline_floorline_length", baseline)
        object.__setattr__(self, "visible_floorline_length", visible)
        object.__setattr__(self, "per_vehicle", tuple(normalized))


@dataclass(frozen=True)
class OcclusionAssessment:
    controller_version: str
    requested_floorline_occlusion_ratio: float
    achieved_floorline_occlusion_ratio: float
    vehicle_facade_occlusion_ratio: float
    attempt_count: int
    status: str
    sample_kind: str
    failure_reasons: tuple[str, ...]
    per_vehicle: tuple[Mapping[str, Any], ...]

    def __post_init__(self) -> None:
        if self.controller_version != OCCLUSION_CONTROLLER_VERSION:
            raise ValueError(f"controller_version must be {OCCLUSION_CONTROLLER_VERSION}")
        for name in (
            "requested_floorline_occlusion_ratio",
            "achieved_floorline_occlusion_ratio",
            "vehicle_facade_occlusion_ratio",
        ):
            ratio = _finite(getattr(self, name), name)
            if not 0.0 <= ratio <= 1.0:
                raise ValueError(f"{name} must be between 0.0 and 1.0")
            object.__setattr__(self, name, ratio)
        if isinstance(self.attempt_count, bool) or not isinstance(self.attempt_count, int) or self.attempt_count < 1:
            raise ValueError("attempt_count must be a positive integer")
        if self.status not in {"passed", "failed"}:
            raise ValueError("status must be passed or failed")
        if self.sample_kind not in {"trainable", "diagnostic"}:
            raise ValueError("sample_kind must be trainable or diagnostic")
        if self.status == "passed" and self.failure_reasons:
            raise ValueError("passed assessment cannot contain failure_reasons")

    def to_dict(self) -> dict[str, Any]:
        return {
            "controller_version": self.controller_version,
            "requested_floorline_occlusion_ratio": self.requested_floorline_occlusion_ratio,
            "achieved_floorline_occlusion_ratio": self.achieved_floorline_occlusion_ratio,
            "vehicle_facade_occlusion_ratio": self.vehicle_facade_occlusion_ratio,
            "attempt_count": self.attempt_count,
            "status": self.status,
            "sample_kind": self.sample_kind,
            "failure_reasons": list(self.failure_reasons),
            "per_vehicle": [dict(item) for item in self.per_vehicle],
        }


class OcclusionController:
    """Evaluate real rendered evidence against frozen vehicle occlusion bands."""

    def __init__(self, requested_ratio: float, *, max_attempts: int = 12) -> None:
        self.target = occlusion_target(requested_ratio)
        if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or not 1 <= max_attempts <= 100:
            raise ValueError("max_attempts must be an integer between 1 and 100")
        self.max_attempts = max_attempts

    def assess(self, measurement: OcclusionMeasurement, *, attempt_count: int) -> OcclusionAssessment:
        if not isinstance(measurement, OcclusionMeasurement):
            raise ValueError("measurement must be an OcclusionMeasurement")
        if isinstance(attempt_count, bool) or not isinstance(attempt_count, int) or not 1 <= attempt_count <= self.max_attempts:
            raise ValueError("attempt_count must be within the configured attempt range")
        achieved = measurement.vehicle_floorline_occlusion_ratio
        passed = self.target.minimum_ratio <= achieved <= self.target.maximum_ratio
        reasons: tuple[str, ...] = ()
        if not passed:
            direction = "below" if achieved < self.target.minimum_ratio else "above"
            reasons = (f"vehicle_floorline_occlusion_{direction}_target",)
        sample_kind = self.target.sample_kind if passed else "diagnostic"
        return OcclusionAssessment(
            controller_version=OCCLUSION_CONTROLLER_VERSION,
            requested_floorline_occlusion_ratio=self.target.requested_ratio,
            achieved_floorline_occlusion_ratio=achieved,
            vehicle_facade_occlusion_ratio=measurement.vehicle_facade_occlusion_ratio,
            attempt_count=attempt_count,
            status="passed" if passed else "failed",
            sample_kind=sample_kind,
            failure_reasons=reasons,
            per_vehicle=measurement.per_vehicle,
        )

    def closest(self, assessments: Sequence[OcclusionAssessment]) -> OcclusionAssessment:
        if not assessments:
            raise ValueError("assessments must contain at least one result")
        passed = [item for item in assessments if item.status == "passed"]
        if passed:
            return passed[0]
        selected = min(
            assessments,
            key=lambda item: (
                abs(item.achieved_floorline_occlusion_ratio - self.target.requested_ratio),
                item.attempt_count,
            ),
        )
        reasons = tuple(dict.fromkeys((*selected.failure_reasons, "maximum_attempts_exhausted")))
        return OcclusionAssessment(
            controller_version=selected.controller_version,
            requested_floorline_occlusion_ratio=selected.requested_floorline_occlusion_ratio,
            achieved_floorline_occlusion_ratio=selected.achieved_floorline_occlusion_ratio,
            vehicle_facade_occlusion_ratio=selected.vehicle_facade_occlusion_ratio,
            attempt_count=self.max_attempts,
            status="failed",
            sample_kind="diagnostic",
            failure_reasons=reasons,
            per_vehicle=selected.per_vehicle,
        )


def occlusion_target(requested_ratio: float) -> OcclusionTarget:
    ratio = _finite(requested_ratio, "requested_ratio")
    for supported in SUPPORTED_OCCLUSION_TARGETS:
        if math.isclose(ratio, supported, abs_tol=1e-9):
            if supported == 0.0:
                return OcclusionTarget(0.0, 0.0, 0.001, "trainable")
            if supported == 0.10:
                return OcclusionTarget(0.10, 0.08, 0.12, "trainable")
            if supported == 0.30:
                return OcclusionTarget(0.30, 0.27, 0.30, "trainable")
            return OcclusionTarget(0.50, 0.45, 0.55, "diagnostic")
    raise ValueError("requested_ratio must be one of: 0.0, 0.1, 0.3, 0.5")


def measure_vehicle_occlusion(
    projected_floorlines: Sequence[Sequence[tuple[int, int]]],
    *,
    baseline_boundary_id_mask: np.ndarray,
    visible_boundary_id_mask: np.ndarray,
    baseline_component_mask: np.ndarray,
    vehicle_instance_mask: np.ndarray,
    vehicle_ids: Sequence[str],
    background_id: int = 8,
) -> OcclusionMeasurement:
    """Measure vehicle-only occlusion from actual rendered ID passes."""

    shape = baseline_boundary_id_mask.shape
    for name, mask in (
        ("baseline_boundary_id_mask", baseline_boundary_id_mask),
        ("visible_boundary_id_mask", visible_boundary_id_mask),
        ("baseline_component_mask", baseline_component_mask),
        ("vehicle_instance_mask", vehicle_instance_mask),
    ):
        if not isinstance(mask, np.ndarray) or mask.ndim != 2 or mask.shape != shape:
            raise ValueError(f"{name} must be a two-dimensional array with shape {shape}")
    if len(vehicle_ids) != len(set(vehicle_ids)) or any(not isinstance(item, str) or not item for item in vehicle_ids):
        raise ValueError("vehicle_ids must contain unique non-empty strings")

    baseline_length = _visible_floorline_length(projected_floorlines, baseline_boundary_id_mask)
    visible_length = _visible_floorline_length(projected_floorlines, visible_boundary_id_mask)
    visible_length = min(baseline_length, visible_length)
    floorline_ratio = (
        max(0.0, baseline_length - visible_length) / baseline_length
        if baseline_length > 0.0
        else 0.0
    )
    baseline_facade = baseline_component_mask != int(background_id)
    facade_denominator = int(np.count_nonzero(baseline_facade))
    vehicle_over_facade = baseline_facade & (vehicle_instance_mask > 0)
    facade_ratio = (
        float(np.count_nonzero(vehicle_over_facade) / facade_denominator)
        if facade_denominator
        else 0.0
    )

    per_vehicle = []
    for instance_index, vehicle_id in enumerate(vehicle_ids, start=1):
        instance_pixels = vehicle_instance_mask == instance_index
        instance_facade_ratio = (
            float(np.count_nonzero(baseline_facade & instance_pixels) / facade_denominator)
            if facade_denominator
            else 0.0
        )
        boundary_without_instance = baseline_boundary_id_mask.copy()
        boundary_without_instance[instance_pixels] = 0
        length_without_instance = _visible_floorline_length(
            projected_floorlines, boundary_without_instance
        )
        instance_floorline_ratio = (
            max(0.0, baseline_length - length_without_instance) / baseline_length
            if baseline_length > 0.0
            else 0.0
        )
        per_vehicle.append(
            {
                "vehicle_id": vehicle_id,
                "facade_occlusion_contribution": round(min(1.0, instance_facade_ratio), 6),
                "floorline_occlusion_contribution": round(min(1.0, instance_floorline_ratio), 6),
            }
        )
    return OcclusionMeasurement(
        vehicle_floorline_occlusion_ratio=round(min(1.0, floorline_ratio), 6),
        vehicle_facade_occlusion_ratio=round(min(1.0, facade_ratio), 6),
        baseline_floorline_length=round(baseline_length, 6),
        visible_floorline_length=round(visible_length, 6),
        per_vehicle=tuple(per_vehicle),
    )


def _visible_floorline_length(
    projected_floorlines: Sequence[Sequence[tuple[int, int]]],
    boundary_id_mask: np.ndarray,
) -> float:
    total = 0.0
    for boundary_index, polyline in enumerate(projected_floorlines, start=1):
        projected = [(int(point[0]), int(point[1])) for point in polyline]
        if polyline_length(projected) < 1.0:
            continue
        segments = extract_visible_polyline_segments(
            projected,
            boundary_id_mask == boundary_index,
            tolerance_px=1,
            minimum_length_px=1.0,
        )
        total += sum(polyline_length(segment) for segment in segments)
    return total


def _finite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number")
    return float(value)
