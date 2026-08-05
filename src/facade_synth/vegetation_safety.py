"""Rendered-evidence safety checks for procedural vegetation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np

from .seed_v31.projection import extract_visible_polyline_segments, polyline_length


VEGETATION_SAFETY_VERSION = "vegetation_safety/v1"
MAX_VEGETATION_FACADE_OCCLUSION = 0.15
MAX_VEGETATION_FLOORLINE_OCCLUSION = 0.15
MAX_PRIMARY_WINDOW_OCCLUSION = 0.30
MIN_ASSESSED_WINDOW_PIXELS = 16


@dataclass(frozen=True)
class VegetationSafetyMeasurement:
    vegetation_facade_occlusion_ratio: float
    vegetation_floorline_occlusion_ratio: float
    vegetation_window_occlusion_ratio: float
    max_window_occlusion_ratio: float
    assessed_window_count: int
    baseline_floorline_length: float
    visible_floorline_length: float
    per_vegetation: tuple[Mapping[str, Any], ...]

    def __post_init__(self) -> None:
        for name in (
            "vegetation_facade_occlusion_ratio",
            "vegetation_floorline_occlusion_ratio",
            "vegetation_window_occlusion_ratio",
            "max_window_occlusion_ratio",
        ):
            value = _finite(getattr(self, name), name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0.0 and 1.0")
            object.__setattr__(self, name, value)
        if isinstance(self.assessed_window_count, bool) or not isinstance(self.assessed_window_count, int) or self.assessed_window_count < 0:
            raise ValueError("assessed_window_count must be a non-negative integer")
        baseline = _finite(self.baseline_floorline_length, "baseline_floorline_length")
        visible = _finite(self.visible_floorline_length, "visible_floorline_length")
        if baseline < 0.0 or visible < 0.0 or visible > baseline + 1e-6:
            raise ValueError("floorline lengths must satisfy 0 <= visible <= baseline")
        normalized: list[Mapping[str, Any]] = []
        seen: set[str] = set()
        for index, item in enumerate(self.per_vegetation):
            if not isinstance(item, Mapping):
                raise ValueError(f"per_vegetation[{index}] must be an object")
            record = dict(item)
            vegetation_id = record.get("vegetation_id")
            if not isinstance(vegetation_id, str) or not vegetation_id.strip() or vegetation_id in seen:
                raise ValueError("per_vegetation vegetation_id values must be unique and non-empty")
            seen.add(vegetation_id)
            for key in (
                "facade_occlusion_contribution",
                "floorline_occlusion_contribution",
                "window_occlusion_contribution",
            ):
                value = _finite(record.get(key), f"per_vegetation[{index}].{key}")
                if not 0.0 <= value <= 1.0:
                    raise ValueError(f"per_vegetation[{index}].{key} must be between 0.0 and 1.0")
                record[key] = value
            normalized.append(MappingProxyType(record))
        object.__setattr__(self, "baseline_floorline_length", baseline)
        object.__setattr__(self, "visible_floorline_length", visible)
        object.__setattr__(self, "per_vegetation", tuple(normalized))


@dataclass(frozen=True)
class VegetationSafetyAssessment:
    controller_version: str
    attempt_count: int
    vegetation_facade_occlusion_ratio: float
    vegetation_floorline_occlusion_ratio: float
    vegetation_window_occlusion_ratio: float
    max_window_occlusion_ratio: float
    assessed_window_count: int
    status: str
    sample_kind: str
    failure_reasons: tuple[str, ...]
    per_vegetation: tuple[Mapping[str, Any], ...]
    baseline_floorline_length: float
    visible_floorline_length: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "controller_version": self.controller_version,
            "attempt_count": self.attempt_count,
            "vegetation_facade_occlusion_ratio": self.vegetation_facade_occlusion_ratio,
            "vegetation_floorline_occlusion_ratio": self.vegetation_floorline_occlusion_ratio,
            "vegetation_window_occlusion_ratio": self.vegetation_window_occlusion_ratio,
            "max_window_occlusion_ratio": self.max_window_occlusion_ratio,
            "assessed_window_count": self.assessed_window_count,
            "status": self.status,
            "sample_kind": self.sample_kind,
            "failure_reasons": list(self.failure_reasons),
            "per_vegetation": [dict(item) for item in self.per_vegetation],
            "baseline_floorline_length": self.baseline_floorline_length,
            "visible_floorline_length": self.visible_floorline_length,
        }


class VegetationSafetyController:
    """Fail closed when vegetation obscures the target facade evidence."""

    def __init__(self, *, max_attempts: int = 12) -> None:
        if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or not 1 <= max_attempts <= 100:
            raise ValueError("max_attempts must be an integer between 1 and 100")
        self.max_attempts = max_attempts

    def assess(
        self,
        measurement: VegetationSafetyMeasurement,
        *,
        attempt_count: int,
    ) -> VegetationSafetyAssessment:
        if not isinstance(measurement, VegetationSafetyMeasurement):
            raise ValueError("measurement must be a VegetationSafetyMeasurement")
        if isinstance(attempt_count, bool) or not isinstance(attempt_count, int) or not 1 <= attempt_count <= self.max_attempts:
            raise ValueError("attempt_count must be within the configured attempt range")
        reasons: list[str] = []
        if measurement.vegetation_facade_occlusion_ratio > MAX_VEGETATION_FACADE_OCCLUSION:
            reasons.append("vegetation_facade_occlusion_above_limit")
        if measurement.vegetation_floorline_occlusion_ratio > MAX_VEGETATION_FLOORLINE_OCCLUSION:
            reasons.append("vegetation_floorline_occlusion_above_limit")
        if measurement.max_window_occlusion_ratio > MAX_PRIMARY_WINDOW_OCCLUSION:
            reasons.append("vegetation_window_occlusion_above_limit")
        passed = not reasons
        return VegetationSafetyAssessment(
            controller_version=VEGETATION_SAFETY_VERSION,
            attempt_count=attempt_count,
            vegetation_facade_occlusion_ratio=measurement.vegetation_facade_occlusion_ratio,
            vegetation_floorline_occlusion_ratio=measurement.vegetation_floorline_occlusion_ratio,
            vegetation_window_occlusion_ratio=measurement.vegetation_window_occlusion_ratio,
            max_window_occlusion_ratio=measurement.max_window_occlusion_ratio,
            assessed_window_count=measurement.assessed_window_count,
            status="passed" if passed else "failed",
            sample_kind="trainable" if passed else "diagnostic",
            failure_reasons=tuple(reasons),
            per_vegetation=measurement.per_vegetation,
            baseline_floorline_length=measurement.baseline_floorline_length,
            visible_floorline_length=measurement.visible_floorline_length,
        )

    def closest(
        self,
        assessments: Sequence[VegetationSafetyAssessment],
    ) -> VegetationSafetyAssessment:
        if not assessments:
            raise ValueError("assessments must contain at least one result")
        passed = [item for item in assessments if item.status == "passed"]
        if passed:
            return passed[0]
        selected = min(
            assessments,
            key=lambda item: (
                max(0.0, item.vegetation_facade_occlusion_ratio - MAX_VEGETATION_FACADE_OCCLUSION)
                + max(0.0, item.vegetation_floorline_occlusion_ratio - MAX_VEGETATION_FLOORLINE_OCCLUSION)
                + max(0.0, item.max_window_occlusion_ratio - MAX_PRIMARY_WINDOW_OCCLUSION),
                item.attempt_count,
            ),
        )
        reasons = tuple(dict.fromkeys((*selected.failure_reasons, "maximum_attempts_exhausted")))
        return VegetationSafetyAssessment(
            controller_version=selected.controller_version,
            attempt_count=self.max_attempts,
            vegetation_facade_occlusion_ratio=selected.vegetation_facade_occlusion_ratio,
            vegetation_floorline_occlusion_ratio=selected.vegetation_floorline_occlusion_ratio,
            vegetation_window_occlusion_ratio=selected.vegetation_window_occlusion_ratio,
            max_window_occlusion_ratio=selected.max_window_occlusion_ratio,
            assessed_window_count=selected.assessed_window_count,
            status="failed",
            sample_kind="diagnostic",
            failure_reasons=reasons,
            per_vegetation=selected.per_vegetation,
            baseline_floorline_length=selected.baseline_floorline_length,
            visible_floorline_length=selected.visible_floorline_length,
        )


def measure_vegetation_safety(
    projected_floorlines: Sequence[Sequence[tuple[int, int]]],
    *,
    baseline_boundary_id_mask: np.ndarray,
    visible_boundary_id_mask: np.ndarray,
    baseline_component_mask: np.ndarray,
    baseline_window_instance_mask: np.ndarray,
    visible_window_instance_mask: np.ndarray,
    vegetation_instance_mask: np.ndarray,
    vegetation_ids: Sequence[str],
    background_id: int = 8,
) -> VegetationSafetyMeasurement:
    shape = baseline_boundary_id_mask.shape
    for name, mask in (
        ("baseline_boundary_id_mask", baseline_boundary_id_mask),
        ("visible_boundary_id_mask", visible_boundary_id_mask),
        ("baseline_component_mask", baseline_component_mask),
        ("baseline_window_instance_mask", baseline_window_instance_mask),
        ("visible_window_instance_mask", visible_window_instance_mask),
        ("vegetation_instance_mask", vegetation_instance_mask),
    ):
        if not isinstance(mask, np.ndarray) or mask.ndim != 2 or mask.shape != shape:
            raise ValueError(f"{name} must be a two-dimensional array with shape {shape}")
    if len(vegetation_ids) != len(set(vegetation_ids)) or any(
        not isinstance(item, str) or not item for item in vegetation_ids
    ):
        raise ValueError("vegetation_ids must contain unique non-empty strings")

    baseline_length = _visible_floorline_length(projected_floorlines, baseline_boundary_id_mask)
    visible_length = min(
        baseline_length,
        _visible_floorline_length(projected_floorlines, visible_boundary_id_mask),
    )
    floorline_ratio = (
        max(0.0, baseline_length - visible_length) / baseline_length
        if baseline_length > 0.0
        else 0.0
    )
    baseline_facade = baseline_component_mask != int(background_id)
    facade_denominator = int(np.count_nonzero(baseline_facade))
    vegetation_over_facade = baseline_facade & (vegetation_instance_mask > 0)
    facade_ratio = (
        float(np.count_nonzero(vegetation_over_facade) / facade_denominator)
        if facade_denominator
        else 0.0
    )

    window_baseline = baseline_window_instance_mask > 0
    window_denominator = int(np.count_nonzero(window_baseline))
    window_ratio = (
        float(np.count_nonzero(window_baseline & (vegetation_instance_mask > 0)) / window_denominator)
        if window_denominator
        else 0.0
    )
    window_ratios: list[float] = []
    for window_id in np.unique(baseline_window_instance_mask):
        if int(window_id) <= 0:
            continue
        baseline_pixels = baseline_window_instance_mask == window_id
        pixel_count = int(np.count_nonzero(baseline_pixels))
        if pixel_count < MIN_ASSESSED_WINDOW_PIXELS:
            continue
        visible_pixels = int(np.count_nonzero(visible_window_instance_mask == window_id))
        window_ratios.append(max(0.0, pixel_count - visible_pixels) / pixel_count)

    per_vegetation = []
    for instance_index, vegetation_id in enumerate(vegetation_ids, start=1):
        instance_pixels = vegetation_instance_mask == instance_index
        instance_facade = (
            float(np.count_nonzero(baseline_facade & instance_pixels) / facade_denominator)
            if facade_denominator
            else 0.0
        )
        boundary_without_instance = baseline_boundary_id_mask.copy()
        boundary_without_instance[instance_pixels] = 0
        instance_length = _visible_floorline_length(projected_floorlines, boundary_without_instance)
        instance_floorline = (
            max(0.0, baseline_length - instance_length) / baseline_length
            if baseline_length > 0.0
            else 0.0
        )
        instance_window = (
            float(np.count_nonzero(window_baseline & instance_pixels) / window_denominator)
            if window_denominator
            else 0.0
        )
        per_vegetation.append(
            {
                "vegetation_id": vegetation_id,
                "facade_occlusion_contribution": round(min(1.0, instance_facade), 6),
                "floorline_occlusion_contribution": round(min(1.0, instance_floorline), 6),
                "window_occlusion_contribution": round(min(1.0, instance_window), 6),
            }
        )
    return VegetationSafetyMeasurement(
        vegetation_facade_occlusion_ratio=round(min(1.0, facade_ratio), 6),
        vegetation_floorline_occlusion_ratio=round(min(1.0, floorline_ratio), 6),
        vegetation_window_occlusion_ratio=round(min(1.0, window_ratio), 6),
        max_window_occlusion_ratio=round(min(1.0, max(window_ratios, default=0.0)), 6),
        assessed_window_count=len(window_ratios),
        baseline_floorline_length=round(baseline_length, 6),
        visible_floorline_length=round(visible_length, 6),
        per_vegetation=tuple(per_vegetation),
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
