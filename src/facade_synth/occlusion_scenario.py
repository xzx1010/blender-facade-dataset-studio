"""Combined urban-occlusion scene truth and frozen level assessment."""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np

from .seed_v31.projection import extract_visible_polyline_segments, polyline_length


OCCLUSION_SCENARIO_VERSION = "urban_occlusion_scenario/v1"
OCCLUSION_LEVELS = ("Level0", "Level1", "Level2", "Level3")
OCCLUSION_SOURCE_TYPES = ("vehicle", "vegetation", "street_object")
MINIMUM_SOURCE_CONTRIBUTION = 0.001


@dataclass(frozen=True)
class OcclusionObject:
    """One indexed foreground object contributing to combined occlusion."""

    object_index: int
    object_id: str
    source_type: str

    def __post_init__(self) -> None:
        if (
            isinstance(self.object_index, bool)
            or not isinstance(self.object_index, int)
            or self.object_index < 1
        ):
            raise ValueError("object_index must be a positive integer")
        _require_id(self.object_id, "object_id")
        if self.source_type not in OCCLUSION_SOURCE_TYPES:
            raise ValueError(
                f"source_type must be one of: {', '.join(OCCLUSION_SOURCE_TYPES)}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "object_index": self.object_index,
            "object_id": self.object_id,
            "source_type": self.source_type,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "OcclusionObject":
        return cls(**_mapping(value, "OcclusionObject"))


@dataclass(frozen=True)
class CombinedOcclusionMeasurement:
    """Measured combined occlusion from one final frontmost-object ID pass."""

    facade_visible_ratio: float
    floorline_visible_ratio: float
    combined_facade_occlusion_ratio: float
    combined_floorline_occlusion_ratio: float
    baseline_floorline_length: float
    visible_floorline_length: float
    sources: tuple[Mapping[str, Any], ...]
    per_object: tuple[Mapping[str, Any], ...]

    def __post_init__(self) -> None:
        for name in (
            "facade_visible_ratio",
            "floorline_visible_ratio",
            "combined_facade_occlusion_ratio",
            "combined_floorline_occlusion_ratio",
        ):
            ratio = _finite(getattr(self, name), name)
            if not 0.0 <= ratio <= 1.0:
                raise ValueError(f"{name} must be between 0.0 and 1.0")
            object.__setattr__(self, name, ratio)
        if not math.isclose(
            self.facade_visible_ratio + self.combined_facade_occlusion_ratio,
            1.0,
            abs_tol=2e-6,
        ):
            raise ValueError("facade visible and occlusion ratios must sum to 1.0")
        if not math.isclose(
            self.floorline_visible_ratio + self.combined_floorline_occlusion_ratio,
            1.0,
            abs_tol=2e-6,
        ):
            raise ValueError("floorline visible and occlusion ratios must sum to 1.0")
        baseline = _finite(self.baseline_floorline_length, "baseline_floorline_length")
        visible = _finite(self.visible_floorline_length, "visible_floorline_length")
        if baseline < 0.0 or visible < 0.0 or visible > baseline + 1e-6:
            raise ValueError("floorline lengths must satisfy 0 <= visible <= baseline")
        normalized_sources = _normalize_contributions(
            self.sources,
            id_key="source_type",
            allowed_ids=OCCLUSION_SOURCE_TYPES,
            name="sources",
        )
        normalized_objects = _normalize_contributions(
            self.per_object,
            id_key="object_id",
            allowed_ids=None,
            name="per_object",
            require_source_type=True,
        )
        object.__setattr__(self, "baseline_floorline_length", baseline)
        object.__setattr__(self, "visible_floorline_length", visible)
        object.__setattr__(self, "sources", normalized_sources)
        object.__setattr__(self, "per_object", normalized_objects)

    def to_dict(self) -> dict[str, Any]:
        return {
            "facade_visible_ratio": self.facade_visible_ratio,
            "floorline_visible_ratio": self.floorline_visible_ratio,
            "combined_facade_occlusion_ratio": self.combined_facade_occlusion_ratio,
            "combined_floorline_occlusion_ratio": self.combined_floorline_occlusion_ratio,
            "baseline_floorline_length": self.baseline_floorline_length,
            "visible_floorline_length": self.visible_floorline_length,
            "sources": [dict(item) for item in self.sources],
            "per_object": [dict(item) for item in self.per_object],
        }


@dataclass(frozen=True)
class OcclusionScenario:
    """Immutable decision for one requested combined-occlusion level."""

    scenario_id: str
    version: str
    level: str
    seed: int
    attempt_index: int
    active_source_types: tuple[str, ...]
    source_layout_ids: Mapping[str, str]
    facade_visible_ratio: float
    floorline_visible_ratio: float
    combined_facade_occlusion_ratio: float
    combined_floorline_occlusion_ratio: float
    sources: tuple[Mapping[str, Any], ...]
    per_object: tuple[Mapping[str, Any], ...]
    status: str
    sample_kind: str
    failure_reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_id(self.scenario_id, "scenario_id")
        if self.version != OCCLUSION_SCENARIO_VERSION:
            raise ValueError(f"version must be {OCCLUSION_SCENARIO_VERSION}")
        if self.level not in OCCLUSION_LEVELS:
            raise ValueError(f"level must be one of: {', '.join(OCCLUSION_LEVELS)}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if (
            isinstance(self.attempt_index, bool)
            or not isinstance(self.attempt_index, int)
            or self.attempt_index < 0
        ):
            raise ValueError("attempt_index must be a non-negative integer")
        active = tuple(self.active_source_types)
        if len(active) != len(set(active)) or any(
            item not in OCCLUSION_SOURCE_TYPES for item in active
        ):
            raise ValueError("active_source_types must contain unique supported sources")
        layouts = _mapping(self.source_layout_ids, "source_layout_ids")
        if any(key not in OCCLUSION_SOURCE_TYPES for key in layouts):
            raise ValueError("source_layout_ids keys must be supported source types")
        for key, value in layouts.items():
            _require_id(value, f"source_layout_ids.{key}")
        for name in (
            "facade_visible_ratio",
            "floorline_visible_ratio",
            "combined_facade_occlusion_ratio",
            "combined_floorline_occlusion_ratio",
        ):
            ratio = _finite(getattr(self, name), name)
            if not 0.0 <= ratio <= 1.0:
                raise ValueError(f"{name} must be between 0.0 and 1.0")
            object.__setattr__(self, name, ratio)
        if self.status not in {"passed", "failed"}:
            raise ValueError("status must be passed or failed")
        if self.sample_kind not in {"trainable", "diagnostic"}:
            raise ValueError("sample_kind must be trainable or diagnostic")
        reasons = tuple(self.failure_reasons)
        if self.status == "passed" and reasons:
            raise ValueError("passed scenario cannot contain failure_reasons")
        if self.status == "failed" and self.sample_kind != "diagnostic":
            raise ValueError("failed scenario must be diagnostic")
        object.__setattr__(self, "active_source_types", active)
        object.__setattr__(self, "source_layout_ids", MappingProxyType(layouts))
        object.__setattr__(self, "sources", tuple(self.sources))
        object.__setattr__(self, "per_object", tuple(self.per_object))
        object.__setattr__(self, "failure_reasons", reasons)

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "version": self.version,
            "level": self.level,
            "seed": self.seed,
            "attempt_index": self.attempt_index,
            "active_source_types": list(self.active_source_types),
            "source_layout_ids": dict(self.source_layout_ids),
            "facade_visible_ratio": self.facade_visible_ratio,
            "floorline_visible_ratio": self.floorline_visible_ratio,
            "combined_facade_occlusion_ratio": self.combined_facade_occlusion_ratio,
            "combined_floorline_occlusion_ratio": self.combined_floorline_occlusion_ratio,
            "sources": [dict(item) for item in self.sources],
            "per_object": [dict(item) for item in self.per_object],
            "status": self.status,
            "sample_kind": self.sample_kind,
            "failure_reasons": list(self.failure_reasons),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "OcclusionScenario":
        data = _mapping(value, "OcclusionScenario")
        data["active_source_types"] = tuple(data.get("active_source_types", ()))
        data["failure_reasons"] = tuple(data.get("failure_reasons", ()))
        data["sources"] = tuple(data.get("sources", ()))
        data["per_object"] = tuple(data.get("per_object", ()))
        return cls(**data)


class OcclusionScenarioController:
    """Assess actual combined render evidence against one frozen level."""

    def __init__(self, level: str, *, seed: int, max_attempts: int = 12) -> None:
        if level not in OCCLUSION_LEVELS:
            raise ValueError(f"level must be one of: {', '.join(OCCLUSION_LEVELS)}")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if (
            isinstance(max_attempts, bool)
            or not isinstance(max_attempts, int)
            or not 1 <= max_attempts <= 100
        ):
            raise ValueError("max_attempts must be an integer between 1 and 100")
        self.level = level
        self.seed = seed
        self.max_attempts = max_attempts

    def assess(
        self,
        measurement: CombinedOcclusionMeasurement,
        *,
        attempt_index: int,
        source_layout_ids: Mapping[str, str],
    ) -> OcclusionScenario:
        if not isinstance(measurement, CombinedOcclusionMeasurement):
            raise ValueError("measurement must be a CombinedOcclusionMeasurement")
        if (
            isinstance(attempt_index, bool)
            or not isinstance(attempt_index, int)
            or not 0 <= attempt_index < self.max_attempts
        ):
            raise ValueError("attempt_index must be within the configured attempt range")
        source_records = {item["source_type"]: item for item in measurement.sources}
        active = tuple(
            source_type
            for source_type in OCCLUSION_SOURCE_TYPES
            if source_records[source_type]["floorline_occlusion_contribution"]
            >= MINIMUM_SOURCE_CONTRIBUTION
        )
        ratio = measurement.combined_floorline_occlusion_ratio
        reasons = _failure_reasons(
            self.level,
            ratio,
            active,
            facade_ratio=measurement.combined_facade_occlusion_ratio,
        )
        passed = not reasons
        return OcclusionScenario(
            scenario_id=f"occlusion_{self.seed}_{self.level.lower()}_{attempt_index:03d}",
            version=OCCLUSION_SCENARIO_VERSION,
            level=self.level,
            seed=self.seed,
            attempt_index=attempt_index,
            active_source_types=active,
            source_layout_ids=source_layout_ids,
            facade_visible_ratio=measurement.facade_visible_ratio,
            floorline_visible_ratio=measurement.floorline_visible_ratio,
            combined_facade_occlusion_ratio=measurement.combined_facade_occlusion_ratio,
            combined_floorline_occlusion_ratio=measurement.combined_floorline_occlusion_ratio,
            sources=measurement.sources,
            per_object=measurement.per_object,
            status="passed" if passed else "failed",
            sample_kind="trainable" if passed else "diagnostic",
            failure_reasons=reasons,
        )

    def closest(self, scenarios: Sequence[OcclusionScenario]) -> OcclusionScenario:
        if not scenarios:
            raise ValueError("scenarios must contain at least one result")
        passed = [item for item in scenarios if item.status == "passed"]
        if passed:
            return passed[0]
        target = {"Level0": 0.0, "Level1": 0.10, "Level2": 0.225, "Level3": 0.225}[
            self.level
        ]
        selected = min(
            scenarios,
            key=lambda item: (
                abs(item.combined_floorline_occlusion_ratio - target),
                item.attempt_index,
            ),
        )
        data = selected.to_dict()
        data["failure_reasons"] = list(
            dict.fromkeys((*selected.failure_reasons, "maximum_attempts_exhausted"))
        )
        return OcclusionScenario.from_dict(data)


def measure_combined_occlusion(
    projected_floorlines: Sequence[Sequence[tuple[int, int]]],
    *,
    baseline_boundary_id_mask: np.ndarray,
    visible_boundary_id_mask: np.ndarray,
    baseline_component_mask: np.ndarray,
    occluder_instance_mask: np.ndarray,
    objects: Sequence[OcclusionObject],
    background_id: int = 8,
) -> CombinedOcclusionMeasurement:
    """Measure unique per-object contributions from a final frontmost ID pass."""

    shape = baseline_boundary_id_mask.shape
    for name, mask in (
        ("baseline_boundary_id_mask", baseline_boundary_id_mask),
        ("visible_boundary_id_mask", visible_boundary_id_mask),
        ("baseline_component_mask", baseline_component_mask),
        ("occluder_instance_mask", occluder_instance_mask),
    ):
        if not isinstance(mask, np.ndarray) or mask.ndim != 2 or mask.shape != shape:
            raise ValueError(f"{name} must be a two-dimensional array with shape {shape}")
    normalized_objects = tuple(objects)
    if any(not isinstance(item, OcclusionObject) for item in normalized_objects):
        raise ValueError("objects must contain OcclusionObject values")
    indices = [item.object_index for item in normalized_objects]
    ids = [item.object_id for item in normalized_objects]
    if len(indices) != len(set(indices)) or len(ids) != len(set(ids)):
        raise ValueError("objects must contain unique object_index and object_id values")
    mask_indices = set(int(item) for item in np.unique(occluder_instance_mask) if item > 0)
    unknown = mask_indices - set(indices)
    if unknown:
        raise ValueError("occluder_instance_mask contains an unknown object index")

    baseline_length = _visible_floorline_length(
        projected_floorlines, baseline_boundary_id_mask
    )
    visible_length = _visible_floorline_length(
        projected_floorlines, visible_boundary_id_mask
    )
    visible_length = min(baseline_length, visible_length)
    floorline_occlusion = (
        max(0.0, baseline_length - visible_length) / baseline_length
        if baseline_length > 0.0
        else 0.0
    )
    baseline_facade = baseline_component_mask != int(background_id)
    facade_denominator = int(np.count_nonzero(baseline_facade))
    foreground = occluder_instance_mask > 0
    facade_occlusion = (
        float(np.count_nonzero(baseline_facade & foreground) / facade_denominator)
        if facade_denominator
        else 0.0
    )

    per_object: list[dict[str, Any]] = []
    for item in normalized_objects:
        pixels = occluder_instance_mask == item.object_index
        facade_contribution = (
            float(np.count_nonzero(baseline_facade & pixels) / facade_denominator)
            if facade_denominator
            else 0.0
        )
        boundary_without_object = baseline_boundary_id_mask.copy()
        boundary_without_object[pixels] = 0
        length_without_object = _visible_floorline_length(
            projected_floorlines, boundary_without_object
        )
        floorline_contribution = (
            max(0.0, baseline_length - length_without_object) / baseline_length
            if baseline_length > 0.0
            else 0.0
        )
        per_object.append(
            {
                "object_id": item.object_id,
                "source_type": item.source_type,
                "object_index": item.object_index,
                "facade_occlusion_contribution": round(
                    min(1.0, facade_contribution), 6
                ),
                "floorline_occlusion_contribution": round(
                    min(1.0, floorline_contribution), 6
                ),
            }
        )

    sources = []
    for source_type in OCCLUSION_SOURCE_TYPES:
        records = [item for item in per_object if item["source_type"] == source_type]
        sources.append(
            {
                "source_type": source_type,
                "object_count": len(records),
                "facade_occlusion_contribution": round(
                    min(
                        1.0,
                        sum(item["facade_occlusion_contribution"] for item in records),
                    ),
                    6,
                ),
                "floorline_occlusion_contribution": round(
                    min(
                        1.0,
                        sum(
                            item["floorline_occlusion_contribution"]
                            for item in records
                        ),
                    ),
                    6,
                ),
            }
        )
    return CombinedOcclusionMeasurement(
        facade_visible_ratio=round(max(0.0, 1.0 - facade_occlusion), 6),
        floorline_visible_ratio=round(max(0.0, 1.0 - floorline_occlusion), 6),
        combined_facade_occlusion_ratio=round(min(1.0, facade_occlusion), 6),
        combined_floorline_occlusion_ratio=round(min(1.0, floorline_occlusion), 6),
        baseline_floorline_length=round(baseline_length, 6),
        visible_floorline_length=round(visible_length, 6),
        sources=tuple(sources),
        per_object=tuple(per_object),
    )


def _failure_reasons(
    level: str,
    ratio: float,
    active: tuple[str, ...],
    *,
    facade_ratio: float,
) -> tuple[str, ...]:
    reasons: list[str] = []
    if facade_ratio > 0.30 and not math.isclose(facade_ratio, 0.30, abs_tol=1e-9):
        reasons.append("combined_facade_occlusion_above_training_limit")
    if ratio > 0.30 and not math.isclose(ratio, 0.30, abs_tol=1e-9):
        reasons.append("combined_floorline_occlusion_above_training_limit")
    if level == "Level0":
        if ratio > 0.001 and not math.isclose(ratio, 0.001, abs_tol=1e-9):
            reasons.append("combined_floorline_occlusion_above_level0")
        if active:
            reasons.append("level0_has_effective_occlusion_source")
    elif level == "Level1":
        if ratio < 0.001 and not math.isclose(ratio, 0.001, abs_tol=1e-9):
            reasons.append("combined_floorline_occlusion_below_level1")
        if ratio > 0.15 and not math.isclose(ratio, 0.15, abs_tol=1e-9):
            reasons.append("combined_floorline_occlusion_above_level1")
        if not active:
            reasons.append("level1_requires_effective_occlusion_source")
    elif level == "Level2":
        if ratio < 0.15 and not math.isclose(ratio, 0.15, abs_tol=1e-9):
            reasons.append("combined_floorline_occlusion_below_level2")
        if ratio > 0.30 and not math.isclose(ratio, 0.30, abs_tol=1e-9):
            reasons.append("combined_floorline_occlusion_above_level2")
        if not 1 <= len(active) <= 2:
            reasons.append("level2_requires_one_or_two_effective_sources")
    else:
        if ratio < 0.15 and not math.isclose(ratio, 0.15, abs_tol=1e-9):
            reasons.append("combined_floorline_occlusion_below_level3")
        if ratio > 0.30 and not math.isclose(ratio, 0.30, abs_tol=1e-9):
            reasons.append("combined_floorline_occlusion_above_level3")
        if set(active) != set(OCCLUSION_SOURCE_TYPES):
            reasons.append("level3_requires_three_effective_sources")
    return tuple(dict.fromkeys(reasons))


def _normalize_contributions(
    values: Sequence[Mapping[str, Any]],
    *,
    id_key: str,
    allowed_ids: tuple[str, ...] | None,
    name: str,
    require_source_type: bool = False,
) -> tuple[Mapping[str, Any], ...]:
    normalized = []
    seen: set[str] = set()
    for index, item in enumerate(values):
        record = _mapping(item, f"{name}[{index}]")
        identifier = record.get(id_key)
        _require_id(identifier, f"{name}[{index}].{id_key}")
        if identifier in seen:
            raise ValueError(f"{name} {id_key} values must be unique")
        if allowed_ids is not None and identifier not in allowed_ids:
            raise ValueError(f"{name}[{index}].{id_key} is unsupported")
        seen.add(identifier)
        if require_source_type:
            source_type = record.get("source_type")
            if source_type not in OCCLUSION_SOURCE_TYPES:
                raise ValueError(f"{name}[{index}].source_type is unsupported")
            object_index = record.get("object_index")
            if (
                isinstance(object_index, bool)
                or not isinstance(object_index, int)
                or object_index < 1
            ):
                raise ValueError(f"{name}[{index}].object_index must be positive")
        else:
            object_count = record.get("object_count")
            if (
                isinstance(object_count, bool)
                or not isinstance(object_count, int)
                or object_count < 0
            ):
                raise ValueError(f"{name}[{index}].object_count must be non-negative")
        for key in (
            "facade_occlusion_contribution",
            "floorline_occlusion_contribution",
        ):
            contribution = _finite(record.get(key), f"{name}[{index}].{key}")
            if not 0.0 <= contribution <= 1.0:
                raise ValueError(f"{name}[{index}].{key} must be between 0.0 and 1.0")
            record[key] = contribution
        normalized.append(MappingProxyType(record))
    if allowed_ids is not None and set(seen) != set(allowed_ids):
        raise ValueError(f"{name} must contain all supported source types")
    return tuple(normalized)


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


def _mapping(value: Mapping[str, Any], name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return dict(value)


def _require_id(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _finite(value: object, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{name} must be a finite number")
    return float(value)
