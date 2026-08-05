"""Task-specific scene-truth visibility gates."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np
from PIL import Image

from .contracts import TaskKind, TaskVisibilityGate
from .runtime import RuntimeGateError


class VisibilityGateError(RuntimeGateError):
    """Raised when a rendered sample cannot enter a trainable package."""

    def __init__(self, sample_id: str, assessment: "VisibilityAssessment") -> None:
        self.sample_id = sample_id
        self.assessment = assessment
        codes = ", ".join(str(check["code"]) for check in assessment.failed_checks)
        super().__init__(f"sample {sample_id} failed visibility gate: {codes}")


@dataclass(frozen=True)
class VisibilityAssessment:
    """Immutable result of evaluating one rendered Facade Sample."""

    passed: bool
    metrics: Mapping[str, float]
    failed_checks: tuple[Mapping[str, Any], ...]
    gate_version: str

    @property
    def sample_kind(self) -> str:
        return "trainable" if self.passed else "diagnostic"

    @property
    def visibility_status(self) -> str:
        return "passed" if self.passed else "failed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_kind": self.sample_kind,
            "visibility_status": self.visibility_status,
            "gate_version": self.gate_version,
            "metrics": {key: float(value) for key, value in self.metrics.items()},
            "failed_checks": [dict(check) for check in self.failed_checks],
        }


def evaluate_task_visibility(
    metadata: Mapping[str, Any],
    sample_root: Path | str,
    gate: TaskVisibilityGate,
    *,
    task: TaskKind = TaskKind.FLOORLINE_HEATMAP,
) -> VisibilityAssessment:
    """Evaluate floorline evidence without changing labels or rendering.

    Non-floorline tasks retain their existing task-specific validation until a
    later BR defines their independent visibility curriculum.
    """

    if task is not TaskKind.FLOORLINE_HEATMAP:
        return VisibilityAssessment(
            passed=True,
            metrics=MappingProxyType({}),
            failed_checks=(),
            gate_version=gate.gate_version,
        )

    root = Path(sample_root)
    image = metadata.get("image")
    labels = metadata.get("labels")
    building = metadata.get("building")
    geometry = metadata.get("geometry")
    if not all(isinstance(value, Mapping) for value in (image, labels, building, geometry)):
        raise ValueError("visibility assessment requires image, labels, building, and geometry metadata")

    width = _positive_int(image.get("width"), "image.width")
    height = _positive_int(image.get("height"), "image.height")
    facade = _load_mask(root, labels["facade_mask_path"], width, height, "facade_mask_path")
    heatmap = _load_mask(root, labels["floorline_heatmap_path"], width, height, "floorline_heatmap_path")
    facade_pixels = int(np.count_nonzero(facade))
    total_pixels = width * height
    target_area_ratio = float(facade_pixels / total_pixels) if total_pixels else 0.0
    heatmap_pixels = int(np.count_nonzero(heatmap))
    heatmap_valid_ratio = float(heatmap_pixels / facade_pixels) if facade_pixels else 0.0

    boundaries = geometry.get("floorline_boundaries")
    if not isinstance(boundaries, list):
        boundaries = []
    full_length = sum(_finite_nonnegative(item.get("full_length")) for item in boundaries if isinstance(item, Mapping))
    visible_length = sum(
        _finite_nonnegative(item.get("visible_length")) for item in boundaries if isinstance(item, Mapping)
    )
    total_visible_ratio = min(1.0, visible_length / full_length) if full_length else 0.0
    valid_boundary_count = 0
    for boundary in boundaries:
        if not isinstance(boundary, Mapping):
            continue
        ratio = _finite_nonnegative(boundary.get("visibility_ratio"))
        length = _finite_nonnegative(boundary.get("visible_length"))
        longest = _finite_nonnegative(boundary.get("longest_segment"))
        if (
            ratio >= gate.min_boundary_visibility_ratio
            and length >= gate.min_boundary_visible_length_px
            and longest >= gate.min_longest_segment_px
        ):
            valid_boundary_count += 1

    metrics = MappingProxyType(
        {
            "target_area_ratio": round(target_area_ratio, 6),
            "valid_boundary_count": float(valid_boundary_count),
            "total_visible_ratio": round(total_visible_ratio, 6),
            "heatmap_valid_ratio": round(heatmap_valid_ratio, 6),
            "boundary_count": float(len(boundaries)),
            "full_boundary_length_px": full_length,
            "visible_boundary_length_px": visible_length,
        }
    )
    failed: list[Mapping[str, Any]] = []
    _check_range(
        failed,
        "target_area_ratio",
        target_area_ratio,
        minimum=gate.min_target_area_ratio,
        maximum=gate.max_target_area_ratio,
    )
    _check_minimum(
        failed,
        "valid_boundary_count",
        valid_boundary_count,
        gate.min_valid_boundary_count,
    )
    _check_minimum(failed, "total_visible_ratio", total_visible_ratio, gate.min_total_visible_ratio)
    _check_minimum(failed, "heatmap_valid_ratio", heatmap_valid_ratio, gate.min_heatmap_valid_ratio)
    return VisibilityAssessment(
        passed=not failed,
        metrics=metrics,
        failed_checks=tuple(failed),
        gate_version=gate.gate_version,
    )


def quality_metadata(assessment: VisibilityAssessment) -> dict[str, Any]:
    """Return the optional metadata quality block for a sample."""

    return assessment.to_dict()


def _check_range(
    failures: list[Mapping[str, Any]],
    metric: str,
    actual: float,
    *,
    minimum: float,
    maximum: float,
) -> None:
    if actual < minimum and not math.isclose(actual, minimum, abs_tol=1e-9):
        code = f"{metric}_below_min"
    elif actual > maximum and not math.isclose(actual, maximum, abs_tol=1e-9):
        code = f"{metric}_above_max"
    else:
        return
    expected: dict[str, float] = {"min": float(minimum), "max": float(maximum)}
    failures.append({"code": code, "metric": metric, "actual": float(actual), "expected": expected})


def _check_minimum(
    failures: list[Mapping[str, Any]],
    metric: str,
    actual: float,
    minimum: float,
) -> None:
    if actual < minimum and not math.isclose(actual, minimum, abs_tol=1e-9):
        failures.append(
            {
                "code": f"{metric}_below_min",
                "metric": metric,
                "actual": float(actual),
                "expected": float(minimum),
            }
        )


def _load_mask(root: Path, relative: Any, width: int, height: int, label: str) -> np.ndarray:
    if not isinstance(relative, str) or not relative:
        raise ValueError(f"{label} must be a relative dataset path")
    path = root / relative
    try:
        with Image.open(path) as image:
            image.load()
            array = np.asarray(image.convert("L"))
    except OSError as exc:
        raise ValueError(f"cannot read {label}: {path}") from exc
    if array.shape != (height, width):
        raise ValueError(f"{label} shape must be {(height, width)}")
    return array


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _finite_nonnegative(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        return 0.0
    return max(0.0, float(value))
