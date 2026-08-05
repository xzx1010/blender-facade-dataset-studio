"""Deterministic, Blender-independent urban block layout generation."""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from typing import Any

from .contracts import UrbanBlockLayout, UrbanBuildingPlacement, UrbanContextSpec


class UrbanBlockGenerator:
    """Generate a collision-free block around one primary facade building.

    The generator only plans spatial context. It does not create Blender
    objects, materials, vehicles, vegetation, weather, or public labels.
    """

    def __init__(self, seed: int) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        self.seed = seed

    def generate(
        self,
        primary_building: Mapping[str, Any] | Any,
        urban_context: UrbanContextSpec,
        camera_position: tuple[float, float, float] = (0.0, -40.0, 1.6),
    ) -> UrbanBlockLayout:
        if not isinstance(urban_context, UrbanContextSpec):
            raise ValueError("urban_context must be an UrbanContextSpec")
        if len(camera_position) != 3 or any(not math.isfinite(float(v)) for v in camera_position):
            raise ValueError("camera_position must be a finite 3-vector")
        width = _value(primary_building, "width_m", 20.0)
        depth = _value(primary_building, "depth_m", 10.0)
        height = _value(primary_building, "height_m", _value(primary_building, "total_height_m", 30.0))
        if not 1.0 <= width <= 200.0 or not 1.0 <= depth <= 200.0:
            raise ValueError("primary building dimensions must be between 1.0 and 200.0 metres")
        if not 1.0 <= height <= 500.0:
            raise ValueError("primary building height must be between 1.0 and 500.0 metres")

        block_id = urban_context.block_id
        street_width = urban_context.street_width if urban_context.street_width is not None else 12.0
        distribution = dict(urban_context.building_distribution)
        if not distribution:
            distribution = {"adjacent": 0.6, "background": 0.4}

        # Keep legacy topology untouched when no explicit street was requested.
        # Street-enabled layouts use the actual Blender footprint convention:
        # the facade starts at y=0 and the building extends into positive y.
        street_enabled = urban_context.street_width is not None
        spacing = max(2.0, 5.5 - 3.0 * urban_context.density)
        side = 1 if urban_context.density < 1.0 / 3.0 else 2 if urban_context.density < 2.0 / 3.0 else 3
        rng = random.Random(self.seed)
        primary = UrbanBuildingPlacement(
            building_id=f"{block_id}_primary",
            role="primary",
            position=(0.0, depth / 2.0 if street_enabled else 0.0, height / 2.0),
            rotation=0.0,
            footprint=(float(width), float(depth)),
            height=float(height),
            distance_to_camera=_distance((0.0, 0.0, height / 2.0), camera_position),
        )
        buildings = [primary]
        legacy_candidates = [
            (-(width / 2.0 + spacing + width * 0.55), 0.0),
            ((width / 2.0 + spacing + width * 0.55), 0.0),
            (0.0, depth + spacing + depth * 0.55),
            (-(width + spacing), depth + spacing + depth * 0.55),
            ((width + spacing), depth + spacing + depth * 0.55),
            (-(width + spacing), -(depth + spacing + depth * 0.55)),
            ((width + spacing), -(depth + spacing + depth * 0.55)),
            (0.0, -(depth + spacing + depth * 0.55)),
        ]
        street_candidates = [
            (-(width / 2.0 + spacing + width * 0.55), 0.0),
            ((width / 2.0 + spacing + width * 0.55), 0.0),
            (0.0, depth + spacing + depth * 0.55),
            (-(width + spacing), depth + spacing + depth * 0.55),
            ((width + spacing), depth + spacing + depth * 0.55),
            (-2.0 * (width + spacing), depth + spacing + depth * 0.55),
            (2.0 * (width + spacing), depth + spacing + depth * 0.55),
            (0.0, 2.0 * (depth + spacing + depth * 0.55)),
        ]
        candidates = street_candidates if street_enabled else legacy_candidates
        count = min(len(candidates), side * 2 + (1 if side > 1 else 0))
        for index, (x, y) in enumerate(candidates[:count], start=1):
            role = _role_for_index(index, count, distribution)
            scale = 0.72 + rng.random() * 0.35
            footprint = (max(6.0, width * scale), max(6.0, depth * scale))
            building_height = max(8.0, height * (0.45 + rng.random() * 0.5))
            position_y = max(float(y), footprint[1] / 2.0) if street_enabled else float(y)
            position = (float(x), position_y, building_height / 2.0)
            buildings.append(
                UrbanBuildingPlacement(
                    building_id=f"{block_id}_{role}_{index:03d}",
                    role=role,
                    position=position,
                    rotation=0.0,
                    footprint=footprint,
                    height=building_height,
                    distance_to_camera=_distance(position, camera_position),
                )
            )

        half_x = max(
            width * 1.8,
            width + 2.0 * (width + spacing),
            max(building.position[0] + building.footprint[0] / 2.0 for building in buildings),
            -min(building.position[0] - building.footprint[0] / 2.0 for building in buildings),
        )
        half_y = max(
            depth * 2.0,
            depth + 2.0 * (depth + spacing) + street_width,
            max(abs(building.position[1]) + building.footprint[1] / 2.0 for building in buildings),
        )
        boundary = ((-half_x, -half_y), (half_x, -half_y), (half_x, half_y), (-half_x, half_y))
        _assert_no_overlap(buildings, gap=0.5)
        return UrbanBlockLayout(
            block_id=block_id,
            target_building_id=primary.building_id,
            boundary=boundary,
            density=urban_context.density,
            street_width=street_width,
            building_distribution=distribution,
            buildings=tuple(buildings),
        )


def _value(value: Mapping[str, Any] | Any, name: str, default: float) -> float:
    if isinstance(value, Mapping):
        result = value.get(name, default)
    else:
        result = getattr(value, name, default)
    try:
        result = float(result)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _distance(first: tuple[float, float, float], second: tuple[float, float, float]) -> float:
    return math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(first, second)))


def _role_for_index(index: int, count: int, distribution: Mapping[str, float]) -> str:
    if count <= 1:
        return "adjacent"
    ratio = float(distribution.get("adjacent", 0.0))
    return "adjacent" if (index - 1) / max(count - 1, 1) < ratio else "background"


def _assert_no_overlap(buildings: tuple[UrbanBuildingPlacement, ...] | list[UrbanBuildingPlacement], *, gap: float) -> None:
    for index, first in enumerate(buildings):
        for second in buildings[index + 1 :]:
            first_x, first_y = first.position[:2]
            second_x, second_y = second.position[:2]
            overlap_x = abs(first_x - second_x) < (first.footprint[0] + second.footprint[0]) / 2.0 + gap
            overlap_y = abs(first_y - second_y) < (first.footprint[1] + second.footprint[1]) / 2.0 + gap
            if overlap_x and overlap_y:
                raise ValueError(f"urban block buildings overlap: {first.building_id}, {second.building_id}")
