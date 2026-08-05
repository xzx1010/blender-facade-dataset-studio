"""Deterministic, Blender-independent procedural street-furniture placement."""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .contracts import UrbanBlockLayout
from .street_network import Sidewalk, StreetNetwork


STREET_OBJECT_TYPES = ("lamp", "sign", "pole", "barrier", "utility_box")
STREET_FURNITURE_PLACEMENT_ZONES = (
    "building_side_sidewalk",
    "opposite_side_sidewalk",
    "branch_sidewalk",
)
STREET_FURNITURE_SCHEMA_VERSION = "procedural_street_furniture/v1"
STREET_FURNITURE_LIBRARY_VERSION = "1.0.0"

_OBJECT_DIMENSIONS = {
    "lamp": (0.82, 0.46, 5.50),
    "sign": (0.55, 0.24, 2.40),
    "pole": (0.18, 0.18, 3.60),
    "barrier": (1.50, 0.38, 1.00),
    "utility_box": (0.90, 0.58, 1.20),
}
_OBJECT_MATERIALS = {
    "lamp": "metal_v1",
    "sign": "aluminum_panel_v1",
    "pole": "metal_v1",
    "barrier": "metal_v1",
    "utility_box": "aluminum_panel_v1",
}
_TYPE_SEQUENCE = ("lamp", "sign", "pole", "barrier", "utility_box")


@dataclass(frozen=True)
class StreetObjectSpec:
    """Immutable scene truth for one procedural street object."""

    street_object_id: str
    object_type: str
    position: tuple[float, float, float]
    rotation: float
    dimensions: tuple[float, float, float]
    bbox3d: tuple[float, float, float, float, float, float]
    host_surface_id: str
    placement_zone: str
    distance_to_target: float
    material_id: str

    def __post_init__(self) -> None:
        _require_id(self.street_object_id, "street_object_id")
        if self.object_type not in STREET_OBJECT_TYPES:
            raise ValueError(
                f"object_type must be one of: {', '.join(STREET_OBJECT_TYPES)}"
            )
        position = _finite_vector(self.position, 3, "position")
        if not math.isclose(position[2], 0.0, abs_tol=1e-6):
            raise ValueError("position z must be 0.0 so the street object touches the ground")
        rotation = _finite_number(self.rotation, "rotation")
        if not -math.pi <= rotation <= math.pi:
            raise ValueError("rotation must be between -pi and pi")
        dimensions = _finite_vector(self.dimensions, 3, "dimensions")
        if any(value <= 0.0 or value > 20.0 for value in dimensions):
            raise ValueError(
                "dimensions must be greater than 0.0 and no greater than 20.0 metres"
            )
        bbox = _finite_vector(self.bbox3d, 6, "bbox3d")
        if not (bbox[0] < bbox[3] and bbox[1] < bbox[4] and bbox[2] < bbox[5]):
            raise ValueError("bbox3d must contain ordered min/max coordinates")
        expected = _axis_aligned_bbox(position, dimensions, rotation)
        if any(
            not math.isclose(actual, wanted, abs_tol=1e-6)
            for actual, wanted in zip(bbox, expected)
        ):
            raise ValueError("bbox3d must match position, dimensions, and rotation")
        _require_id(self.host_surface_id, "host_surface_id")
        if self.placement_zone not in STREET_FURNITURE_PLACEMENT_ZONES:
            raise ValueError(
                "placement_zone must be one of: "
                + ", ".join(STREET_FURNITURE_PLACEMENT_ZONES)
            )
        distance = _finite_number(self.distance_to_target, "distance_to_target")
        if not 0.0 <= distance <= 2000.0:
            raise ValueError("distance_to_target must be between 0.0 and 2000.0 metres")
        _require_id(self.material_id, "material_id")
        if self.material_id != _OBJECT_MATERIALS[self.object_type]:
            raise ValueError("material_id must match the procedural street-object material")
        object.__setattr__(self, "position", position)
        object.__setattr__(self, "rotation", rotation)
        object.__setattr__(self, "dimensions", dimensions)
        object.__setattr__(self, "bbox3d", bbox)
        object.__setattr__(self, "distance_to_target", distance)

    def to_dict(self) -> dict[str, Any]:
        return {
            "street_object_id": self.street_object_id,
            "object_type": self.object_type,
            "position": list(self.position),
            "rotation": self.rotation,
            "dimensions": list(self.dimensions),
            "bbox3d": list(self.bbox3d),
            "host_surface_id": self.host_surface_id,
            "placement_zone": self.placement_zone,
            "distance_to_target": self.distance_to_target,
            "material_id": self.material_id,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "StreetObjectSpec":
        data = _mapping(value, "StreetObjectSpec")
        for key in ("position", "dimensions", "bbox3d"):
            if key in data:
                data[key] = tuple(data[key])
        return cls(**data)


@dataclass(frozen=True)
class StreetFurnitureLayout:
    """One deterministic, collision-free street-furniture layout."""

    schema_version: str
    version: str
    seed: int
    layout_id: str
    density: float
    attempt_index: int
    instances: tuple[StreetObjectSpec, ...]

    def __post_init__(self) -> None:
        if self.schema_version != STREET_FURNITURE_SCHEMA_VERSION:
            raise ValueError(
                f"schema_version must be {STREET_FURNITURE_SCHEMA_VERSION}"
            )
        if self.version != STREET_FURNITURE_LIBRARY_VERSION:
            raise ValueError(f"version must be {STREET_FURNITURE_LIBRARY_VERSION}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        _require_id(self.layout_id, "layout_id")
        density = _finite_number(self.density, "density")
        if not 0.0 <= density <= 1.0:
            raise ValueError("density must be between 0.0 and 1.0")
        if (
            isinstance(self.attempt_index, bool)
            or not isinstance(self.attempt_index, int)
            or self.attempt_index < 0
        ):
            raise ValueError("attempt_index must be a non-negative integer")
        instances = tuple(self.instances)
        ids = [item.street_object_id for item in instances]
        if len(ids) != len(set(ids)):
            raise ValueError("street_object_id values must be unique")
        _assert_no_overlap(instances)
        object.__setattr__(self, "density", density)
        object.__setattr__(self, "instances", instances)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "version": self.version,
            "seed": self.seed,
            "layout_id": self.layout_id,
            "density": self.density,
            "attempt_index": self.attempt_index,
            "instances": [item.to_dict() for item in self.instances],
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "StreetFurnitureLayout":
        data = _mapping(value, "StreetFurnitureLayout")
        data["instances"] = tuple(
            StreetObjectSpec.from_dict(item) for item in data.get("instances", ())
        )
        return cls(**data)


@dataclass(frozen=True)
class _PlacementCandidate:
    host_surface_id: str
    placement_zone: str
    position: tuple[float, float, float]
    rotation: float
    surface_bounds: tuple[float, float, float, float]


class StreetFurnitureGenerator:
    """Generate sidewalk-constrained street objects without Blender objects."""

    def __init__(self, seed: int) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        self.seed = seed

    def generate(
        self,
        street_network: StreetNetwork,
        urban_block: UrbanBlockLayout,
        camera_position: tuple[float, float, float],
        density: float,
        *,
        attempt_index: int = 0,
        reserved_bboxes: Sequence[Sequence[float]] = (),
    ) -> StreetFurnitureLayout:
        if not isinstance(street_network, StreetNetwork):
            raise ValueError("street_network must be a StreetNetwork")
        if not isinstance(urban_block, UrbanBlockLayout):
            raise ValueError("urban_block must be an UrbanBlockLayout")
        camera = _finite_vector(camera_position, 3, "camera_position")
        normalized_density = _finite_number(density, "density")
        if not 0.0 <= normalized_density <= 1.0:
            raise ValueError("density must be between 0.0 and 1.0")
        if (
            isinstance(attempt_index, bool)
            or not isinstance(attempt_index, int)
            or attempt_index < 0
        ):
            raise ValueError("attempt_index must be a non-negative integer")
        reserved = _validated_bboxes(reserved_bboxes, "reserved_bboxes")
        layout_id = f"{street_network.network_id}_street_furniture_{attempt_index:03d}"
        if normalized_density == 0.0:
            return StreetFurnitureLayout(
                STREET_FURNITURE_SCHEMA_VERSION,
                STREET_FURNITURE_LIBRARY_VERSION,
                self.seed,
                layout_id,
                normalized_density,
                attempt_index,
                (),
            )

        target = next(
            item
            for item in urban_block.buildings
            if item.building_id == urban_block.target_building_id
        )
        rng = random.Random(_attempt_seed(self.seed, attempt_index))
        candidates = _placement_candidates(street_network)
        rng.shuffle(candidates)
        candidates.sort(
            key=lambda item: _candidate_priority(
                item, camera, target.position, target.footprint[0], attempt_index
            )
        )
        requested_count = max(2, int(round(2.0 + 18.0 * normalized_density)))
        type_offset = attempt_index % len(_TYPE_SEQUENCE)
        selected: list[StreetObjectSpec] = []
        candidate_index = 0
        while candidates and len(selected) < requested_count:
            candidate = candidates.pop(0)
            object_type = _TYPE_SEQUENCE[
                (candidate_index + type_offset) % len(_TYPE_SEQUENCE)
            ]
            candidate_index += 1
            dimensions = _OBJECT_DIMENSIONS[object_type]
            bbox = _axis_aligned_bbox(
                candidate.position, dimensions, candidate.rotation
            )
            if not _bbox_inside_bounds(bbox, candidate.surface_bounds, margin=0.12):
                continue
            if _bbox_intersects_buildings(bbox, urban_block, gap=0.20):
                continue
            if _bbox_blocks_target_entrance(
                bbox, candidate.placement_zone, target.position[0], target.footprint[0]
            ):
                continue
            if _bbox_contains_camera(bbox, camera, margin=0.75):
                continue
            if any(_bbox_overlap(bbox, other, gap=0.25) for other in reserved):
                continue
            if any(_bbox_overlap(bbox, item.bbox3d, gap=0.30) for item in selected):
                continue
            selected.append(
                StreetObjectSpec(
                    street_object_id=f"{layout_id}_{len(selected) + 1:03d}",
                    object_type=object_type,
                    position=candidate.position,
                    rotation=candidate.rotation,
                    dimensions=dimensions,
                    bbox3d=bbox,
                    host_surface_id=candidate.host_surface_id,
                    placement_zone=candidate.placement_zone,
                    distance_to_target=round(
                        math.dist(candidate.position, target.position), 6
                    ),
                    material_id=_OBJECT_MATERIALS[object_type],
                )
            )

        return StreetFurnitureLayout(
            STREET_FURNITURE_SCHEMA_VERSION,
            STREET_FURNITURE_LIBRARY_VERSION,
            self.seed,
            layout_id,
            normalized_density,
            attempt_index,
            tuple(selected),
        )


def _placement_candidates(network: StreetNetwork) -> list[_PlacementCandidate]:
    candidates: list[_PlacementCandidate] = []
    for sidewalk in network.sidewalks:
        bounds = _polygon_bounds(sidewalk.polygon)
        x0, y0, x1, y1 = bounds
        horizontal = x1 - x0 >= y1 - y0
        length0, length1 = (x0, x1) if horizontal else (y0, y1)
        inset = 1.05
        if length1 - length0 <= 2.0 * inset:
            continue
        usable = length1 - length0 - 2.0 * inset
        count = max(1, int(math.floor(usable / 2.15)) + 1)
        fixed = (y0 + y1) / 2.0 if horizontal else (x0 + x1) / 2.0
        zone = _placement_zone(sidewalk)
        for index in range(count):
            value = (
                length0 + inset
                if count == 1
                else length0 + inset + usable * index / (count - 1)
            )
            position = (value, fixed, 0.0) if horizontal else (fixed, value, 0.0)
            candidates.append(
                _PlacementCandidate(
                    host_surface_id=sidewalk.sidewalk_id,
                    placement_zone=zone,
                    position=position,
                    rotation=0.0 if horizontal else math.pi / 2.0,
                    surface_bounds=bounds,
                )
            )
    return candidates


def _placement_zone(sidewalk: Sidewalk) -> str:
    if sidewalk.side == "building_side":
        return "building_side_sidewalk"
    if sidewalk.side == "opposite_side":
        return "opposite_side_sidewalk"
    return "branch_sidewalk"


def _candidate_priority(
    candidate: _PlacementCandidate,
    camera: tuple[float, float, float],
    target_position: tuple[float, float, float],
    target_width: float,
    attempt_index: int,
) -> tuple[float, ...]:
    view_x = target_position[0] - camera[0]
    view_y = target_position[1] - camera[1]
    view_length_sq = view_x * view_x + view_y * view_y
    relative_x = candidate.position[0] - camera[0]
    relative_y = candidate.position[1] - camera[1]
    forward_fraction = (
        (relative_x * view_x + relative_y * view_y) / view_length_sq
        if view_length_sq > 1e-9
        else 0.0
    )
    outside_view_corridor = not 0.05 <= forward_fraction <= 1.10
    target_offset = abs(candidate.position[0] - target_position[0])
    entrance_half = max(2.0, target_width * 0.12)
    desired_offset = entrance_half + 0.8 + (attempt_index % 3) * target_width * 0.08
    zone_orders = (
        ("building_side_sidewalk", "opposite_side_sidewalk", "branch_sidewalk"),
        ("opposite_side_sidewalk", "building_side_sidewalk", "branch_sidewalk"),
        ("branch_sidewalk", "building_side_sidewalk", "opposite_side_sidewalk"),
    )
    zone_order = zone_orders[attempt_index % len(zone_orders)]
    return (
        float(outside_view_corridor),
        float(zone_order.index(candidate.placement_zone)),
        round(abs(target_offset - desired_offset), 6),
        round(abs(forward_fraction - 0.65), 6),
        round(math.dist(candidate.position[:2], camera[:2]), 6),
    )


def _attempt_seed(seed: int, attempt_index: int) -> int:
    digest = hashlib.sha256(
        f"{seed}:{attempt_index}:{STREET_FURNITURE_LIBRARY_VERSION}".encode("ascii")
    ).digest()
    return int.from_bytes(digest[:8], "big")


def _axis_aligned_bbox(
    position: tuple[float, float, float],
    dimensions: tuple[float, float, float],
    rotation: float,
) -> tuple[float, float, float, float, float, float]:
    cosine = abs(math.cos(rotation))
    sine = abs(math.sin(rotation))
    width_x = dimensions[0] * cosine + dimensions[1] * sine
    width_y = dimensions[0] * sine + dimensions[1] * cosine
    return (
        position[0] - width_x / 2.0,
        position[1] - width_y / 2.0,
        position[2],
        position[0] + width_x / 2.0,
        position[1] + width_y / 2.0,
        position[2] + dimensions[2],
    )


def _bbox_inside_bounds(
    bbox: tuple[float, float, float, float, float, float],
    bounds: tuple[float, float, float, float],
    *,
    margin: float,
) -> bool:
    return (
        bbox[0] >= bounds[0] + margin
        and bbox[1] >= bounds[1] + margin
        and bbox[3] <= bounds[2] - margin
        and bbox[4] <= bounds[3] - margin
    )


def _bbox_intersects_buildings(
    bbox: tuple[float, float, float, float, float, float],
    block: UrbanBlockLayout,
    *,
    gap: float,
) -> bool:
    for building in block.buildings:
        building_bbox = (
            building.position[0] - building.footprint[0] / 2.0,
            building.position[1] - building.footprint[1] / 2.0,
            0.0,
            building.position[0] + building.footprint[0] / 2.0,
            building.position[1] + building.footprint[1] / 2.0,
            building.height,
        )
        if _bbox_overlap(bbox, building_bbox, gap=gap):
            return True
    return False


def _bbox_blocks_target_entrance(
    bbox: tuple[float, float, float, float, float, float],
    placement_zone: str,
    target_x: float,
    target_width: float,
) -> bool:
    if placement_zone != "building_side_sidewalk":
        return False
    entrance_half = max(2.0, target_width * 0.12)
    return bbox[0] < target_x + entrance_half and bbox[3] > target_x - entrance_half


def _bbox_contains_camera(
    bbox: tuple[float, float, float, float, float, float],
    camera: tuple[float, float, float],
    *,
    margin: float,
) -> bool:
    return (
        bbox[0] - margin <= camera[0] <= bbox[3] + margin
        and bbox[1] - margin <= camera[1] <= bbox[4] + margin
    )


def _bbox_overlap(
    first: tuple[float, float, float, float, float, float],
    second: tuple[float, float, float, float, float, float],
    *,
    gap: float,
) -> bool:
    return (
        first[0] < second[3] + gap
        and first[3] > second[0] - gap
        and first[1] < second[4] + gap
        and first[4] > second[1] - gap
        and first[2] < second[5] + gap
        and first[5] > second[2] - gap
    )


def _assert_no_overlap(instances: tuple[StreetObjectSpec, ...]) -> None:
    for index, first in enumerate(instances):
        for second in instances[index + 1 :]:
            if _bbox_overlap(first.bbox3d, second.bbox3d, gap=0.0):
                raise ValueError(
                    "street objects overlap: "
                    f"{first.street_object_id}, {second.street_object_id}"
                )


def _polygon_bounds(
    polygon: tuple[tuple[float, float], ...],
) -> tuple[float, float, float, float]:
    xs = [point[0] for point in polygon]
    ys = [point[1] for point in polygon]
    return min(xs), min(ys), max(xs), max(ys)


def _validated_bboxes(
    value: Sequence[Sequence[float]], name: str
) -> tuple[tuple[float, float, float, float, float, float], ...]:
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of finite 3D bounding boxes")
    result = []
    for index, item in enumerate(value):
        bbox = _finite_vector(item, 6, f"{name}[{index}]")
        if not (bbox[0] < bbox[3] and bbox[1] < bbox[4] and bbox[2] < bbox[5]):
            raise ValueError(f"{name}[{index}] must contain ordered min/max coordinates")
        result.append(bbox)
    return tuple(result)


def _mapping(value: Mapping[str, Any], name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return dict(value)


def _require_id(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _finite_number(value: object, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _finite_vector(value: object, length: int, name: str) -> tuple[float, ...]:
    if not isinstance(value, (tuple, list)) or len(value) != length:
        raise ValueError(f"{name} must be a finite {length}-vector")
    return tuple(_finite_number(item, name) for item in value)
