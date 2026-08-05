"""Deterministic, Blender-independent procedural vegetation placement."""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass
from typing import Any, Mapping

from .contracts import UrbanBlockLayout
from .street_network import StreetNetwork


VEGETATION_TYPES = ("tree", "shrub", "grass")
VEGETATION_PLACEMENT_ZONES = (
    "building_side_green_strip",
    "opposite_side_green_strip",
    "branch_green_strip",
)
VEGETATION_SCHEMA_VERSION = "procedural_vegetation/v1"
VEGETATION_LIBRARY_VERSION = "1.0.0"

_BASE_DIMENSIONS = {
    "tree": (3.2, 3.2, 7.0),
    "shrub": (1.5, 1.5, 1.05),
    "grass": (2.2, 1.2, 0.22),
}
_TYPE_SEQUENCE = ("tree", "shrub", "grass", "shrub", "grass")


@dataclass(frozen=True)
class VegetationSpec:
    """Immutable scene truth for one procedural vegetation instance."""

    vegetation_id: str
    species_type: str
    position: tuple[float, float, float]
    scale: float
    height: float
    distance_to_target: float
    placement_zone: str
    bbox3d: tuple[float, float, float, float, float, float]

    def __post_init__(self) -> None:
        _require_id(self.vegetation_id, "vegetation_id")
        if self.species_type not in VEGETATION_TYPES:
            raise ValueError(f"species_type must be one of: {', '.join(VEGETATION_TYPES)}")
        position = _finite_vector(self.position, 3, "position")
        if not math.isclose(position[2], 0.0, abs_tol=1e-6):
            raise ValueError("position z must be 0.0 so the vegetation root touches the ground")
        scale = _finite_number(self.scale, "scale")
        if not 0.5 <= scale <= 1.5:
            raise ValueError("scale must be between 0.5 and 1.5")
        height = _finite_number(self.height, "height")
        minimum_height, maximum_height = {
            "tree": (4.0, 10.0),
            "shrub": (0.5, 1.8),
            "grass": (0.08, 0.35),
        }[self.species_type]
        if not minimum_height <= height <= maximum_height:
            raise ValueError(
                f"height for {self.species_type} must be between {minimum_height} and {maximum_height} metres"
            )
        distance = _finite_number(self.distance_to_target, "distance_to_target")
        if not 0.0 <= distance <= 2000.0:
            raise ValueError("distance_to_target must be between 0.0 and 2000.0 metres")
        if self.placement_zone not in VEGETATION_PLACEMENT_ZONES:
            raise ValueError(
                f"placement_zone must be one of: {', '.join(VEGETATION_PLACEMENT_ZONES)}"
            )
        bbox = _finite_vector(self.bbox3d, 6, "bbox3d")
        if not (bbox[0] < bbox[3] and bbox[1] < bbox[4] and bbox[2] < bbox[5]):
            raise ValueError("bbox3d must contain ordered min/max coordinates")
        expected = _bbox_for(position, self.species_type, scale, height)
        if any(not math.isclose(actual, wanted, abs_tol=1e-6) for actual, wanted in zip(bbox, expected)):
            raise ValueError("bbox3d must match position, species_type, scale, and height")
        object.__setattr__(self, "position", position)
        object.__setattr__(self, "scale", scale)
        object.__setattr__(self, "height", height)
        object.__setattr__(self, "distance_to_target", distance)
        object.__setattr__(self, "bbox3d", bbox)

    def to_dict(self) -> dict[str, Any]:
        return {
            "vegetation_id": self.vegetation_id,
            "species_type": self.species_type,
            "position": list(self.position),
            "scale": self.scale,
            "height": self.height,
            "distance_to_target": self.distance_to_target,
            "placement_zone": self.placement_zone,
            "bbox3d": list(self.bbox3d),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "VegetationSpec":
        data = _mapping(value, "VegetationSpec")
        for key in ("position", "bbox3d"):
            if key in data:
                data[key] = tuple(data[key])
        return cls(**data)


@dataclass(frozen=True)
class VegetationLayout:
    """One deterministic, collision-free vegetation layout."""

    schema_version: str
    version: str
    seed: int
    layout_id: str
    density: float
    attempt_index: int
    instances: tuple[VegetationSpec, ...]

    def __post_init__(self) -> None:
        if self.schema_version != VEGETATION_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {VEGETATION_SCHEMA_VERSION}")
        if self.version != VEGETATION_LIBRARY_VERSION:
            raise ValueError(f"version must be {VEGETATION_LIBRARY_VERSION}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        _require_id(self.layout_id, "layout_id")
        density = _finite_number(self.density, "density")
        if not 0.0 <= density <= 1.0:
            raise ValueError("density must be between 0.0 and 1.0")
        if isinstance(self.attempt_index, bool) or not isinstance(self.attempt_index, int) or self.attempt_index < 0:
            raise ValueError("attempt_index must be a non-negative integer")
        instances = tuple(self.instances)
        ids = [item.vegetation_id for item in instances]
        if len(ids) != len(set(ids)):
            raise ValueError("vegetation_id values must be unique")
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
    def from_dict(cls, value: Mapping[str, Any]) -> "VegetationLayout":
        data = _mapping(value, "VegetationLayout")
        data["instances"] = tuple(
            VegetationSpec.from_dict(item) for item in data.get("instances", ())
        )
        return cls(**data)


@dataclass(frozen=True)
class _Candidate:
    position: tuple[float, float, float]
    placement_zone: str


class VegetationGenerator:
    """Generate deterministic vegetation without creating Blender objects."""

    def __init__(self, seed: int) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        self.seed = seed

    def generate(
        self,
        urban_block: UrbanBlockLayout,
        street_network: StreetNetwork,
        camera_position: tuple[float, float, float],
        density: float,
        *,
        attempt_index: int = 0,
    ) -> VegetationLayout:
        if not isinstance(urban_block, UrbanBlockLayout):
            raise ValueError("urban_block must be an UrbanBlockLayout")
        if not isinstance(street_network, StreetNetwork):
            raise ValueError("street_network must be a StreetNetwork")
        camera = _finite_vector(camera_position, 3, "camera_position")
        normalized_density = _finite_number(density, "density")
        if not 0.0 <= normalized_density <= 1.0:
            raise ValueError("density must be between 0.0 and 1.0")
        if isinstance(attempt_index, bool) or not isinstance(attempt_index, int) or attempt_index < 0:
            raise ValueError("attempt_index must be a non-negative integer")
        layout_id = f"{street_network.network_id}_vegetation_{attempt_index:03d}"
        if normalized_density == 0.0:
            return VegetationLayout(
                VEGETATION_SCHEMA_VERSION,
                VEGETATION_LIBRARY_VERSION,
                self.seed,
                layout_id,
                normalized_density,
                attempt_index,
                (),
            )

        target = next(
            item for item in urban_block.buildings if item.building_id == urban_block.target_building_id
        )
        candidates = _placement_candidates(street_network, target.position[0], target.footprint[0])
        rng = random.Random(_attempt_seed(self.seed, attempt_index))
        rng.shuffle(candidates)
        candidates.sort(
            key=lambda candidate: _candidate_priority(
                candidate,
                camera,
                target.position,
                target.footprint[0],
                attempt_index,
            )
        )
        requested_count = max(3, int(round(4.0 + 14.0 * normalized_density)))
        selected: list[VegetationSpec] = []
        candidate_index = 0
        while candidates and len(selected) < requested_count:
            candidate = candidates.pop(0)
            species_type = _TYPE_SEQUENCE[candidate_index % len(_TYPE_SEQUENCE)]
            candidate_index += 1
            scale = round(0.78 + rng.random() * 0.32, 6)
            base_height = _BASE_DIMENSIONS[species_type][2]
            height = round(base_height * scale, 6)
            position = candidate.position
            bbox = _bbox_for(position, species_type, scale, height)
            if _bbox_intersects_buildings(bbox, urban_block, gap=0.35):
                continue
            if _bbox_contains_camera(bbox, camera, margin=1.0):
                continue
            if _bbox_intersects_roads_or_intersections(bbox, street_network):
                continue
            if any(_bbox_overlap(bbox, item.bbox3d, gap=0.35) for item in selected):
                continue
            selected.append(
                VegetationSpec(
                    vegetation_id=f"{layout_id}_{len(selected) + 1:03d}",
                    species_type=species_type,
                    position=position,
                    scale=scale,
                    height=height,
                    distance_to_target=round(math.dist(position, target.position), 6),
                    placement_zone=candidate.placement_zone,
                    bbox3d=bbox,
                )
            )

        return VegetationLayout(
            VEGETATION_SCHEMA_VERSION,
            VEGETATION_LIBRARY_VERSION,
            self.seed,
            layout_id,
            normalized_density,
            attempt_index,
            tuple(selected),
        )


def _placement_candidates(
    network: StreetNetwork,
    target_x: float,
    target_width: float,
) -> list[_Candidate]:
    candidates: list[_Candidate] = []
    for sidewalk in network.sidewalks:
        xs = [point[0] for point in sidewalk.polygon]
        ys = [point[1] for point in sidewalk.polygon]
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        inset = min(0.55, max(0.2, min(x1 - x0, y1 - y0) * 0.18))
        if x1 - x0 <= 2.0 * inset or y1 - y0 <= 2.0 * inset:
            continue
        if sidewalk.side == "building_side":
            zone = "building_side_green_strip"
        elif sidewalk.side == "opposite_side":
            zone = "opposite_side_green_strip"
        else:
            zone = "branch_green_strip"
        horizontal = (x1 - x0) >= (y1 - y0)
        length0, length1 = (x0 + inset, x1 - inset) if horizontal else (y0 + inset, y1 - inset)
        fixed = (y0 + y1) / 2.0 if horizontal else (x0 + x1) / 2.0
        step = 3.4
        count = max(1, int((length1 - length0) // step) + 1)
        for index in range(count):
            value = length0 if count == 1 else length0 + (length1 - length0) * index / (count - 1)
            position = (value, fixed, 0.0) if horizontal else (fixed, value, 0.0)
            candidates.append(_Candidate(position, zone))

    # Prefer positions outside the central 70% of the target facade. Central
    # candidates remain available for high-density resampling and are checked
    # again against rendered window evidence before publication.
    safe_half = target_width * 0.35
    return sorted(
        candidates,
        key=lambda item: abs(item.position[0] - target_x) < safe_half,
    )


def _zone_priority(zone: str, attempt_index: int) -> int:
    orders = (
        ("opposite_side_green_strip", "branch_green_strip", "building_side_green_strip"),
        ("branch_green_strip", "opposite_side_green_strip", "building_side_green_strip"),
        ("building_side_green_strip", "opposite_side_green_strip", "branch_green_strip"),
    )
    return orders[attempt_index % len(orders)].index(zone)


def _candidate_priority(
    candidate: _Candidate,
    camera: tuple[float, float, float],
    target_position: tuple[float, float, float],
    target_width: float,
    attempt_index: int,
) -> tuple[float, ...]:
    """Prefer safe facade-edge greenery that can contribute to the rendered view."""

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
    outside_forward_corridor = not 0.05 <= forward_fraction <= 1.15
    target_offset = abs(candidate.position[0] - target_position[0])
    safe_half = target_width * 0.35
    inside_central_facade = target_offset < safe_half
    distance_to_safe_edge = abs(target_offset - safe_half)
    return (
        float(outside_forward_corridor),
        float(inside_central_facade),
        round(distance_to_safe_edge, 6),
        float(_zone_priority(candidate.placement_zone, attempt_index)),
        round(abs(forward_fraction - 0.75), 6),
        round(math.dist(candidate.position[:2], camera[:2]), 6),
    )


def _attempt_seed(seed: int, attempt_index: int) -> int:
    digest = hashlib.sha256(
        f"{seed}:{attempt_index}:{VEGETATION_LIBRARY_VERSION}".encode("ascii")
    ).digest()
    return int.from_bytes(digest[:8], "big")


def _bbox_for(
    position: tuple[float, float, float],
    species_type: str,
    scale: float,
    height: float,
) -> tuple[float, float, float, float, float, float]:
    width, depth, _base_height = _BASE_DIMENSIONS[species_type]
    width *= scale
    depth *= scale
    return (
        position[0] - width / 2.0,
        position[1] - depth / 2.0,
        position[2],
        position[0] + width / 2.0,
        position[1] + depth / 2.0,
        position[2] + height,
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


def _bbox_intersects_roads_or_intersections(
    bbox: tuple[float, float, float, float, float, float],
    network: StreetNetwork,
) -> bool:
    for road in network.road_segments:
        (x0, y0), (x1, y1) = road.centerline
        half = road.width / 2.0
        road_bounds = (
            (min(x0, x1), y0 - half, max(x0, x1), y0 + half)
            if math.isclose(y0, y1, abs_tol=1e-9)
            else (x0 - half, min(y0, y1), x0 + half, max(y0, y1))
        )
        if _bbox_overlap_2d(bbox, road_bounds):
            return True
    for intersection in network.intersections:
        xs = [point[0] for point in intersection.polygon]
        ys = [point[1] for point in intersection.polygon]
        if _bbox_overlap_2d(bbox, (min(xs), min(ys), max(xs), max(ys))):
            return True
    return False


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


def _bbox_overlap_2d(
    bbox: tuple[float, float, float, float, float, float],
    bounds: tuple[float, float, float, float],
) -> bool:
    return bbox[0] < bounds[2] and bbox[3] > bounds[0] and bbox[1] < bounds[3] and bbox[4] > bounds[1]


def _assert_no_overlap(instances: tuple[VegetationSpec, ...]) -> None:
    for index, first in enumerate(instances):
        for second in instances[index + 1 :]:
            if _bbox_overlap(first.bbox3d, second.bbox3d, gap=0.0):
                raise ValueError(
                    f"vegetation instances overlap: {first.vegetation_id}, {second.vegetation_id}"
                )


def _mapping(value: Mapping[str, Any], name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return dict(value)


def _require_id(value: object, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")


def _finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _finite_vector(value: object, length: int, name: str) -> tuple[float, ...]:
    if not isinstance(value, (tuple, list)) or len(value) != length:
        raise ValueError(f"{name} must be a finite {length}-vector")
    return tuple(_finite_number(item, name) for item in value)
