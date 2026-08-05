"""Deterministic, Blender-independent procedural vehicle placement."""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .contracts import UrbanBlockLayout
from .street_network import Intersection, RoadSegment, StreetNetwork


VEHICLE_TYPES = ("sedan", "SUV", "truck", "bus")
VEHICLE_STATES = ("parked", "moving_proxy")
VEHICLE_PLACEMENTS = ("lane", "parking", "intersection")
VEHICLE_SCHEMA_VERSION = "procedural_vehicles/v1"
VEHICLE_LIBRARY_VERSION = "1.0.0"

_VEHICLE_DIMENSIONS = {
    "sedan": (4.60, 1.82, 1.48),
    "SUV": (4.75, 1.92, 1.78),
    "truck": (5.90, 2.18, 3.10),
    "bus": (10.50, 2.50, 3.25),
}


@dataclass(frozen=True)
class VehicleSpec:
    """Immutable scene truth for one procedural vehicle."""

    vehicle_id: str
    vehicle_type: str
    state: str
    placement: str
    road_id: str
    position: tuple[float, float, float]
    rotation: float
    dimensions: tuple[float, float, float]
    bbox3d: tuple[float, float, float, float, float, float]
    distance_to_target: float

    def __post_init__(self) -> None:
        _require_id(self.vehicle_id, "vehicle_id")
        if self.vehicle_type not in VEHICLE_TYPES:
            raise ValueError(f"vehicle_type must be one of: {', '.join(VEHICLE_TYPES)}")
        if self.state not in VEHICLE_STATES:
            raise ValueError(f"state must be one of: {', '.join(VEHICLE_STATES)}")
        if self.placement not in VEHICLE_PLACEMENTS:
            raise ValueError(f"placement must be one of: {', '.join(VEHICLE_PLACEMENTS)}")
        _require_id(self.road_id, "road_id")
        position = _finite_vector(self.position, 3, "position")
        rotation = _finite_number(self.rotation, "rotation")
        if not -math.pi <= rotation <= math.pi:
            raise ValueError("rotation must be between -pi and pi")
        dimensions = _finite_vector(self.dimensions, 3, "dimensions")
        if any(value <= 0.0 or value > 20.0 for value in dimensions):
            raise ValueError("dimensions must be greater than 0.0 and no greater than 20.0 metres")
        bbox = _finite_vector(self.bbox3d, 6, "bbox3d")
        if not (bbox[0] < bbox[3] and bbox[1] < bbox[4] and bbox[2] < bbox[5]):
            raise ValueError("bbox3d must contain ordered min/max coordinates")
        expected = _axis_aligned_bbox(position, dimensions, rotation)
        if any(not math.isclose(actual, wanted, abs_tol=1e-6) for actual, wanted in zip(bbox, expected)):
            raise ValueError("bbox3d must match position, dimensions, and rotation")
        distance = _finite_number(self.distance_to_target, "distance_to_target")
        if not 0.0 <= distance <= 2000.0:
            raise ValueError("distance_to_target must be between 0.0 and 2000.0 metres")
        object.__setattr__(self, "position", position)
        object.__setattr__(self, "rotation", rotation)
        object.__setattr__(self, "dimensions", dimensions)
        object.__setattr__(self, "bbox3d", bbox)
        object.__setattr__(self, "distance_to_target", distance)

    def to_dict(self) -> dict[str, Any]:
        return {
            "vehicle_id": self.vehicle_id,
            "vehicle_type": self.vehicle_type,
            "state": self.state,
            "placement": self.placement,
            "road_id": self.road_id,
            "position": list(self.position),
            "rotation": self.rotation,
            "dimensions": list(self.dimensions),
            "bbox3d": list(self.bbox3d),
            "distance_to_target": self.distance_to_target,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "VehicleSpec":
        data = _mapping(value, "VehicleSpec")
        for key in ("position", "dimensions", "bbox3d"):
            if key in data:
                data[key] = tuple(data[key])
        return cls(**data)


@dataclass(frozen=True)
class VehicleLayout:
    """One deterministic collision-free layout for an urban street scene."""

    schema_version: str
    version: str
    seed: int
    layout_id: str
    attempt_index: int
    vehicles: tuple[VehicleSpec, ...]

    def __post_init__(self) -> None:
        if self.schema_version != VEHICLE_SCHEMA_VERSION:
            raise ValueError(f"schema_version must be {VEHICLE_SCHEMA_VERSION}")
        if self.version != VEHICLE_LIBRARY_VERSION:
            raise ValueError(f"version must be {VEHICLE_LIBRARY_VERSION}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        _require_id(self.layout_id, "layout_id")
        if isinstance(self.attempt_index, bool) or not isinstance(self.attempt_index, int) or self.attempt_index < 0:
            raise ValueError("attempt_index must be a non-negative integer")
        vehicles = tuple(self.vehicles)
        ids = [vehicle.vehicle_id for vehicle in vehicles]
        if len(ids) != len(set(ids)):
            raise ValueError("vehicle_id values must be unique")
        _assert_no_vehicle_overlap(vehicles)
        object.__setattr__(self, "vehicles", vehicles)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "version": self.version,
            "seed": self.seed,
            "layout_id": self.layout_id,
            "attempt_index": self.attempt_index,
            "vehicles": [vehicle.to_dict() for vehicle in self.vehicles],
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "VehicleLayout":
        data = _mapping(value, "VehicleLayout")
        data["vehicles"] = tuple(VehicleSpec.from_dict(item) for item in data.get("vehicles", ()))
        return cls(**data)


@dataclass(frozen=True)
class _PlacementCandidate:
    road_id: str
    placement: str
    position_xy: tuple[float, float]
    rotation: float


class VehicleGenerator:
    """Generate road-constrained vehicles without creating Blender objects."""

    def __init__(self, seed: int) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        self.seed = seed

    def generate(
        self,
        street_network: StreetNetwork,
        urban_block: UrbanBlockLayout,
        camera_position: tuple[float, float, float],
        *,
        attempt_index: int = 0,
        max_vehicles: int = 6,
        preferred_vehicle_types: Sequence[str] | None = None,
        preferred_placements: Sequence[str] | None = None,
        preferred_target_offset_ratios: Sequence[float] | None = None,
        preferred_camera_distance: float | None = None,
    ) -> VehicleLayout:
        if not isinstance(street_network, StreetNetwork):
            raise ValueError("street_network must be a StreetNetwork")
        if not isinstance(urban_block, UrbanBlockLayout):
            raise ValueError("urban_block must be an UrbanBlockLayout")
        camera = _finite_vector(camera_position, 3, "camera_position")
        if isinstance(attempt_index, bool) or not isinstance(attempt_index, int) or attempt_index < 0:
            raise ValueError("attempt_index must be a non-negative integer")
        if isinstance(max_vehicles, bool) or not isinstance(max_vehicles, int) or not 0 <= max_vehicles <= 64:
            raise ValueError("max_vehicles must be an integer between 0 and 64")

        known_roads = {road.road_id for road in street_network.road_segments}
        target = next(
            building
            for building in urban_block.buildings
            if building.building_id == urban_block.target_building_id
        )
        if max_vehicles == 0:
            return VehicleLayout(
                VEHICLE_SCHEMA_VERSION,
                VEHICLE_LIBRARY_VERSION,
                self.seed,
                f"{street_network.network_id}_vehicles_{attempt_index:03d}",
                attempt_index,
                (),
            )

        vehicle_types = _validated_preference(
            preferred_vehicle_types, VEHICLE_TYPES, "preferred_vehicle_types"
        )
        placements = _validated_preference(
            preferred_placements, VEHICLE_PLACEMENTS, "preferred_placements"
        )
        target_offset_ratios = _validated_offset_ratios(preferred_target_offset_ratios)
        camera_distance = (
            _finite_number(preferred_camera_distance, "preferred_camera_distance")
            if preferred_camera_distance is not None
            else None
        )
        if camera_distance is not None and not 0.0 <= camera_distance <= 1000.0:
            raise ValueError("preferred_camera_distance must be between 0.0 and 1000.0")
        rng = random.Random(_attempt_seed(self.seed, attempt_index))
        candidates = _placement_candidates(street_network, urban_block, camera)
        rng.shuffle(candidates)
        placement_priority = placements or tuple(
            VEHICLE_PLACEMENTS[(attempt_index + offset) % len(VEHICLE_PLACEMENTS)]
            for offset in range(len(VEHICLE_PLACEMENTS))
        )
        candidates = _ordered_candidates(
            candidates,
            street_network,
            target,
            camera,
            placement_priority=placement_priority,
            target_offset_ratios=target_offset_ratios,
            preferred_camera_distance=camera_distance,
        )
        type_order = vehicle_types or _vehicle_type_order(attempt_index)
        selected: list[VehicleSpec] = []
        for candidate_index, candidate in enumerate(candidates):
            if len(selected) >= max_vehicles:
                break
            if candidate.road_id not in known_roads:
                continue
            vehicle_type = type_order[len(selected) % len(type_order)]
            dimensions = _VEHICLE_DIMENSIONS[vehicle_type]
            x, y = candidate.position_xy
            position = (x, y, dimensions[2] / 2.0)
            bbox = _axis_aligned_bbox(position, dimensions, candidate.rotation)
            if _bbox_contains_point_xy(bbox, camera, margin=0.8):
                continue
            if _bbox_intersects_buildings(bbox, urban_block, gap=0.25):
                continue
            if any(_bbox_overlap(bbox, vehicle.bbox3d, gap=0.35) for vehicle in selected):
                continue
            if not _candidate_fits_street(candidate, dimensions, street_network):
                continue
            state = "parked" if candidate.placement == "parking" else "moving_proxy"
            selected.append(
                VehicleSpec(
                    vehicle_id=(
                        f"{street_network.network_id}_vehicle_"
                        f"{attempt_index:03d}_{len(selected) + 1:03d}"
                    ),
                    vehicle_type=vehicle_type,
                    state=state,
                    placement=candidate.placement,
                    road_id=candidate.road_id,
                    position=position,
                    rotation=candidate.rotation,
                    dimensions=dimensions,
                    bbox3d=bbox,
                    distance_to_target=round(
                        math.dist(position, target.position), 6
                    ),
                )
            )

        return VehicleLayout(
            VEHICLE_SCHEMA_VERSION,
            VEHICLE_LIBRARY_VERSION,
            self.seed,
            f"{street_network.network_id}_vehicles_{attempt_index:03d}",
            attempt_index,
            tuple(selected),
        )


def _placement_candidates(
    network: StreetNetwork,
    block: UrbanBlockLayout,
    camera: tuple[float, float, float],
) -> list[_PlacementCandidate]:
    target = next(item for item in block.buildings if item.building_id == block.target_building_id)
    candidates: list[_PlacementCandidate] = []
    for road_index, road in enumerate(network.road_segments):
        (x0, y0), (x1, y1) = road.centerline
        horizontal = math.isclose(y0, y1, abs_tol=1e-9)
        length = abs(x1 - x0) if horizontal else abs(y1 - y0)
        lane_width = road.width / road.lane_count
        longitudinal_center = target.position[0] if horizontal else target.position[1]
        road_min = min(x0, x1) if horizontal else min(y0, y1)
        road_max = max(x0, x1) if horizontal else max(y0, y1)
        usable_min = road_min + 2.5
        usable_max = road_max - 2.5
        if usable_max <= usable_min:
            continue
        target_span = target.footprint[0] if horizontal else target.footprint[1]
        offsets = (
            0.0,
            -0.10 * target_span,
            0.10 * target_span,
            -0.22 * target_span,
            0.22 * target_span,
            -0.42 * target_span,
            0.42 * target_span,
        )
        lane_indices = list(range(road.lane_count))
        lane_indices.sort(key=lambda index: abs((index + 0.5) - road.lane_count / 2.0))
        for lane_index in lane_indices:
            lateral = (lane_index + 0.5 - road.lane_count / 2.0) * lane_width
            for offset in offsets:
                longitudinal = min(usable_max, max(usable_min, longitudinal_center + offset))
                position = (longitudinal, y0 + lateral) if horizontal else (x0 + lateral, longitudinal)
                candidates.append(
                    _PlacementCandidate(
                        road.road_id,
                        "lane",
                        position,
                        0.0 if horizontal else math.pi / 2.0,
                    )
                )
        # Parking is derived inside the carriageway edge; BR-10's public road
        # contract remains unchanged and no parking-band field is introduced.
        parking_lateral = road.width / 2.0 - 1.35
        if horizontal:
            building_is_positive = target.position[1] >= y0
            parking_y = y0 + parking_lateral * (1.0 if building_is_positive else -1.0)
            for offset in offsets[:4]:
                x = min(usable_max, max(usable_min, target.position[0] + offset))
                candidates.append(_PlacementCandidate(road.road_id, "parking", (x, parking_y), 0.0))
        else:
            building_is_positive = target.position[0] >= x0
            parking_x = x0 + parking_lateral * (1.0 if building_is_positive else -1.0)
            for offset in offsets[:4]:
                y = min(usable_max, max(usable_min, target.position[1] + offset))
                candidates.append(
                    _PlacementCandidate(road.road_id, "parking", (parking_x, y), math.pi / 2.0)
                )
        if road_index > 0 and math.dist((x0, y0), camera[:2]) < 4.0:
            candidates.reverse()

    for intersection in network.intersections:
        candidates.extend(_intersection_candidates(intersection, network, target.position[:2]))
    return candidates


def _intersection_candidates(
    intersection: Intersection,
    network: StreetNetwork,
    target_xy: tuple[float, float],
) -> list[_PlacementCandidate]:
    xs = [point[0] for point in intersection.polygon]
    ys = [point[1] for point in intersection.polygon]
    center = ((min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0)
    road_by_id = {road.road_id: road for road in network.road_segments}
    road_id = intersection.connected_road_ids[0]
    road = road_by_id[road_id]
    horizontal = math.isclose(road.centerline[0][1], road.centerline[1][1], abs_tol=1e-9)
    rotation = 0.0 if horizontal else math.pi / 2.0
    direction = -1.0 if (target_xy[0] if horizontal else target_xy[1]) < (center[0] if horizontal else center[1]) else 1.0
    delta = min(max(road.width * 0.16, 0.8), 2.0) * direction
    positions = (
        center,
        (center[0] + delta, center[1]) if horizontal else (center[0], center[1] + delta),
    )
    return [
        _PlacementCandidate(road_id, "intersection", position, rotation)
        for position in positions
    ]


def _candidate_fits_street(
    candidate: _PlacementCandidate,
    dimensions: tuple[float, float, float],
    network: StreetNetwork,
) -> bool:
    bbox = _axis_aligned_bbox(
        (candidate.position_xy[0], candidate.position_xy[1], dimensions[2] / 2.0),
        dimensions,
        candidate.rotation,
    )
    if candidate.placement == "intersection":
        intersections = [
            item for item in network.intersections if candidate.road_id in item.connected_road_ids
        ]
        return any(_bbox_inside_polygon_bounds(bbox, item.polygon, tolerance=1.0) for item in intersections)
    road = next(item for item in network.road_segments if item.road_id == candidate.road_id)
    bounds = _road_bounds(road)
    return (
        bbox[0] >= bounds[0] - 1e-6
        and bbox[1] >= bounds[1] - 1e-6
        and bbox[3] <= bounds[2] + 1e-6
        and bbox[4] <= bounds[3] + 1e-6
    )


def _attempt_seed(seed: int, attempt_index: int) -> int:
    digest = hashlib.sha256(
        f"{seed}:{attempt_index}:{VEHICLE_LIBRARY_VERSION}".encode("ascii")
    ).digest()
    return int.from_bytes(digest[:8], "big")


def _vehicle_type_order(attempt_index: int) -> tuple[str, ...]:
    if attempt_index < 4:
        # Training-band attempts begin with lower vehicles. Trucks and buses
        # remain in the cross-distribution tail and heavy diagnostic attempts.
        return ("sedan", "SUV", "sedan", "SUV", "truck", "bus")
    offset = attempt_index % len(VEHICLE_TYPES)
    return tuple(VEHICLE_TYPES[(offset + index) % len(VEHICLE_TYPES)] for index in range(len(VEHICLE_TYPES)))


def _candidate_view_priority(
    candidate: _PlacementCandidate,
    network: StreetNetwork,
    target: object,
    camera: tuple[float, float, float],
    *,
    target_offset_ratios: tuple[float, ...] | None,
    preferred_camera_distance: float | None,
) -> float:
    road_index = next(
        index for index, road in enumerate(network.road_segments) if road.road_id == candidate.road_id
    )
    target_x, target_y = target.position[:2]
    camera_x, camera_y = camera[:2]
    sight_midpoint = ((target_x + camera_x) / 2.0, (target_y + camera_y) / 2.0)
    distance_to_sightline = math.dist(candidate.position_xy, sight_midpoint)
    road = network.road_segments[road_index]
    horizontal = math.isclose(road.centerline[0][1], road.centerline[1][1], abs_tol=1e-9)
    target_axis = target_x if horizontal else target_y
    candidate_axis = candidate.position_xy[0] if horizontal else candidate.position_xy[1]
    target_span = target.footprint[0] if horizontal else target.footprint[1]
    desired_axes = (
        tuple(target_axis + ratio * target_span for ratio in target_offset_ratios)
        if target_offset_ratios is not None
        else (target_axis,)
    )
    distance_to_target_axis = min(abs(candidate_axis - value) for value in desired_axes)
    camera_distance_penalty = (
        abs(math.dist(candidate.position_xy, camera[:2]) - preferred_camera_distance)
        if preferred_camera_distance is not None
        else 0.0
        if target_offset_ratios is not None
        else distance_to_sightline
    )
    return road_index * 1000.0 + distance_to_target_axis * 2.0 + camera_distance_penalty * 0.75


def _ordered_candidates(
    candidates: list[_PlacementCandidate],
    network: StreetNetwork,
    target: object,
    camera: tuple[float, float, float],
    *,
    placement_priority: tuple[str, ...],
    target_offset_ratios: tuple[float, ...] | None,
    preferred_camera_distance: float | None,
) -> list[_PlacementCandidate]:
    if target_offset_ratios is None or len(target_offset_ratios) <= 1:
        return sorted(
            candidates,
            key=lambda candidate: (
                placement_priority.index(candidate.placement),
                _candidate_view_priority(
                    candidate,
                    network,
                    target,
                    camera,
                    target_offset_ratios=target_offset_ratios,
                    preferred_camera_distance=preferred_camera_distance,
                ),
            ),
        )
    groups = [
        sorted(
            candidates,
            key=lambda candidate: (
                placement_priority.index(candidate.placement),
                _candidate_view_priority(
                    candidate,
                    network,
                    target,
                    camera,
                    target_offset_ratios=(ratio,),
                    preferred_camera_distance=preferred_camera_distance,
                ),
            ),
        )
        for ratio in target_offset_ratios
    ]
    ordered: list[_PlacementCandidate] = []
    seen: set[_PlacementCandidate] = set()
    maximum = max(len(group) for group in groups)
    for rank in range(maximum):
        for group in groups:
            if rank >= len(group):
                continue
            candidate = group[rank]
            if candidate not in seen:
                seen.add(candidate)
                ordered.append(candidate)
    ordered.extend(candidate for candidate in candidates if candidate not in seen)
    return ordered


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
        position[2] - dimensions[2] / 2.0,
        position[0] + width_x / 2.0,
        position[1] + width_y / 2.0,
        position[2] + dimensions[2] / 2.0,
    )


def _road_bounds(road: RoadSegment) -> tuple[float, float, float, float]:
    (x0, y0), (x1, y1) = road.centerline
    half = road.width / 2.0
    if math.isclose(y0, y1, abs_tol=1e-9):
        return min(x0, x1), y0 - half, max(x0, x1), y0 + half
    return x0 - half, min(y0, y1), x0 + half, max(y0, y1)


def _bbox_inside_polygon_bounds(
    bbox: tuple[float, float, float, float, float, float],
    polygon: tuple[tuple[float, float], ...],
    *,
    tolerance: float,
) -> bool:
    xs = [point[0] for point in polygon]
    ys = [point[1] for point in polygon]
    return (
        bbox[0] >= min(xs) - tolerance
        and bbox[1] >= min(ys) - tolerance
        and bbox[3] <= max(xs) + tolerance
        and bbox[4] <= max(ys) + tolerance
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


def _bbox_contains_point_xy(
    bbox: tuple[float, float, float, float, float, float],
    point: tuple[float, float, float],
    *,
    margin: float,
) -> bool:
    return (
        bbox[0] - margin <= point[0] <= bbox[3] + margin
        and bbox[1] - margin <= point[1] <= bbox[4] + margin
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


def _assert_no_vehicle_overlap(vehicles: tuple[VehicleSpec, ...]) -> None:
    for index, first in enumerate(vehicles):
        for second in vehicles[index + 1 :]:
            if _bbox_overlap(first.bbox3d, second.bbox3d, gap=0.0):
                raise ValueError(f"vehicles overlap: {first.vehicle_id}, {second.vehicle_id}")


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


def _validated_preference(
    value: Sequence[str] | None,
    supported: tuple[str, ...],
    name: str,
) -> tuple[str, ...] | None:
    if value is None:
        return None
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a non-empty sequence")
    normalized = tuple(value)
    if not normalized:
        raise ValueError(f"{name} must be a non-empty sequence")
    invalid = [item for item in normalized if item not in supported]
    if invalid:
        raise ValueError(f"{name} contains unsupported values: {', '.join(invalid)}")
    return normalized


def _validated_offset_ratios(value: Sequence[float] | None) -> tuple[float, ...] | None:
    if value is None:
        return None
    if isinstance(value, (str, bytes)):
        raise ValueError("preferred_target_offset_ratios must be a non-empty sequence")
    normalized = tuple(
        _finite_number(item, "preferred_target_offset_ratios") for item in value
    )
    if not normalized:
        raise ValueError("preferred_target_offset_ratios must be a non-empty sequence")
    if any(not -0.75 <= item <= 0.75 for item in normalized):
        raise ValueError("preferred_target_offset_ratios values must be between -0.75 and 0.75")
    return normalized
