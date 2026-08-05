"""Deterministic, Blender-independent street topology generation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

from .contracts import CAMERA_SOURCES, ENVIRONMENT_TYPES, UrbanBlockLayout


STREET_PROFILES = ("narrow", "standard", "wide")
CAMERA_VIEW_MODES = ("curb_view", "street_view")
SIDEWALK_SIDES = ("building_side", "opposite_side", "left", "right")


@dataclass(frozen=True)
class RoadSegment:
    """One straight carriageway segment in generated scene truth."""

    road_id: str
    centerline: tuple[tuple[float, float], ...]
    width: float
    lane_count: int
    sidewalk_width: float
    material_id: str = "road_v1"

    def __post_init__(self) -> None:
        _require_id(self.road_id, "road_id")
        centerline = _finite_polyline(self.centerline, "centerline")
        if len(centerline) != 2 or not _axis_aligned(centerline):
            raise ValueError("centerline must contain two distinct axis-aligned points")
        width = _finite_number(self.width, "width")
        if not 3.0 <= width <= 40.0:
            raise ValueError("width must be between 3.0 and 40.0 metres")
        if isinstance(self.lane_count, bool) or not isinstance(self.lane_count, int):
            raise ValueError("lane_count must be an integer between 1 and 8")
        if not 1 <= self.lane_count <= 8:
            raise ValueError("lane_count must be between 1 and 8")
        sidewalk_width = _finite_number(self.sidewalk_width, "sidewalk_width")
        if not 0.8 <= sidewalk_width <= 8.0:
            raise ValueError("sidewalk_width must be between 0.8 and 8.0 metres")
        _require_id(self.material_id, "material_id")
        object.__setattr__(self, "centerline", centerline)
        object.__setattr__(self, "width", width)
        object.__setattr__(self, "sidewalk_width", sidewalk_width)

    def to_dict(self) -> dict[str, Any]:
        return {
            "road_id": self.road_id,
            "centerline": [list(point) for point in self.centerline],
            "width": self.width,
            "lane_count": self.lane_count,
            "sidewalk_width": self.sidewalk_width,
            "material_id": self.material_id,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "RoadSegment":
        data = _mapping(value, "RoadSegment")
        if "centerline" in data:
            data["centerline"] = tuple(tuple(point) for point in data["centerline"])
        return cls(**data)


@dataclass(frozen=True)
class Sidewalk:
    """One sidewalk surface associated with a road segment."""

    sidewalk_id: str
    road_id: str
    side: str
    polygon: tuple[tuple[float, float], ...]
    width: float
    material_id: str = "sidewalk_v1"

    def __post_init__(self) -> None:
        _require_id(self.sidewalk_id, "sidewalk_id")
        _require_id(self.road_id, "road_id")
        if self.side not in SIDEWALK_SIDES:
            raise ValueError(f"side must be one of: {', '.join(SIDEWALK_SIDES)}")
        polygon = _finite_polygon(self.polygon, "polygon")
        width = _finite_number(self.width, "width")
        if not 0.8 <= width <= 8.0:
            raise ValueError("width must be between 0.8 and 8.0 metres")
        _require_id(self.material_id, "material_id")
        object.__setattr__(self, "polygon", polygon)
        object.__setattr__(self, "width", width)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sidewalk_id": self.sidewalk_id,
            "road_id": self.road_id,
            "side": self.side,
            "polygon": [list(point) for point in self.polygon],
            "width": self.width,
            "material_id": self.material_id,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "Sidewalk":
        data = _mapping(value, "Sidewalk")
        if "polygon" in data:
            data["polygon"] = tuple(tuple(point) for point in data["polygon"])
        return cls(**data)


@dataclass(frozen=True)
class Curb:
    """One curb edge associated with a sidewalk and road segment."""

    curb_id: str
    road_id: str
    side: str
    polyline: tuple[tuple[float, float], ...]
    width: float = 0.18
    height: float = 0.15
    material_id: str = "curb_v1"

    def __post_init__(self) -> None:
        _require_id(self.curb_id, "curb_id")
        _require_id(self.road_id, "road_id")
        if self.side not in SIDEWALK_SIDES:
            raise ValueError(f"side must be one of: {', '.join(SIDEWALK_SIDES)}")
        polyline = _finite_polyline(self.polyline, "polyline")
        if len(polyline) != 2 or not _axis_aligned(polyline):
            raise ValueError("polyline must contain two distinct axis-aligned points")
        width = _finite_number(self.width, "width")
        height = _finite_number(self.height, "height")
        if not 0.08 <= width <= 0.5:
            raise ValueError("width must be between 0.08 and 0.5 metres")
        if not 0.05 <= height <= 0.4:
            raise ValueError("height must be between 0.05 and 0.4 metres")
        _require_id(self.material_id, "material_id")
        object.__setattr__(self, "polyline", polyline)
        object.__setattr__(self, "width", width)
        object.__setattr__(self, "height", height)

    def to_dict(self) -> dict[str, Any]:
        return {
            "curb_id": self.curb_id,
            "road_id": self.road_id,
            "side": self.side,
            "polyline": [list(point) for point in self.polyline],
            "width": self.width,
            "height": self.height,
            "material_id": self.material_id,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "Curb":
        data = _mapping(value, "Curb")
        if "polyline" in data:
            data["polyline"] = tuple(tuple(point) for point in data["polyline"])
        return cls(**data)


@dataclass(frozen=True)
class Intersection:
    """Road-surface polygon where generated road segments meet."""

    intersection_id: str
    connected_road_ids: tuple[str, ...]
    polygon: tuple[tuple[float, float], ...]
    material_id: str = "road_v1"

    def __post_init__(self) -> None:
        _require_id(self.intersection_id, "intersection_id")
        connected = tuple(self.connected_road_ids)
        if len(connected) < 2 or len(set(connected)) != len(connected):
            raise ValueError("connected_road_ids must contain at least two unique road IDs")
        for road_id in connected:
            _require_id(road_id, "connected_road_ids")
        polygon = _finite_polygon(self.polygon, "polygon")
        _require_id(self.material_id, "material_id")
        object.__setattr__(self, "connected_road_ids", connected)
        object.__setattr__(self, "polygon", polygon)

    def to_dict(self) -> dict[str, Any]:
        return {
            "intersection_id": self.intersection_id,
            "connected_road_ids": list(self.connected_road_ids),
            "polygon": [list(point) for point in self.polygon],
            "material_id": self.material_id,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "Intersection":
        data = _mapping(value, "Intersection")
        if "connected_road_ids" in data:
            data["connected_road_ids"] = tuple(data["connected_road_ids"])
        if "polygon" in data:
            data["polygon"] = tuple(tuple(point) for point in data["polygon"])
        return cls(**data)


@dataclass(frozen=True)
class StreetNetwork:
    """Complete deterministic street topology for one urban block."""

    network_id: str
    profile: str
    road_segments: tuple[RoadSegment, ...]
    sidewalks: tuple[Sidewalk, ...]
    curbs: tuple[Curb, ...]
    intersections: tuple[Intersection, ...]
    camera_view_mode: str
    camera_to_road_distance: float

    def __post_init__(self) -> None:
        _require_id(self.network_id, "network_id")
        if self.profile not in STREET_PROFILES:
            raise ValueError(f"profile must be one of: {', '.join(STREET_PROFILES)}")
        roads = tuple(self.road_segments)
        sidewalks = tuple(self.sidewalks)
        curbs = tuple(self.curbs)
        intersections = tuple(self.intersections)
        if not roads:
            raise ValueError("road_segments must contain at least one road")
        ids = [road.road_id for road in roads]
        if len(ids) != len(set(ids)):
            raise ValueError("road_id values must be unique")
        known = set(ids)
        if any(sidewalk.road_id not in known for sidewalk in sidewalks):
            raise ValueError("sidewalk road_id must reference a road segment")
        if any(curb.road_id not in known for curb in curbs):
            raise ValueError("curb road_id must reference a road segment")
        for intersection in intersections:
            if any(road_id not in known for road_id in intersection.connected_road_ids):
                raise ValueError("intersection connected_road_ids must reference road segments")
        object_ids = (
            ids
            + [item.sidewalk_id for item in sidewalks]
            + [item.curb_id for item in curbs]
            + [item.intersection_id for item in intersections]
        )
        if len(object_ids) != len(set(object_ids)):
            raise ValueError("street object IDs must be unique")
        if self.camera_view_mode not in CAMERA_VIEW_MODES:
            raise ValueError(f"camera_view_mode must be one of: {', '.join(CAMERA_VIEW_MODES)}")
        distance = _finite_number(self.camera_to_road_distance, "camera_to_road_distance")
        if not 0.0 <= distance <= 1000.0:
            raise ValueError("camera_to_road_distance must be between 0.0 and 1000.0 metres")
        object.__setattr__(self, "road_segments", roads)
        object.__setattr__(self, "sidewalks", sidewalks)
        object.__setattr__(self, "curbs", curbs)
        object.__setattr__(self, "intersections", intersections)
        object.__setattr__(self, "camera_to_road_distance", distance)

    def to_dict(self) -> dict[str, Any]:
        return {
            "network_id": self.network_id,
            "profile": self.profile,
            "road_segments": [item.to_dict() for item in self.road_segments],
            "sidewalks": [item.to_dict() for item in self.sidewalks],
            "curbs": [item.to_dict() for item in self.curbs],
            "intersections": [item.to_dict() for item in self.intersections],
            "camera_view_mode": self.camera_view_mode,
            "camera_to_road_distance": self.camera_to_road_distance,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "StreetNetwork":
        data = _mapping(value, "StreetNetwork")
        data["road_segments"] = tuple(RoadSegment.from_dict(item) for item in data["road_segments"])
        data["sidewalks"] = tuple(Sidewalk.from_dict(item) for item in data["sidewalks"])
        data["curbs"] = tuple(Curb.from_dict(item) for item in data["curbs"])
        data["intersections"] = tuple(Intersection.from_dict(item) for item in data["intersections"])
        return cls(**data)


class StreetNetworkGenerator:
    """Generate a street cross-section without creating Blender objects."""

    def __init__(self, seed: int) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        self.seed = seed

    def generate(
        self,
        urban_block: UrbanBlockLayout,
        camera_position: tuple[float, float, float],
        camera_source: str,
        street_width: float,
        environment_type: str,
    ) -> StreetNetwork:
        if not isinstance(urban_block, UrbanBlockLayout):
            raise ValueError("urban_block must be an UrbanBlockLayout")
        if len(camera_position) != 3 or any(not math.isfinite(float(v)) for v in camera_position):
            raise ValueError("camera_position must be a finite 3-vector")
        if camera_source not in CAMERA_SOURCES:
            raise ValueError(f"camera_source must be one of: {', '.join(CAMERA_SOURCES)}")
        if environment_type not in ENVIRONMENT_TYPES:
            raise ValueError(f"environment_type must be one of: {', '.join(ENVIRONMENT_TYPES)}")
        width = _finite_number(street_width, "street_width")
        if not 3.0 <= width <= 40.0:
            raise ValueError("street_width must be between 3.0 and 40.0 metres")

        profile = _profile_for_width(width)
        sidewalk_width = _sidewalk_width(profile, environment_type)
        lane_count = _lane_count(width, profile)
        min_x = min(point[0] for point in urban_block.boundary)
        max_x = max(point[0] for point in urban_block.boundary)
        min_y = min(point[1] for point in urban_block.boundary)
        road_y = -sidewalk_width - width / 2.0
        main_id = f"{urban_block.block_id}_road_main"
        branch_id = f"{urban_block.block_id}_road_branch"
        main = RoadSegment(
            road_id=main_id,
            centerline=((min_x, road_y), (max_x, road_y)),
            width=width,
            lane_count=lane_count,
            sidewalk_width=sidewalk_width,
        )

        occupied_max_x = max(
            building.position[0] + building.footprint[0] / 2.0
            for building in urban_block.buildings
        )
        branch_width = min(width, 8.0)
        safe_min_x = occupied_max_x + sidewalk_width + branch_width / 2.0 + 1.0
        preferred_x = max_x - sidewalk_width - branch_width / 2.0
        branch_x = min(max_x - branch_width / 2.0, max(safe_min_x, preferred_x))
        if branch_x <= occupied_max_x + branch_width / 2.0:
            branch_x = max_x + branch_width / 2.0 + sidewalk_width
        branch_lane_count = _lane_count(branch_width, _profile_for_width(branch_width))
        branch = RoadSegment(
            road_id=branch_id,
            centerline=((branch_x, road_y), (branch_x, min_y)),
            width=branch_width,
            lane_count=branch_lane_count,
            sidewalk_width=sidewalk_width,
        )
        roads = (main, branch)

        sidewalks = (
            Sidewalk(
                sidewalk_id=f"{main_id}_sidewalk_building",
                road_id=main_id,
                side="building_side",
                polygon=_rectangle(min_x, -sidewalk_width, max_x, 0.0),
                width=sidewalk_width,
            ),
            Sidewalk(
                sidewalk_id=f"{main_id}_sidewalk_opposite",
                road_id=main_id,
                side="opposite_side",
                polygon=_rectangle(min_x, -sidewalk_width - width - sidewalk_width, max_x, -sidewalk_width - width),
                width=sidewalk_width,
            ),
            Sidewalk(
                sidewalk_id=f"{branch_id}_sidewalk_left",
                road_id=branch_id,
                side="left",
                polygon=_rectangle(branch_x - branch_width / 2.0 - sidewalk_width, min_y, branch_x - branch_width / 2.0, road_y),
                width=sidewalk_width,
            ),
            Sidewalk(
                sidewalk_id=f"{branch_id}_sidewalk_right",
                road_id=branch_id,
                side="right",
                polygon=_rectangle(branch_x + branch_width / 2.0, min_y, branch_x + branch_width / 2.0 + sidewalk_width, road_y),
                width=sidewalk_width,
            ),
        )
        curbs = (
            Curb(f"{main_id}_curb_building", main_id, "building_side", ((min_x, -sidewalk_width), (max_x, -sidewalk_width))),
            Curb(f"{main_id}_curb_opposite", main_id, "opposite_side", ((min_x, -sidewalk_width - width), (max_x, -sidewalk_width - width))),
            Curb(f"{branch_id}_curb_left", branch_id, "left", ((branch_x - branch_width / 2.0, min_y), (branch_x - branch_width / 2.0, road_y))),
            Curb(f"{branch_id}_curb_right", branch_id, "right", ((branch_x + branch_width / 2.0, min_y), (branch_x + branch_width / 2.0, road_y))),
        )
        intersection = Intersection(
            intersection_id=f"{urban_block.block_id}_intersection_001",
            connected_road_ids=(main_id, branch_id),
            polygon=_rectangle(
                branch_x - branch_width / 2.0,
                road_y - width / 2.0,
                branch_x + branch_width / 2.0,
                road_y + width / 2.0,
            ),
        )
        _assert_buildings_clear_of_roads(urban_block, roads)
        camera_xy = (float(camera_position[0]), float(camera_position[1]))
        distance = min(_point_to_road_rectangle_distance(camera_xy, road) for road in roads)
        view_mode = "street_view" if camera_source == "vehicle_mounted" else "curb_view"
        return StreetNetwork(
            network_id=f"{urban_block.block_id}_street_{self.seed}",
            profile=profile,
            road_segments=roads,
            sidewalks=sidewalks,
            curbs=curbs,
            intersections=(intersection,),
            camera_view_mode=view_mode,
            camera_to_road_distance=round(distance, 6),
        )


def _profile_for_width(width: float) -> str:
    if width < 8.0:
        return "narrow"
    if width < 16.0:
        return "standard"
    return "wide"


def _lane_count(width: float, profile: str) -> int:
    if profile == "narrow":
        return 1 if width < 5.5 else 2
    if profile == "standard":
        return max(2, min(4, int(round(width / 3.25))))
    return max(4, min(8, int(round(width / 3.25))))


def _sidewalk_width(profile: str, environment_type: str) -> float:
    width = {"narrow": 1.5, "standard": 2.5, "wide": 3.5}[profile]
    if environment_type == "commercial_frontage_street":
        width += 0.5
    elif environment_type == "building_entrance_plaza":
        width += 1.0
    return width


def _assert_buildings_clear_of_roads(block: UrbanBlockLayout, roads: tuple[RoadSegment, ...]) -> None:
    for building in block.buildings:
        bx0 = building.position[0] - building.footprint[0] / 2.0
        bx1 = building.position[0] + building.footprint[0] / 2.0
        by0 = building.position[1] - building.footprint[1] / 2.0
        by1 = building.position[1] + building.footprint[1] / 2.0
        for road in roads:
            rx0, ry0, rx1, ry1 = _road_bounds(road)
            if bx0 < rx1 and bx1 > rx0 and by0 < ry1 and by1 > ry0:
                raise ValueError(f"building footprint enters road: {building.building_id}, {road.road_id}")


def _point_to_road_rectangle_distance(point: tuple[float, float], road: RoadSegment) -> float:
    x0, y0, x1, y1 = _road_bounds(road)
    dx = max(x0 - point[0], 0.0, point[0] - x1)
    dy = max(y0 - point[1], 0.0, point[1] - y1)
    return math.hypot(dx, dy)


def _road_bounds(road: RoadSegment) -> tuple[float, float, float, float]:
    (x0, y0), (x1, y1) = road.centerline
    half = road.width / 2.0
    if abs(y1 - y0) < 1e-9:
        return min(x0, x1), y0 - half, max(x0, x1), y0 + half
    return x0 - half, min(y0, y1), x0 + half, max(y0, y1)


def _rectangle(x0: float, y0: float, x1: float, y1: float) -> tuple[tuple[float, float], ...]:
    left, right = sorted((float(x0), float(x1)))
    bottom, top = sorted((float(y0), float(y1)))
    if right - left <= 0.01 or top - bottom <= 0.01:
        raise ValueError("street polygon must have positive area")
    return ((left, bottom), (right, bottom), (right, top), (left, top))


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


def _finite_polyline(value: object, name: str) -> tuple[tuple[float, float], ...]:
    if not isinstance(value, (tuple, list)) or len(value) < 2:
        raise ValueError(f"{name} must contain at least two points")
    points = tuple(_finite_point(point, name) for point in value)
    if len(set(points)) < 2:
        raise ValueError(f"{name} must contain distinct points")
    return points


def _finite_polygon(value: object, name: str) -> tuple[tuple[float, float], ...]:
    if not isinstance(value, (tuple, list)) or len(value) < 4:
        raise ValueError(f"{name} must contain at least four points")
    points = tuple(_finite_point(point, name) for point in value)
    area = abs(sum(
        points[index][0] * points[(index + 1) % len(points)][1]
        - points[(index + 1) % len(points)][0] * points[index][1]
        for index in range(len(points))
    )) / 2.0
    if area <= 0.01:
        raise ValueError(f"{name} must have positive area")
    return points


def _finite_point(value: object, name: str) -> tuple[float, float]:
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(f"{name} points must be finite 2-vectors")
    x = _finite_number(value[0], name)
    y = _finite_number(value[1], name)
    return x, y


def _axis_aligned(points: tuple[tuple[float, float], ...]) -> bool:
    (x0, y0), (x1, y1) = points
    return abs(x1 - x0) < 1e-9 or abs(y1 - y0) < 1e-9
