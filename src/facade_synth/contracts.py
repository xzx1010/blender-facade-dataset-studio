"""Public contracts for confirmed generation and publication."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Mapping
from uuid import uuid4


class TaskKind(StrEnum):
    WINDOW_INSTANCE_COUNT = "window_instance_count"
    FLOORLINE_HEATMAP = "floorline_heatmap"
    VISIBLE_FLOOR_COUNT = "visible_floor_count"
    BUILDING_USE = "building_use"
    FACADE_COMPONENT_SEGMENTATION = "facade_component_segmentation"


class JobState(StrEnum):
    DRAFT = "draft"
    QUEUED = "queued"
    RUNNING = "running"
    READY_FOR_REVIEW = "ready_for_review"
    PUBLISHED = "published"
    FAILED = "failed"
    CANCELLED = "cancelled"


BUILDING_USES = ("residential", "office", "commercial", "mixed_use")
VIEW_BANDS = ("frontal", "light_medium_oblique", "strong_oblique")
EXTENDED_FLOOR_COUNT_VIEW_BANDS = VIEW_BANDS + ("high_oblique_overhead",)
VIEW_SAMPLING_MODES = ("complete_recipe_family", "independent_samples")
DAYLIGHT_CONDITIONS = ("clear", "overcast", "warm_low_angle", "backlit")
CONTROLLED_DAYLIGHT_CONDITIONS = ("clear", "overcast")
OCCLUSION_BANDS = ("clear", "light_0_15", "moderate_15_30")
COMPONENT_CLASSES = (
    "facade_wall",
    "window_glass",
    "window_frame",
    "door",
    "balcony",
    "floor_band",
    "podium_storefront",
    "roof_parapet",
    "background",
)
SPLITS = ("train", "validation", "test")
FLOOR_TYPES = (
    "basement",
    "ground",
    "podium",
    "standard",
    "mechanical",
    "refuge",
    "commercial_ground",
    "double_height",
    "transfer",
)
ENVIRONMENT_TYPES = (
    "legacy_unset",
    "residential_community_access_road",
    "urban_secondary_arterial",
    "commercial_frontage_street",
    "building_entrance_plaza",
)
CAMERA_SOURCES = ("unspecified", "mobile_ground", "vehicle_mounted")
URBAN_BUILDING_ROLES = ("primary", "adjacent", "background")
OCCLUSION_SCENARIO_LEVELS = ("Level0", "Level1", "Level2", "Level3")
_ASSET_VERSION_PATTERN = re.compile(r"^[a-z0-9._-]{1,64}$")


@dataclass(frozen=True)
class FloorSpec:
    """Physical floor scene truth; it does not introduce a training target."""

    floor_id: int = 0
    floor_type: str = "standard"
    height: float = 3.0
    elevation: float = 0.0

    def __post_init__(self) -> None:
        if not _is_nonnegative_int(self.floor_id):
            raise ValueError("floor_id must be a non-negative integer")
        if self.floor_type not in FLOOR_TYPES:
            raise ValueError(f"floor_type must be one of: {', '.join(FLOOR_TYPES)}")
        height = _finite_number(self.height, "height")
        if not 0.0 < height <= 20.0:
            raise ValueError("height must be greater than 0.0 and no greater than 20.0 metres")
        elevation = _finite_number(self.elevation, "elevation")
        if not -50.0 <= elevation <= 1000.0:
            raise ValueError("elevation must be between -50.0 and 1000.0 metres")
        object.__setattr__(self, "height", height)
        object.__setattr__(self, "elevation", elevation)

    def to_dict(self) -> dict[str, Any]:
        return {
            "floor_id": self.floor_id,
            "floor_type": self.floor_type,
            "height": self.height,
            "elevation": self.elevation,
        }

    @property
    def floor_bottom(self) -> float:
        return self.elevation

    @property
    def floor_height(self) -> float:
        return self.height

    @property
    def floor_top(self) -> float:
        return round(self.elevation + self.height, 3)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "FloorSpec":
        if not isinstance(value, Mapping):
            raise ValueError("FloorSpec must be an object")
        return cls(**dict(value))


@dataclass(frozen=True)
class UrbanContextSpec:
    """Confirmed urban-context recipe values, distinct from rendered evidence."""

    environment_type: str = "legacy_unset"
    density: float = 0.0
    vegetation_density: float = 0.0
    street_furniture_density: float = 0.0
    camera_source: str = "unspecified"
    occlusion_distribution: Mapping[str, float] = field(default_factory=dict)
    occlusion_scenario_distribution: Mapping[str, float] = field(default_factory=dict)
    block_id: str = "legacy_unset"
    building_distribution: Mapping[str, float] = field(default_factory=dict)
    street_width: float | None = None

    def __post_init__(self) -> None:
        if self.environment_type not in ENVIRONMENT_TYPES:
            raise ValueError(f"environment_type must be one of: {', '.join(ENVIRONMENT_TYPES)}")
        density = _finite_number(self.density, "density")
        if not 0.0 <= density <= 1.0:
            raise ValueError("density must be between 0.0 and 1.0")
        vegetation_density = _finite_number(self.vegetation_density, "vegetation_density")
        if not 0.0 <= vegetation_density <= 1.0:
            raise ValueError("vegetation_density must be between 0.0 and 1.0")
        street_furniture_density = _finite_number(
            self.street_furniture_density, "street_furniture_density"
        )
        if not 0.0 <= street_furniture_density <= 1.0:
            raise ValueError("street_furniture_density must be between 0.0 and 1.0")
        if self.camera_source not in CAMERA_SOURCES:
            raise ValueError(f"camera_source must be one of: {', '.join(CAMERA_SOURCES)}")
        if not isinstance(self.occlusion_distribution, Mapping):
            raise ValueError("occlusion_distribution must be an object")
        occlusion_distribution = dict(self.occlusion_distribution)
        if occlusion_distribution:
            _validate_distribution(occlusion_distribution, OCCLUSION_BANDS, "occlusion_distribution")
        if not isinstance(self.occlusion_scenario_distribution, Mapping):
            raise ValueError("occlusion_scenario_distribution must be an object")
        occlusion_scenario_distribution = dict(self.occlusion_scenario_distribution)
        if occlusion_scenario_distribution:
            _validate_distribution(
                occlusion_scenario_distribution,
                OCCLUSION_SCENARIO_LEVELS,
                "occlusion_scenario_distribution",
            )
            if occlusion_scenario_distribution.get("Level3", 0.0) > 0.0:
                if vegetation_density == 0.0:
                    raise ValueError(
                        "vegetation_density must be greater than 0.0 when Level3 is requested"
                    )
                if street_furniture_density == 0.0:
                    raise ValueError(
                        "street_furniture_density must be greater than 0.0 when Level3 is requested"
                    )
        if not isinstance(self.block_id, str) or not self.block_id.strip():
            raise ValueError("block_id must be a non-empty string")
        if not isinstance(self.building_distribution, Mapping):
            raise ValueError("building_distribution must be an object")
        building_distribution = dict(self.building_distribution)
        if building_distribution:
            _validate_distribution(
                building_distribution,
                ("adjacent", "background"),
                "building_distribution",
                require_all_keys=False,
            )
        street_width = _optional_finite_number(self.street_width, "street_width")
        if street_width is not None and not 3.0 <= street_width <= 40.0:
            raise ValueError("street_width must be between 3.0 and 40.0 metres")
        object.__setattr__(self, "density", density)
        object.__setattr__(self, "vegetation_density", vegetation_density)
        object.__setattr__(self, "street_furniture_density", street_furniture_density)
        object.__setattr__(self, "occlusion_distribution", MappingProxyType(occlusion_distribution))
        object.__setattr__(
            self,
            "occlusion_scenario_distribution",
            MappingProxyType(occlusion_scenario_distribution),
        )
        object.__setattr__(self, "building_distribution", MappingProxyType(building_distribution))
        object.__setattr__(self, "street_width", street_width)

    def to_dict(self) -> dict[str, Any]:
        return {
            "environment_type": self.environment_type,
            "density": self.density,
            "vegetation_density": self.vegetation_density,
            "street_furniture_density": self.street_furniture_density,
            "camera_source": self.camera_source,
            "occlusion_distribution": dict(self.occlusion_distribution),
            "occlusion_scenario_distribution": dict(
                self.occlusion_scenario_distribution
            ),
            "block_id": self.block_id,
            "building_distribution": dict(self.building_distribution),
            "street_width": self.street_width,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "UrbanContextSpec":
        if not isinstance(value, Mapping):
            raise ValueError("UrbanContextSpec must be an object")
        return cls(**dict(value))


@dataclass(frozen=True)
class UrbanBuildingPlacement:
    """Immutable placement truth for one building in an urban block."""

    building_id: str
    role: str = "background"
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: float = 0.0
    footprint: tuple[float, float] = (10.0, 10.0)
    height: float = 10.0
    distance_to_camera: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.building_id, str) or not self.building_id.strip():
            raise ValueError("building_id must be a non-empty string")
        if self.role not in URBAN_BUILDING_ROLES:
            raise ValueError(f"role must be one of: {', '.join(URBAN_BUILDING_ROLES)}")
        if len(self.position) != 3 or any(not math.isfinite(float(v)) for v in self.position):
            raise ValueError("position must be a finite 3-vector")
        rotation = _finite_number(self.rotation, "rotation")
        if not -math.pi <= rotation <= math.pi:
            raise ValueError("rotation must be between -pi and pi")
        if len(self.footprint) != 2 or any(not math.isfinite(float(v)) for v in self.footprint):
            raise ValueError("footprint must be a finite 2-vector")
        if not 1.0 <= float(self.footprint[0]) <= 200.0 or not 1.0 <= float(self.footprint[1]) <= 200.0:
            raise ValueError("footprint dimensions must be between 1.0 and 200.0 metres")
        height = _finite_number(self.height, "height")
        if not 1.0 <= height <= 500.0:
            raise ValueError("height must be between 1.0 and 500.0 metres")
        distance = _finite_number(self.distance_to_camera, "distance_to_camera")
        if distance < 0.0 or distance > 1000.0:
            raise ValueError("distance_to_camera must be between 0.0 and 1000.0 metres")
        object.__setattr__(self, "position", tuple(float(v) for v in self.position))
        object.__setattr__(self, "rotation", rotation)
        object.__setattr__(self, "footprint", tuple(float(v) for v in self.footprint))
        object.__setattr__(self, "height", height)
        object.__setattr__(self, "distance_to_camera", distance)

    def to_dict(self) -> dict[str, Any]:
        return {
            "building_id": self.building_id,
            "role": self.role,
            "position": list(self.position),
            "rotation": self.rotation,
            "footprint": list(self.footprint),
            "height": self.height,
            "distance_to_camera": self.distance_to_camera,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "UrbanBuildingPlacement":
        if not isinstance(value, Mapping):
            raise ValueError("UrbanBuildingPlacement must be an object")
        data = dict(value)
        if "position" in data:
            data["position"] = tuple(data["position"])
        if "footprint" in data:
            data["footprint"] = tuple(data["footprint"])
        return cls(**data)


@dataclass(frozen=True)
class UrbanBlockLayout:
    """Generated urban block topology and building placement truth."""

    block_id: str
    target_building_id: str
    boundary: tuple[tuple[float, float], ...]
    density: float
    street_width: float
    building_distribution: Mapping[str, float]
    buildings: tuple[UrbanBuildingPlacement, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.block_id, str) or not self.block_id.strip():
            raise ValueError("block_id must be a non-empty string")
        if not isinstance(self.target_building_id, str) or not self.target_building_id.strip():
            raise ValueError("target_building_id must be a non-empty string")
        density = _finite_number(self.density, "density")
        if not 0.0 <= density <= 1.0:
            raise ValueError("density must be between 0.0 and 1.0")
        street_width = _finite_number(self.street_width, "street_width")
        if not 3.0 <= street_width <= 40.0:
            raise ValueError("street_width must be between 3.0 and 40.0 metres")
        if len(self.boundary) < 4 or any(len(point) != 2 for point in self.boundary):
            raise ValueError("boundary must contain at least four 2D points")
        distribution = dict(self.building_distribution)
        if distribution:
            _validate_distribution(distribution, ("adjacent", "background"), "building_distribution", require_all_keys=False)
        buildings = tuple(self.buildings)
        if not buildings or buildings[0].role != "primary":
            raise ValueError("buildings must start with a primary building")
        ids = [building.building_id for building in buildings]
        if len(ids) != len(set(ids)):
            raise ValueError("building_id values must be unique")
        primary_buildings = [building for building in buildings if building.role == "primary"]
        if len(primary_buildings) != 1:
            raise ValueError("buildings must contain exactly one primary building")
        if ids.count(self.target_building_id) != 1:
            raise ValueError("target_building_id must identify exactly one building")
        if primary_buildings[0].building_id != self.target_building_id:
            raise ValueError("target_building_id must identify the primary building")
        object.__setattr__(self, "density", density)
        object.__setattr__(self, "street_width", street_width)
        object.__setattr__(self, "boundary", tuple((float(x), float(y)) for x, y in self.boundary))
        object.__setattr__(self, "building_distribution", MappingProxyType(distribution))
        object.__setattr__(self, "buildings", buildings)

    def to_dict(self) -> dict[str, Any]:
        return {
            "block_id": self.block_id,
            "target_building_id": self.target_building_id,
            "boundary": [list(point) for point in self.boundary],
            "density": self.density,
            "street_width": self.street_width,
            "building_distribution": dict(self.building_distribution),
            "buildings": [building.to_dict() for building in self.buildings],
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "UrbanBlockLayout":
        if not isinstance(value, Mapping):
            raise ValueError("UrbanBlockLayout must be an object")
        data = dict(value)
        data["boundary"] = tuple(tuple(point) for point in data["boundary"])
        data["buildings"] = tuple(UrbanBuildingPlacement.from_dict(item) for item in data["buildings"])
        return cls(**data)


@dataclass(frozen=True)
class CameraRecipe:
    """Confirmed camera recipe; actual intrinsics remain sample metadata."""

    source: str = "unspecified"
    height: float | None = None
    focal_length: float | None = None
    angle: float | None = None
    camera_height: float | None = None
    vehicle_height: float | None = None
    pitch: float | None = None
    distance: float | None = None
    view_angle: float | None = None

    def __post_init__(self) -> None:
        if self.source not in CAMERA_SOURCES:
            raise ValueError(f"source must be one of: {', '.join(CAMERA_SOURCES)}")
        height = _optional_finite_number(self.height, "height")
        if height is not None and not 0.5 <= height <= 6.0:
            raise ValueError("height must be between 0.5 and 6.0 metres")
        focal_length = _optional_finite_number(self.focal_length, "focal_length")
        if focal_length is not None and not 12.0 <= focal_length <= 200.0:
            raise ValueError("focal_length must be between 12.0 and 200.0 millimetres")
        angle = _optional_finite_number(self.angle, "angle")
        if angle is not None and not -85.0 <= angle <= 85.0:
            raise ValueError("angle must be between -85.0 and 85.0 degrees")
        camera_height = _optional_finite_number(self.camera_height, "camera_height")
        if camera_height is not None and not 0.8 <= camera_height <= 3.0:
            raise ValueError("camera_height must be between 0.8 and 3.0 metres")
        vehicle_height = _optional_finite_number(self.vehicle_height, "vehicle_height")
        if vehicle_height is not None and not 1.0 <= vehicle_height <= 4.5:
            raise ValueError("vehicle_height must be between 1.0 and 4.5 metres")
        pitch = _optional_finite_number(self.pitch, "pitch")
        if pitch is not None and not -25.0 <= pitch <= 25.0:
            raise ValueError("pitch must be between -25.0 and 25.0 degrees")
        distance = _optional_finite_number(self.distance, "distance")
        if distance is not None and not 5.0 <= distance <= 150.0:
            raise ValueError("distance must be between 5.0 and 150.0 metres")
        view_angle = _optional_finite_number(self.view_angle, "view_angle")
        if view_angle is not None and not -40.0 <= view_angle <= 40.0:
            raise ValueError("view_angle must be between -40.0 and 40.0 degrees")
        if self.source == "mobile_ground" and vehicle_height is not None:
            raise ValueError("vehicle_height is only valid for vehicle_mounted cameras")
        if self.source == "vehicle_mounted" and camera_height is not None:
            raise ValueError("camera_height is only valid for mobile_ground cameras")
        object.__setattr__(self, "height", height)
        object.__setattr__(self, "focal_length", focal_length)
        object.__setattr__(self, "angle", angle)
        object.__setattr__(self, "camera_height", camera_height)
        object.__setattr__(self, "vehicle_height", vehicle_height)
        object.__setattr__(self, "pitch", pitch)
        object.__setattr__(self, "distance", distance)
        object.__setattr__(self, "view_angle", view_angle)

    def to_dict(self) -> dict[str, Any]:
        value = {
            "source": self.source,
            "height": self.height,
            "focal_length": self.focal_length,
            "angle": self.angle,
        }
        optional = {
            "camera_height": self.camera_height,
            "vehicle_height": self.vehicle_height,
            "pitch": self.pitch,
            "distance": self.distance,
            "view_angle": self.view_angle,
        }
        value.update({key: item for key, item in optional.items() if item is not None})
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "CameraRecipe":
        if not isinstance(value, Mapping):
            raise ValueError("CameraRecipe must be an object")
        return cls(**dict(value))


@dataclass(frozen=True)
class TaskVisibilityGate:
    """Immutable first-release evidence thresholds for floorline samples."""

    gate_version: str = "floorline_v1"
    min_target_area_ratio: float = 0.20
    max_target_area_ratio: float = 0.80
    min_valid_boundary_count: int = 3
    min_boundary_visibility_ratio: float = 0.25
    min_boundary_visible_length_px: float = 64.0
    min_longest_segment_px: float = 64.0
    min_total_visible_ratio: float = 0.45
    min_heatmap_valid_ratio: float = 0.01

    def __post_init__(self) -> None:
        if self.gate_version != "floorline_v1":
            raise ValueError("gate_version must be floorline_v1")
        minimum_area = _finite_number(self.min_target_area_ratio, "min_target_area_ratio")
        maximum_area = _finite_number(self.max_target_area_ratio, "max_target_area_ratio")
        boundary_ratio = _finite_number(
            self.min_boundary_visibility_ratio,
            "min_boundary_visibility_ratio",
        )
        visible_length = _finite_number(
            self.min_boundary_visible_length_px,
            "min_boundary_visible_length_px",
        )
        longest_segment = _finite_number(self.min_longest_segment_px, "min_longest_segment_px")
        total_ratio = _finite_number(self.min_total_visible_ratio, "min_total_visible_ratio")
        heatmap_ratio = _finite_number(self.min_heatmap_valid_ratio, "min_heatmap_valid_ratio")
        if not 0.20 <= minimum_area <= maximum_area <= 0.80:
            raise ValueError(
                "target area thresholds must satisfy 0.20 <= min_target_area_ratio "
                "<= max_target_area_ratio <= 0.80"
            )
        if not _is_nonnegative_int(self.min_valid_boundary_count) or self.min_valid_boundary_count < 3:
            raise ValueError("min_valid_boundary_count must be an integer of at least 3")
        if not 0.25 <= boundary_ratio <= 1.0:
            raise ValueError("min_boundary_visibility_ratio must be between 0.25 and 1.0")
        if visible_length < 64.0:
            raise ValueError("min_boundary_visible_length_px must be at least 64.0 pixels")
        if longest_segment < 64.0:
            raise ValueError("min_longest_segment_px must be at least 64.0 pixels")
        if not 0.45 <= total_ratio <= 1.0:
            raise ValueError("min_total_visible_ratio must be between 0.45 and 1.0")
        if not 0.01 <= heatmap_ratio <= 1.0:
            raise ValueError("min_heatmap_valid_ratio must be between 0.01 and 1.0")
        object.__setattr__(self, "min_target_area_ratio", minimum_area)
        object.__setattr__(self, "max_target_area_ratio", maximum_area)
        object.__setattr__(self, "min_boundary_visibility_ratio", boundary_ratio)
        object.__setattr__(self, "min_boundary_visible_length_px", visible_length)
        object.__setattr__(self, "min_longest_segment_px", longest_segment)
        object.__setattr__(self, "min_total_visible_ratio", total_ratio)
        object.__setattr__(self, "min_heatmap_valid_ratio", heatmap_ratio)

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate_version": self.gate_version,
            "min_target_area_ratio": self.min_target_area_ratio,
            "max_target_area_ratio": self.max_target_area_ratio,
            "min_valid_boundary_count": self.min_valid_boundary_count,
            "min_boundary_visibility_ratio": self.min_boundary_visibility_ratio,
            "min_boundary_visible_length_px": self.min_boundary_visible_length_px,
            "min_longest_segment_px": self.min_longest_segment_px,
            "min_total_visible_ratio": self.min_total_visible_ratio,
            "min_heatmap_valid_ratio": self.min_heatmap_valid_ratio,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "TaskVisibilityGate":
        if not isinstance(value, Mapping):
            raise ValueError("TaskVisibilityGate must be an object")
        return cls(**dict(value))


@dataclass(frozen=True)
class GenerationBrief:
    """The user-confirmed input for exactly one Task Dataset job."""

    task: TaskKind
    output_target: int
    split_ratio: Mapping[str, float]
    building_use_distribution: Mapping[str, float]
    render_width: int = 1024
    render_height: int = 768
    seed: int = 0
    view_family: tuple[str, ...] = VIEW_BANDS
    view_distribution: Mapping[str, float] = field(default_factory=dict)
    view_sampling_mode: str = "complete_recipe_family"
    daylight_profile: str = "daylight_diverse"
    daylight_distribution: Mapping[str, float] = field(default_factory=dict)
    lighting_intensity_range: Mapping[str, float] = field(default_factory=lambda: {"min": 0.8, "max": 1.2})
    occlusion_profile: str = "light_controlled_occlusion"
    occlusion_distribution: Mapping[str, float] = field(default_factory=dict)
    target_domain: str = "china_post_2000_urban_facades"
    asset_paths: tuple[str, ...] = ()
    asset_fingerprints: tuple[str, ...] = ()
    task_visibility_threshold: float = 0.5
    task_visibility_gate: TaskVisibilityGate = field(default_factory=TaskVisibilityGate)
    urban_context: UrbanContextSpec = field(default_factory=UrbanContextSpec)
    camera_recipe: CameraRecipe = field(default_factory=CameraRecipe)
    view_camera_recipes: Mapping[str, CameraRecipe] = field(default_factory=dict)
    procedural_asset_version: str = "legacy_seed_v31"

    def __post_init__(self) -> None:
        if self.output_target < 1:
            raise ValueError("output_target must be at least 1")
        if self.render_width < 32 or self.render_height < 32:
            raise ValueError("render dimensions must be at least 32 pixels")
        if not 0.0 <= self.task_visibility_threshold <= 1.0:
            raise ValueError("task_visibility_threshold must be between 0 and 1")
        object.__setattr__(
            self,
            "task_visibility_gate",
            _coerce_task_visibility_gate(self.task_visibility_gate),
        )
        split_ratio = dict(self.split_ratio)
        _validate_distribution(split_ratio, SPLITS, "split_ratio")
        object.__setattr__(self, "split_ratio", MappingProxyType(split_ratio))
        building_use_distribution = dict(self.building_use_distribution)
        _validate_distribution(
            building_use_distribution,
            BUILDING_USES,
            "building_use_distribution",
            require_all_keys=False,
        )
        object.__setattr__(self, "building_use_distribution", MappingProxyType(building_use_distribution))
        if self.view_sampling_mode not in VIEW_SAMPLING_MODES:
            raise ValueError(
                f"view_sampling_mode must be one of: {', '.join(VIEW_SAMPLING_MODES)}"
            )
        if self.view_sampling_mode == "complete_recipe_family":
            if tuple(self.view_family) != VIEW_BANDS:
                raise ValueError("view_family must be the complete first-release view_family")
            if self.output_target % len(VIEW_BANDS) != 0:
                raise ValueError("output_target must be divisible by the complete view_family")
            view_distribution = dict(self.view_distribution) or _equal_distribution(VIEW_BANDS)
            _validate_distribution(view_distribution, VIEW_BANDS, "view_distribution")
            if view_distribution != _equal_distribution(VIEW_BANDS):
                raise ValueError("view_distribution must represent every view in each Building Recipe")
        else:
            if self.task is not TaskKind.VISIBLE_FLOOR_COUNT:
                raise ValueError(
                    "independent_samples view sampling is only supported for visible_floor_count"
                )
            if tuple(self.view_family) != EXTENDED_FLOOR_COUNT_VIEW_BANDS:
                raise ValueError(
                    "independent floor-count sampling requires the versioned extended view family"
                )
            view_distribution = dict(self.view_distribution)
            _validate_distribution(
                view_distribution,
                EXTENDED_FLOOR_COUNT_VIEW_BANDS,
                "view_distribution",
            )
        object.__setattr__(self, "view_distribution", MappingProxyType(view_distribution))
        if self.daylight_profile not in {"daylight_diverse", "controlled_daylight"}:
            raise ValueError("daylight_profile must be daylight_diverse or controlled_daylight")
        daylight_conditions = (
            DAYLIGHT_CONDITIONS
            if self.daylight_profile == "daylight_diverse"
            else CONTROLLED_DAYLIGHT_CONDITIONS
        )
        daylight_distribution = dict(self.daylight_distribution) or _equal_distribution(daylight_conditions)
        _validate_distribution(daylight_distribution, daylight_conditions, "daylight_distribution")
        object.__setattr__(self, "daylight_distribution", MappingProxyType(daylight_distribution))
        lighting_intensity_range = dict(self.lighting_intensity_range)
        if set(lighting_intensity_range) != {"min", "max"}:
            raise ValueError("lighting_intensity_range must contain min and max")
        minimum = lighting_intensity_range["min"]
        maximum = lighting_intensity_range["max"]
        if (
            not isinstance(minimum, (int, float))
            or not isinstance(maximum, (int, float))
            or not math.isfinite(float(minimum))
            or not math.isfinite(float(maximum))
            or not 0.1 <= float(minimum) <= float(maximum) <= 4.0
        ):
            raise ValueError("lighting_intensity_range must be finite and within 0.1?4.0")
        object.__setattr__(
            self,
            "lighting_intensity_range",
            MappingProxyType({"min": float(minimum), "max": float(maximum)}),
        )
        if self.occlusion_profile != "light_controlled_occlusion":
            raise ValueError("only light_controlled_occlusion is supported")
        occlusion_distribution = dict(self.occlusion_distribution) or _equal_distribution(OCCLUSION_BANDS)
        _validate_distribution(occlusion_distribution, OCCLUSION_BANDS, "occlusion_distribution")
        object.__setattr__(self, "occlusion_distribution", MappingProxyType(occlusion_distribution))
        urban_context = _coerce_urban_context(self.urban_context)
        if urban_context.occlusion_distribution and dict(urban_context.occlusion_distribution) != occlusion_distribution:
            raise ValueError(
                "urban_context.occlusion_distribution must match GenerationBrief.occlusion_distribution"
            )
        if urban_context.occlusion_scenario_distribution:
            mapped_distribution = {
                "clear": float(
                    urban_context.occlusion_scenario_distribution.get("Level0", 0.0)
                ),
                "light_0_15": float(
                    urban_context.occlusion_scenario_distribution.get("Level1", 0.0)
                ),
                "moderate_15_30": float(
                    urban_context.occlusion_scenario_distribution.get("Level2", 0.0)
                    + urban_context.occlusion_scenario_distribution.get("Level3", 0.0)
                ),
            }
            if any(
                not math.isclose(
                    mapped_distribution[key], occlusion_distribution[key], abs_tol=1e-9
                )
                for key in OCCLUSION_BANDS
            ):
                raise ValueError(
                    "urban_context.occlusion_scenario_distribution must map to "
                    "GenerationBrief.occlusion_distribution"
                )
        camera_recipe = _coerce_camera_recipe(self.camera_recipe)
        if not isinstance(self.view_camera_recipes, Mapping):
            raise ValueError("view_camera_recipes must be an object")
        view_camera_recipes = {
            str(view_band): _coerce_camera_recipe(recipe)
            for view_band, recipe in self.view_camera_recipes.items()
        }
        if self.view_sampling_mode == "independent_samples":
            if set(view_camera_recipes) != set(self.view_family):
                raise ValueError(
                    "independent_samples requires exactly one camera recipe per view_family entry"
                )
        elif view_camera_recipes and set(view_camera_recipes) != set(self.view_family):
            raise ValueError(
                "view_camera_recipes must define exactly one recipe per view_family entry"
            )
        if (
            urban_context.camera_source != "unspecified"
            and camera_recipe.source != "unspecified"
            and urban_context.camera_source != camera_recipe.source
        ):
            raise ValueError("urban_context.camera_source must match camera_recipe.source")
        camera_source = (
            camera_recipe.source if camera_recipe.source != "unspecified" else urban_context.camera_source
        )
        urban_context = UrbanContextSpec(
            environment_type=urban_context.environment_type,
            density=urban_context.density,
            vegetation_density=urban_context.vegetation_density,
            street_furniture_density=urban_context.street_furniture_density,
            camera_source=camera_source,
            occlusion_distribution=occlusion_distribution,
            occlusion_scenario_distribution=urban_context.occlusion_scenario_distribution,
            block_id=urban_context.block_id,
            building_distribution=urban_context.building_distribution,
            street_width=urban_context.street_width,
        )
        camera_recipe = CameraRecipe(
            source=camera_source,
            height=camera_recipe.height,
            focal_length=camera_recipe.focal_length,
            angle=camera_recipe.angle,
            camera_height=camera_recipe.camera_height,
            vehicle_height=camera_recipe.vehicle_height,
            pitch=camera_recipe.pitch,
            distance=camera_recipe.distance,
            view_angle=camera_recipe.view_angle,
        )
        object.__setattr__(self, "urban_context", urban_context)
        object.__setattr__(self, "camera_recipe", camera_recipe)
        object.__setattr__(
            self,
            "view_camera_recipes",
            MappingProxyType(view_camera_recipes),
        )
        if not isinstance(self.procedural_asset_version, str) or not _ASSET_VERSION_PATTERN.fullmatch(
            self.procedural_asset_version
        ):
            raise ValueError(
                "procedural_asset_version must contain 1 to 64 lowercase letters, numbers, dots, underscores, or hyphens"
            )
        if self.target_domain != "china_post_2000_urban_facades":
            raise ValueError("only china_post_2000_urban_facades is supported")
        if len(self.asset_paths) != len(self.asset_fingerprints):
            raise ValueError("asset_paths and asset_fingerprints must have matching lengths")
        object.__setattr__(self, "asset_paths", tuple(self.asset_paths))
        object.__setattr__(self, "asset_fingerprints", tuple(self.asset_fingerprints))

    @property
    def brief_hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @property
    def legacy_brief_hash(self) -> str:
        payload = json.dumps(self._legacy_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @property
    def pre_vegetation_brief_hash(self) -> str:
        """Hash used by confirmed BR-01..BR-11 briefs before vegetation_density existed."""

        payload = self.to_dict()
        payload.pop("view_sampling_mode", None)
        payload.pop("view_camera_recipes", None)
        urban_context = dict(payload["urban_context"])
        urban_context.pop("vegetation_density", None)
        urban_context.pop("street_furniture_density", None)
        urban_context.pop("occlusion_scenario_distribution", None)
        payload["urban_context"] = urban_context
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    @property
    def supports_legacy_brief_hash(self) -> bool:
        return (
            self.urban_context.environment_type == "legacy_unset"
            and self.urban_context.density == 0.0
            and self.urban_context.vegetation_density == 0.0
            and self.urban_context.street_furniture_density == 0.0
            and not self.urban_context.occlusion_scenario_distribution
            and self.urban_context.camera_source == "unspecified"
            and dict(self.urban_context.occlusion_distribution) == dict(self.occlusion_distribution)
            and self.urban_context.block_id == "legacy_unset"
            and not self.urban_context.building_distribution
            and self.urban_context.street_width is None
            and self.camera_recipe == CameraRecipe()
            and self.view_sampling_mode == "complete_recipe_family"
            and not self.view_camera_recipes
            and self.procedural_asset_version == "legacy_seed_v31"
            and self.task_visibility_gate == TaskVisibilityGate()
        )

    @property
    def supports_pre_vegetation_brief_hash(self) -> bool:
        return (
            self.view_sampling_mode == "complete_recipe_family"
            and not self.view_camera_recipes
            and self.urban_context.vegetation_density == 0.0
            and self.supports_pre_street_furniture_brief_hash
        )

    @property
    def pre_street_furniture_brief_hash(self) -> str:
        """Hash used by confirmed BR-12 briefs before BR-13 context fields existed."""

        payload = self.to_dict()
        payload.pop("view_sampling_mode", None)
        payload.pop("view_camera_recipes", None)
        urban_context = dict(payload["urban_context"])
        urban_context.pop("street_furniture_density", None)
        urban_context.pop("occlusion_scenario_distribution", None)
        payload["urban_context"] = urban_context
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    @property
    def supports_pre_street_furniture_brief_hash(self) -> bool:
        return (
            self.view_sampling_mode == "complete_recipe_family"
            and not self.view_camera_recipes
            and self.urban_context.street_furniture_density == 0.0
            and not self.urban_context.occlusion_scenario_distribution
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task.value,
            "output_target": self.output_target,
            "split_ratio": dict(self.split_ratio),
            "building_use_distribution": dict(self.building_use_distribution),
            "render_width": self.render_width,
            "render_height": self.render_height,
            "seed": self.seed,
            "view_family": list(self.view_family),
            "view_distribution": dict(self.view_distribution),
            "view_sampling_mode": self.view_sampling_mode,
            "daylight_profile": self.daylight_profile,
            "daylight_distribution": dict(self.daylight_distribution),
            "lighting_intensity_range": dict(self.lighting_intensity_range),
            "occlusion_profile": self.occlusion_profile,
            "occlusion_distribution": dict(self.occlusion_distribution),
            "target_domain": self.target_domain,
            "asset_paths": list(self.asset_paths),
            "asset_fingerprints": list(self.asset_fingerprints),
            "task_visibility_threshold": self.task_visibility_threshold,
            "task_visibility_gate": self.task_visibility_gate.to_dict(),
            "urban_context": self.urban_context.to_dict(),
            "camera_recipe": self.camera_recipe.to_dict(),
            "view_camera_recipes": {
                view_band: recipe.to_dict()
                for view_band, recipe in self.view_camera_recipes.items()
            },
            "procedural_asset_version": self.procedural_asset_version,
        }

    def _legacy_dict(self) -> dict[str, Any]:
        value = self.to_dict()
        for key in (
            "urban_context",
            "camera_recipe",
            "procedural_asset_version",
            "task_visibility_gate",
            "view_sampling_mode",
            "view_camera_recipes",
        ):
            value.pop(key)
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "GenerationBrief":
        data = dict(value)
        data["task"] = TaskKind(data["task"])
        data["view_family"] = tuple(data.get("view_family", ()))
        data["asset_paths"] = tuple(data.get("asset_paths", ()))
        data["asset_fingerprints"] = tuple(data.get("asset_fingerprints", ()))
        data["urban_context"] = UrbanContextSpec.from_dict(data.get("urban_context", {}))
        data["camera_recipe"] = CameraRecipe.from_dict(data.get("camera_recipe", {}))
        data["view_camera_recipes"] = {
            str(view_band): CameraRecipe.from_dict(recipe)
            for view_band, recipe in data.get("view_camera_recipes", {}).items()
        }
        data["task_visibility_gate"] = TaskVisibilityGate.from_dict(
            data.get("task_visibility_gate", {})
        )
        if "task_visibility_threshold" not in data and "visibility_threshold" in data:
            data["task_visibility_threshold"] = data.pop("visibility_threshold")
        return cls(**data)

    def camera_recipe_for_view(self, view_band: str) -> CameraRecipe:
        """Return the immutable camera recipe confirmed for one planned view."""

        if view_band not in self.view_family:
            raise ValueError(f"view_band is not part of this GenerationBrief: {view_band}")
        return self.view_camera_recipes.get(view_band, self.camera_recipe)


@dataclass
class GenerationJob:
    id: str
    brief: GenerationBrief
    state: JobState = JobState.DRAFT
    confirmed_by: str | None = None
    confirmed_brief_hash: str | None = None
    reviewed_by: str | None = None
    review_approved: bool | None = None
    validated_sample_count: int = 0
    package_dir: str | None = None
    failure_reason: str | None = None
    renderer_identity: str | None = None
    code_revision: str | None = None
    blender_version: str | None = None
    blenderproc_version: str | None = None
    cancelled_requested: bool = False
    queue_sequence: int = 0

    @classmethod
    def new(cls, brief: GenerationBrief) -> "GenerationJob":
        return cls(id=f"job_{uuid4().hex}", brief=brief)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "brief": self.brief.to_dict(),
            "state": self.state.value,
            "confirmed_by": self.confirmed_by,
            "confirmed_brief_hash": self.confirmed_brief_hash,
            "reviewed_by": self.reviewed_by,
            "review_approved": self.review_approved,
            "validated_sample_count": self.validated_sample_count,
            "package_dir": self.package_dir,
            "failure_reason": self.failure_reason,
            "renderer_identity": self.renderer_identity,
            "code_revision": self.code_revision,
            "blender_version": self.blender_version,
            "blenderproc_version": self.blenderproc_version,
            "cancelled_requested": self.cancelled_requested,
            "queue_sequence": self.queue_sequence,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "GenerationJob":
        data = dict(value)
        data["brief"] = GenerationBrief.from_dict(data["brief"])
        data["state"] = JobState(data["state"])
        data.setdefault("queue_sequence", 0)
        data.setdefault("confirmed_brief_hash", None)
        return cls(**data)


@dataclass(frozen=True)
class RenderedPackage:
    package_dir: str
    validated_sample_count: int
    renderer_identity: str
    code_revision: str
    blender_version: str
    blenderproc_version: str
    sample_records: tuple[Mapping[str, Any], ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class DatasetReceipt:
    job_id: str
    task: str
    output_target: int
    brief_hash: str
    package_dir: str
    renderer_identity: str
    code_revision: str
    blender_version: str
    blenderproc_version: str
    asset_fingerprints: tuple[str, ...]
    published_by: str
    sample_seeds: tuple[int, ...]
    actual_render_parameters: tuple[Mapping[str, Any], ...]
    validation_evidence: Mapping[str, Any]
    publication_decision: Mapping[str, Any]
    validation_status: str = "passed"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _validate_distribution(
    value: Mapping[str, float],
    allowed_keys: tuple[str, ...],
    label: str,
    *,
    require_all_keys: bool = True,
) -> None:
    actual = set(value)
    allowed = set(allowed_keys)
    if not actual or not actual.issubset(allowed) or (require_all_keys and actual != allowed):
        qualifier = "exactly" if require_all_keys else "only"
        raise ValueError(f"{label} must contain {qualifier} {', '.join(allowed_keys)}")
    if any(
        isinstance(item, bool)
        or not isinstance(item, (int, float))
        or not math.isfinite(float(item))
        or item < 0
        for item in value.values()
    ):
        raise ValueError(f"{label} values must be finite non-negative numbers")
    if abs(sum(float(item) for item in value.values()) - 1.0) > 1e-9:
        raise ValueError(f"{label} must sum to 1")


def _equal_distribution(values: tuple[str, ...]) -> dict[str, float]:
    return {value: 1.0 / len(values) for value in values}


def _is_nonnegative_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def _optional_finite_number(value: Any, label: str) -> float | None:
    if value is None:
        return None
    return _finite_number(value, label)


def _coerce_urban_context(value: UrbanContextSpec | Mapping[str, Any]) -> UrbanContextSpec:
    if isinstance(value, UrbanContextSpec):
        return value
    if isinstance(value, Mapping):
        return UrbanContextSpec.from_dict(value)
    raise ValueError("urban_context must be an UrbanContextSpec or object")


def _coerce_camera_recipe(value: CameraRecipe | Mapping[str, Any]) -> CameraRecipe:
    if isinstance(value, CameraRecipe):
        return value
    if isinstance(value, Mapping):
        return CameraRecipe.from_dict(value)
    raise ValueError("camera_recipe must be a CameraRecipe or object")


def _coerce_task_visibility_gate(
    value: TaskVisibilityGate | Mapping[str, Any],
) -> TaskVisibilityGate:
    if isinstance(value, TaskVisibilityGate):
        return value
    if isinstance(value, Mapping):
        return TaskVisibilityGate.from_dict(value)
    raise ValueError("task_visibility_gate must be a TaskVisibilityGate or object")
