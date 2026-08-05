from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "synthetic_facade_mvp/v1"
_FLOOR_TYPES = frozenset(("standard", "commercial_ground", "double_height", "mechanical", "transfer"))
_BUILDING_USES = frozenset(("residential", "office", "commercial", "mixed_use"))
_FLOOR_MODES = frozenset(("layered", "uniform_legacy"))

LABEL_PATH_KEYS = (
    "facade_mask_path",
    "window_semantic_mask_path",
    "window_instance_mask_path",
    "floorline_heatmap_path",
    "roofline_heatmap_path",
    "groundline_heatmap_path",
    "depth_path",
    "normal_path",
)
OPTIONAL_LABEL_PATH_KEYS = ("component_semantic_mask_path",)

_TOP_LEVEL_KEYS = frozenset(
    (
        "schema_version",
        "sample_id",
        "image",
        "labels",
        "building",
        "windows",
        "geometry",
        "camera",
        "generation_params",
        "scene_truth",
        "quality",
    )
)
_IMAGE_KEYS = frozenset(("width", "height", "rgb_path"))
_LABEL_KEYS = frozenset((*LABEL_PATH_KEYS, *OPTIONAL_LABEL_PATH_KEYS))
_BUILDING_KEYS = frozenset(
    (
        "archetype",
        "floor_count_true",
        "floor_count_visible",
        "story_height_m",
        "total_height_m",
        "building_use",
        "floor_mode",
        "floors",
        "width_m",
        "depth_m",
        "roof_type",
        "facade_bbox_px",
        "occlusion_ratio",
        "urban_occlusion_ratio",
        "vehicle_facade_occlusion_ratio",
        "vehicle_floorline_occlusion_ratio",
        "vegetation_facade_occlusion_ratio",
        "vegetation_floorline_occlusion_ratio",
        "street_object_facade_occlusion_ratio",
        "street_object_floorline_occlusion_ratio",
        "target_building_id",
    )
)
_WINDOWS_KEYS = frozenset(("rows", "columns", "instance_count", "instances"))
_WINDOW_INSTANCE_KEYS = frozenset(
    (
        "id",
        "floor_index",
        "column_index",
        "bbox_px",
        "visible_fraction",
        "occluded",
        "opening_bbox_px",
        "glass_bbox_px",
        "visibility_fraction",
        "mullion_count",
    )
)
_GEOMETRY_KEYS = frozenset(
    (
        "floorline_polylines_px",
        "floorline_boundaries",
        "roofline_polyline_px",
        "groundline_polyline_px",
        "floor_index_polygons_px",
        "floor_visibility_fraction",
    )
)
_CAMERA_KEYS = frozenset(("source", "recipe", "intrinsics", "extrinsics_cam_to_world", "view"))
_CAMERA_INTRINSICS_KEYS = frozenset(("fx", "fy", "cx", "cy"))
_CAMERA_VIEW_KEYS = frozenset(("azimuth_deg", "elevation_deg", "distance_m", "focal_length_mm"))
_GENERATION_PARAMS_KEYS = frozenset(
    (
        "seed",
        "material_variant",
        "lighting_variant",
        "occluder_variant",
        "structure_variant",
        "target_domain",
        "lighting_recipe",
        "asset_fingerprints",
        "material_library",
        "daylight_profile",
        "daylight_condition",
        "camera_source",
    )
)
_SCENE_TRUTH_KEYS = frozenset(("component_mask_origin", "component_class_ids", "visibility", "attachments", "glass"))
_ATTACHMENT_KEYS = frozenset(("attachment_id", "attachment_type", "density", "host_object", "floor_id", "position", "orientation"))
_QUALITY_KEYS = frozenset(("sample_kind", "visibility_status", "gate_version", "metrics", "failed_checks"))
_QUALITY_METRIC_KEYS = frozenset(
    (
        "target_area_ratio",
        "valid_boundary_count",
        "total_visible_ratio",
        "heatmap_valid_ratio",
        "boundary_count",
        "full_boundary_length_px",
        "visible_boundary_length_px",
    )
)
_REQUIRED_QUALITY_METRICS = _QUALITY_METRIC_KEYS
_QUALITY_FAILURE_KEYS = frozenset(("code", "metric", "actual", "expected"))


class ValidationError(ValueError):
    pass


def load_metadata(path: Path) -> dict[str, Any]:
    try:
        metadata = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_reject_json_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except json.JSONDecodeError as exc:
        raise ValidationError(f"invalid JSON: {exc.msg}") from exc
    if not isinstance(metadata, dict):
        raise ValidationError("metadata must be an object")
    return metadata


def write_metadata(path: Path, metadata: dict[str, Any]) -> None:
    """Write strict JSON without implicitly validating the metadata schema."""
    try:
        content = json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    except ValueError as exc:
        raise ValidationError(f"metadata contains non-standard JSON value: {exc}") from exc
    except TypeError as exc:
        raise ValidationError(f"metadata is not JSON serializable: {exc}") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def validate_dataset_path(value: Any, key: str = "path") -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{key} must be a non-empty relative POSIX path")
    if value != value.strip():
        raise ValidationError(f"{key} must not contain leading or trailing whitespace")
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise ValidationError(f"{key} must not contain control characters")
    if value.startswith("/") or "\\" in value or _has_windows_drive_prefix(value):
        raise ValidationError(f"{key} must be a relative POSIX path")

    parts = value.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValidationError(f"{key} must not contain empty, current, or parent path segments")
    return value


def validate_metadata(metadata: dict[str, Any]) -> None:
    if not isinstance(metadata, dict):
        raise ValidationError("metadata must be an object")
    _reject_unknown_keys(metadata, _TOP_LEVEL_KEYS, "metadata")

    _require_value(metadata, "schema_version", SCHEMA_VERSION)
    _require_nonempty_string(metadata, "sample_id")

    image = _require_mapping(metadata, "image")
    _reject_unknown_keys(image, _IMAGE_KEYS, "image")
    image_width = _require_positive_int(image, "width")
    image_height = _require_positive_int(image, "height")
    _require_dataset_path(image, "rgb_path")

    labels = _require_mapping(metadata, "labels")
    _reject_unknown_keys(labels, _LABEL_KEYS, "labels")
    for key in LABEL_PATH_KEYS:
        _require_dataset_path(labels, key)
    if "component_semantic_mask_path" in labels:
        _require_dataset_path(labels, "component_semantic_mask_path")

    building = _require_mapping(metadata, "building")
    _reject_unknown_keys(building, _BUILDING_KEYS, "building")
    _require_nonempty_string(building, "archetype")
    floor_count_true = _require_positive_int(building, "floor_count_true")
    floor_count_visible = _require_nonnegative_int(building, "floor_count_visible")
    if floor_count_visible > floor_count_true:
        raise ValidationError("floor_count_visible must be <= floor_count_true")
    _require_positive_number(building, "story_height_m")
    if "total_height_m" in building:
        total_height = _require_positive_number(building, "total_height_m")
    else:
        total_height = None
    if "building_use" in building:
        building_use = _require_nonempty_string(building, "building_use")
        if building_use not in _BUILDING_USES:
            raise ValidationError("building_use must be one of the supported building uses")
    if "floor_mode" in building:
        floor_mode = _require_nonempty_string(building, "floor_mode")
        if floor_mode not in _FLOOR_MODES:
            raise ValidationError("floor_mode must be layered or uniform_legacy")
    if "floors" in building:
        _validate_floor_metadata(
            building["floors"],
            floor_count_true=floor_count_true,
            total_height_m=total_height,
        )
    _require_positive_number(building, "width_m")
    _require_positive_number(building, "depth_m")
    _require_nonempty_string(building, "roof_type")
    _validate_bbox(building.get("facade_bbox_px"), image_width, image_height, "facade_bbox_px")
    _validate_ratio(building.get("occlusion_ratio"), "occlusion_ratio")
    if "urban_occlusion_ratio" in building:
        _validate_ratio(building.get("urban_occlusion_ratio"), "urban_occlusion_ratio")
    if "vehicle_facade_occlusion_ratio" in building:
        _validate_ratio(
            building.get("vehicle_facade_occlusion_ratio"),
            "vehicle_facade_occlusion_ratio",
        )
    if "vehicle_floorline_occlusion_ratio" in building:
        _validate_ratio(
            building.get("vehicle_floorline_occlusion_ratio"),
            "vehicle_floorline_occlusion_ratio",
        )
    if "vegetation_facade_occlusion_ratio" in building:
        _validate_ratio(
            building.get("vegetation_facade_occlusion_ratio"),
            "vegetation_facade_occlusion_ratio",
        )
    if "vegetation_floorline_occlusion_ratio" in building:
        _validate_ratio(
            building.get("vegetation_floorline_occlusion_ratio"),
            "vegetation_floorline_occlusion_ratio",
        )
    if "street_object_facade_occlusion_ratio" in building:
        _validate_ratio(
            building.get("street_object_facade_occlusion_ratio"),
            "street_object_facade_occlusion_ratio",
        )
    if "street_object_floorline_occlusion_ratio" in building:
        _validate_ratio(
            building.get("street_object_floorline_occlusion_ratio"),
            "street_object_floorline_occlusion_ratio",
        )
    if "target_building_id" in building:
        _require_nonempty_string(building, "target_building_id")

    windows = _require_mapping(metadata, "windows")
    _reject_unknown_keys(windows, _WINDOWS_KEYS, "windows")
    rows = _require_nonnegative_int(windows, "rows")
    columns = _require_nonnegative_int(windows, "columns")
    instance_count = _require_nonnegative_int(windows, "instance_count")
    instances = windows.get("instances")
    if not isinstance(instances, list):
        raise ValidationError("windows.instances must be a list")
    if instance_count != len(instances):
        raise ValidationError("windows.instance_count must match windows.instances length")

    seen_ids: set[int] = set()
    for index, instance in enumerate(instances):
        _validate_window_instance(instance, index, image_width, image_height, rows, columns, seen_ids)

    geometry = _require_mapping(metadata, "geometry")
    _reject_unknown_keys(geometry, _GEOMETRY_KEYS, "geometry")
    _validate_polylines(
        geometry.get("floorline_polylines_px"),
        image_width,
        image_height,
        "floorline_polylines_px",
    )
    if "floorline_boundaries" in geometry:
        _validate_floorline_boundaries(
            geometry["floorline_boundaries"],
            geometry["floorline_polylines_px"],
            image_width,
            image_height,
        )
    _validate_polyline(
        geometry.get("roofline_polyline_px"),
        image_width,
        image_height,
        "roofline_polyline_px",
    )
    _validate_polyline(
        geometry.get("groundline_polyline_px"),
        image_width,
        image_height,
        "groundline_polyline_px",
    )
    has_floor_polygons = "floor_index_polygons_px" in geometry
    has_floor_visibility = "floor_visibility_fraction" in geometry
    if has_floor_polygons != has_floor_visibility:
        missing_key = "floor_visibility_fraction" if has_floor_polygons else "floor_index_polygons_px"
        present_key = "floor_index_polygons_px" if has_floor_polygons else "floor_visibility_fraction"
        raise ValidationError(f"{present_key} requires paired {missing_key}")

    floor_polygons = geometry.get("floor_index_polygons_px")
    floor_visibility = geometry.get("floor_visibility_fraction")
    if has_floor_polygons:
        _validate_polygons(floor_polygons, image_width, image_height, "floor_index_polygons_px")
        _validate_ratio_list(floor_visibility, "floor_visibility_fraction")
        if len(floor_polygons) != len(floor_visibility):
            raise ValidationError("floor_visibility_fraction must match floor_index_polygons_px length")

    camera = _require_mapping(metadata, "camera")
    _reject_unknown_keys(camera, _CAMERA_KEYS, "camera")
    if "source" in camera and camera["source"] not in {"unspecified", "mobile_ground", "vehicle_mounted"}:
        raise ValidationError("camera.source must be unspecified, mobile_ground, or vehicle_mounted")
    if "recipe" in camera:
        _validate_camera_recipe(camera["recipe"])
    intrinsics = _require_mapping(camera, "intrinsics")
    _reject_unknown_keys(intrinsics, _CAMERA_INTRINSICS_KEYS, "camera.intrinsics")
    _require_positive_number(intrinsics, "fx")
    _require_positive_number(intrinsics, "fy")
    _require_number(intrinsics, "cx")
    _require_number(intrinsics, "cy")

    extrinsics = camera.get("extrinsics_cam_to_world")
    if not _is_numeric_matrix4(extrinsics):
        raise ValidationError("extrinsics_cam_to_world must be a 4x4 numeric matrix")

    view = _require_mapping(camera, "view")
    _reject_unknown_keys(view, _CAMERA_VIEW_KEYS, "camera.view")
    _require_number(view, "azimuth_deg")
    _require_number(view, "elevation_deg")
    _require_positive_number(view, "distance_m")
    _require_positive_number(view, "focal_length_mm")

    generation_params = _require_mapping(metadata, "generation_params")
    _reject_unknown_keys(generation_params, _GENERATION_PARAMS_KEYS, "generation_params")
    _require_nonnegative_int(generation_params, "seed")
    _require_nonempty_string(generation_params, "material_variant")
    _require_nonempty_string(generation_params, "lighting_variant")
    _require_nonempty_string(generation_params, "occluder_variant")
    if "structure_variant" in generation_params:
        _require_nonempty_string(generation_params, "structure_variant")
    if "target_domain" in generation_params:
        _require_nonempty_string(generation_params, "target_domain")
    if "lighting_recipe" in generation_params:
        _validate_lighting_recipe(generation_params["lighting_recipe"])
    if "asset_fingerprints" in generation_params:
        value = generation_params["asset_fingerprints"]
        if not isinstance(value, list) or any(not isinstance(item, str) or not item for item in value):
            raise ValidationError("asset_fingerprints must be a list of non-empty strings")
    if "material_library" in generation_params:
        _validate_material_library(generation_params["material_library"])
    if "daylight_profile" in generation_params and generation_params["daylight_profile"] not in {"daylight_diverse", "controlled_daylight"}:
        raise ValidationError("generation_params.daylight_profile is unsupported")
    if "daylight_condition" in generation_params and generation_params["daylight_condition"] not in {"clear", "overcast", "warm_low_angle", "backlit"}:
        raise ValidationError("generation_params.daylight_condition is unsupported")
    if "camera_source" in generation_params and generation_params["camera_source"] not in {"unspecified", "mobile_ground", "vehicle_mounted"}:
        raise ValidationError("generation_params.camera_source is unsupported")
    if "scene_truth" in metadata:
        _validate_scene_truth(metadata["scene_truth"])
        urban_block = metadata["scene_truth"].get("urban_block")
        if urban_block is not None:
            target_building_id = building.get("target_building_id")
            if not isinstance(target_building_id, str) or not target_building_id.strip():
                raise ValidationError("building.target_building_id is required for urban block scene truth")
            if target_building_id != urban_block["target_building_id"]:
                raise ValidationError(
                    "building.target_building_id must match scene_truth.urban_block.target_building_id"
                )
    if "quality" in metadata:
        _validate_quality(metadata["quality"])


def _validate_lighting_recipe(value: Any) -> None:
    if not isinstance(value, dict):
        raise ValidationError("lighting_recipe must be an object")
    required = {"sun_elevation_deg", "relative_azimuth_deg", "energy", "world_strength", "exposure_ev", "colour_temperature_k", "intensity_scale"}
    allowed = required | {"fill_light"}
    if not required.issubset(value) or not set(value).issubset(allowed):
        raise ValidationError("lighting_recipe must contain the required actual lighting fields")
    for key in required:
        if not isinstance(value[key], (int, float)) or not math.isfinite(float(value[key])):
            raise ValidationError(f"lighting_recipe.{key} must be finite numeric")
    if not -90.0 <= float(value["sun_elevation_deg"]) <= 90.0:
        raise ValidationError("lighting_recipe.sun_elevation_deg must be within -90..90")
    if not -360.0 <= float(value["relative_azimuth_deg"]) <= 360.0:
        raise ValidationError("lighting_recipe.relative_azimuth_deg must be within -360..360")
    if float(value["energy"]) < 0.0 or float(value["world_strength"]) < 0.0:
        raise ValidationError("lighting_recipe energy and world_strength must be non-negative")
    if not 2500.0 <= float(value["colour_temperature_k"]) <= 10000.0:
        raise ValidationError("lighting_recipe.colour_temperature_k must be within 2500..10000")
    if "fill_light" in value:
        _validate_fill_light(value["fill_light"])


def _validate_fill_light(value: Any) -> None:
    if not isinstance(value, dict):
        raise ValidationError("lighting_recipe.fill_light must be an object")
    required = {"enabled", "type", "energy", "size_m", "position_m", "rotation_deg"}
    if set(value) != required:
        raise ValidationError("lighting_recipe.fill_light must contain the required fields")
    if not isinstance(value["enabled"], bool):
        raise ValidationError("lighting_recipe.fill_light.enabled must be boolean")
    if value["type"] != "AREA":
        raise ValidationError("lighting_recipe.fill_light.type must be AREA")
    for key in ("energy", "size_m"):
        if not isinstance(value[key], (int, float)) or not math.isfinite(float(value[key])):
            raise ValidationError(f"lighting_recipe.fill_light.{key} must be finite numeric")
        if float(value[key]) < 0.0:
            raise ValidationError(f"lighting_recipe.fill_light.{key} must be non-negative")
    for key in ("position_m", "rotation_deg"):
        coordinates = value[key]
        if not isinstance(coordinates, list) or len(coordinates) != 3:
            raise ValidationError(f"lighting_recipe.fill_light.{key} must contain three numeric values")
        if any(not isinstance(item, (int, float)) or not math.isfinite(float(item)) for item in coordinates):
            raise ValidationError(f"lighting_recipe.fill_light.{key} must contain finite numeric values")


def _validate_camera_recipe(value: Any) -> None:
    if not isinstance(value, dict):
        raise ValidationError("camera.recipe must be an object")
    allowed = {"source", "height", "focal_length", "angle", "camera_height", "vehicle_height", "pitch", "distance", "view_angle"}
    if not set(value).issubset(allowed):
        raise ValidationError("camera.recipe contains unsupported fields")
    source = value.get("source", "unspecified")
    if source not in {"unspecified", "mobile_ground", "vehicle_mounted"}:
        raise ValidationError("camera.recipe.source is unsupported")
    ranges = {
        "height": (0.5, 6.0),
        "focal_length": (12.0, 200.0),
        "angle": (-85.0, 85.0),
        "camera_height": (0.8, 3.0),
        "vehicle_height": (1.0, 4.5),
        "pitch": (-25.0, 25.0),
        "distance": (5.0, 150.0),
        "view_angle": (-40.0, 40.0),
    }
    for key, (minimum, maximum) in ranges.items():
        item = value.get(key)
        if item is not None and (not _is_number(item) or not minimum <= float(item) <= maximum):
            raise ValidationError(f"camera.recipe.{key} must be within {minimum}..{maximum}")


def _validate_material_library(value: Any) -> None:
    if not isinstance(value, dict):
        raise ValidationError("material_library must be an object")
    required = {"schema_version", "version", "scene_seed", "materials", "bindings"}
    if set(value) != required:
        raise ValidationError("material_library must contain schema_version, version, scene_seed, materials, bindings")
    if value["schema_version"] != "procedural_materials/v1":
        raise ValidationError("material_library.schema_version must be procedural_materials/v1")
    if value["version"] != "1.0.0":
        raise ValidationError("material_library.version must be 1.0.0")
    _require_nonnegative_int(value, "scene_seed")
    materials = value["materials"]
    if not isinstance(materials, list) or not materials:
        raise ValidationError("material_library.materials must be a non-empty list")
    material_ids: set[str] = set()
    for index, material in enumerate(materials):
        name = f"material_library.materials[{index}]"
        if not isinstance(material, dict) or set(material) != {"material_id", "version", "seed", "parameters"}:
            raise ValidationError(f"{name} must contain material_id, version, seed, parameters")
        material_id = material.get("material_id")
        if not isinstance(material_id, str) or not material_id.strip():
            raise ValidationError(f"{name}.material_id must be a non-empty string")
        if material_id in material_ids:
            raise ValidationError("material_library material_id values must be unique")
        material_ids.add(material_id)
        if material.get("version") != "1.0.0":
            raise ValidationError(f"{name}.version must be 1.0.0")
        _require_nonnegative_int(material, "seed")
        parameters = material.get("parameters")
        if not isinstance(parameters, dict):
            raise ValidationError(f"{name}.parameters must be an object")
        _validate_material_parameters(parameters, name)
    bindings = value["bindings"]
    if not isinstance(bindings, dict):
        raise ValidationError("material_library.bindings must be an object")
    for binding, material_id in bindings.items():
        if not isinstance(binding, str) or not isinstance(material_id, str) or material_id not in material_ids:
            raise ValidationError("material_library.bindings must reference declared material IDs")


def _validate_material_parameters(parameters: dict[str, Any], name: str) -> None:
    required = {"base_color", "roughness", "metallic", "normal_strength", "scale_m", "node_family"}
    if "ior" in parameters or "transmission" in parameters:
        required |= {"ior", "transmission"}
    if not required.issubset(parameters):
        missing = ", ".join(sorted(required - set(parameters)))
        raise ValidationError(f"{name}.parameters missing: {missing}")
    color = parameters["base_color"]
    if not isinstance(color, list) or len(color) != 4:
        raise ValidationError(f"{name}.parameters.base_color must contain four values")
    for index, channel in enumerate(color):
        if not isinstance(channel, (int, float)) or isinstance(channel, bool) or not math.isfinite(float(channel)) or not 0.0 <= float(channel) <= 1.0:
            raise ValidationError(f"{name}.parameters.base_color[{index}] must be within 0.0..1.0")
    for key in ("roughness", "metallic", "normal_strength"):
        value = parameters[key]
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0:
            raise ValidationError(f"{name}.parameters.{key} must be within 0.0..1.0")
    scale = parameters["scale_m"]
    if not isinstance(scale, (int, float)) or isinstance(scale, bool) or not math.isfinite(float(scale)) or not 0.02 <= float(scale) <= 10.0:
        raise ValidationError(f"{name}.parameters.scale_m must be within 0.02..10.0")
    if not isinstance(parameters["node_family"], str) or not parameters["node_family"]:
        raise ValidationError(f"{name}.parameters.node_family must be a non-empty string")
    if "ior" in parameters:
        if not isinstance(parameters["ior"], (int, float)) or not 1.0 <= float(parameters["ior"]) <= 2.5:
            raise ValidationError(f"{name}.parameters.ior must be within 1.0..2.5")
        if not isinstance(parameters["transmission"], (int, float)) or not 0.0 <= float(parameters["transmission"]) <= 1.0:
            raise ValidationError(f"{name}.parameters.transmission must be within 0.0..1.0")


def _validate_floorline_boundaries(
    value: Any,
    published_polylines: Any,
    width: int,
    height: int,
) -> None:
    if not isinstance(value, list):
        raise ValidationError("floorline_boundaries must be a list")
    required = {
        "stable_id",
        "boundary_3d_world",
        "projected_polyline_px",
        "visible_polylines_px",
        "full_length",
        "visible_length",
        "visibility_ratio",
        "longest_segment",
        "length_unit",
    }
    stable_ids: set[str] = set()
    flattened_visible: list[Any] = []
    for index, boundary in enumerate(value):
        name = f"floorline_boundaries[{index}]"
        if not isinstance(boundary, dict) or set(boundary) != required:
            raise ValidationError(f"{name} must contain exactly the boundary truth fields")
        stable_id = _require_nonempty_string(boundary, "stable_id")
        if stable_id in stable_ids:
            raise ValidationError("floorline boundary stable_id values must be unique")
        stable_ids.add(stable_id)
        points_world = boundary["boundary_3d_world"]
        if (
            not isinstance(points_world, list)
            or len(points_world) != 2
            or any(not isinstance(point, list) or len(point) != 3 or any(not _is_number(v) for v in point) for point in points_world)
        ):
            raise ValidationError(f"{name}.boundary_3d_world must contain two finite 3D points")
        projected = boundary["projected_polyline_px"]
        if projected:
            _validate_polyline(projected, width, height, f"{name}.projected_polyline_px")
        elif not isinstance(projected, list):
            raise ValidationError(f"{name}.projected_polyline_px must be a list")
        visible = boundary["visible_polylines_px"]
        if not isinstance(visible, list):
            raise ValidationError(f"{name}.visible_polylines_px must be a list")
        for segment_index, segment in enumerate(visible):
            _validate_polyline(segment, width, height, f"{name}.visible_polylines_px[{segment_index}]")
            flattened_visible.append(segment)
        full_length = _require_nonnegative_number(boundary, "full_length")
        visible_length = _require_nonnegative_number(boundary, "visible_length")
        visibility_ratio = _require_number(boundary, "visibility_ratio")
        longest_segment = _require_nonnegative_number(boundary, "longest_segment")
        if visible_length > full_length + 1e-6 or longest_segment > visible_length + 1e-6:
            raise ValidationError(f"{name} visibility lengths are inconsistent")
        if not 0.0 <= visibility_ratio <= 1.0:
            raise ValidationError(f"{name}.visibility_ratio must be between 0.0 and 1.0")
        expected_ratio = visible_length / full_length if full_length else 0.0
        if not math.isclose(visibility_ratio, expected_ratio, abs_tol=1e-5):
            raise ValidationError(f"{name}.visibility_ratio must equal visible_length / full_length")
        if boundary["length_unit"] != "px":
            raise ValidationError(f"{name}.length_unit must be px")
    if flattened_visible != published_polylines:
        raise ValidationError("floorline_polylines_px must equal flattened visible floorline boundary segments")


def _validate_floor_metadata(value: Any, *, floor_count_true: int, total_height_m: float | None) -> None:
    if not isinstance(value, list) or len(value) != floor_count_true:
        raise ValidationError("building.floors must be a list matching floor_count_true")
    previous_top = 0.0
    for index, floor in enumerate(value):
        if not isinstance(floor, dict):
            raise ValidationError(f"building.floors[{index}] must be an object")
        required = {"floor_id", "floor_type", "height", "elevation", "floor_bottom", "floor_top"}
        if set(floor) != required:
            raise ValidationError(f"building.floors[{index}] must contain exactly the floor fields")
        floor_id = floor["floor_id"]
        if not _is_int(floor_id) or floor_id != index:
            raise ValidationError(f"building.floors[{index}].floor_id must be {index}")
        floor_type = _require_nonempty_string(floor, "floor_type")
        if floor_type not in _FLOOR_TYPES:
            raise ValidationError(f"building.floors[{index}].floor_type is unsupported")
        height = _require_positive_number(floor, "height")
        if height > 20.0:
            raise ValidationError(f"building.floors[{index}].height must be no greater than 20.0")
        elevation = _require_number(floor, "elevation")
        floor_bottom = _require_number(floor, "floor_bottom")
        floor_top = _require_number(floor, "floor_top")
        if not math.isclose(elevation, floor_bottom, abs_tol=1e-6):
            raise ValidationError(f"building.floors[{index}] elevation must equal floor_bottom")
        if not math.isclose(floor_top, floor_bottom + height, abs_tol=1e-6):
            raise ValidationError(f"building.floors[{index}] floor_top must equal floor_bottom + height")
        if not math.isclose(floor_bottom, previous_top, abs_tol=1e-6):
            raise ValidationError("building.floors must be contiguous without gaps or overlaps")
        previous_top = floor_top
    if total_height_m is not None and not math.isclose(previous_top, total_height_m, abs_tol=1e-6):
        raise ValidationError("building.total_height_m must equal the top of the last floor")


def _validate_scene_truth(value: Any) -> None:
    if not isinstance(value, dict):
        raise ValidationError("scene_truth must be an object")
    # Keep unknown scene-truth keys readable for older producers; BR-07 only
    # validates the newly introduced optional attachments member.
    if value.get("component_mask_origin") != "blender_object_index_pass":
        raise ValidationError("scene_truth.component_mask_origin must be blender_object_index_pass")
    class_ids = value.get("component_class_ids")
    expected_names = {
        "facade_wall", "window_glass", "window_frame", "door", "balcony",
        "floor_band", "podium_storefront", "roof_parapet", "background",
    }
    if not isinstance(class_ids, dict) or set(class_ids) != expected_names:
        raise ValidationError("scene_truth.component_class_ids must contain the versioned vocabulary")
    if {int(number) for number in class_ids.values()} != set(range(len(expected_names))):
        raise ValidationError("scene_truth.component_class_ids must be contiguous 0..8")
    visibility = value.get("visibility")
    if not isinstance(visibility, dict) or "facade_components" not in visibility:
        raise ValidationError("scene_truth.visibility must include facade_components")
    for key, ratio in visibility.items():
        if not isinstance(key, str) or not isinstance(ratio, (int, float)) or not 0.0 <= float(ratio) <= 1.0:
            raise ValidationError("scene_truth.visibility values must be ratios")
    if "attachments" in value:
        attachments = value["attachments"]
        if not isinstance(attachments, list):
            raise ValidationError("scene_truth.attachments must be a list")
        seen: set[str] = set()
        for index, attachment in enumerate(attachments):
            name = f"scene_truth.attachments[{index}]"
            if not isinstance(attachment, dict):
                raise ValidationError(f"{name} must be an object")
            _reject_unknown_keys(attachment, _ATTACHMENT_KEYS, name)
            for key in ("attachment_id", "attachment_type", "density", "host_object"):
                if not isinstance(attachment.get(key), str) or not attachment[key].strip():
                    raise ValidationError(f"{name}.{key} must be a non-empty string")
            attachment_id = attachment["attachment_id"]
            if attachment_id in seen:
                raise ValidationError(f"{name}.attachment_id must be unique")
            seen.add(attachment_id)
            if attachment["attachment_type"] not in {"air_conditioner", "pipe", "signage", "awning"}:
                raise ValidationError(f"{name}.attachment_type is unsupported")
            if attachment["density"] not in {"none", "low", "medium", "high"}:
                raise ValidationError(f"{name}.density is unsupported")
            if not _is_int(attachment.get("floor_id")) or int(attachment["floor_id"]) < 0:
                raise ValidationError(f"{name}.floor_id must be a non-negative integer")
            for key in ("position", "orientation"):
                vector = attachment.get(key)
                if not isinstance(vector, list) or len(vector) != 3 or any(not _is_number(item) or not math.isfinite(float(item)) for item in vector):
                    raise ValidationError(f"{name}.{key} must be a finite 3-vector")
            if any(abs(float(value_)) > 1000.0 for value_ in attachment["position"]):
                raise ValidationError(f"{name}.position values must be within [-1000.0, 1000.0]")
            if any(abs(float(value_)) > math.pi for value_ in attachment["orientation"]):
                raise ValidationError(f"{name}.orientation values must be within [-pi, pi]")
    if "glass" in value:
        glass = value["glass"]
        if not isinstance(glass, dict) or set(glass) != {"version", "seed", "windows"}:
            raise ValidationError("scene_truth.glass must contain version, seed, and windows")
        if glass["version"] != "glass/v1":
            raise ValidationError("scene_truth.glass.version must be glass/v1")
        if not _is_int(glass["seed"]) or int(glass["seed"]) < 0:
            raise ValidationError("scene_truth.glass.seed must be a non-negative integer")
        windows = glass["windows"]
        if not isinstance(windows, list):
            raise ValidationError("scene_truth.glass.windows must be a list")
        seen_window_ids: set[int] = set()
        for index, window in enumerate(windows):
            name = f"scene_truth.glass.windows[{index}]"
            required = {"window_instance_id", "state", "seed", "roughness", "transmission", "ior"}
            if not isinstance(window, dict) or set(window) != required:
                raise ValidationError(f"{name} must contain the complete glass state fields")
            window_id = window["window_instance_id"]
            if not _is_int(window_id) or int(window_id) < 1 or int(window_id) in seen_window_ids:
                raise ValidationError(f"{name}.window_instance_id must be a unique positive integer")
            seen_window_ids.add(int(window_id))
            if window["state"] not in {"clear", "curtain", "blind", "dark_interior"}:
                raise ValidationError(f"{name}.state is unsupported")
            if not _is_int(window["seed"]) or int(window["seed"]) < 0:
                raise ValidationError(f"{name}.seed must be a non-negative integer")
            for key in ("roughness", "transmission"):
                if not _is_number(window[key]) or not 0.0 <= float(window[key]) <= 1.0:
                    raise ValidationError(f"{name}.{key} must be between 0.0 and 1.0")
            if not _is_number(window["ior"]) or not 1.0 <= float(window["ior"]) <= 2.5:
                raise ValidationError(f"{name}.ior must be between 1.0 and 2.5")
    if "urban_block" in value:
        _validate_urban_block_truth(value["urban_block"])
    if "street_network" in value:
        _validate_street_network_truth(value["street_network"])
    if "vehicles" in value:
        _validate_vehicle_layout_truth(value["vehicles"])
    if "vehicle_occlusion" in value:
        _validate_vehicle_occlusion_truth(value["vehicle_occlusion"])
    if "vegetation" in value:
        _validate_vegetation_layout_truth(value["vegetation"])
    if "vegetation_safety" in value:
        _validate_vegetation_safety_truth(value["vegetation_safety"])
    if "street_furniture" in value:
        _validate_street_furniture_truth(value["street_furniture"])
    if "occlusion_scenario" in value:
        _validate_occlusion_scenario_truth(value["occlusion_scenario"])
        scenario_id = value.get("scenario_id")
        if scenario_id != value["occlusion_scenario"].get("scenario_id"):
            raise ValidationError(
                "scene_truth.scenario_id must match occlusion_scenario.scenario_id"
            )


def _validate_vegetation_layout_truth(value: Any) -> None:
    if not isinstance(value, dict):
        raise ValidationError("scene_truth.vegetation must be an object")
    required = {
        "schema_version", "version", "seed", "layout_id", "density", "attempt_index", "instances"
    }
    if set(value) != required:
        raise ValidationError("scene_truth.vegetation must contain the complete vegetation layout fields")
    if value["schema_version"] != "procedural_vegetation/v1":
        raise ValidationError("scene_truth.vegetation.schema_version must be procedural_vegetation/v1")
    if value["version"] != "1.0.0":
        raise ValidationError("scene_truth.vegetation.version must be 1.0.0")
    if not _is_int(value["seed"]) or int(value["seed"]) < 0:
        raise ValidationError("scene_truth.vegetation.seed must be a non-negative integer")
    if not isinstance(value["layout_id"], str) or not value["layout_id"].strip():
        raise ValidationError("scene_truth.vegetation.layout_id must be a non-empty string")
    if not _is_number(value["density"]) or not 0.0 <= float(value["density"]) <= 1.0:
        raise ValidationError("scene_truth.vegetation.density must be between 0.0 and 1.0")
    if not _is_int(value["attempt_index"]) or int(value["attempt_index"]) < 0:
        raise ValidationError("scene_truth.vegetation.attempt_index must be a non-negative integer")
    instances = value["instances"]
    if not isinstance(instances, list):
        raise ValidationError("scene_truth.vegetation.instances must be a list")
    seen: set[str] = set()
    for index, item in enumerate(instances):
        name = f"scene_truth.vegetation.instances[{index}]"
        required_item = {
            "vegetation_id", "species_type", "position", "scale", "height",
            "distance_to_target", "placement_zone", "bbox3d",
        }
        if not isinstance(item, dict) or set(item) != required_item:
            raise ValidationError(f"{name} must contain the complete vegetation fields")
        vegetation_id = item["vegetation_id"]
        if not isinstance(vegetation_id, str) or not vegetation_id.strip() or vegetation_id in seen:
            raise ValidationError(f"{name}.vegetation_id must be unique and non-empty")
        seen.add(vegetation_id)
        species = item["species_type"]
        if species not in {"tree", "shrub", "grass"}:
            raise ValidationError(f"{name}.species_type is unsupported")
        position = item["position"]
        if not isinstance(position, list) or len(position) != 3 or any(
            not _is_number(component) or not math.isfinite(float(component)) for component in position
        ):
            raise ValidationError(f"{name}.position must be a finite 3-vector")
        if not math.isclose(float(position[2]), 0.0, abs_tol=1e-6):
            raise ValidationError(f"{name}.position root must touch the ground")
        if not _is_number(item["scale"]) or not 0.5 <= float(item["scale"]) <= 1.5:
            raise ValidationError(f"{name}.scale must be between 0.5 and 1.5")
        height_ranges = {"tree": (4.0, 10.0), "shrub": (0.5, 1.8), "grass": (0.08, 0.35)}
        minimum, maximum = height_ranges[species]
        if not _is_number(item["height"]) or not minimum <= float(item["height"]) <= maximum:
            raise ValidationError(f"{name}.height is outside the supported species range")
        if not _is_number(item["distance_to_target"]) or not 0.0 <= float(item["distance_to_target"]) <= 2000.0:
            raise ValidationError(f"{name}.distance_to_target must be between 0.0 and 2000.0")
        if item["placement_zone"] not in {
            "building_side_green_strip", "opposite_side_green_strip", "branch_green_strip"
        }:
            raise ValidationError(f"{name}.placement_zone is unsupported")
        bbox = item["bbox3d"]
        if not isinstance(bbox, list) or len(bbox) != 6 or any(
            not _is_number(component) or not math.isfinite(float(component)) for component in bbox
        ):
            raise ValidationError(f"{name}.bbox3d must be a finite 6-vector")
        if not (float(bbox[0]) < float(bbox[3]) and float(bbox[1]) < float(bbox[4]) and float(bbox[2]) < float(bbox[5])):
            raise ValidationError(f"{name}.bbox3d must contain ordered min/max coordinates")


def _validate_street_furniture_truth(value: Any) -> None:
    if not isinstance(value, dict):
        raise ValidationError("scene_truth.street_furniture must be an object")
    required = {
        "schema_version",
        "version",
        "seed",
        "layout_id",
        "density",
        "attempt_index",
        "instances",
    }
    if set(value) != required:
        raise ValidationError(
            "scene_truth.street_furniture must contain the complete layout fields"
        )
    if value["schema_version"] != "procedural_street_furniture/v1":
        raise ValidationError(
            "scene_truth.street_furniture.schema_version must be "
            "procedural_street_furniture/v1"
        )
    if value["version"] != "1.0.0":
        raise ValidationError("scene_truth.street_furniture.version must be 1.0.0")
    if not _is_int(value["seed"]) or int(value["seed"]) < 0:
        raise ValidationError(
            "scene_truth.street_furniture.seed must be a non-negative integer"
        )
    if not isinstance(value["layout_id"], str) or not value["layout_id"].strip():
        raise ValidationError(
            "scene_truth.street_furniture.layout_id must be a non-empty string"
        )
    if not _is_number(value["density"]) or not 0.0 <= float(value["density"]) <= 1.0:
        raise ValidationError(
            "scene_truth.street_furniture.density must be between 0.0 and 1.0"
        )
    if not _is_int(value["attempt_index"]) or int(value["attempt_index"]) < 0:
        raise ValidationError(
            "scene_truth.street_furniture.attempt_index must be a non-negative integer"
        )
    instances = value["instances"]
    if not isinstance(instances, list):
        raise ValidationError("scene_truth.street_furniture.instances must be a list")
    seen: set[str] = set()
    materials = {
        "lamp": "metal_v1",
        "sign": "aluminum_panel_v1",
        "pole": "metal_v1",
        "barrier": "metal_v1",
        "utility_box": "aluminum_panel_v1",
    }
    zones = {
        "building_side_sidewalk",
        "opposite_side_sidewalk",
        "branch_sidewalk",
    }
    for index, item in enumerate(instances):
        name = f"scene_truth.street_furniture.instances[{index}]"
        required_item = {
            "street_object_id",
            "object_type",
            "position",
            "rotation",
            "dimensions",
            "bbox3d",
            "host_surface_id",
            "placement_zone",
            "distance_to_target",
            "material_id",
        }
        if not isinstance(item, dict) or set(item) != required_item:
            raise ValidationError(f"{name} must contain the complete street-object fields")
        object_id = item["street_object_id"]
        if not isinstance(object_id, str) or not object_id.strip() or object_id in seen:
            raise ValidationError(f"{name}.street_object_id must be unique and non-empty")
        seen.add(object_id)
        object_type = item["object_type"]
        if object_type not in materials:
            raise ValidationError(f"{name}.object_type is unsupported")
        if item["material_id"] != materials[object_type]:
            raise ValidationError(f"{name}.material_id is unsupported for its object_type")
        for key, length in (("position", 3), ("dimensions", 3), ("bbox3d", 6)):
            vector = item[key]
            if not isinstance(vector, list) or len(vector) != length or any(
                not _is_number(component) or not math.isfinite(float(component))
                for component in vector
            ):
                raise ValidationError(f"{name}.{key} must be a finite {length}-vector")
        if not math.isclose(float(item["position"][2]), 0.0, abs_tol=1e-6):
            raise ValidationError(f"{name}.position root must touch the ground")
        if any(float(component) <= 0.0 for component in item["dimensions"]):
            raise ValidationError(f"{name}.dimensions must be positive")
        bbox = [float(component) for component in item["bbox3d"]]
        if not (bbox[0] < bbox[3] and bbox[1] < bbox[4] and bbox[2] < bbox[5]):
            raise ValidationError(f"{name}.bbox3d must contain ordered min/max coordinates")
        if not _is_number(item["rotation"]) or not -math.pi <= float(item["rotation"]) <= math.pi:
            raise ValidationError(f"{name}.rotation must be between -pi and pi")
        if not isinstance(item["host_surface_id"], str) or not item["host_surface_id"].strip():
            raise ValidationError(f"{name}.host_surface_id must be a non-empty string")
        if item["placement_zone"] not in zones:
            raise ValidationError(f"{name}.placement_zone is unsupported")
        if not _is_number(item["distance_to_target"]) or not 0.0 <= float(
            item["distance_to_target"]
        ) <= 2000.0:
            raise ValidationError(
                f"{name}.distance_to_target must be between 0.0 and 2000.0"
            )


def _validate_occlusion_scenario_truth(value: Any) -> None:
    if not isinstance(value, dict):
        raise ValidationError("scene_truth.occlusion_scenario must be an object")
    required = {
        "scenario_id",
        "version",
        "level",
        "seed",
        "attempt_index",
        "active_source_types",
        "source_layout_ids",
        "facade_visible_ratio",
        "floorline_visible_ratio",
        "combined_facade_occlusion_ratio",
        "combined_floorline_occlusion_ratio",
        "sources",
        "per_object",
        "status",
        "sample_kind",
        "failure_reasons",
    }
    if set(value) != required:
        raise ValidationError(
            "scene_truth.occlusion_scenario must contain the complete scenario fields"
        )
    if not isinstance(value["scenario_id"], str) or not value["scenario_id"].strip():
        raise ValidationError(
            "scene_truth.occlusion_scenario.scenario_id must be a non-empty string"
        )
    if value["version"] != "urban_occlusion_scenario/v1":
        raise ValidationError(
            "scene_truth.occlusion_scenario.version must be urban_occlusion_scenario/v1"
        )
    if value["level"] not in {"Level0", "Level1", "Level2", "Level3"}:
        raise ValidationError("scene_truth.occlusion_scenario.level is unsupported")
    if not _is_int(value["seed"]) or int(value["seed"]) < 0:
        raise ValidationError(
            "scene_truth.occlusion_scenario.seed must be a non-negative integer"
        )
    if not _is_int(value["attempt_index"]) or int(value["attempt_index"]) < 0:
        raise ValidationError(
            "scene_truth.occlusion_scenario.attempt_index must be non-negative"
        )
    source_types = {"vehicle", "vegetation", "street_object"}
    active = value["active_source_types"]
    if not isinstance(active, list) or len(active) != len(set(active)) or any(
        item not in source_types for item in active
    ):
        raise ValidationError(
            "scene_truth.occlusion_scenario.active_source_types is invalid"
        )
    layouts = value["source_layout_ids"]
    if not isinstance(layouts, dict) or any(key not in source_types for key in layouts):
        raise ValidationError(
            "scene_truth.occlusion_scenario.source_layout_ids is invalid"
        )
    if any(not isinstance(item, str) or not item.strip() for item in layouts.values()):
        raise ValidationError(
            "scene_truth.occlusion_scenario source layout IDs must be non-empty"
        )
    for key in (
        "facade_visible_ratio",
        "floorline_visible_ratio",
        "combined_facade_occlusion_ratio",
        "combined_floorline_occlusion_ratio",
    ):
        if not _is_number(value[key]) or not 0.0 <= float(value[key]) <= 1.0:
            raise ValidationError(
                f"scene_truth.occlusion_scenario.{key} must be between 0.0 and 1.0"
            )
    if not math.isclose(
        float(value["facade_visible_ratio"])
        + float(value["combined_facade_occlusion_ratio"]),
        1.0,
        abs_tol=2e-6,
    ):
        raise ValidationError(
            "scene_truth.occlusion_scenario facade ratios must sum to 1.0"
        )
    if not math.isclose(
        float(value["floorline_visible_ratio"])
        + float(value["combined_floorline_occlusion_ratio"]),
        1.0,
        abs_tol=2e-6,
    ):
        raise ValidationError(
            "scene_truth.occlusion_scenario floorline ratios must sum to 1.0"
        )
    sources = value["sources"]
    if not isinstance(sources, list) or {
        item.get("source_type") for item in sources if isinstance(item, dict)
    } != source_types:
        raise ValidationError(
            "scene_truth.occlusion_scenario.sources must contain all source types"
        )
    for index, item in enumerate(sources):
        name = f"scene_truth.occlusion_scenario.sources[{index}]"
        expected = {
            "source_type",
            "object_count",
            "facade_occlusion_contribution",
            "floorline_occlusion_contribution",
        }
        if not isinstance(item, dict) or set(item) != expected:
            raise ValidationError(f"{name} must contain the complete source fields")
        if not _is_int(item["object_count"]) or int(item["object_count"]) < 0:
            raise ValidationError(f"{name}.object_count must be non-negative")
        for key in (
            "facade_occlusion_contribution",
            "floorline_occlusion_contribution",
        ):
            if not _is_number(item[key]) or not 0.0 <= float(item[key]) <= 1.0:
                raise ValidationError(f"{name}.{key} must be between 0.0 and 1.0")
    per_object = value["per_object"]
    if not isinstance(per_object, list):
        raise ValidationError("scene_truth.occlusion_scenario.per_object must be a list")
    seen_ids: set[str] = set()
    seen_indices: set[int] = set()
    for index, item in enumerate(per_object):
        name = f"scene_truth.occlusion_scenario.per_object[{index}]"
        expected = {
            "object_id",
            "source_type",
            "object_index",
            "facade_occlusion_contribution",
            "floorline_occlusion_contribution",
        }
        if not isinstance(item, dict) or set(item) != expected:
            raise ValidationError(f"{name} must contain the complete object fields")
        object_id = item["object_id"]
        object_index = item["object_index"]
        if not isinstance(object_id, str) or not object_id.strip() or object_id in seen_ids:
            raise ValidationError(f"{name}.object_id must be unique and non-empty")
        if not _is_int(object_index) or int(object_index) < 1 or int(object_index) in seen_indices:
            raise ValidationError(f"{name}.object_index must be unique and positive")
        seen_ids.add(object_id)
        seen_indices.add(int(object_index))
        if item["source_type"] not in source_types:
            raise ValidationError(f"{name}.source_type is unsupported")
        for key in (
            "facade_occlusion_contribution",
            "floorline_occlusion_contribution",
        ):
            if not _is_number(item[key]) or not 0.0 <= float(item[key]) <= 1.0:
                raise ValidationError(f"{name}.{key} must be between 0.0 and 1.0")
    if value["status"] not in {"passed", "failed"}:
        raise ValidationError("scene_truth.occlusion_scenario.status is unsupported")
    if value["sample_kind"] not in {"trainable", "diagnostic"}:
        raise ValidationError("scene_truth.occlusion_scenario.sample_kind is unsupported")
    reasons = value["failure_reasons"]
    if not isinstance(reasons, list) or any(
        not isinstance(item, str) or not item for item in reasons
    ):
        raise ValidationError(
            "scene_truth.occlusion_scenario.failure_reasons must be a string list"
        )
    if value["status"] == "passed" and reasons:
        raise ValidationError(
            "scene_truth.occlusion_scenario passed status cannot contain failures"
        )
    if value["status"] == "failed" and value["sample_kind"] != "diagnostic":
        raise ValidationError(
            "scene_truth.occlusion_scenario failed status must be diagnostic"
        )


def _validate_vegetation_safety_truth(value: Any) -> None:
    if not isinstance(value, dict):
        raise ValidationError("scene_truth.vegetation_safety must be an object")
    required = {
        "controller_version", "attempt_count", "vegetation_facade_occlusion_ratio",
        "vegetation_floorline_occlusion_ratio", "vegetation_window_occlusion_ratio",
        "max_window_occlusion_ratio", "assessed_window_count", "status", "sample_kind",
        "failure_reasons", "per_vegetation", "baseline_floorline_length", "visible_floorline_length",
    }
    if set(value) != required:
        raise ValidationError("scene_truth.vegetation_safety must contain the complete safety fields")
    if value["controller_version"] != "vegetation_safety/v1":
        raise ValidationError("scene_truth.vegetation_safety.controller_version must be vegetation_safety/v1")
    if not _is_int(value["attempt_count"]) or not 1 <= int(value["attempt_count"]) <= 100:
        raise ValidationError("scene_truth.vegetation_safety.attempt_count must be between 1 and 100")
    for key in (
        "vegetation_facade_occlusion_ratio", "vegetation_floorline_occlusion_ratio",
        "vegetation_window_occlusion_ratio", "max_window_occlusion_ratio",
    ):
        if not _is_number(value[key]) or not 0.0 <= float(value[key]) <= 1.0:
            raise ValidationError(f"scene_truth.vegetation_safety.{key} must be between 0.0 and 1.0")
    if not _is_int(value["assessed_window_count"]) or int(value["assessed_window_count"]) < 0:
        raise ValidationError("scene_truth.vegetation_safety.assessed_window_count must be non-negative")
    if value["status"] not in {"passed", "failed"}:
        raise ValidationError("scene_truth.vegetation_safety.status is unsupported")
    if value["sample_kind"] not in {"trainable", "diagnostic"}:
        raise ValidationError("scene_truth.vegetation_safety.sample_kind is unsupported")
    if not isinstance(value["failure_reasons"], list) or any(
        not isinstance(item, str) or not item for item in value["failure_reasons"]
    ):
        raise ValidationError("scene_truth.vegetation_safety.failure_reasons must be a string list")
    for key in ("baseline_floorline_length", "visible_floorline_length"):
        if not _is_number(value[key]) or float(value[key]) < 0.0:
            raise ValidationError(f"scene_truth.vegetation_safety.{key} must be non-negative")
    if float(value["visible_floorline_length"]) > float(value["baseline_floorline_length"]) + 1e-6:
        raise ValidationError("scene_truth.vegetation_safety visible length cannot exceed baseline")
    per_vegetation = value["per_vegetation"]
    if not isinstance(per_vegetation, list):
        raise ValidationError("scene_truth.vegetation_safety.per_vegetation must be a list")
    seen: set[str] = set()
    for index, item in enumerate(per_vegetation):
        name = f"scene_truth.vegetation_safety.per_vegetation[{index}]"
        expected = {
            "vegetation_id", "facade_occlusion_contribution",
            "floorline_occlusion_contribution", "window_occlusion_contribution",
        }
        if not isinstance(item, dict) or set(item) != expected:
            raise ValidationError(f"{name} must contain the complete contribution fields")
        vegetation_id = item["vegetation_id"]
        if not isinstance(vegetation_id, str) or not vegetation_id.strip() or vegetation_id in seen:
            raise ValidationError(f"{name}.vegetation_id must be unique and non-empty")
        seen.add(vegetation_id)
        for key in expected - {"vegetation_id"}:
            if not _is_number(item[key]) or not 0.0 <= float(item[key]) <= 1.0:
                raise ValidationError(f"{name}.{key} must be between 0.0 and 1.0")


def _validate_vehicle_layout_truth(value: Any) -> None:
    if not isinstance(value, dict):
        raise ValidationError("scene_truth.vehicles must be an object")
    required = {"schema_version", "version", "seed", "layout_id", "attempt_index", "vehicles"}
    if set(value) != required:
        raise ValidationError("scene_truth.vehicles must contain the complete vehicle layout fields")
    if value["schema_version"] != "procedural_vehicles/v1":
        raise ValidationError("scene_truth.vehicles.schema_version must be procedural_vehicles/v1")
    if value["version"] != "1.0.0":
        raise ValidationError("scene_truth.vehicles.version must be 1.0.0")
    if not _is_int(value["seed"]) or int(value["seed"]) < 0:
        raise ValidationError("scene_truth.vehicles.seed must be a non-negative integer")
    if not isinstance(value["layout_id"], str) or not value["layout_id"].strip():
        raise ValidationError("scene_truth.vehicles.layout_id must be a non-empty string")
    if not _is_int(value["attempt_index"]) or int(value["attempt_index"]) < 0:
        raise ValidationError("scene_truth.vehicles.attempt_index must be a non-negative integer")
    vehicles = value["vehicles"]
    if not isinstance(vehicles, list):
        raise ValidationError("scene_truth.vehicles.vehicles must be a list")
    seen: set[str] = set()
    for index, vehicle in enumerate(vehicles):
        name = f"scene_truth.vehicles.vehicles[{index}]"
        required_vehicle = {
            "vehicle_id", "vehicle_type", "state", "placement", "road_id", "position",
            "rotation", "dimensions", "bbox3d", "distance_to_target",
        }
        if not isinstance(vehicle, dict) or set(vehicle) != required_vehicle:
            raise ValidationError(f"{name} must contain the complete vehicle fields")
        vehicle_id = vehicle["vehicle_id"]
        if not isinstance(vehicle_id, str) or not vehicle_id.strip() or vehicle_id in seen:
            raise ValidationError(f"{name}.vehicle_id must be unique and non-empty")
        seen.add(vehicle_id)
        if vehicle["vehicle_type"] not in {"sedan", "SUV", "truck", "bus"}:
            raise ValidationError(f"{name}.vehicle_type is unsupported")
        if vehicle["state"] not in {"parked", "moving_proxy"}:
            raise ValidationError(f"{name}.state is unsupported")
        if vehicle["placement"] not in {"lane", "parking", "intersection"}:
            raise ValidationError(f"{name}.placement is unsupported")
        if not isinstance(vehicle["road_id"], str) or not vehicle["road_id"].strip():
            raise ValidationError(f"{name}.road_id must be a non-empty string")
        for key, length in (("position", 3), ("dimensions", 3), ("bbox3d", 6)):
            vector = vehicle[key]
            if not isinstance(vector, list) or len(vector) != length or any(
                not _is_number(item) or not math.isfinite(float(item)) for item in vector
            ):
                raise ValidationError(f"{name}.{key} must be a finite {length}-vector")
        if any(float(item) <= 0.0 for item in vehicle["dimensions"]):
            raise ValidationError(f"{name}.dimensions must be positive")
        bbox = [float(item) for item in vehicle["bbox3d"]]
        if not (bbox[0] < bbox[3] and bbox[1] < bbox[4] and bbox[2] < bbox[5]):
            raise ValidationError(f"{name}.bbox3d must contain ordered min/max coordinates")
        if not _is_number(vehicle["rotation"]) or not -math.pi <= float(vehicle["rotation"]) <= math.pi:
            raise ValidationError(f"{name}.rotation must be between -pi and pi")
        if not _is_number(vehicle["distance_to_target"]) or not 0.0 <= float(vehicle["distance_to_target"]) <= 2000.0:
            raise ValidationError(f"{name}.distance_to_target must be between 0.0 and 2000.0")


def _validate_vehicle_occlusion_truth(value: Any) -> None:
    if not isinstance(value, dict):
        raise ValidationError("scene_truth.vehicle_occlusion must be an object")
    required = {
        "controller_version", "requested_floorline_occlusion_ratio",
        "achieved_floorline_occlusion_ratio", "vehicle_facade_occlusion_ratio",
        "attempt_count", "status", "sample_kind", "failure_reasons", "per_vehicle",
        "baseline_floorline_length", "visible_floorline_length",
    }
    allowed = required | {"total_facade_occlusion_ratio"}
    if not required.issubset(value) or not set(value).issubset(allowed):
        raise ValidationError("scene_truth.vehicle_occlusion must contain the complete controller fields")
    if value["controller_version"] != "vehicle_occlusion/v1":
        raise ValidationError("scene_truth.vehicle_occlusion.controller_version must be vehicle_occlusion/v1")
    for key in (
        "requested_floorline_occlusion_ratio", "achieved_floorline_occlusion_ratio",
        "vehicle_facade_occlusion_ratio", "total_facade_occlusion_ratio",
    ):
        if key in value and (not _is_number(value[key]) or not 0.0 <= float(value[key]) <= 1.0):
            raise ValidationError(f"scene_truth.vehicle_occlusion.{key} must be between 0.0 and 1.0")
    if not _is_int(value["attempt_count"]) or int(value["attempt_count"]) < 1:
        raise ValidationError("scene_truth.vehicle_occlusion.attempt_count must be positive")
    if value["status"] not in {"passed", "failed"}:
        raise ValidationError("scene_truth.vehicle_occlusion.status is unsupported")
    if value["sample_kind"] not in {"trainable", "diagnostic"}:
        raise ValidationError("scene_truth.vehicle_occlusion.sample_kind is unsupported")
    if not isinstance(value["failure_reasons"], list) or any(
        not isinstance(item, str) or not item for item in value["failure_reasons"]
    ):
        raise ValidationError("scene_truth.vehicle_occlusion.failure_reasons must be a string list")
    for key in ("baseline_floorline_length", "visible_floorline_length"):
        if not _is_number(value[key]) or float(value[key]) < 0.0:
            raise ValidationError(f"scene_truth.vehicle_occlusion.{key} must be non-negative")
    if float(value["visible_floorline_length"]) > float(value["baseline_floorline_length"]) + 1e-6:
        raise ValidationError("scene_truth.vehicle_occlusion visible length cannot exceed baseline")
    per_vehicle = value["per_vehicle"]
    if not isinstance(per_vehicle, list):
        raise ValidationError("scene_truth.vehicle_occlusion.per_vehicle must be a list")
    seen: set[str] = set()
    for index, item in enumerate(per_vehicle):
        name = f"scene_truth.vehicle_occlusion.per_vehicle[{index}]"
        if not isinstance(item, dict) or set(item) != {
            "vehicle_id", "facade_occlusion_contribution", "floorline_occlusion_contribution"
        }:
            raise ValidationError(f"{name} must contain the complete contribution fields")
        if not isinstance(item["vehicle_id"], str) or not item["vehicle_id"] or item["vehicle_id"] in seen:
            raise ValidationError(f"{name}.vehicle_id must be unique and non-empty")
        seen.add(item["vehicle_id"])
        for key in ("facade_occlusion_contribution", "floorline_occlusion_contribution"):
            if not _is_number(item[key]) or not 0.0 <= float(item[key]) <= 1.0:
                raise ValidationError(f"{name}.{key} must be between 0.0 and 1.0")


def _validate_urban_block_truth(value: Any) -> None:
    if not isinstance(value, dict):
        raise ValidationError("scene_truth.urban_block must be an object")
    required = {
        "block_id",
        "target_building_id",
        "boundary",
        "density",
        "street_width",
        "building_distribution",
        "buildings",
        "occlusion_ratio",
    }
    if set(value) != required:
        raise ValidationError("scene_truth.urban_block must contain the complete topology fields")
    if not isinstance(value["block_id"], str) or not value["block_id"].strip():
        raise ValidationError("scene_truth.urban_block.block_id must be a non-empty string")
    target_building_id = value["target_building_id"]
    if not isinstance(target_building_id, str) or not target_building_id.strip():
        raise ValidationError("scene_truth.urban_block.target_building_id must be a non-empty string")
    boundary = value["boundary"]
    if not isinstance(boundary, list) or len(boundary) < 4:
        raise ValidationError("scene_truth.urban_block.boundary must contain at least four points")
    for point in boundary:
        if not isinstance(point, list) or len(point) != 2 or any(not _is_number(item) or not math.isfinite(float(item)) for item in point):
            raise ValidationError("scene_truth.urban_block.boundary points must be finite 2-vectors")
    density = value["density"]
    if not _is_number(density) or not 0.0 <= float(density) <= 1.0:
        raise ValidationError("scene_truth.urban_block.density must be between 0.0 and 1.0")
    street_width = value["street_width"]
    if not _is_number(street_width) or not 3.0 <= float(street_width) <= 40.0:
        raise ValidationError("scene_truth.urban_block.street_width must be between 3.0 and 40.0")
    if not _is_number(value["occlusion_ratio"]) or not 0.0 <= float(value["occlusion_ratio"]) <= 1.0:
        raise ValidationError("scene_truth.urban_block.occlusion_ratio must be between 0.0 and 1.0")
    distribution = value["building_distribution"]
    if not isinstance(distribution, dict):
        raise ValidationError("scene_truth.urban_block.building_distribution must be an object")
    if distribution:
        if set(distribution) - {"adjacent", "background"}:
            raise ValidationError("scene_truth.urban_block.building_distribution has unsupported keys")
        if any(not _is_number(item) or float(item) < 0.0 for item in distribution.values()):
            raise ValidationError("scene_truth.urban_block.building_distribution values must be non-negative")
        if not math.isclose(sum(float(item) for item in distribution.values()), 1.0, abs_tol=1e-9):
            raise ValidationError("scene_truth.urban_block.building_distribution must sum to 1")
    buildings = value["buildings"]
    if not isinstance(buildings, list) or not buildings:
        raise ValidationError("scene_truth.urban_block.buildings must be a non-empty list")
    seen: set[str] = set()
    primary_ids: list[str] = []
    for index, building in enumerate(buildings):
        name = f"scene_truth.urban_block.buildings[{index}]"
        if not isinstance(building, dict):
            raise ValidationError(f"{name} must be an object")
        expected = {"building_id", "role", "position", "rotation", "footprint", "height", "distance_to_camera"}
        if set(building) != expected:
            raise ValidationError(f"{name} must contain the complete placement fields")
        if not isinstance(building["building_id"], str) or not building["building_id"].strip() or building["building_id"] in seen:
            raise ValidationError(f"{name}.building_id must be unique and non-empty")
        seen.add(building["building_id"])
        if building["role"] not in {"primary", "adjacent", "background"}:
            raise ValidationError(f"{name}.role is unsupported")
        if building["role"] == "primary":
            primary_ids.append(building["building_id"])
        for key, length in (("position", 3), ("footprint", 2)):
            vector = building[key]
            if not isinstance(vector, list) or len(vector) != length or any(not _is_number(item) or not math.isfinite(float(item)) for item in vector):
                raise ValidationError(f"{name}.{key} must be a finite vector")
        if not _is_number(building["rotation"]) or not -math.pi <= float(building["rotation"]) <= math.pi:
            raise ValidationError(f"{name}.rotation must be between -pi and pi")
        if not _is_number(building["height"]) or not 1.0 <= float(building["height"]) <= 500.0:
            raise ValidationError(f"{name}.height must be between 1.0 and 500.0")
        if not _is_number(building["distance_to_camera"]) or not 0.0 <= float(building["distance_to_camera"]) <= 1000.0:
            raise ValidationError(f"{name}.distance_to_camera must be between 0.0 and 1000.0")
    if len(primary_ids) != 1:
        raise ValidationError("scene_truth.urban_block.buildings must contain exactly one primary building")
    if target_building_id not in seen:
        raise ValidationError("scene_truth.urban_block.target_building_id must identify a building")
    if primary_ids[0] != target_building_id:
        raise ValidationError("scene_truth.urban_block.target_building_id must identify the primary building")


def _validate_street_network_truth(value: Any) -> None:
    if not isinstance(value, dict):
        raise ValidationError("scene_truth.street_network must be an object")
    required = {
        "network_id", "profile", "road_segments", "sidewalks", "curbs",
        "intersections", "camera_view_mode", "camera_to_road_distance",
    }
    if set(value) != required:
        raise ValidationError("scene_truth.street_network must contain the complete topology fields")
    if not isinstance(value["network_id"], str) or not value["network_id"].strip():
        raise ValidationError("scene_truth.street_network.network_id must be a non-empty string")
    if value["profile"] not in {"narrow", "standard", "wide"}:
        raise ValidationError("scene_truth.street_network.profile is unsupported")
    if value["camera_view_mode"] not in {"curb_view", "street_view"}:
        raise ValidationError("scene_truth.street_network.camera_view_mode is unsupported")
    distance = value["camera_to_road_distance"]
    if not _is_number(distance) or not 0.0 <= float(distance) <= 1000.0:
        raise ValidationError("scene_truth.street_network.camera_to_road_distance must be between 0.0 and 1000.0")

    roads = value["road_segments"]
    if not isinstance(roads, list) or not roads:
        raise ValidationError("scene_truth.street_network.road_segments must be a non-empty list")
    road_ids: set[str] = set()
    for index, road in enumerate(roads):
        name = f"scene_truth.street_network.road_segments[{index}]"
        expected = {"road_id", "centerline", "width", "lane_count", "sidewalk_width", "material_id"}
        if not isinstance(road, dict) or set(road) != expected:
            raise ValidationError(f"{name} must contain the complete road fields")
        road_id = road["road_id"]
        if not isinstance(road_id, str) or not road_id.strip() or road_id in road_ids:
            raise ValidationError(f"{name}.road_id must be unique and non-empty")
        road_ids.add(road_id)
        _validate_street_polyline(road["centerline"], f"{name}.centerline")
        if not _is_number(road["width"]) or not 3.0 <= float(road["width"]) <= 40.0:
            raise ValidationError(f"{name}.width must be between 3.0 and 40.0")
        if not _is_int(road["lane_count"]) or not 1 <= int(road["lane_count"]) <= 8:
            raise ValidationError(f"{name}.lane_count must be between 1 and 8")
        if not _is_number(road["sidewalk_width"]) or not 0.8 <= float(road["sidewalk_width"]) <= 8.0:
            raise ValidationError(f"{name}.sidewalk_width must be between 0.8 and 8.0")
        _validate_street_material_id(road["material_id"], f"{name}.material_id", "road_v1")

    sidewalks = value["sidewalks"]
    if not isinstance(sidewalks, list):
        raise ValidationError("scene_truth.street_network.sidewalks must be a list")
    sidewalk_ids: set[str] = set()
    for index, sidewalk in enumerate(sidewalks):
        name = f"scene_truth.street_network.sidewalks[{index}]"
        expected = {"sidewalk_id", "road_id", "side", "polygon", "width", "material_id"}
        if not isinstance(sidewalk, dict) or set(sidewalk) != expected:
            raise ValidationError(f"{name} must contain the complete sidewalk fields")
        sidewalk_id = sidewalk["sidewalk_id"]
        if not isinstance(sidewalk_id, str) or not sidewalk_id.strip() or sidewalk_id in sidewalk_ids:
            raise ValidationError(f"{name}.sidewalk_id must be unique and non-empty")
        sidewalk_ids.add(sidewalk_id)
        if sidewalk["road_id"] not in road_ids:
            raise ValidationError(f"{name}.road_id must reference a road segment")
        if sidewalk["side"] not in {"building_side", "opposite_side", "left", "right"}:
            raise ValidationError(f"{name}.side is unsupported")
        _validate_street_polygon(sidewalk["polygon"], f"{name}.polygon")
        if not _is_number(sidewalk["width"]) or not 0.8 <= float(sidewalk["width"]) <= 8.0:
            raise ValidationError(f"{name}.width must be between 0.8 and 8.0")
        _validate_street_material_id(sidewalk["material_id"], f"{name}.material_id", "sidewalk_v1")

    curbs = value["curbs"]
    if not isinstance(curbs, list):
        raise ValidationError("scene_truth.street_network.curbs must be a list")
    curb_ids: set[str] = set()
    for index, curb in enumerate(curbs):
        name = f"scene_truth.street_network.curbs[{index}]"
        expected = {"curb_id", "road_id", "side", "polyline", "width", "height", "material_id"}
        if not isinstance(curb, dict) or set(curb) != expected:
            raise ValidationError(f"{name} must contain the complete curb fields")
        curb_id = curb["curb_id"]
        if not isinstance(curb_id, str) or not curb_id.strip() or curb_id in curb_ids:
            raise ValidationError(f"{name}.curb_id must be unique and non-empty")
        curb_ids.add(curb_id)
        if curb["road_id"] not in road_ids:
            raise ValidationError(f"{name}.road_id must reference a road segment")
        if curb["side"] not in {"building_side", "opposite_side", "left", "right"}:
            raise ValidationError(f"{name}.side is unsupported")
        _validate_street_polyline(curb["polyline"], f"{name}.polyline")
        if not _is_number(curb["width"]) or not 0.08 <= float(curb["width"]) <= 0.5:
            raise ValidationError(f"{name}.width must be between 0.08 and 0.5")
        if not _is_number(curb["height"]) or not 0.05 <= float(curb["height"]) <= 0.4:
            raise ValidationError(f"{name}.height must be between 0.05 and 0.4")
        _validate_street_material_id(curb["material_id"], f"{name}.material_id", "curb_v1")

    intersections = value["intersections"]
    if not isinstance(intersections, list):
        raise ValidationError("scene_truth.street_network.intersections must be a list")
    intersection_ids: set[str] = set()
    for index, intersection in enumerate(intersections):
        name = f"scene_truth.street_network.intersections[{index}]"
        expected = {"intersection_id", "connected_road_ids", "polygon", "material_id"}
        if not isinstance(intersection, dict) or set(intersection) != expected:
            raise ValidationError(f"{name} must contain the complete intersection fields")
        intersection_id = intersection["intersection_id"]
        if not isinstance(intersection_id, str) or not intersection_id.strip() or intersection_id in intersection_ids:
            raise ValidationError(f"{name}.intersection_id must be unique and non-empty")
        intersection_ids.add(intersection_id)
        connected = intersection["connected_road_ids"]
        if not isinstance(connected, list) or len(connected) < 2 or len(set(connected)) != len(connected):
            raise ValidationError(f"{name}.connected_road_ids must contain at least two unique road IDs")
        if any(road_id not in road_ids for road_id in connected):
            raise ValidationError(f"{name}.connected_road_ids must reference road segments")
        _validate_street_polygon(intersection["polygon"], f"{name}.polygon")
        _validate_street_material_id(intersection["material_id"], f"{name}.material_id", "road_v1")


def _validate_street_polyline(value: Any, name: str) -> None:
    if not isinstance(value, list) or len(value) != 2:
        raise ValidationError(f"{name} must contain two finite points")
    for point in value:
        if not isinstance(point, list) or len(point) != 2 or any(not _is_number(item) or not math.isfinite(float(item)) for item in point):
            raise ValidationError(f"{name} must contain two finite points")
    if value[0] == value[1] or not (math.isclose(float(value[0][0]), float(value[1][0])) or math.isclose(float(value[0][1]), float(value[1][1]))):
        raise ValidationError(f"{name} must be a distinct axis-aligned segment")


def _validate_street_polygon(value: Any, name: str) -> None:
    if not isinstance(value, list) or len(value) < 4:
        raise ValidationError(f"{name} must contain at least four finite points")
    for point in value:
        if not isinstance(point, list) or len(point) != 2 or any(not _is_number(item) or not math.isfinite(float(item)) for item in point):
            raise ValidationError(f"{name} must contain finite 2-vectors")
    area = abs(sum(
        float(value[index][0]) * float(value[(index + 1) % len(value)][1])
        - float(value[(index + 1) % len(value)][0]) * float(value[index][1])
        for index in range(len(value))
    )) / 2.0
    if area <= 0.01:
        raise ValidationError(f"{name} must have positive area")


def _validate_street_material_id(value: Any, name: str, expected: str) -> None:
    if value != expected:
        raise ValidationError(f"{name} must be {expected}")


def _validate_quality(value: Any) -> None:
    if not isinstance(value, dict):
        raise ValidationError("quality must be an object")
    _reject_unknown_keys(value, _QUALITY_KEYS, "quality")
    sample_kind = value.get("sample_kind")
    status = value.get("visibility_status")
    gate_version = value.get("gate_version")
    if sample_kind not in {"trainable", "diagnostic"}:
        raise ValidationError("quality.sample_kind must be trainable or diagnostic")
    if status not in {"passed", "failed"}:
        raise ValidationError("quality.visibility_status must be passed or failed")
    if not isinstance(gate_version, str) or not gate_version:
        raise ValidationError("quality.gate_version must be a non-empty string")
    metrics = value.get("metrics")
    if not isinstance(metrics, dict):
        raise ValidationError("quality.metrics must be an object")
    _reject_unknown_keys(metrics, _QUALITY_METRIC_KEYS, "quality.metrics")
    if set(metrics) != _REQUIRED_QUALITY_METRICS:
        raise ValidationError("quality.metrics must contain the complete visibility metric set")
    for key, metric in metrics.items():
        if not _is_number(metric) or not math.isfinite(float(metric)):
            raise ValidationError(f"quality.metrics.{key} must be finite numeric")
        if key.endswith("ratio") and not 0.0 <= float(metric) <= 1.0:
            raise ValidationError(f"quality.metrics.{key} must be between 0.0 and 1.0")
        if key.endswith("count") and float(metric) < 0.0:
            raise ValidationError(f"quality.metrics.{key} must be non-negative")
        if key.endswith("count") and not float(metric).is_integer():
            raise ValidationError(f"quality.metrics.{key} must be an integer value")
        if key.endswith("px") and float(metric) < 0.0:
            raise ValidationError(f"quality.metrics.{key} must be non-negative")
    failed_checks = value.get("failed_checks")
    if not isinstance(failed_checks, list):
        raise ValidationError("quality.failed_checks must be a list")
    for index, check in enumerate(failed_checks):
        if not isinstance(check, dict):
            raise ValidationError(f"quality.failed_checks[{index}] must be an object")
        _reject_unknown_keys(check, _QUALITY_FAILURE_KEYS, f"quality.failed_checks[{index}]")
        if not isinstance(check.get("code"), str) or not check["code"]:
            raise ValidationError(f"quality.failed_checks[{index}].code must be a non-empty string")
        if not isinstance(check.get("metric"), str) or not check["metric"]:
            raise ValidationError(f"quality.failed_checks[{index}].metric must be a non-empty string")
        for key in ("actual", "expected"):
            if key not in check:
                continue
            candidate = check[key]
            if isinstance(candidate, dict):
                if not candidate or any(
                    isinstance(item, bool)
                    or not isinstance(item, (int, float))
                    or not math.isfinite(float(item))
                    for item in candidate.values()
                ):
                    raise ValidationError(f"quality.failed_checks[{index}].{key} must be finite numeric")
            elif (
                isinstance(candidate, bool)
                or not isinstance(candidate, (int, float))
                or not math.isfinite(float(candidate))
            ):
                raise ValidationError(f"quality.failed_checks[{index}].{key} must be finite numeric")
    if sample_kind == "trainable" and (status != "passed" or failed_checks):
        raise ValidationError("trainable quality must be passed without failed_checks")
    if sample_kind == "diagnostic" and (status != "failed" or not failed_checks):
        raise ValidationError("diagnostic quality must be failed with failed_checks")


def _require_value(mapping: dict[str, Any], key: str, expected: Any) -> None:
    if mapping.get(key) != expected:
        raise ValidationError(f"{key} must be {expected!r}")


def _require_mapping(mapping: dict[str, Any], key: str) -> dict[str, Any]:
    value = mapping.get(key)
    if not isinstance(value, dict):
        raise ValidationError(f"{key} must be an object")
    return value


def _require_nonempty_string(mapping: dict[str, Any], key: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValidationError(f"{key} must be a non-empty string")
    return value


def _require_dataset_path(mapping: dict[str, Any], key: str) -> str:
    return validate_dataset_path(mapping.get(key), key=key)


def _has_windows_drive_prefix(value: str) -> bool:
    return len(value) >= 2 and value[0].isalpha() and value[1] == ":"


def _require_positive_int(mapping: dict[str, Any], key: str) -> int:
    value = mapping.get(key)
    if not _is_int(value) or value <= 0:
        raise ValidationError(f"{key} must be a positive integer")
    return value


def _require_nonnegative_int(mapping: dict[str, Any], key: str) -> int:
    value = mapping.get(key)
    if not _is_int(value) or value < 0:
        raise ValidationError(f"{key} must be a non-negative integer")
    return value


def _require_number(mapping: dict[str, Any], key: str) -> float:
    value = mapping.get(key)
    if not _is_number(value):
        raise ValidationError(f"{key} must be a number")
    return float(value)


def _require_positive_number(mapping: dict[str, Any], key: str) -> float:
    value = mapping.get(key)
    if not _is_number(value) or value <= 0:
        raise ValidationError(f"{key} must be a positive number")
    return float(value)


def _require_nonnegative_number(mapping: dict[str, Any], key: str) -> float:
    value = mapping.get(key)
    if not _is_number(value) or value < 0:
        raise ValidationError(f"{key} must be a non-negative number")
    return float(value)


def _validate_ratio(value: Any, name: str) -> None:
    if not _is_number(value) or not 0.0 <= value <= 1.0:
        raise ValidationError(f"{name} must be a number between 0.0 and 1.0")


def _validate_bbox(value: Any, width: int, height: int, name: str) -> None:
    if not isinstance(value, list) or len(value) != 4 or not all(_is_number(item) for item in value):
        raise ValidationError(f"{name} must be a four-number [x_min, y_min, x_max, y_max] list")

    x_min, y_min, x_max, y_max = (float(item) for item in value)
    if x_min >= x_max or y_min >= y_max:
        raise ValidationError(f"{name} must have increasing x and y bounds")
    if x_min < 0 or y_min < 0 or x_max > width or y_max > height:
        raise ValidationError(f"{name} must lie inside image bounds")


def _validate_window_instance(
    instance: Any,
    index: int,
    width: int,
    height: int,
    rows: int,
    columns: int,
    seen_ids: set[int],
) -> None:
    if not isinstance(instance, dict):
        raise ValidationError(f"windows.instances[{index}] must be an object")
    _reject_unknown_keys(instance, _WINDOW_INSTANCE_KEYS, f"windows.instances[{index}]")

    instance_id = _require_positive_int(instance, "id")
    if instance_id in seen_ids:
        raise ValidationError(f"windows.instances[{index}].id must be unique")
    seen_ids.add(instance_id)

    floor_index = _require_nonnegative_int(instance, "floor_index")
    if floor_index >= rows:
        raise ValidationError(f"windows.instances[{index}].floor_index must be less than rows")

    column_index = _require_nonnegative_int(instance, "column_index")
    if column_index >= columns:
        raise ValidationError(f"windows.instances[{index}].column_index must be less than columns")

    _validate_bbox(instance.get("bbox_px"), width, height, f"windows.instances[{index}].bbox_px")
    _validate_ratio(instance.get("visible_fraction"), f"windows.instances[{index}].visible_fraction")
    if not isinstance(instance.get("occluded"), bool):
        raise ValidationError(f"windows.instances[{index}].occluded must be bool")
    if "opening_bbox_px" in instance:
        _validate_bbox(
            instance.get("opening_bbox_px"),
            width,
            height,
            f"windows.instances[{index}].opening_bbox_px",
        )
    if "glass_bbox_px" in instance:
        _validate_bbox(
            instance.get("glass_bbox_px"),
            width,
            height,
            f"windows.instances[{index}].glass_bbox_px",
        )
    if "visibility_fraction" in instance:
        _validate_ratio(instance.get("visibility_fraction"), f"windows.instances[{index}].visibility_fraction")
    if "mullion_count" in instance:
        _require_nonnegative_int(instance, "mullion_count")


def _validate_polylines(value: Any, width: int, height: int, name: str) -> None:
    if not isinstance(value, list) or not value:
        raise ValidationError(f"{name} must be a non-empty list")
    for index, polyline in enumerate(value):
        _validate_polyline(polyline, width, height, f"{name}[{index}]")


def _validate_polygons(value: Any, width: int, height: int, name: str) -> None:
    if not isinstance(value, list) or not value:
        raise ValidationError(f"{name} must be a non-empty list")
    for index, polygon in enumerate(value):
        _validate_polygon(polygon, width, height, f"{name}[{index}]")


def _validate_polygon(value: Any, width: int, height: int, name: str) -> None:
    if not isinstance(value, list) or len(value) < 3:
        raise ValidationError(f"{name} must contain at least three points")
    for index, point in enumerate(value):
        _validate_point(point, width, height, f"{name}[{index}]")


def _validate_ratio_list(value: Any, name: str) -> None:
    if not isinstance(value, list):
        raise ValidationError(f"{name} must be a list")
    for index, item in enumerate(value):
        _validate_ratio(item, f"{name}[{index}]")


def _validate_polyline(value: Any, width: int, height: int, name: str) -> None:
    if not isinstance(value, list) or len(value) < 2:
        raise ValidationError(f"{name} must contain at least two points")
    for index, point in enumerate(value):
        _validate_point(point, width, height, f"{name}[{index}]")


def _validate_point(value: Any, width: int, height: int, name: str) -> None:
    if not isinstance(value, list) or len(value) != 2 or not all(_is_number(item) for item in value):
        raise ValidationError(f"{name} must be an [x, y] numeric point")

    x, y = (float(item) for item in value)
    if x < 0 or y < 0 or x >= width or y >= height:
        raise ValidationError(f"{name} must lie inside image bounds")


def _is_numeric_matrix4(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 4
        and all(
            isinstance(row, list)
            and len(row) == 4
            and all(_is_number(item) for item in row)
            for row in value
        )
    )


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    return False


def _reject_unknown_keys(mapping: dict[str, Any], allowed: frozenset[str], name: str) -> None:
    unknown_keys = [key for key in mapping if key not in allowed]
    if unknown_keys:
        joined = ", ".join(str(key) for key in unknown_keys)
        raise ValidationError(f"{name} contains unknown key(s): {joined}")


def _reject_json_constant(value: str) -> None:
    raise ValidationError(f"unsupported JSON constant: {value}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValidationError(f"duplicate JSON object key: {key}")
        result[key] = value
    return result
