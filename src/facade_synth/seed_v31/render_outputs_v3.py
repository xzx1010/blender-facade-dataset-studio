from __future__ import annotations

import copy
from typing import Any, Sequence

import numpy as np

from facade_synth.seed_v31.blender_scene import FacadeSceneSpec, Point3D
from facade_synth.seed_v31.blenderproc_facade_mvp import GeneratedSample
from facade_synth.seed_v31.projection import (
    draw_line_heatmap,
    draw_polygon_mask,
    extract_visible_polyline_segments,
    polyline_length,
    project_points_px,
)
from facade_synth.seed_v31.render_outputs import build_projected_sample
from facade_synth.seed_v31.schema import validate_metadata
from facade_synth.seed_v31.structure_scene import FacadeStructureSpec, FloorRegion3D, StructuredWindow3D


Point2D = tuple[int, int]


def build_projected_structure_sample(
    spec: FacadeStructureSpec,
    *,
    width: int,
    height: int,
    rgb: np.ndarray | None = None,
    component_semantic_mask: np.ndarray | None = None,
    scene_truth: Any | None = None,
    asset_fingerprints: tuple[str, ...] = (),
) -> GeneratedSample:
    base = build_projected_sample(spec.label_scene_spec, width=width, height=height, rgb=rgb)
    metadata = copy.deepcopy(base.metadata)
    floor_regions = _sorted_contiguous_floor_regions(spec)

    metadata["generation_params"]["structure_variant"] = spec.structure_variant
    metadata["generation_params"]["target_domain"] = "china_post_2000_urban_facades"
    metadata["generation_params"]["asset_fingerprints"] = list(asset_fingerprints)
    if scene_truth is not None:
        metadata["generation_params"]["lighting_recipe"] = dict(scene_truth.lighting_recipe)
        metadata["generation_params"]["occluder_variant"] = str(scene_truth.occluder_variant)
        material_library = getattr(scene_truth, "material_library", None)
        if material_library is not None:
            metadata["generation_params"]["material_library"] = copy.deepcopy(material_library)
        metadata["building"]["occlusion_ratio"] = round(float(scene_truth.occlusion_ratio), 4)
        metadata["building"]["urban_occlusion_ratio"] = round(float(getattr(scene_truth, "urban_occlusion_ratio", 0.0)), 4)
        metadata["building"]["vehicle_facade_occlusion_ratio"] = round(
            float(getattr(scene_truth, "vehicle_facade_occlusion_ratio", 0.0)), 4
        )
        metadata["building"]["vehicle_floorline_occlusion_ratio"] = round(
            float(getattr(scene_truth, "vehicle_floorline_occlusion_ratio", 0.0)), 4
        )
        metadata["building"]["vegetation_facade_occlusion_ratio"] = round(
            float(getattr(scene_truth, "vegetation_facade_occlusion_ratio", 0.0)), 4
        )
        metadata["building"]["vegetation_floorline_occlusion_ratio"] = round(
            float(getattr(scene_truth, "vegetation_floorline_occlusion_ratio", 0.0)), 4
        )
        metadata["building"]["street_object_facade_occlusion_ratio"] = round(
            float(getattr(scene_truth, "street_object_facade_occlusion_ratio", 0.0)), 4
        )
        metadata["building"]["street_object_floorline_occlusion_ratio"] = round(
            float(getattr(scene_truth, "street_object_floorline_occlusion_ratio", 0.0)), 4
        )
        metadata["scene_truth"] = {
            "component_mask_origin": "blender_object_index_pass",
            "component_class_ids": {
                name: index
                for index, name in enumerate(
                    (
                        "facade_wall", "window_glass", "window_frame", "door", "balcony",
                        "floor_band", "podium_storefront", "roof_parapet", "background",
                    )
                )
            },
            "visibility": {key: round(float(value), 6) for key, value in scene_truth.visibility.items()},
        }
        glass = getattr(scene_truth, "glass", None)
        if glass is not None:
            metadata["scene_truth"]["glass"] = copy.deepcopy(glass)
        attachments = getattr(scene_truth, "attachments", ())
        if attachments:
            metadata["scene_truth"]["attachments"] = copy.deepcopy(list(attachments))
        urban_block = getattr(scene_truth, "urban_block", None)
        if urban_block is not None:
            urban_block_truth = copy.deepcopy(urban_block)
            target_building_id = urban_block_truth.get("target_building_id")
            if not isinstance(target_building_id, str) or not target_building_id.strip():
                raise ValueError("urban block scene truth requires target_building_id")
            urban_block_truth["occlusion_ratio"] = round(
                float(getattr(scene_truth, "urban_occlusion_ratio", 0.0)), 6
            )
            metadata["building"]["target_building_id"] = target_building_id
            metadata["scene_truth"]["urban_block"] = urban_block_truth
        street_network = getattr(scene_truth, "street_network", None)
        if street_network is not None:
            metadata["scene_truth"]["street_network"] = copy.deepcopy(street_network)
        vehicles = getattr(scene_truth, "vehicles", None)
        if vehicles is not None:
            metadata["scene_truth"]["vehicles"] = copy.deepcopy(vehicles)
        vehicle_occlusion = getattr(scene_truth, "vehicle_occlusion", None)
        if vehicle_occlusion is not None:
            metadata["scene_truth"]["vehicle_occlusion"] = copy.deepcopy(vehicle_occlusion)
        vegetation = getattr(scene_truth, "vegetation", None)
        if vegetation is not None:
            metadata["scene_truth"]["vegetation"] = copy.deepcopy(vegetation)
        vegetation_safety = getattr(scene_truth, "vegetation_safety", None)
        if vegetation_safety is not None:
            metadata["scene_truth"]["vegetation_safety"] = copy.deepcopy(vegetation_safety)
        street_furniture = getattr(scene_truth, "street_furniture", None)
        if street_furniture is not None:
            metadata["scene_truth"]["street_furniture"] = copy.deepcopy(street_furniture)
        occlusion_scenario = getattr(scene_truth, "occlusion_scenario", None)
        if occlusion_scenario is not None:
            metadata["scene_truth"]["occlusion_scenario"] = copy.deepcopy(
                occlusion_scenario
            )
        scenario_id = getattr(scene_truth, "scenario_id", None)
        if scenario_id is not None:
            metadata["scene_truth"]["scenario_id"] = scenario_id
    if component_semantic_mask is not None:
        expected = (height, width)
        if component_semantic_mask.shape != expected:
            raise ValueError(f"component semantic mask must have shape {expected}")
        metadata["labels"]["component_semantic_mask_path"] = f"masks/{spec.sample_id}_component_semantic_mask.png"
    metadata["geometry"]["floor_index_polygons_px"] = [
        _points_to_json(
            _project_nonempty_polygon(
                floor.corners_world,
                spec=spec.label_scene_spec,
                width=width,
                height=height,
                label=f"floor {floor.floor_index}",
            )
        )
        for floor in floor_regions
    ]
    metadata["geometry"]["floor_visibility_fraction"] = [
        float(floor.visibility_fraction) for floor in floor_regions
    ]

    structured_by_id = {window.instance_id: window for window in spec.windows}
    for instance in metadata["windows"]["instances"]:
        structured_window = structured_by_id.get(int(instance["id"]))
        if structured_window is None:
            raise ValueError(f"missing StructuredWindow3D for metadata instance {instance['id']}")
        _augment_window_instance(
            instance,
            structured_window,
            spec=spec.label_scene_spec,
            width=width,
            height=height,
        )

    facade_mask = base.facade_mask
    window_semantic_mask = base.window_semantic_mask
    window_instance_mask = base.window_instance_mask
    floorline_heatmap = base.floorline_heatmap
    roofline_heatmap = base.roofline_heatmap
    boundary_id_mask = getattr(scene_truth, "floor_boundary_id_mask", None) if scene_truth is not None else None
    floor_band_visible = None
    if component_semantic_mask is not None:
        has_foreground_occlusion = scene_truth is not None and float(scene_truth.occlusion_ratio) > 0.0
        if boundary_id_mask is None or has_foreground_occlusion:
            floor_band_visible = component_semantic_mask == 5
    if boundary_id_mask is not None or floor_band_visible is not None:
        floorline_heatmap = _apply_floorline_visibility_truth(
            metadata,
            width=width,
            height=height,
            boundary_id_mask=boundary_id_mask,
            additional_visible_mask=floor_band_visible,
        )
    if component_semantic_mask is not None:
        facade_mask, window_semantic_mask, window_instance_mask, roofline_heatmap = (
            _apply_visible_scene_truth_to_task_labels(
                base=base,
                metadata=metadata,
                component_semantic_mask=component_semantic_mask,
            )
        )

    # Quality is added by the package worker after persisted masks exist; the
    # renderer keeps the optional field absent for legacy direct callers.
    validate_metadata(metadata)
    return GeneratedSample(
        metadata=metadata,
        rgb=base.rgb,
        facade_mask=facade_mask,
        window_semantic_mask=window_semantic_mask,
        window_instance_mask=window_instance_mask,
        floorline_heatmap=floorline_heatmap,
        roofline_heatmap=roofline_heatmap,
        groundline_heatmap=base.groundline_heatmap,
        depth=base.depth,
        normal=base.normal,
    )


def _apply_visible_scene_truth_to_task_labels(
    *,
    base: GeneratedSample,
    metadata: dict[str, Any],
    component_semantic_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Remove foreground-occluded evidence from all published task labels."""

    class_ids = {
        "facade_wall": 0,
        "window_glass": 1,
        "floor_band": 5,
        "roof_parapet": 7,
        "background": 8,
    }
    visible_facade = component_semantic_mask != class_ids["background"]
    window_semantic = np.where(
        component_semantic_mask == class_ids["window_glass"], 255, 0
    ).astype(np.uint8)
    instances = np.where(window_semantic > 0, base.window_instance_mask, 0).astype(np.uint8)
    visible_instances = []
    for instance in metadata["windows"]["instances"]:
        instance_id = int(instance["id"])
        projected = base.window_instance_mask == instance_id
        visible = instances == instance_id
        total_pixels = int(np.count_nonzero(projected))
        visible_pixels = int(np.count_nonzero(visible))
        if visible_pixels == 0:
            continue
        visible_fraction = float(visible_pixels / total_pixels) if total_pixels else 0.0
        instance["bbox_px"] = list(_mask_bbox(visible))
        instance["visible_fraction"] = visible_fraction
        instance["visibility_fraction"] = visible_fraction
        instance["occluded"] = visible_fraction < 1.0
        visible_instances.append(instance)
    metadata["windows"]["instances"] = visible_instances
    metadata["windows"]["instance_count"] = len(metadata["windows"]["instances"])
    roofline = np.where(component_semantic_mask == class_ids["roof_parapet"], 255, 0).astype(np.uint8)
    floor_visibility = []
    for polygon in metadata["geometry"]["floor_index_polygons_px"]:
        floor_mask = draw_polygon_mask(component_semantic_mask.shape[1], component_semantic_mask.shape[0], polygon) > 0
        total_pixels = int(np.count_nonzero(floor_mask))
        visible_pixels = int(np.count_nonzero(floor_mask & visible_facade))
        floor_visibility.append(float(visible_pixels / total_pixels) if total_pixels else 0.0)
    metadata["geometry"]["floor_visibility_fraction"] = floor_visibility
    metadata["building"]["floor_count_visible"] = sum(value >= 0.5 for value in floor_visibility)
    return (
        np.where(visible_facade, 255, 0).astype(np.uint8),
        window_semantic,
        instances,
        roofline,
    )


def _mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask)
    if xs.size == 0 or ys.size == 0:
        raise ValueError("visible raster mask must contain at least one pixel")
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _apply_floorline_visibility_truth(
    metadata: dict[str, Any],
    *,
    width: int,
    height: int,
    boundary_id_mask: np.ndarray | None,
    additional_visible_mask: np.ndarray | None,
) -> np.ndarray:
    if boundary_id_mask is not None and boundary_id_mask.shape != (height, width):
        raise ValueError(f"floor boundary ID mask must have shape {(height, width)}")
    if additional_visible_mask is not None and additional_visible_mask.shape != (height, width):
        raise ValueError(f"floorline visibility mask must have shape {(height, width)}")

    all_visible_polylines: list[list[tuple[int, int]]] = []
    for boundary_index, boundary in enumerate(metadata["geometry"]["floorline_boundaries"], start=1):
        projected = [(int(point[0]), int(point[1])) for point in boundary["projected_polyline_px"]]
        full_length = polyline_length(projected)
        visible_mask = np.ones((height, width), dtype=bool)
        if boundary_id_mask is not None:
            visible_mask &= boundary_id_mask == boundary_index
        if additional_visible_mask is not None:
            visible_mask &= additional_visible_mask
        visible_segments = extract_visible_polyline_segments(
            projected,
            visible_mask,
            tolerance_px=1,
            minimum_length_px=1.0,
        ) if full_length >= 1.0 else []
        visible_length = sum(polyline_length(segment) for segment in visible_segments)
        visible_length = min(full_length, visible_length)
        longest_segment = max((polyline_length(segment) for segment in visible_segments), default=0.0)
        boundary["visible_polylines_px"] = [
            [[int(x), int(y)] for x, y in segment] for segment in visible_segments
        ]
        boundary["full_length"] = round(full_length, 6)
        boundary["visible_length"] = round(visible_length, 6)
        boundary["visibility_ratio"] = round(visible_length / full_length, 6) if full_length else 0.0
        boundary["longest_segment"] = round(min(longest_segment, full_length), 6)
        all_visible_polylines.extend(visible_segments)

    if not all_visible_polylines:
        raise ValueError("sample must contain at least one visible floorline segment")
    metadata["geometry"]["floorline_polylines_px"] = [
        [[int(x), int(y)] for x, y in polyline] for polyline in all_visible_polylines
    ]
    return draw_line_heatmap(width, height, all_visible_polylines, sigma=2.0)


def _sorted_contiguous_floor_regions(spec: FacadeStructureSpec) -> tuple[FloorRegion3D, ...]:
    regions = tuple(sorted(spec.floor_regions, key=lambda floor: floor.floor_index))
    expected = tuple(range(spec.floor_count))
    actual = tuple(floor.floor_index for floor in regions)
    if actual != expected:
        raise ValueError(
            "floor_regions must have unique contiguous floor_index values matching "
            f"0..{spec.floor_count - 1}: got {actual}"
        )
    return regions


def _augment_window_instance(
    instance: dict[str, Any],
    structured_window: StructuredWindow3D,
    *,
    spec: FacadeSceneSpec,
    width: int,
    height: int,
) -> None:
    opening_polygon = _project_nonempty_polygon(
        structured_window.opening_corners_world,
        spec=spec,
        width=width,
        height=height,
        label=f"window {structured_window.instance_id} opening",
    )
    glass_polygon = _project_nonempty_polygon(
        structured_window.glass_window.corners_world,
        spec=spec,
        width=width,
        height=height,
        label=f"window {structured_window.instance_id} glass",
    )

    instance["opening_bbox_px"] = _polygon_bbox(
        opening_polygon,
        width=width,
        height=height,
        label=f"window {structured_window.instance_id} opening",
    )
    instance["glass_bbox_px"] = _polygon_bbox(
        glass_polygon,
        width=width,
        height=height,
        label=f"window {structured_window.instance_id} glass",
    )
    instance["visibility_fraction"] = float(structured_window.visibility_fraction)
    instance["mullion_count"] = int(structured_window.mullion_count)


def _project_nonempty_polygon(
    points_world: Sequence[Point3D],
    *,
    spec: FacadeSceneSpec,
    width: int,
    height: int,
    label: str,
) -> list[Point2D]:
    polygon = _project_polygon(points_world, spec=spec, width=width, height=height)
    mask = draw_polygon_mask(width, height, polygon)
    if not np.any(mask):
        raise ValueError(f"{label} polygon must contain at least one pixel")
    return polygon


def _project_polygon(
    points_world: Sequence[Point3D],
    *,
    spec: FacadeSceneSpec,
    width: int,
    height: int,
) -> list[Point2D]:
    if len(points_world) < 3:
        raise ValueError("polygon must have at least three points")
    projected = project_points_px(
        np.asarray(points_world, dtype=np.float64),
        np.asarray(spec.camera_world_to_camera, dtype=np.float64),
        spec.camera_intrinsics.as_dict(),
    )
    return [_projected_point_to_pixel(point, width=width, height=height) for point in projected]


def _projected_point_to_pixel(point: np.ndarray, *, width: int, height: int) -> Point2D:
    x = float(point[0])
    y = float(point[1])
    if (
        not np.isfinite(x)
        or not np.isfinite(y)
        or x < 0.0
        or y < 0.0
        or x > width - 1
        or y > height - 1
    ):
        raise ValueError(
            "projected point is outside image bounds: "
            f"point=({x:.6g}, {y:.6g}) bounds=(0..{width - 1}, 0..{height - 1})"
        )
    return int(round(x)), int(round(y))


def _polygon_bbox(polygon: Sequence[Point2D], *, width: int, height: int, label: str) -> list[int]:
    mask = draw_polygon_mask(width, height, polygon)
    ys, xs = np.where(mask > 0)
    if xs.size == 0 or ys.size == 0:
        raise ValueError(f"{label} mask must contain at least one pixel")
    x0 = int(np.min(xs))
    y0 = int(np.min(ys))
    x1 = min(int(np.max(xs)) + 1, width)
    y1 = min(int(np.max(ys)) + 1, height)
    if x0 >= x1 or y0 >= y1:
        raise ValueError(f"{label} has an invalid bounding box")
    return [x0, y0, x1, y1]


def _points_to_json(points: Sequence[Point2D]) -> list[list[int]]:
    return [[int(x), int(y)] for x, y in points]
