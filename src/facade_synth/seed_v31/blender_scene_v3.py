from __future__ import annotations

import json
import random
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from facade_synth.seed_v31.blender_scene import (
    _clear_blender_scene,
    _create_camera,
    _create_ground,
    _create_lighting,
    _sky_color,
)
from facade_synth.seed_v31.facade_geometry import (
    DetailPart3D,
    GeometryProfile,
    plan_facade_geometry,
)
from facade_synth.seed_v31.attachment_geometry import AttachmentPlan, plan_attachments
from facade_synth.seed_v31.material_library import (
    build_material_library,
    create_blender_material,
    validate_blender_material,
)
from facade_synth.seed_v31.structure_scene import BalconyModule3D, FacadeStructureSpec, StructuredWindow3D
from facade_synth.contracts import UrbanBlockLayout
from facade_synth.occlusion_controller import OcclusionController, measure_vehicle_occlusion
from facade_synth.occlusion_scenario import (
    OcclusionObject,
    OcclusionScenarioController,
    measure_combined_occlusion,
)
from facade_synth.street_furniture import StreetFurnitureLayout, StreetObjectSpec
from facade_synth.street_network import Curb, RoadSegment, Sidewalk, StreetNetwork
from facade_synth.vehicle_generator import VehicleLayout, VehicleSpec
from facade_synth.vegetation_generator import VegetationLayout, VegetationSpec
from facade_synth.vegetation_safety import VegetationSafetyController, measure_vegetation_safety


@dataclass(frozen=True)
class WindowPartBox:
    name: str
    location: tuple[float, float, float]
    dimensions: tuple[float, float, float]
    material_key: str
    semantic_label: str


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
_FOREGROUND_OCCLUDER_ID = len(COMPONENT_CLASSES)
_OBJECT_COMPONENTS = {
    "facade": "facade_wall",
    "window": "window_glass",
    "window_detail": "window_frame",
    "door": "door",
    "balcony": "balcony",
    "floor_band": "floor_band",
    "podium_storefront": "podium_storefront",
    "roof_parapet": "roof_parapet",
    "foreground_occluder": "foreground_occluder",
    "environment": "background",
    "ground": "background",
    "non_target_detail": "background",
    "attachment": "background",
    "vehicle": "background",
    "vegetation": "background",
    "street_object": "background",
}


@dataclass(frozen=True)
class SceneTruthRender:
    component_mask: np.ndarray
    occlusion_ratio: float
    occluder_variant: str
    visibility: dict[str, float]
    lighting_recipe: dict[str, object]
    floor_boundary_id_mask: np.ndarray | None = None
    material_library: dict[str, object] | None = None
    attachments: tuple[dict[str, object], ...] = ()
    glass: dict[str, object] | None = None
    urban_block: dict[str, object] | None = None
    street_network: dict[str, object] | None = None
    urban_occlusion_ratio: float = 0.0
    vehicles: dict[str, object] | None = None
    vehicle_occlusion: dict[str, object] | None = None
    vehicle_facade_occlusion_ratio: float = 0.0
    vehicle_floorline_occlusion_ratio: float = 0.0
    vegetation: dict[str, object] | None = None
    vegetation_safety: dict[str, object] | None = None
    vegetation_facade_occlusion_ratio: float = 0.0
    vegetation_floorline_occlusion_ratio: float = 0.0
    street_furniture: dict[str, object] | None = None
    occlusion_scenario: dict[str, object] | None = None
    scenario_id: str | None = None
    street_object_facade_occlusion_ratio: float = 0.0
    street_object_floorline_occlusion_ratio: float = 0.0


def window_part_names(instance_id: int) -> dict[str, str]:
    base_name = f"v3_window_{instance_id:03d}"
    return {
        "opening": f"{base_name}_opening",
        "glass": f"{base_name}_glass",
        "frame_left": f"{base_name}_frame_left",
        "frame_right": f"{base_name}_frame_right",
        "frame_top": f"{base_name}_frame_top",
        "frame_bottom": f"{base_name}_frame_bottom",
        "sill": f"{base_name}_sill",
    }


def build_blender_structure_scene(
    spec: FacadeStructureSpec,
    *,
    width: int,
    height: int,
    render_samples: int,
    occlusion_band: str = "clear",
    lighting_intensity_scale: float = 1.0,
    asset_paths: Sequence[str] = (),
    geometry_profile: GeometryProfile = "detailed_v1",
    attachment_density: str = "none",
    urban_block: UrbanBlockLayout | None = None,
    street_network: StreetNetwork | None = None,
    vehicle_layout: VehicleLayout | None = None,
    vegetation_layout: VegetationLayout | None = None,
    street_furniture_layout: StreetFurnitureLayout | None = None,
) -> None:
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    if render_samples <= 0:
        raise ValueError("render_samples must be positive")
    if not 0.1 <= lighting_intensity_scale <= 4.0:
        raise ValueError("lighting_intensity_scale must be within 0.1–4.0")

    if geometry_profile not in {"legacy_v3", "detailed_v1"}:
        raise ValueError("geometry_profile must be legacy_v3 or detailed_v1")
    if vehicle_layout is not None and occlusion_band != "clear":
        raise ValueError("vehicle layouts cannot be combined with the abstract foreground occluder")
    if vegetation_layout is not None and occlusion_band != "clear":
        raise ValueError("vegetation layouts cannot be combined with the abstract foreground occluder")
    if street_furniture_layout is not None and occlusion_band != "clear":
        raise ValueError("street furniture cannot be combined with the abstract foreground occluder")

    import bpy

    label_spec = spec.label_scene_spec
    _clear_blender_scene(bpy)
    _configure_scene(bpy, spec, width=width, height=height, render_samples=render_samples)
    bpy.context.scene["facade_total_height_m"] = float(label_spec.total_height_m)
    bpy.context.scene["facade_geometry_profile"] = geometry_profile

    materials = _create_v3_materials(bpy, spec, asset_paths=asset_paths)
    target_objects = []
    if geometry_profile == "legacy_v3":
        target_objects.append(_create_body(bpy, spec, materials["facade"]))
        target_objects.extend(_create_podium_storefront_and_door(bpy, spec, materials))
        target_objects.append(_create_roof_parapet(bpy, spec, materials["roof_parapet"]))
        target_objects.extend(_create_structured_windows(bpy, spec.windows, materials))
        target_objects.extend(_create_balconies(bpy, spec.balconies, materials["balcony"]))
    else:
        target_objects.extend(_create_detailed_geometry(bpy, spec, materials))
    glass_truth = _apply_window_glass_states(bpy, spec)
    bpy.context.scene["glass_truth_json"] = json.dumps(
        glass_truth, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    if attachment_density != "none" and attachment_density != spec.attachment_density:
        spec = replace(spec, attachment_density=attachment_density)
    attachment_plan = plan_attachments(spec, plan_facade_geometry(spec) if geometry_profile == "detailed_v1" else None)
    target_objects.extend(_create_attachments(bpy, attachment_plan, materials))
    bpy.context.scene["attachments_json"] = json.dumps(
        [
            {
                "attachment_id": item.attachment_id,
                "attachment_type": item.attachment_type,
                "density": item.density,
                "host_object": item.host_object,
                "floor_id": item.floor_id,
                "position": list(item.position),
                "orientation": list(item.orientation),
            }
            for item in attachment_plan.attachments
        ],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    target_objects.extend(_create_floor_bands(bpy, spec, materials["floor_band"]))
    if urban_block is not None:
        _bind_target_building_identity(target_objects, urban_block.target_building_id)
        bpy.context.scene["target_building_id"] = urban_block.target_building_id
    if street_network is None:
        _create_environment_strips(bpy, spec, materials["sidewalk"], materials["road"])
    else:
        _create_street_network(bpy, street_network, materials)
        bpy.context.scene["street_network_json"] = json.dumps(
            street_network.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
    if urban_block is not None:
        _create_urban_block_proxies(bpy, urban_block, materials["facade"])
        bpy.context.scene["urban_block_json"] = json.dumps(
            urban_block.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
    if vehicle_layout is not None:
        _create_vehicle_layout(bpy, vehicle_layout, materials)
        bpy.context.scene["vehicle_layout_json"] = json.dumps(
            vehicle_layout.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
    if vegetation_layout is not None:
        _create_vegetation_layout(bpy, vegetation_layout, materials)
        bpy.context.scene["vegetation_layout_json"] = json.dumps(
            vegetation_layout.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
    if street_furniture_layout is not None:
        _create_street_furniture_layout(bpy, street_furniture_layout, materials)
        bpy.context.scene["street_furniture_layout_json"] = json.dumps(
            street_furniture_layout.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    _create_ground(bpy, label_spec, materials["ground"])
    _create_lighting(
        bpy,
        label_spec,
        intensity_scale=lighting_intensity_scale,
        daylight_profile=label_spec.daylight_profile,
        daylight_condition=label_spec.daylight_condition,
    )
    bpy.context.scene["facade_lighting_intensity_scale"] = float(lighting_intensity_scale)
    camera = _create_camera(bpy, label_spec)
    _create_controlled_foreground_occluder(bpy, spec, camera, materials["occluder"], occlusion_band)
    bpy.context.view_layer.update()


def _create_street_furniture_layout(
    bpy,
    layout: StreetFurnitureLayout,
    materials: dict[str, object],
) -> list:
    objects = []
    for instance_index, item in enumerate(layout.instances, start=1):
        objects.extend(_create_street_object(bpy, item, instance_index, materials))
    bpy.context.scene["street_furniture_object_count"] = len(objects)
    bpy.context.scene["street_furniture_instance_count"] = len(layout.instances)
    return objects


def _create_street_object(
    bpy,
    item: StreetObjectSpec,
    instance_index: int,
    materials: dict[str, object],
) -> list:
    width, depth, height = item.dimensions
    if item.object_type == "lamp":
        parts = (
            ("base", (0.0, 0.0, 0.14), (0.40, 0.40, 0.28), "street_object_concrete"),
            ("shaft", (0.0, 0.0, height * 0.47), (0.20, 0.20, height * 0.90), "street_object_metal"),
            ("luminaire", (0.0, 0.0, height - 0.12), (0.82, 0.32, 0.24), "street_object_panel"),
        )
    elif item.object_type == "sign":
        parts = (
            ("post", (0.0, 0.0, height * 0.42), (0.14, 0.14, height * 0.84), "street_object_metal"),
            ("plate", (0.0, 0.0, height * 0.80), (width, depth, height * 0.34), "street_object_panel"),
        )
    elif item.object_type == "pole":
        parts = (
            ("pole", (0.0, 0.0, height / 2.0), (width, depth, height), "street_object_metal"),
        )
    elif item.object_type == "barrier":
        parts = (
            ("rail_top", (0.0, 0.0, height * 0.82), (width, depth, height * 0.12), "street_object_metal"),
            ("rail_mid", (0.0, 0.0, height * 0.48), (width, depth, height * 0.10), "street_object_metal"),
            ("post_left", (-width * 0.43, 0.0, height / 2.0), (0.12, depth, height), "street_object_metal"),
            ("post_right", (width * 0.43, 0.0, height / 2.0), (0.12, depth, height), "street_object_metal"),
        )
    else:
        parts = (
            ("cabinet", (0.0, 0.0, height / 2.0), (width, depth, height), "street_object_panel"),
            ("plinth", (0.0, 0.0, 0.08), (width, depth, 0.16), "street_object_concrete"),
        )
    objects = []
    cosine = float(np.cos(item.rotation))
    sine = float(np.sin(item.rotation))
    for part_name, local, dimensions, material_key in parts:
        local_x, local_y, local_z = local
        location = (
            item.position[0] + local_x * cosine - local_y * sine,
            item.position[1] + local_x * sine + local_y * cosine,
            item.position[2] + local_z,
        )
        obj = _add_box(
            bpy,
            f"street_object_{item.street_object_id}_{part_name}",
            location=location,
            dimensions=dimensions,
            material=materials[material_key],
            semantic_label="street_object",
        )
        obj.rotation_euler[2] = item.rotation
        obj["street_object_id"] = item.street_object_id
        obj["street_object_instance_index"] = int(instance_index)
        obj["street_object_type"] = item.object_type
        obj["street_object_part"] = part_name
        obj["host_surface_id"] = item.host_surface_id
        obj["placement_zone"] = item.placement_zone
        obj["material_id"] = item.material_id
        objects.append(obj)
    return objects


def _create_vegetation_layout(
    bpy,
    layout: VegetationLayout,
    materials: dict[str, object],
) -> list:
    objects = []
    for instance_index, item in enumerate(layout.instances, start=1):
        objects.extend(_create_vegetation(bpy, item, instance_index, materials))
    bpy.context.scene["vegetation_object_count"] = len(objects)
    bpy.context.scene["vegetation_instance_count"] = len(layout.instances)
    return objects


def _create_vegetation(
    bpy,
    item: VegetationSpec,
    instance_index: int,
    materials: dict[str, object],
) -> list:
    x, y, root_z = item.position
    objects = []
    parts: list[tuple[str, tuple[float, float, float], tuple[float, float, float], str, str]]
    if item.species_type == "tree":
        trunk_height = item.height * 0.46
        trunk_width = max(0.18, item.scale * 0.28)
        crown_height = item.height - trunk_height * 0.72
        crown_width = max(1.8, item.scale * 3.0)
        parts = [
            ("trunk", (x, y, root_z + trunk_height / 2.0), (trunk_width, trunk_width, trunk_height), "vegetation_bark", "cylinder"),
            ("crown_low", (x, y, root_z + trunk_height + crown_height * 0.30), (crown_width, crown_width * 0.88, crown_height * 0.56), "vegetation_leaf", "ellipsoid"),
            ("crown_high", (x + crown_width * 0.12, y, root_z + trunk_height + crown_height * 0.67), (crown_width * 0.72, crown_width * 0.76, crown_height * 0.48), "vegetation_leaf", "ellipsoid"),
        ]
    elif item.species_type == "shrub":
        width = 1.45 * item.scale
        parts = [
            ("shrub_left", (x - width * 0.20, y, root_z + item.height * 0.47), (width * 0.72, width * 0.84, item.height * 0.94), "vegetation_leaf", "ellipsoid"),
            ("shrub_right", (x + width * 0.22, y, root_z + item.height * 0.42), (width * 0.66, width * 0.74, item.height * 0.82), "vegetation_leaf", "ellipsoid"),
        ]
    else:
        width = 2.1 * item.scale
        parts = [
            ("grass_patch", (x, y, root_z + item.height / 2.0), (width, 1.1 * item.scale, item.height), "vegetation_grass", "box"),
        ]
    for part_name, location, dimensions, material_key, geometry in parts:
        creator = {
            "box": _add_box,
            "cylinder": _add_vegetation_cylinder,
            "ellipsoid": _add_vegetation_ellipsoid,
        }[geometry]
        obj = creator(
            bpy,
            f"vegetation_{item.vegetation_id}_{part_name}",
            location=location,
            dimensions=dimensions,
            material=materials[material_key],
            semantic_label="vegetation",
        )
        obj["vegetation_id"] = item.vegetation_id
        obj["vegetation_instance_index"] = int(instance_index)
        obj["species_type"] = item.species_type
        obj["vegetation_part"] = part_name
        obj["placement_zone"] = item.placement_zone
        objects.append(obj)
    return objects


def _add_vegetation_cylinder(
    bpy,
    name: str,
    *,
    location: tuple[float, float, float],
    dimensions: tuple[float, float, float],
    material,
    semantic_label: str,
):
    mesh = bpy.data.meshes.get("v3_vegetation_cylinder_mesh")
    if mesh is None:
        bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=0.5, depth=1.0)
        template = bpy.context.object
        mesh = template.data
        mesh.name = "v3_vegetation_cylinder_mesh"
        bpy.data.objects.remove(template, do_unlink=True)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = tuple(float(value) for value in location)
    obj.dimensions = tuple(max(float(value), 0.01) for value in dimensions)
    obj.data.materials.append(material)
    obj["semantic_label"] = semantic_label
    return obj


def _add_vegetation_ellipsoid(
    bpy,
    name: str,
    *,
    location: tuple[float, float, float],
    dimensions: tuple[float, float, float],
    material,
    semantic_label: str,
):
    mesh = bpy.data.meshes.get("v3_vegetation_icosphere_mesh")
    if mesh is None:
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.5)
        template = bpy.context.object
        mesh = template.data
        mesh.name = "v3_vegetation_icosphere_mesh"
        bpy.data.objects.remove(template, do_unlink=True)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = tuple(float(value) for value in location)
    obj.dimensions = tuple(max(float(value), 0.01) for value in dimensions)
    obj.data.materials.append(material)
    obj["semantic_label"] = semantic_label
    return obj


def _create_vehicle_layout(bpy, layout: VehicleLayout, materials: dict[str, object]) -> list:
    objects = []
    for instance_index, vehicle in enumerate(layout.vehicles, start=1):
        objects.extend(_create_vehicle(bpy, vehicle, instance_index, materials))
    bpy.context.scene["vehicle_object_count"] = len(objects)
    bpy.context.scene["vehicle_instance_count"] = len(layout.vehicles)
    return objects


def _create_vehicle(
    bpy,
    vehicle: VehicleSpec,
    instance_index: int,
    materials: dict[str, object],
) -> list:
    length, width, height = vehicle.dimensions
    body_height = min(max(height * 0.38, 0.52), 1.05)
    body_z = body_height / 2.0 + 0.24
    parts: list[tuple[str, tuple[float, float, float], tuple[float, float, float], str]] = [
        ("body", (0.0, 0.0, body_z), (length, width, body_height), "vehicle_body"),
        ("front_bumper", (-length * 0.48, 0.0, 0.42), (length * 0.05, width * 0.92, 0.24), "vehicle_metal"),
        ("rear_bumper", (length * 0.48, 0.0, 0.42), (length * 0.05, width * 0.92, 0.24), "vehicle_metal"),
    ]
    if vehicle.vehicle_type in {"sedan", "SUV"}:
        cabin_height = max(height - body_z - body_height / 2.0, 0.45)
        cabin_length = length * (0.53 if vehicle.vehicle_type == "sedan" else 0.62)
        cabin_z = body_z + body_height / 2.0 + cabin_height / 2.0 - 0.04
        parts.extend(
            (
                ("cabin", (length * 0.02, 0.0, cabin_z), (cabin_length, width * 0.84, cabin_height), "vehicle_glass"),
                ("roof", (length * 0.02, 0.0, height - 0.06), (cabin_length * 0.82, width * 0.78, 0.12), "vehicle_body"),
            )
        )
    elif vehicle.vehicle_type == "truck":
        cabin_length = length * 0.32
        cargo_length = length * 0.60
        parts.extend(
            (
                ("truck_cabin", (-length * 0.31, 0.0, height * 0.57), (cabin_length, width * 0.92, height * 0.66), "vehicle_body"),
                ("truck_windshield", (-length * 0.475, 0.0, height * 0.65), (0.06, width * 0.70, height * 0.25), "vehicle_glass"),
                ("cargo", (length * 0.17, 0.0, height * 0.58), (cargo_length, width * 0.96, height * 0.72), "vehicle_body"),
            )
        )
    else:
        parts.extend(
            (
                ("bus_body", (0.0, 0.0, height * 0.56), (length * 0.97, width * 0.96, height * 0.72), "vehicle_body"),
                ("bus_window_left", (0.0, width * 0.49, height * 0.68), (length * 0.78, 0.045, height * 0.25), "vehicle_glass"),
                ("bus_window_right", (0.0, -width * 0.49, height * 0.68), (length * 0.78, 0.045, height * 0.25), "vehicle_glass"),
                ("bus_windshield", (-length * 0.49, 0.0, height * 0.66), (0.055, width * 0.72, height * 0.30), "vehicle_glass"),
            )
        )

    axle_offset = length * (0.31 if vehicle.vehicle_type != "bus" else 0.38)
    wheel_width = max(width * 0.14, 0.24)
    wheel_length = min(max(length * 0.11, 0.58), 0.95)
    wheel_height = min(max(height * 0.24, 0.58), 0.92)
    for axle_name, local_x in (("front", -axle_offset), ("rear", axle_offset)):
        for side_name, local_y in (("left", width * 0.49), ("right", -width * 0.49)):
            parts.append(
                (
                    f"wheel_{axle_name}_{side_name}",
                    (local_x, local_y, wheel_height / 2.0),
                    (wheel_length, wheel_width, wheel_height),
                    "vehicle_tire",
                )
            )

    objects = []
    for part_name, local_position, dimensions, material_key in parts:
        world_position = _vehicle_world_position(vehicle, local_position)
        obj = _add_box(
            bpy,
            f"vehicle_{vehicle.vehicle_id}_{part_name}",
            location=world_position,
            dimensions=dimensions,
            material=materials[material_key],
            semantic_label="vehicle",
        )
        if obj.material_slots:
            obj.material_slots[0].link = "OBJECT"
            obj.material_slots[0].material = materials[material_key]
        obj.rotation_euler[2] = vehicle.rotation
        obj["vehicle_id"] = vehicle.vehicle_id
        obj["vehicle_instance_index"] = int(instance_index)
        obj["vehicle_type"] = vehicle.vehicle_type
        obj["vehicle_state"] = vehicle.state
        obj["vehicle_placement"] = vehicle.placement
        obj["road_id"] = vehicle.road_id
        obj["vehicle_part"] = part_name
        objects.append(obj)
    return objects


def _vehicle_world_position(
    vehicle: VehicleSpec,
    local_position: tuple[float, float, float],
) -> tuple[float, float, float]:
    cosine = float(np.cos(vehicle.rotation))
    sine = float(np.sin(vehicle.rotation))
    local_x, local_y, local_z = local_position
    return (
        vehicle.position[0] + local_x * cosine - local_y * sine,
        vehicle.position[1] + local_x * sine + local_y * cosine,
        local_z,
    )


def _create_urban_block_proxies(bpy, layout: UrbanBlockLayout, material) -> list:
    """Create low-complexity background buildings without touching target labels."""
    objects = []
    for placement in layout.buildings[1:]:
        width, depth = placement.footprint
        obj = _add_box(
            bpy,
            f"urban_{placement.building_id}",
            location=placement.position,
            dimensions=(width, depth, placement.height),
            material=material,
            semantic_label="environment",
        )
        obj.rotation_euler[2] = placement.rotation
        obj["urban_building_id"] = placement.building_id
        obj["urban_building_role"] = placement.role
        objects.append(obj)
    return objects


def _bind_target_building_identity(objects: Sequence[object], target_building_id: str) -> None:
    """Bind every target-building component without tagging environment objects."""
    if not isinstance(target_building_id, str) or not target_building_id.strip():
        raise ValueError("target_building_id must be a non-empty string")
    for obj in objects:
        obj["target_building_id"] = target_building_id
        obj["urban_building_id"] = target_building_id
        obj["urban_building_role"] = "primary"


def _create_detailed_geometry(bpy, spec: FacadeStructureSpec, materials: dict[str, object]) -> list:
    plan = plan_facade_geometry(spec)
    objects = []
    for part in plan.parts:
        objects.append(_create_detail_part(bpy, part, materials))
    bpy.context.scene["facade_geometry_version"] = plan.version
    bpy.context.scene["facade_geometry_part_count"] = len(objects)
    return objects


def _create_attachments(bpy, plan: AttachmentPlan, materials: dict[str, object]) -> list:
    objects = []
    for part in plan.parts:
        obj = _add_box(
            bpy,
            f"v3_attachment_{part.attachment_id}_{part.family}",
            location=part.location,
            dimensions=part.dimensions,
            material=materials[part.material_key],
            semantic_label="attachment",
        )
        obj.rotation_euler = tuple(float(value) for value in part.rotation_euler)
        obj["attachment_id"] = part.attachment_id
        obj["attachment_type"] = part.family
        obj["host_object"] = part.host_object
        obj["floor_id"] = int(part.floor_id)
        objects.append(obj)
    return objects


def _create_detail_part(bpy, part: DetailPart3D, materials: dict[str, object]):
    try:
        material = materials[part.material_key]
    except KeyError as exc:
        raise ValueError(f"unknown detail material key: {part.material_key}") from exc
    obj = _add_box(
        bpy,
        f"v3_detail_{part.stable_id}",
        location=part.location,
        dimensions=part.dimensions,
        material=material,
        semantic_label=part.semantic_label,
    )
    obj.rotation_euler = tuple(float(value) for value in part.rotation_euler)
    obj["stable_id"] = part.stable_id
    obj["detail_family"] = part.family
    if part.floor_index is not None:
        obj["floor_index"] = int(part.floor_index)
    if part.column_index is not None:
        obj["column_index"] = int(part.column_index)
    if part.window_instance_id is not None:
        obj["instance_id"] = int(part.window_instance_id)
    return obj


def _configure_scene(bpy, spec: FacadeStructureSpec, *, width: int, height: int, render_samples: int) -> None:
    scene = bpy.context.scene
    scene.render.resolution_x = int(width)
    scene.render.resolution_y = int(height)
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    try:
        scene.render.engine = "CYCLES"
        scene.cycles.samples = int(render_samples)
        scene.cycles.use_denoising = True
    except (AttributeError, TypeError):
        pass

    if scene.world is None:
        scene.world = bpy.data.worlds.new("World")
    scene.world.color = tuple(float(value) for value in _sky_color(spec.label_scene_spec.lighting_variant))


def _create_v3_materials(bpy, spec: FacadeStructureSpec, *, asset_paths: Sequence[str]) -> dict[str, object]:
    library = build_material_library(
        scene_seed=int(spec.seed),
        material_variant=spec.label_scene_spec.material_variant,
    )
    specs_by_id = {material.material_id: material for material in library.materials}
    materials_by_id: dict[str, object] = {}
    for material_id in dict.fromkeys(library.bindings.values()):
        material = create_blender_material(
            bpy,
            specs_by_id[material_id],
            name=f"v3_{material_id}",
        )
        validate_blender_material(material)
        materials_by_id[material_id] = material
    materials = {
        binding: materials_by_id[material_id]
        for binding, material_id in library.bindings.items()
    }
    bpy.context.scene["material_library_json"] = json.dumps(
        library.to_dict(), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    _apply_optional_visual_assets(bpy, materials, asset_paths)
    return materials


def _create_body(bpy, spec: FacadeStructureSpec, material):
    label_spec = spec.label_scene_spec
    height_m = label_spec.total_height_m
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, label_spec.depth_m / 2.0, height_m / 2.0))
    body = bpy.context.object
    body.name = "v3_facade_body"
    body.dimensions = (float(label_spec.width_m), float(label_spec.depth_m), float(height_m))
    body.data.materials.append(material)
    body["semantic_label"] = "facade"
    body["structure_variant"] = spec.structure_variant
    return body


def _create_floor_bands(bpy, spec: FacadeStructureSpec, material) -> list:
    bands = []
    for boundary_index, boundary in enumerate(spec.label_scene_spec.resolved_floor_boundaries, start=1):
        segment = boundary.points_world
        points = np.asarray(segment, dtype=np.float64)
        x0, y0, z0 = np.min(points, axis=0)
        x1, _y1, _z1 = np.max(points, axis=0)
        band = _add_box(
            bpy,
            f"v3_floor_band_{boundary_index:03d}",
            location=(float((x0 + x1) / 2.0), float(y0 - 0.03), float(z0)),
            dimensions=(max(float(x1 - x0), 0.01), 0.08, 0.055),
            material=material,
            semantic_label="floor_band",
        )
        band["floor_boundary_index"] = int(boundary_index)
        band["floor_boundary_stable_id"] = boundary.stable_id
        bands.append(band)
    return bands


def _create_podium_storefront_and_door(bpy, spec: FacadeStructureSpec, materials: dict[str, object]) -> list:
    """Add explicit semantic objects instead of inferring podium or doors in 2D."""

    label_spec = spec.label_scene_spec
    if spec.podium_floor_count <= 0:
        return []
    floors = label_spec.resolved_floors
    podium_height = floors[spec.podium_floor_count - 1].floor_top
    storefront = _add_box(
        bpy,
        "v3_podium_storefront",
        location=(0.0, -0.045, podium_height / 2.0),
        dimensions=(float(label_spec.width_m) * 0.98, 0.065, podium_height * 0.92),
        material=materials["podium"],
        semantic_label="podium_storefront",
    )
    door_width = min(max(label_spec.width_m * 0.12, 1.2), 3.2)
    door = _add_box(
        bpy,
        "v3_podium_door",
        location=(
            -float(label_spec.width_m) * 0.22,
            -0.095,
            floors[0].floor_bottom + floors[0].floor_height * 0.44,
        ),
        dimensions=(door_width, 0.08, floors[0].floor_height * 0.72),
        material=materials["door"],
        semantic_label="door",
    )
    return [storefront, door]


def _create_roof_parapet(bpy, spec: FacadeStructureSpec, material):
    label_spec = spec.label_scene_spec
    height_m = label_spec.total_height_m
    return _add_box(
        bpy,
        "v3_roof_parapet",
        location=(0.0, -0.035, height_m + 0.18),
        dimensions=(float(label_spec.width_m) * 1.02, 0.12, 0.36),
        material=material,
        semantic_label="roof_parapet",
    )


def _create_controlled_foreground_occluder(bpy, spec: FacadeStructureSpec, camera, material, occlusion_band: str):
    """Place a real foreground billboard in the camera frustum for 0–30% occlusion."""

    if occlusion_band == "clear":
        return None
    fractions = {"light_0_15": 0.12, "moderate_15_30": 0.24}
    try:
        fraction = fractions[occlusion_band]
    except KeyError as exc:
        raise ValueError(f"unsupported occlusion band: {occlusion_band}") from exc

    from mathutils import Vector

    label_spec = spec.label_scene_spec
    target_distance = max(float(label_spec.camera_view.distance_m) * 0.78, 2.0)
    forward = camera.matrix_world.to_quaternion() @ Vector((0.0, 0.0, -1.0))
    right = camera.matrix_world.to_quaternion() @ Vector((1.0, 0.0, 0.0))
    # The small fixed offset keeps its stripe inside the facade rather than at an edge.
    center = camera.location + forward * target_distance + right * (float(label_spec.width_m) * 0.11)
    height_m = label_spec.total_height_m
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=center)
    occluder = bpy.context.object
    occluder.name = f"v3_{occlusion_band}_foreground_occluder"
    occluder.rotation_euler = camera.rotation_euler
    occluder.dimensions = (
        max(float(label_spec.width_m) * fraction * 0.82, 0.2),
        max(height_m * 1.35, 0.2),
        0.08,
    )
    occluder.data.materials.append(material)
    occluder["semantic_label"] = "foreground_occluder"
    occluder["occlusion_band"] = occlusion_band
    return occluder


def _create_structured_windows(bpy, windows: tuple[StructuredWindow3D, ...], materials: dict[str, object]) -> list:
    objects = []
    for window in windows:
        objects.extend(_create_window_parts(bpy, window, materials))
    return objects


def _create_window_parts(bpy, window: StructuredWindow3D, materials: dict[str, object]) -> list:
    return [
        _window_box(
            bpy,
            box.name,
            window,
            location=box.location,
            dimensions=box.dimensions,
            material=materials[box.material_key],
            semantic_label=box.semantic_label,
        )
        for box in _window_part_boxes(window)
    ]


def _window_part_boxes(window: StructuredWindow3D) -> list[WindowPartBox]:
    names = window_part_names(window.instance_id)
    x0, y0, z0, x1, _y1, z1 = _bounds(window.opening_corners_world)
    gx0, gy0, gz0, gx1, _gy1, gz1 = _bounds(window.glass_window.corners_world)

    opening_width = max(x1 - x0, 0.01)
    opening_height = max(z1 - z0, 0.01)
    glass_width = max(gx1 - gx0, 0.01)
    glass_height = max(gz1 - gz0, 0.01)
    opening_depth = max(float(window.opening_depth_m), 0.04)
    frame_depth = max(min(opening_depth * 0.75, 0.12), 0.045)
    frame_thickness = max(
        min(float(window.frame_thickness_m), opening_width * 0.22, opening_height * 0.22),
        0.025,
    )
    sill_depth = max(float(window.sill_depth_m), 0.05)
    front_y = float(y0)
    back_panel_depth = min(max(opening_depth * 0.18, 0.02), 0.05)
    recess_start_y = front_y + 0.004
    recess_depth = max(opening_depth - 0.004, 0.02)
    frame_y = front_y - frame_depth / 2.0 - 0.015
    glass_y = float(gy0) - 0.025
    recess_y = recess_start_y + recess_depth / 2.0

    boxes = [
        WindowPartBox(
            names["opening"],
            location=((x0 + x1) / 2.0, front_y + opening_depth - back_panel_depth / 2.0, (z0 + z1) / 2.0),
            dimensions=(opening_width, back_panel_depth, opening_height),
            material_key="opening",
            semantic_label="window_detail",
        ),
        WindowPartBox(
            f"v3_window_{window.instance_id:03d}_recess_left",
            location=((x0 + gx0) / 2.0, recess_y, (z0 + z1) / 2.0),
            dimensions=(max(gx0 - x0, frame_thickness), recess_depth, opening_height),
            material_key="opening",
            semantic_label="window_detail",
        ),
        WindowPartBox(
            f"v3_window_{window.instance_id:03d}_recess_right",
            location=((gx1 + x1) / 2.0, recess_y, (z0 + z1) / 2.0),
            dimensions=(max(x1 - gx1, frame_thickness), recess_depth, opening_height),
            material_key="opening",
            semantic_label="window_detail",
        ),
        WindowPartBox(
            f"v3_window_{window.instance_id:03d}_recess_top",
            location=((x0 + x1) / 2.0, recess_y, (gz1 + z1) / 2.0),
            dimensions=(opening_width, recess_depth, max(z1 - gz1, frame_thickness)),
            material_key="opening",
            semantic_label="window_detail",
        ),
        WindowPartBox(
            f"v3_window_{window.instance_id:03d}_recess_bottom",
            location=((x0 + x1) / 2.0, recess_y, (z0 + gz0) / 2.0),
            dimensions=(opening_width, recess_depth, max(gz0 - z0, frame_thickness)),
            material_key="opening",
            semantic_label="window_detail",
        ),
        WindowPartBox(
            names["glass"],
            location=((gx0 + gx1) / 2.0, glass_y, (gz0 + gz1) / 2.0),
            dimensions=(glass_width, 0.035, glass_height),
            material_key="glass",
            semantic_label="window",
        ),
        WindowPartBox(
            names["frame_left"],
            location=((x0 + gx0) / 2.0, frame_y, (z0 + z1) / 2.0),
            dimensions=(max(gx0 - x0, frame_thickness), frame_depth, opening_height),
            material_key="frame",
            semantic_label="window_detail",
        ),
        WindowPartBox(
            names["frame_right"],
            location=((gx1 + x1) / 2.0, frame_y, (z0 + z1) / 2.0),
            dimensions=(max(x1 - gx1, frame_thickness), frame_depth, opening_height),
            material_key="frame",
            semantic_label="window_detail",
        ),
        WindowPartBox(
            names["frame_top"],
            location=((x0 + x1) / 2.0, frame_y, (gz1 + z1) / 2.0),
            dimensions=(opening_width, frame_depth, max(z1 - gz1, frame_thickness)),
            material_key="frame",
            semantic_label="window_detail",
        ),
        WindowPartBox(
            names["frame_bottom"],
            location=((x0 + x1) / 2.0, frame_y, (z0 + gz0) / 2.0),
            dimensions=(opening_width, frame_depth, max(gz0 - z0, frame_thickness)),
            material_key="frame",
            semantic_label="window_detail",
        ),
        WindowPartBox(
            names["sill"],
            location=((x0 + x1) / 2.0, front_y - sill_depth / 2.0 - 0.035, z0 - frame_thickness / 2.0),
            dimensions=(opening_width + frame_thickness * 1.4, sill_depth, frame_thickness),
            material_key="sill",
            semantic_label="window_detail",
        ),
    ]

    for mullion_index in range(max(int(window.mullion_count), 0)):
        x = gx0 + glass_width * float(mullion_index + 1) / float(window.mullion_count + 1)
        mullion_width = min(frame_thickness * 0.55, max(glass_width / 8.0, 0.018))
        boxes.append(
            WindowPartBox(
                f"v3_window_{window.instance_id:03d}_mullion_{mullion_index + 1:03d}",
                location=(x, frame_y, (gz0 + gz1) / 2.0),
                dimensions=(mullion_width, frame_depth, glass_height),
                material_key="frame",
                semantic_label="window_detail",
            )
        )

    return boxes


def _window_box(
    bpy,
    name: str,
    window: StructuredWindow3D,
    *,
    location: tuple[float, float, float],
    dimensions: tuple[float, float, float],
    material,
    semantic_label: str,
):
    obj = _add_box(
        bpy,
        name,
        location=location,
        dimensions=dimensions,
        material=material,
        semantic_label=semantic_label,
    )
    obj["instance_id"] = int(window.instance_id)
    obj["floor_index"] = int(window.floor_index)
    obj["column_index"] = int(window.column_index)
    return obj


def _create_balconies(bpy, balconies: tuple[BalconyModule3D, ...], material) -> list:
    objects = []
    for index, balcony in enumerate(balconies, start=1):
        obj = _add_box(
            bpy,
            f"v3_balcony_{index:03d}",
            location=tuple(float(value) for value in balcony.center_world),
            dimensions=(float(balcony.width_m), float(balcony.depth_m), float(balcony.height_m)),
            material=material,
            semantic_label="balcony",
        )
        obj["floor_index"] = int(balcony.floor_index)
        obj["column_index"] = int(balcony.column_index)
        objects.append(obj)
    return objects


def _create_environment_strips(bpy, spec: FacadeStructureSpec, sidewalk_material, road_material) -> list:
    label_spec = spec.label_scene_spec
    facade_width = float(label_spec.width_m)
    sidewalk_depth = 2.2
    road_depth = 5.0
    sidewalk = _add_box(
        bpy,
        "v3_sidewalk_strip",
        location=(0.0, -sidewalk_depth / 2.0 - 0.1, 0.0),
        dimensions=(facade_width * 1.8, sidewalk_depth, 0.04),
        material=sidewalk_material,
        semantic_label="environment",
    )
    road = _add_box(
        bpy,
        "v3_road_strip",
        location=(0.0, -sidewalk_depth - road_depth / 2.0 - 0.35, -0.005),
        dimensions=(facade_width * 2.2, road_depth, 0.035),
        material=road_material,
        semantic_label="environment",
    )
    return [sidewalk, road]


def _create_street_network(bpy, network: StreetNetwork, materials: dict[str, object]) -> list:
    """Create background-only road, sidewalk, curb and intersection geometry."""

    objects = []
    for road in network.road_segments:
        objects.append(_create_road_segment(bpy, road, materials["road"]))
    for sidewalk in network.sidewalks:
        objects.append(_create_sidewalk(bpy, sidewalk, materials["sidewalk"]))
    for curb in network.curbs:
        objects.append(_create_curb(bpy, curb, materials["curb"]))
    for intersection in network.intersections:
        x0, y0, x1, y1 = _polygon_bounds(intersection.polygon)
        obj = _add_box(
            bpy,
            f"street_{intersection.intersection_id}",
            location=((x0 + x1) / 2.0, (y0 + y1) / 2.0, -0.005),
            dimensions=(x1 - x0, y1 - y0, 0.035),
            material=materials["road"],
            semantic_label="environment",
        )
        _bind_street_identity(obj, "intersection", intersection.intersection_id)
        objects.append(obj)
    return objects


def _create_road_segment(bpy, road: RoadSegment, material):
    (x0, y0), (x1, y1) = road.centerline
    horizontal = abs(y1 - y0) < 1e-9
    obj = _add_box(
        bpy,
        f"street_{road.road_id}",
        location=((x0 + x1) / 2.0, (y0 + y1) / 2.0, -0.005),
        dimensions=(abs(x1 - x0) if horizontal else road.width, road.width if horizontal else abs(y1 - y0), 0.035),
        material=material,
        semantic_label="environment",
    )
    _bind_street_identity(obj, "road", road.road_id)
    obj["lane_count"] = int(road.lane_count)
    obj["street_width"] = float(road.width)
    obj["material_id"] = road.material_id
    return obj


def _create_sidewalk(bpy, sidewalk: Sidewalk, material):
    x0, y0, x1, y1 = _polygon_bounds(sidewalk.polygon)
    obj = _add_box(
        bpy,
        f"street_{sidewalk.sidewalk_id}",
        location=((x0 + x1) / 2.0, (y0 + y1) / 2.0, 0.02),
        dimensions=(x1 - x0, y1 - y0, 0.08),
        material=material,
        semantic_label="environment",
    )
    _bind_street_identity(obj, "sidewalk", sidewalk.sidewalk_id)
    obj["road_id"] = sidewalk.road_id
    obj["side"] = sidewalk.side
    obj["material_id"] = sidewalk.material_id
    return obj


def _create_curb(bpy, curb: Curb, material):
    (x0, y0), (x1, y1) = curb.polyline
    horizontal = abs(y1 - y0) < 1e-9
    obj = _add_box(
        bpy,
        f"street_{curb.curb_id}",
        location=((x0 + x1) / 2.0, (y0 + y1) / 2.0, curb.height / 2.0),
        dimensions=(abs(x1 - x0) if horizontal else curb.width, curb.width if horizontal else abs(y1 - y0), curb.height),
        material=material,
        semantic_label="environment",
    )
    _bind_street_identity(obj, "curb", curb.curb_id)
    obj["road_id"] = curb.road_id
    obj["side"] = curb.side
    obj["material_id"] = curb.material_id
    return obj


def _bind_street_identity(obj, street_object_type: str, street_object_id: str) -> None:
    obj["street_object_type"] = street_object_type
    obj["street_object_id"] = street_object_id


def _polygon_bounds(polygon: Sequence[tuple[float, float]]) -> tuple[float, float, float, float]:
    xs = [float(point[0]) for point in polygon]
    ys = [float(point[1]) for point in polygon]
    return min(xs), min(ys), max(xs), max(ys)


def _add_box(
    bpy,
    name: str,
    *,
    location: tuple[float, float, float],
    dimensions: tuple[float, float, float],
    material,
    semantic_label: str,
):
    # Reuse one unit-cube mesh and create objects directly; repeated Blender
    # operators become prohibitively expensive for detailed facade plans.
    mesh = bpy.data.meshes.get("v3_unit_cube_mesh")
    if mesh is None:
        mesh = bpy.data.meshes.new("v3_unit_cube_mesh")
        vertices = (
            (-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5),
            (-0.5, -0.5, 0.5), (0.5, -0.5, 0.5), (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5),
        )
        faces = (
            (0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1),
            (1, 5, 6, 2), (2, 6, 7, 3), (4, 0, 3, 7),
        )
        mesh.from_pydata(vertices, (), faces)
        mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = tuple(float(value) for value in location)
    obj.dimensions = tuple(max(float(value), 0.01) for value in dimensions)
    obj.data.materials.append(material)
    obj["semantic_label"] = semantic_label
    return obj


def _apply_optional_visual_assets(bpy, materials: dict[str, object], asset_paths: Sequence[str]) -> None:
    """Make confirmed internal PBR/HDRI inputs affect RGB while never affecting labels."""

    texture_path: Path | None = None
    hdri_path: Path | None = None
    for value in asset_paths:
        path = Path(value)
        suffix = path.suffix.lower()
        if suffix in {".hdr", ".exr"} and hdri_path is None:
            hdri_path = path
        elif suffix in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"} and texture_path is None:
            texture_path = path
    if texture_path is not None:
        image = bpy.data.images.load(str(texture_path), check_existing=True)
        facade = materials["facade"]
        nodes = facade.node_tree.nodes
        links = facade.node_tree.links
        bsdf = nodes.get("Principled BSDF")
        if bsdf is not None:
            image_node = nodes.new("ShaderNodeTexImage")
            image_node.image = image
            links.new(image_node.outputs["Color"], bsdf.inputs["Base Color"])
            facade["visual_asset_path"] = str(texture_path)
    if hdri_path is not None:
        world = bpy.context.scene.world
        if world is None:
            world = bpy.data.worlds.new("World")
            bpy.context.scene.world = world
        world.use_nodes = True
        nodes = world.node_tree.nodes
        links = world.node_tree.links
        background = nodes.get("Background")
        output = nodes.get("World Output")
        if background is not None and output is not None:
            environment = nodes.new("ShaderNodeTexEnvironment")
            environment.image = bpy.data.images.load(str(hdri_path), check_existing=True)
            links.new(environment.outputs["Color"], background.inputs["Color"])
            links.new(background.outputs["Background"], output.inputs["Surface"])
            world["visual_asset_path"] = str(hdri_path)


def render_visible_component_scene_truth(
    *,
    width: int,
    height: int,
    projected_floorlines: Sequence[Sequence[tuple[int, int]]] | None = None,
    vehicle_occlusion_target: float | None = None,
    vehicle_attempt_count: int = 1,
    vegetation_attempt_count: int = 1,
    occlusion_scenario_level: str | None = None,
    occlusion_scenario_attempt_index: int = 0,
) -> SceneTruthRender:
    """Render visible class IDs from Blender object/material passes, including occlusion truth."""

    import bpy

    occluders = [
        object_
        for object_ in bpy.context.scene.objects
        if object_.get("semantic_label") == "foreground_occluder"
    ]
    urban_proxies = [
        object_
        for object_ in bpy.context.scene.objects
        if object_.get("urban_building_id")
        and object_.get("urban_building_role") != "primary"
    ]
    vehicle_objects = [object_ for object_ in bpy.context.scene.objects if object_.get("vehicle_id")]
    vegetation_objects = [object_ for object_ in bpy.context.scene.objects if object_.get("vegetation_id")]
    street_objects = [
        object_
        for object_ in bpy.context.scene.objects
        if object_.get("semantic_label") == "street_object"
        and object_.get("street_object_id")
    ]
    foreground_objects = vehicle_objects + vegetation_objects + street_objects
    hidden_for_baseline = occluders + urban_proxies + foreground_objects
    unoccluded = _render_component_ids_with_hidden(
        bpy, hidden_for_baseline, width=width, height=height
    )
    urban_only = _render_component_ids_with_hidden(
        bpy, occluders + foreground_objects, width=width, height=height
    )
    without_vehicles = _render_component_ids_with_hidden(
        bpy, vehicle_objects, width=width, height=height
    )
    without_vegetation = _render_component_ids_with_hidden(
        bpy, vegetation_objects, width=width, height=height
    )
    occluded = _render_object_index_ids(bpy, width=width, height=height)

    background_id = COMPONENT_CLASSES.index("background")
    facade_present = unoccluded != background_id
    occluder_pixels = occluded == _FOREGROUND_OCCLUDER_ID
    occluded_facade = facade_present & ((occluded == background_id) | occluder_pixels)
    denominator = int(np.count_nonzero(facade_present))
    occlusion_ratio = float(np.count_nonzero(occluded_facade) / denominator) if denominator else 0.0
    urban_occluded_facade = facade_present & (urban_only == background_id)
    urban_occlusion_ratio = float(np.count_nonzero(urban_occluded_facade) / denominator) if denominator else 0.0
    component_mask = np.where(occluder_pixels, background_id, occluded).astype(np.uint8)
    component_mask[component_mask > background_id] = background_id
    floor_boundary_id_mask = _render_floor_boundary_ids(bpy, width=width, height=height)

    visibility: dict[str, float] = {}
    for index, name in enumerate(COMPONENT_CLASSES[:-1]):
        total = int(np.count_nonzero(unoccluded == index))
        visible = int(np.count_nonzero(component_mask == index))
        visibility[name] = min(1.0, float(visible / total)) if total else 0.0
    visibility["facade_components"] = min(
        1.0,
        float(np.count_nonzero(component_mask != background_id) / denominator),
    ) if denominator else 0.0
    occluder_variant = str(occluders[0].get("occlusion_band")) if occluders else "clear"
    raw_attachments = bpy.context.scene.get("attachments_json", "[]")
    attachments = tuple(json.loads(raw_attachments)) if isinstance(raw_attachments, str) else ()
    vehicle_layout = _scene_vehicle_layout_truth(bpy)
    vehicle_occlusion = None
    vehicle_facade_occlusion_ratio = 0.0
    vehicle_floorline_occlusion_ratio = 0.0
    if vehicle_layout is not None and occlusion_scenario_level is None:
        if projected_floorlines is None:
            raise ValueError("projected_floorlines are required when a vehicle layout is present")
        vehicle_ids = [str(item["vehicle_id"]) for item in vehicle_layout["vehicles"]]
        vehicle_instance_mask = _render_vehicle_instance_ids(
            bpy, vehicle_ids=vehicle_ids, width=width, height=height
        )
        baseline_boundary_mask = _render_floor_boundary_ids_with_hidden(
            bpy, vehicle_objects, width=width, height=height
        )
        visible_boundary_mask = _render_floor_boundary_ids_with_hidden(
            bpy, (), width=width, height=height
        )
        measurement = measure_vehicle_occlusion(
            projected_floorlines,
            baseline_boundary_id_mask=baseline_boundary_mask,
            visible_boundary_id_mask=visible_boundary_mask,
            baseline_component_mask=without_vehicles,
            vehicle_instance_mask=vehicle_instance_mask,
            vehicle_ids=vehicle_ids,
            background_id=background_id,
        )
        requested = 0.0 if vehicle_occlusion_target is None else vehicle_occlusion_target
        assessment = OcclusionController(requested).assess(
            measurement, attempt_count=vehicle_attempt_count
        )
        vehicle_occlusion = assessment.to_dict()
        vehicle_occlusion["baseline_floorline_length"] = measurement.baseline_floorline_length
        vehicle_occlusion["visible_floorline_length"] = measurement.visible_floorline_length
        vehicle_facade_occlusion_ratio = measurement.vehicle_facade_occlusion_ratio
        vehicle_floorline_occlusion_ratio = measurement.vehicle_floorline_occlusion_ratio
    vegetation_layout = _scene_vegetation_layout_truth(bpy)
    vegetation_safety = None
    vegetation_facade_occlusion_ratio = 0.0
    vegetation_floorline_occlusion_ratio = 0.0
    if vegetation_layout is not None:
        if projected_floorlines is None:
            raise ValueError("projected_floorlines are required when a vegetation layout is present")
        vegetation_ids = [str(item["vegetation_id"]) for item in vegetation_layout["instances"]]
        vegetation_instance_mask = _render_vegetation_instance_ids(
            bpy, vegetation_ids=vegetation_ids, width=width, height=height
        )
        baseline_boundary_mask = _render_floor_boundary_ids_with_hidden(
            bpy, vegetation_objects, width=width, height=height
        )
        visible_boundary_mask = _render_floor_boundary_ids_with_hidden(
            bpy, (), width=width, height=height
        )
        baseline_window_mask = _render_window_instance_ids_with_hidden(
            bpy, vegetation_objects, width=width, height=height
        )
        visible_window_mask = _render_window_instance_ids_with_hidden(
            bpy, (), width=width, height=height
        )
        measurement = measure_vegetation_safety(
            projected_floorlines,
            baseline_boundary_id_mask=baseline_boundary_mask,
            visible_boundary_id_mask=visible_boundary_mask,
            baseline_component_mask=without_vegetation,
            baseline_window_instance_mask=baseline_window_mask,
            visible_window_instance_mask=visible_window_mask,
            vegetation_instance_mask=vegetation_instance_mask,
            vegetation_ids=vegetation_ids,
            background_id=background_id,
        )
        vegetation_safety = VegetationSafetyController().assess(
            measurement, attempt_count=vegetation_attempt_count
        ).to_dict()
        vegetation_facade_occlusion_ratio = measurement.vegetation_facade_occlusion_ratio
        vegetation_floorline_occlusion_ratio = measurement.vegetation_floorline_occlusion_ratio
    street_furniture_layout = _scene_street_furniture_layout_truth(bpy)
    occlusion_scenario = None
    scenario_id = None
    street_object_facade_occlusion_ratio = 0.0
    street_object_floorline_occlusion_ratio = 0.0
    if street_furniture_layout is not None or occlusion_scenario_level is not None:
        if projected_floorlines is None:
            raise ValueError(
                "projected_floorlines are required when a combined occlusion scenario is present"
            )
        indexed_objects: list[OcclusionObject] = []
        next_index = 1
        source_layout_ids: dict[str, str] = {}
        if vehicle_layout is not None:
            source_layout_ids["vehicle"] = str(vehicle_layout["layout_id"])
            for item in vehicle_layout["vehicles"]:
                indexed_objects.append(
                    OcclusionObject(next_index, str(item["vehicle_id"]), "vehicle")
                )
                next_index += 1
        if vegetation_layout is not None:
            source_layout_ids["vegetation"] = str(vegetation_layout["layout_id"])
            for item in vegetation_layout["instances"]:
                indexed_objects.append(
                    OcclusionObject(next_index, str(item["vegetation_id"]), "vegetation")
                )
                next_index += 1
        if street_furniture_layout is not None:
            source_layout_ids["street_object"] = str(
                street_furniture_layout["layout_id"]
            )
            for item in street_furniture_layout["instances"]:
                indexed_objects.append(
                    OcclusionObject(
                        next_index, str(item["street_object_id"]), "street_object"
                    )
                )
                next_index += 1
        combined_instance_mask = _render_combined_occluder_instance_ids(
            bpy, objects=indexed_objects, width=width, height=height
        )
        baseline_boundary_mask = _render_floor_boundary_ids_with_hidden(
            bpy, urban_proxies + foreground_objects, width=width, height=height
        )
        visible_boundary_mask = _render_floor_boundary_ids_with_hidden(
            bpy, urban_proxies, width=width, height=height
        )
        combined_measurement = measure_combined_occlusion(
            projected_floorlines,
            baseline_boundary_id_mask=baseline_boundary_mask,
            visible_boundary_id_mask=visible_boundary_mask,
            baseline_component_mask=unoccluded,
            occluder_instance_mask=combined_instance_mask,
            objects=indexed_objects,
            background_id=background_id,
        )
        level = occlusion_scenario_level or "Level0"
        scenario = OcclusionScenarioController(level, seed=_scene_seed(bpy)).assess(
            combined_measurement,
            attempt_index=occlusion_scenario_attempt_index,
            source_layout_ids=source_layout_ids,
        )
        occlusion_scenario = scenario.to_dict()
        scenario_id = scenario.scenario_id
        source_by_type = {
            str(item["source_type"]): item for item in combined_measurement.sources
        }
        street_object_facade_occlusion_ratio = float(
            source_by_type["street_object"]["facade_occlusion_contribution"]
        )
        street_object_floorline_occlusion_ratio = float(
            source_by_type["street_object"]["floorline_occlusion_contribution"]
        )
        if occlusion_scenario_level is not None:
            occluder_variant = level
    return SceneTruthRender(
        component_mask=component_mask,
        floor_boundary_id_mask=floor_boundary_id_mask,
        occlusion_ratio=occlusion_ratio,
        occluder_variant=occluder_variant,
        visibility=visibility,
        lighting_recipe=_actual_lighting_recipe(bpy),
        material_library=_scene_material_library(bpy),
        attachments=attachments,
        glass=_scene_glass_truth(bpy),
        urban_block=_scene_urban_block_truth(bpy),
        street_network=_scene_street_network_truth(bpy),
        urban_occlusion_ratio=urban_occlusion_ratio,
        vehicles=vehicle_layout,
        vehicle_occlusion=vehicle_occlusion,
        vehicle_facade_occlusion_ratio=vehicle_facade_occlusion_ratio,
        vehicle_floorline_occlusion_ratio=vehicle_floorline_occlusion_ratio,
        vegetation=vegetation_layout,
        vegetation_safety=vegetation_safety,
        vegetation_facade_occlusion_ratio=vegetation_facade_occlusion_ratio,
        vegetation_floorline_occlusion_ratio=vegetation_floorline_occlusion_ratio,
        street_furniture=street_furniture_layout,
        occlusion_scenario=occlusion_scenario,
        scenario_id=scenario_id,
        street_object_facade_occlusion_ratio=street_object_facade_occlusion_ratio,
        street_object_floorline_occlusion_ratio=street_object_floorline_occlusion_ratio,
    )


def _render_component_ids_with_hidden(bpy, objects: Sequence[object], *, width: int, height: int) -> np.ndarray:
    original = [(object_, bool(object_.hide_render)) for object_ in objects]
    try:
        for object_ in objects:
            object_.hide_render = True
        bpy.context.view_layer.update()
        return _render_object_index_ids(bpy, width=width, height=height)
    finally:
        for object_, hidden in original:
            object_.hide_render = hidden
        bpy.context.view_layer.update()


def _scene_urban_block_truth(bpy) -> dict[str, object] | None:
    raw = bpy.context.scene.get("urban_block_json")
    if not raw:
        return None
    try:
        value = json.loads(str(raw))
    except (TypeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _scene_street_network_truth(bpy) -> dict[str, object] | None:
    raw = bpy.context.scene.get("street_network_json")
    if not raw:
        return None
    try:
        value = json.loads(str(raw))
    except (TypeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _scene_vehicle_layout_truth(bpy) -> dict[str, object] | None:
    raw = bpy.context.scene.get("vehicle_layout_json")
    if not raw:
        return None
    try:
        value = json.loads(str(raw))
    except (TypeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _scene_vegetation_layout_truth(bpy) -> dict[str, object] | None:
    raw = bpy.context.scene.get("vegetation_layout_json")
    if not raw:
        return None
    try:
        value = json.loads(str(raw))
    except (TypeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _scene_street_furniture_layout_truth(bpy) -> dict[str, object] | None:
    raw = bpy.context.scene.get("street_furniture_layout_json")
    if not raw:
        return None
    try:
        value = json.loads(str(raw))
    except (TypeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _scene_seed(bpy) -> int:
    material_library = _scene_material_library(bpy)
    if material_library is not None:
        value = material_library.get("scene_seed")
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return 0


def _scene_material_library(bpy) -> dict[str, object] | None:
    raw = bpy.context.scene.get("material_library_json")
    if not isinstance(raw, str) or not raw:
        return None
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("material_library_json must decode to an object")
    return value


def _scene_glass_truth(bpy) -> dict[str, object] | None:
    raw = bpy.context.scene.get("glass_truth_json")
    if not isinstance(raw, str) or not raw:
        return None
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("glass_truth_json must decode to an object")
    return value


def _apply_window_glass_states(bpy, spec: FacadeStructureSpec) -> dict[str, object]:
    """Assign deterministic visual-only glass states without changing component IDs."""

    rng = random.Random(int(spec.seed) ^ 0xC1A55_08)
    state_choices = (("clear", 0.45), ("curtain", 0.25), ("blind", 0.20), ("dark_interior", 0.10))
    windows: list[dict[str, object]] = []
    for window in spec.windows:
        value = rng.random()
        cumulative = 0.0
        state = "clear"
        for candidate, probability in state_choices:
            cumulative += probability
            if value <= cumulative:
                state = candidate
                break
        glass_objects = [
            object_
            for object_ in bpy.context.scene.objects
            if int(object_.get("instance_id", -1)) == int(window.instance_id)
            and str(object_.name).endswith("_glass")
        ]
        if not glass_objects:
            continue
        source_material = glass_objects[0].data.materials[0] if glass_objects[0].data.materials else None
        if source_material is None:
            continue
        material = source_material.copy()
        material.name = f"{source_material.name}_state_{window.instance_id:03d}"
        material["glass_state"] = state
        material["glass_seed"] = int(spec.seed)
        bsdf = material.node_tree.nodes.get("Principled BSDF") if material.use_nodes else None
        if bsdf is not None:
            if state == "clear":
                roughness, transmission, color = 0.12, 0.42, (0.045, 0.11, 0.16, 1.0)
            elif state == "curtain":
                roughness, transmission, color = 0.28, 0.18, (0.16, 0.14, 0.12, 1.0)
            elif state == "blind":
                roughness, transmission, color = 0.22, 0.24, (0.20, 0.19, 0.16, 1.0)
            else:
                roughness, transmission, color = 0.34, 0.06, (0.025, 0.03, 0.035, 1.0)
            if "Roughness" in bsdf.inputs:
                bsdf.inputs["Roughness"].default_value = roughness
            transmission_input = bsdf.inputs.get("Transmission Weight") or bsdf.inputs.get("Transmission")
            if transmission_input is not None:
                transmission_input.default_value = transmission
            if "Base Color" in bsdf.inputs:
                bsdf.inputs["Base Color"].default_value = color
        for glass_object in glass_objects:
            glass_object.data.materials.clear()
            glass_object.data.materials.append(material)
            glass_object["glass_state"] = state
        windows.append(
            {
                "window_instance_id": int(window.instance_id),
                "state": state,
                "seed": int(spec.seed),
                "roughness": float(roughness),
                "transmission": float(transmission),
                "ior": 1.5,
            }
        )
    return {"version": "glass/v1", "seed": int(spec.seed), "windows": windows}


def _render_object_index_ids(bpy, *, width: int, height: int) -> np.ndarray:
    """Use Blender's visible object-index pass, rather than inferred 2D geometry."""

    raw_ids = _render_object_index_values(
        bpy,
        width=width,
        height=height,
        pass_index_for_object=lambda object_: _component_pass_index(object_),
    )
    ids = raw_ids.astype(np.int32) - 1
    background_id = COMPONENT_CLASSES.index("background")
    ids[(ids < 0) | (ids > _FOREGROUND_OCCLUDER_ID)] = background_id
    return ids.astype(np.uint8)


def _component_pass_index(object_) -> int:
    raw_semantic = object_.get("semantic_label")
    if raw_semantic is None:
        return 0
    try:
        semantic = _OBJECT_COMPONENTS[str(raw_semantic)]
    except KeyError as exc:
        raise ValueError(f"unmapped semantic_label: {raw_semantic}") from exc
    if semantic == "background":
        return 0
    if semantic == "foreground_occluder":
        return _FOREGROUND_OCCLUDER_ID + 1
    return COMPONENT_CLASSES.index(semantic) + 1


def _render_floor_boundary_ids(bpy, *, width: int, height: int) -> np.ndarray:
    occluders = [
        object_
        for object_ in bpy.context.scene.objects
        if object_.get("semantic_label") == "foreground_occluder"
        or (
            object_.get("urban_building_id")
            and object_.get("urban_building_role") != "primary"
        )
    ]
    return _render_floor_boundary_ids_with_hidden(
        bpy, occluders, width=width, height=height
    )


def _render_floor_boundary_ids_with_hidden(
    bpy,
    hidden_objects: Sequence[object],
    *,
    width: int,
    height: int,
) -> np.ndarray:
    original_hide_render = [(object_, bool(object_.hide_render)) for object_ in hidden_objects]
    floor_bands = [
        object_
        for object_ in bpy.context.scene.objects
        if object_.get("semantic_label") == "floor_band"
    ]
    original_dimensions = [(object_, tuple(float(value) for value in object_.dimensions)) for object_ in floor_bands]
    try:
        for object_ in hidden_objects:
            object_.hide_render = True
        # The production floor band can be subpixel at preview resolution. A one-pixel
        # visibility proxy avoids object-index aliasing without changing the RGB scene.
        total_height_m = float(bpy.context.scene.get("facade_total_height_m", 0.0))
        proxy_height_m = max(0.055, total_height_m / float(height) * 1.5)
        for object_ in floor_bands:
            object_.dimensions.z = proxy_height_m
        bpy.context.view_layer.update()
        return _render_object_index_values(
            bpy,
            width=width,
            height=height,
            pass_index_for_object=lambda object_: (
                int(object_.get("floor_boundary_index", 0))
                if object_.get("semantic_label") == "floor_band"
                else 0
            ),
        ).astype(np.uint16)
    finally:
        for object_, hidden in original_hide_render:
            object_.hide_render = hidden
        for object_, dimensions in original_dimensions:
            object_.dimensions = dimensions
        bpy.context.view_layer.update()


def _render_vehicle_instance_ids(
    bpy,
    *,
    vehicle_ids: Sequence[str],
    width: int,
    height: int,
) -> np.ndarray:
    index_by_id = {vehicle_id: index for index, vehicle_id in enumerate(vehicle_ids, start=1)}
    return _render_object_index_values(
        bpy,
        width=width,
        height=height,
        pass_index_for_object=lambda object_: index_by_id.get(str(object_.get("vehicle_id", "")), 0),
    ).astype(np.uint16)


def _render_vegetation_instance_ids(
    bpy,
    *,
    vegetation_ids: Sequence[str],
    width: int,
    height: int,
) -> np.ndarray:
    index_by_id = {vegetation_id: index for index, vegetation_id in enumerate(vegetation_ids, start=1)}
    return _render_object_index_values(
        bpy,
        width=width,
        height=height,
        pass_index_for_object=lambda object_: index_by_id.get(str(object_.get("vegetation_id", "")), 0),
    ).astype(np.uint16)


def _render_combined_occluder_instance_ids(
    bpy,
    *,
    objects: Sequence[OcclusionObject],
    width: int,
    height: int,
) -> np.ndarray:
    by_key = {
        (item.source_type, item.object_id): item.object_index for item in objects
    }

    def pass_index(object_) -> int:
        vehicle_id = str(object_.get("vehicle_id", ""))
        if vehicle_id:
            return by_key.get(("vehicle", vehicle_id), 0)
        vegetation_id = str(object_.get("vegetation_id", ""))
        if vegetation_id:
            return by_key.get(("vegetation", vegetation_id), 0)
        street_object_id = str(object_.get("street_object_id", ""))
        if object_.get("semantic_label") == "street_object" and street_object_id:
            return by_key.get(("street_object", street_object_id), 0)
        return 0

    return _render_object_index_values(
        bpy,
        width=width,
        height=height,
        pass_index_for_object=pass_index,
    ).astype(np.uint16)


def _render_window_instance_ids_with_hidden(
    bpy,
    objects: Sequence[object],
    *,
    width: int,
    height: int,
) -> np.ndarray:
    original = [(object_, bool(object_.hide_render)) for object_ in objects]
    try:
        for object_ in objects:
            object_.hide_render = True
        bpy.context.view_layer.update()
        return _render_object_index_values(
            bpy,
            width=width,
            height=height,
            pass_index_for_object=lambda object_: (
                int(object_.get("instance_id", 0))
                if object_.get("semantic_label") == "window"
                else 0
            ),
        ).astype(np.uint16)
    finally:
        for object_, hidden in original:
            object_.hide_render = hidden
        bpy.context.view_layer.update()


def _render_object_index_values(
    bpy,
    *,
    width: int,
    height: int,
    pass_index_for_object: Callable[[object], int],
) -> np.ndarray:
    """Render raw Blender object pass indices using a caller-provided assignment."""

    import tempfile

    scene = bpy.context.scene
    original_cycles_samples = int(scene.cycles.samples) if hasattr(scene, "cycles") else None
    view_layer = scene.view_layers[0]
    original_object_index_pass = view_layer.use_pass_object_index
    original_pass_indices: list[tuple[object, int]] = []
    try:
        if hasattr(scene, "cycles"):
            scene.cycles.samples = 1
        view_layer.use_pass_object_index = True
        for object_ in scene.objects:
            original_pass_indices.append((object_, int(object_.pass_index)))
            object_.pass_index = int(pass_index_for_object(object_))
        bpy.context.view_layer.update()
        with tempfile.TemporaryDirectory(prefix="facade_semantic_pass_") as temp_dir:
            scene.use_nodes = True
            nodes = scene.node_tree.nodes
            links = scene.node_tree.links
            nodes.clear()
            render_layers = nodes.new("CompositorNodeRLayers")
            output = nodes.new("CompositorNodeOutputFile")
            output.base_path = temp_dir
            output.format.file_format = "OPEN_EXR"
            output.format.color_mode = "RGB"
            output.format.color_depth = "32"
            output.file_slots[0].path = "object_index"
            links.new(render_layers.outputs["IndexOB"], output.inputs[0])
            bpy.ops.render.render(write_still=False)
            candidates = sorted(Path(temp_dir).glob("object_index*.exr"))
            if not candidates:
                raise RuntimeError("Blender did not write an object-index pass")
            image = bpy.data.images.load(str(candidates[0]))
            try:
                pixels = np.asarray(image.pixels[:], dtype=np.float32)
                channels = pixels.size // (width * height)
                if channels < 3:
                    raise RuntimeError("object-index pass has fewer than three channels")
                values = pixels.reshape((height, width, channels))
                ids = np.rint(np.flipud(values[..., 0])).astype(np.int32)
                ids[ids < 0] = 0
                return ids
            finally:
                bpy.data.images.remove(image)
    finally:
        for object_, index in original_pass_indices:
            object_.pass_index = index
        bpy.context.view_layer.update()
        view_layer.use_pass_object_index = original_object_index_pass
        if original_cycles_samples is not None:
            scene.cycles.samples = original_cycles_samples


def _actual_lighting_recipe(bpy) -> dict[str, object]:
    lights = [object_ for object_ in bpy.context.scene.objects if object_.type == "LIGHT"]
    light = next((object_ for object_ in lights if object_.get("facade_light_role") == "primary"), None)
    if light is None:
        light = next((object_ for object_ in lights if object_.get("facade_light_role") is None), None)
    energy = float(light.data.energy) if light is not None else 0.0
    azimuth = float(light.rotation_euler.z * 180.0 / np.pi) if light is not None else 0.0
    elevation = float(light.rotation_euler.x * 180.0 / np.pi) if light is not None else 0.0
    world = bpy.context.scene.world
    world_strength = 1.0
    if world is not None and world.use_nodes and world.node_tree.nodes.get("Background") is not None:
        world_strength = float(world.node_tree.nodes["Background"].inputs["Strength"].default_value)
    recipe: dict[str, object] = {
        "sun_elevation_deg": round(elevation, 4),
        "relative_azimuth_deg": round(azimuth, 4),
        "energy": round(energy, 4),
        "world_strength": round(world_strength, 4),
        "exposure_ev": float(bpy.context.scene.view_settings.exposure),
        "colour_temperature_k": float(bpy.context.scene.get("facade_colour_temperature_k", 6500.0)),
        "intensity_scale": float(bpy.context.scene.get("facade_lighting_intensity_scale", 1.0)),
    }
    fill_light = next((object_ for object_ in lights if object_.get("facade_light_role") == "fill"), None)
    if fill_light is not None:
        recipe["fill_light"] = {
            "enabled": True,
            "type": str(fill_light.data.type),
            "energy": round(float(fill_light.data.energy), 4),
            "size_m": round(float(fill_light.data.size), 4),
            "position_m": [round(float(value), 4) for value in fill_light.location],
            "rotation_deg": [round(float(np.degrees(value)), 4) for value in fill_light.rotation_euler],
        }
    return recipe


def _bounds(corners: object) -> tuple[float, float, float, float, float, float]:
    points = np.asarray(corners, dtype=np.float64)
    x0, y0, z0 = np.min(points, axis=0)
    x1, y1, z1 = np.max(points, axis=0)
    return (float(x0), float(y0), float(z0), float(x1), float(y1), float(z1))


def _darken(rgba: tuple[float, float, float, float], factor: float) -> tuple[float, float, float, float]:
    return (rgba[0] * factor, rgba[1] * factor, rgba[2] * factor, rgba[3])
