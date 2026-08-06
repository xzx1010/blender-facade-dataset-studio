import blenderproc as bproc

bproc.init()

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from facade_synth.contracts import CameraRecipe, UrbanContextSpec
from facade_synth.seed_v31.blender_scene_v3 import (
    _render_object_index_values,
    build_blender_structure_scene,
    render_visible_component_scene_truth,
)
from facade_synth.seed_v31.blenderproc_facade_mvp import (
    prepare_output_dir,
    write_manifest,
    write_sample,
)
from facade_synth.seed_v31.blenderproc_facade_v3 import (
    _projected_floorlines,
    _render_rgb_after_scene_truth,
)
from facade_synth.seed_v31.render_outputs_v3 import build_projected_structure_sample
from facade_synth.seed_v31.structure_scene import sample_structure_scene_spec
from facade_synth.street_furniture import StreetFurnitureGenerator
from facade_synth.street_network import StreetNetworkGenerator
from facade_synth.urban_block import UrbanBlockGenerator
from facade_synth.vegetation_generator import VegetationGenerator
from facade_synth.vehicle_generator import VehicleGenerator


RECIPES = {
    "residential": {
        "structure_variant": "residential_recessed",
        "environment_type": "residential_community_access_road",
        "material_variant": "brick_warm",
        "attachment_density": "high",
        "occlusion_scenario_level": "Level1",
    },
    "office": {
        "structure_variant": "commercial_curtain_wall",
        "environment_type": "urban_secondary_arterial",
        "material_variant": "painted_panel",
        "attachment_density": "low",
        "occlusion_scenario_level": "Level0",
    },
    "commercial": {
        "structure_variant": "commercial_curtain_wall",
        "environment_type": "commercial_frontage_street",
        "material_variant": "brick_warm",
        "attachment_density": "high",
        "occlusion_scenario_level": "Level1",
    },
    "mixed_use": {
        "structure_variant": "podium_mixed_use",
        "environment_type": "building_entrance_plaza",
        "material_variant": "stucco_cool",
        "attachment_density": "medium",
        "occlusion_scenario_level": "Level1",
    },
}


def _forwarded_args() -> list[str] | None:
    if "--" not in sys.argv:
        return None
    forwarded = sys.argv[sys.argv.index("--") + 1 :]
    if len(forwarded) >= 2 and not forwarded[0].startswith("-") and not forwarded[1].startswith("-"):
        return forwarded[2:]
    return forwarded


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--building-use", choices=tuple(RECIPES), required=True)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--height", type=int, default=192)
    parser.add_argument("--render-samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--lighting-intensity-scale", type=float, default=1.35)
    parser.add_argument("--exposure-ev", type=float, default=1.0)
    parser.add_argument("--world-strength", type=float, default=1.18)
    parser.add_argument("--fill-light-scale", type=float, default=1.5)
    parser.add_argument(
        "--view-band",
        choices=("frontal", "light_medium_oblique", "strong_oblique"),
        default="frontal",
    )
    return parser.parse_args(_forwarded_args())


def _camera_recipe(view_band: str = "frontal") -> CameraRecipe:
    view_angle = {
        "frontal": 2.0,
        "light_medium_oblique": 18.0,
        "strong_oblique": 28.0,
    }[view_band]
    return CameraRecipe(
        source="vehicle_mounted",
        vehicle_height=1.8,
        focal_length=42.0,
        pitch=-2.0,
        distance=30.0,
        view_angle=view_angle,
    )


def _urban_context(name: str, recipe: dict, seed: int) -> UrbanContextSpec:
    return UrbanContextSpec(
        environment_type=recipe["environment_type"],
        block_id=f"br13_showcase_{name}_{seed}",
        density=0.55,
        vegetation_density=0.62,
        street_furniture_density=0.68,
        camera_source="vehicle_mounted",
        building_distribution={"adjacent": 0.6, "background": 0.4},
        street_width=22.0,
    )


def _component_preview(mask: np.ndarray) -> Image.Image:
    colours = np.asarray(
        (
            (212, 179, 120),
            (57, 118, 168),
            (239, 221, 175),
            (132, 74, 56),
            (230, 143, 76),
            (238, 207, 78),
            (188, 89, 126),
            (115, 83, 61),
            (34, 38, 43),
        ),
        dtype=np.uint8,
    )
    return Image.fromarray(colours[np.asarray(mask, dtype=np.uint8)], mode="RGB")


def _write_previews(root: Path, sample) -> None:
    preview = root / "preview"
    preview.mkdir(parents=True, exist_ok=True)
    metadata = sample.metadata
    rgb = Image.fromarray(sample.rgb, mode="RGB")
    overlay = rgb.copy()
    draw = ImageDraw.Draw(overlay)
    for boundary in metadata["geometry"]["floorline_boundaries"]:
        for polyline in boundary.get("visible_polylines_px", ()):
            points = [tuple(int(value) for value in point) for point in polyline]
            if len(points) >= 2:
                draw.line(points, fill=(0, 255, 90), width=max(2, rgb.width // 256))
    overlay.save(preview / "facade_000000_visible_polyline_overlay.png")
    _component_preview(
        np.asarray(
            Image.open(root / metadata["labels"]["component_semantic_mask_path"])
        )
    ).save(preview / "facade_000000_component_colour.png")
    heatmap = Image.fromarray(sample.floorline_heatmap, mode="L").convert("RGB")
    heatmap.save(preview / "facade_000000_floorline_heatmap_rgb.png")


def _visible_street_objects() -> dict[str, int]:
    """Measure object pixels in the final camera, independent of facade overlap."""

    import bpy

    vehicle_ids = sorted(
        {
            str(object_.get("vehicle_id"))
            for object_ in bpy.context.scene.objects
            if object_.get("vehicle_id")
        }
    )
    tree_ids = sorted(
        {
            str(object_.get("vegetation_id"))
            for object_ in bpy.context.scene.objects
            if object_.get("vegetation_id") and object_.get("species_type") == "tree"
        }
    )
    visible_ids = vehicle_ids + tree_ids
    index_by_id = {object_id: index for index, object_id in enumerate(visible_ids, start=1)}

    def pass_index(object_) -> int:
        vehicle_id = str(object_.get("vehicle_id", ""))
        if vehicle_id:
            return index_by_id.get(vehicle_id, 0)
        if object_.get("species_type") == "tree":
            return index_by_id.get(str(object_.get("vegetation_id", "")), 0)
        return 0

    instance_mask = _render_object_index_values(
        bpy,
        width=int(bpy.context.scene.render.resolution_x),
        height=int(bpy.context.scene.render.resolution_y),
        pass_index_for_object=pass_index,
    )
    vehicle_pixels = int(sum(np.count_nonzero(instance_mask == index_by_id[item]) for item in vehicle_ids))
    tree_pixels = int(sum(np.count_nonzero(instance_mask == index_by_id[item]) for item in tree_ids))
    return {
        "visible_vehicle_count": sum(
            int(np.count_nonzero(instance_mask == index_by_id[item]) > 0) for item in vehicle_ids
        ),
        "visible_vehicle_pixel_count": vehicle_pixels,
        "visible_tree_count": sum(
            int(np.count_nonzero(instance_mask == index_by_id[item]) > 0) for item in tree_ids
        ),
        "visible_tree_pixel_count": tree_pixels,
    }


def _apply_showcase_lighting(
    *, exposure_ev: float, world_strength: float, fill_light_scale: float
) -> None:
    if not -1.0 <= exposure_ev <= 3.0:
        raise ValueError("exposure_ev must be within -1.0?3.0")
    if not 0.1 <= world_strength <= 3.0:
        raise ValueError("world_strength must be within 0.1?3.0")
    if not 0.5 <= fill_light_scale <= 3.0:
        raise ValueError("fill_light_scale must be within 0.5?3.0")

    import bpy

    scene = bpy.context.scene
    if scene.world is None or not scene.world.use_nodes:
        raise RuntimeError("showcase lighting requires a node-based Blender world")
    background = scene.world.node_tree.nodes.get("Background")
    if background is None:
        raise RuntimeError("showcase lighting requires a World Background node")
    fill_lights = [
        object_
        for object_ in scene.objects
        if object_.type == "LIGHT" and object_.get("facade_light_role") == "fill"
    ]
    if len(fill_lights) != 1:
        raise RuntimeError(
            f"showcase lighting requires exactly one facade fill light; found {len(fill_lights)}"
        )

    scene.view_settings.exposure = float(exposure_ev)
    background.inputs["Strength"].default_value = float(world_strength)
    fill_lights[0].data.energy *= float(fill_light_scale)
    scene["facade_showcase_lighting"] = True
    scene["facade_showcase_exposure_ev"] = float(exposure_ev)
    scene["facade_showcase_world_strength"] = float(world_strength)
    scene["facade_showcase_fill_light_scale"] = float(fill_light_scale)


def main() -> int:
    args = _arguments()
    recipe = RECIPES[args.building_use]
    camera_recipe = _camera_recipe(args.view_band)
    context = _urban_context(args.building_use, recipe, args.seed)
    spec = sample_structure_scene_spec(
        sample_id="facade_000000",
        seed=args.seed,
        width_px=args.width,
        height_px=args.height,
        structure_variant=recipe["structure_variant"],
        building_use=args.building_use,
        view_band=args.view_band,
        lighting_variant="overcast",
        material_variant=recipe["material_variant"],
        attachment_density=recipe["attachment_density"],
        camera_recipe=camera_recipe,
        daylight_profile="controlled_daylight",
        daylight_condition="overcast",
    )
    camera_to_world = np.linalg.inv(
        np.asarray(spec.label_scene_spec.camera_world_to_camera, dtype=np.float64)
    )
    camera_position = tuple(float(value) for value in camera_to_world[:3, 3])
    block = UrbanBlockGenerator(args.seed).generate(
        {
            "width_m": spec.label_scene_spec.width_m,
            "depth_m": spec.label_scene_spec.depth_m,
            "height_m": spec.label_scene_spec.total_height_m,
        },
        context,
        camera_position=camera_position,
    )
    network = StreetNetworkGenerator(args.seed).generate(
        block,
        camera_position,
        camera_recipe.source,
        context.street_width,
        context.environment_type,
    )
    vehicles = VehicleGenerator(args.seed).generate(
        network,
        block,
        camera_position,
        max_vehicles=2,
        preferred_vehicle_types=("sedan", "SUV"),
        preferred_placements=("parking", "lane", "intersection"),
        preferred_target_offset_ratios=(-0.42, 0.42),
        preferred_camera_distance=19.0,
    )
    vegetation = VegetationGenerator(args.seed).generate(
        block,
        network,
        camera_position,
        context.vegetation_density,
    )
    reserved = tuple(item.bbox3d for item in vehicles.vehicles) + tuple(
        item.bbox3d for item in vegetation.instances
    )
    furniture = StreetFurnitureGenerator(args.seed).generate(
        network,
        block,
        camera_position,
        context.street_furniture_density,
        reserved_bboxes=reserved,
    )
    projected = _projected_floorlines(spec, width=args.width, height=args.height)
    build_blender_structure_scene(
        spec,
        width=args.width,
        height=args.height,
        render_samples=args.render_samples,
        lighting_intensity_scale=args.lighting_intensity_scale,
        geometry_profile="detailed_v1",
        attachment_density=recipe["attachment_density"],
        urban_block=block,
        street_network=network,
        vehicle_layout=vehicles,
        vegetation_layout=vegetation,
        street_furniture_layout=furniture,
    )
    _apply_showcase_lighting(
        exposure_ev=args.exposure_ev,
        world_strength=args.world_strength,
        fill_light_scale=args.fill_light_scale,
    )
    truth = render_visible_component_scene_truth(
        width=args.width,
        height=args.height,
        projected_floorlines=projected,
        vehicle_attempt_count=1,
        vegetation_attempt_count=1,
        occlusion_scenario_level=recipe["occlusion_scenario_level"],
        occlusion_scenario_attempt_index=0,
    )
    visible_street_objects = _visible_street_objects()
    rgb = _render_rgb_after_scene_truth(width=args.width, height=args.height)
    sample = build_projected_structure_sample(
        spec,
        width=args.width,
        height=args.height,
        rgb=rgb,
        component_semantic_mask=truth.component_mask,
        scene_truth=truth,
    )
    root = prepare_output_dir(args.output_root / args.building_use)
    write_sample(root, sample)
    component_path = root / sample.metadata["labels"]["component_semantic_mask_path"]
    component_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(truth.component_mask, mode="L").save(component_path)
    write_manifest(root, [sample])
    _write_previews(root, sample)
    summary = {
        "building_use": args.building_use,
        "structure_variant": recipe["structure_variant"],
        "resolution": [args.width, args.height],
        "render_samples": args.render_samples,
        "seed": args.seed,
        "view_band": args.view_band,
        "camera_recipe": camera_recipe.to_dict(),
        "daylight_profile": "controlled_daylight",
        "daylight_condition": "overcast",
        "lighting_intensity_scale": args.lighting_intensity_scale,
        "showcase_lighting": {
            "exposure_ev": args.exposure_ev,
            "world_strength": args.world_strength,
            "fill_light_scale": args.fill_light_scale,
        },
        "requested_occlusion_scenario_level": recipe["occlusion_scenario_level"],
        "occlusion_scenario": truth.occlusion_scenario,
        "vehicle_count": len(vehicles.vehicles),
        "vegetation_count": len(vegetation.instances),
        "tree_count": sum(item.species_type == "tree" for item in vegetation.instances),
        "street_object_count": len(furniture.instances),
        "projection_fallback_count": 0,
        **visible_street_objects,
    }
    (root / "run_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(summary, sort_keys=True))
    return 0


raise SystemExit(main())
