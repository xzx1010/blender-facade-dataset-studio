"""Locally owned V3.1 renderer, invoked only through BlenderProc bootstrap."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from facade_synth.seed_v31.blender_scene import render_current_scene_rgb_array  # noqa: E402
from facade_synth.contracts import CameraRecipe, UrbanContextSpec  # noqa: E402
from facade_synth.urban_block import UrbanBlockGenerator  # noqa: E402
from facade_synth.street_network import StreetNetworkGenerator  # noqa: E402
from facade_synth.vehicle_generator import VehicleGenerator  # noqa: E402
from facade_synth.vegetation_generator import (  # noqa: E402
    VegetationGenerator,
    VegetationLayout,
    VegetationSpec,
)
from facade_synth.street_furniture import (  # noqa: E402
    StreetFurnitureGenerator,
    StreetFurnitureLayout,
    StreetObjectSpec,
)
from facade_synth.vegetation_safety import VegetationSafetyController  # noqa: E402
from facade_synth.seed_v31.blender_scene_v3 import (  # noqa: E402
    SceneTruthRender,
    build_blender_structure_scene,
    render_visible_component_scene_truth,
)
from facade_synth.seed_v31.blenderproc_facade_mvp import (  # noqa: E402
    GeneratedSample,
    prepare_output_dir,
    write_manifest,
    write_sample,
)
from facade_synth.seed_v31.render_outputs_v3 import build_projected_structure_sample  # noqa: E402
from facade_synth.seed_v31.render_outputs import build_projected_sample  # noqa: E402
from facade_synth.seed_v31.facade_geometry import GeometryProfile  # noqa: E402
from facade_synth.seed_v31.structure_scene import (  # noqa: E402
    STRUCTURE_VARIANTS,
    FacadeStructureSpec,
    StructureVariant,
    sample_structure_scene_spec,
)


@dataclass(frozen=True)
class _RenderResult:
    rgb: np.ndarray
    scene_truth: SceneTruthRender
    used_projection_fallback: bool


@dataclass(frozen=True)
class _DatasetGenerationResult:
    samples: list[GeneratedSample]
    rendered_with_blender_count: int
    projection_fallback_count: int


def render_rgb_for_structure_spec(
    spec: FacadeStructureSpec,
    *,
    width: int,
    height: int,
    render_samples: int,
    force_fallback: bool = False,
    occlusion_band: str = "clear",
    lighting_intensity_scale: float = 1.0,
    asset_paths: tuple[str, ...] = (),
    geometry_profile: GeometryProfile = "detailed_v1",
    attachment_density: str = "none",
    camera_recipe: CameraRecipe | None = None,
    daylight_profile: str = "daylight_diverse",
    daylight_condition: str | None = None,
    urban_context: UrbanContextSpec | None = None,
    vehicle_occlusion_target: float | None = None,
    vehicle_max_attempts: int = 12,
    vegetation_max_attempts: int = 12,
    occlusion_scenario_level: str | None = None,
    occlusion_scenario_max_attempts: int = 12,
) -> np.ndarray:
    return _render_rgb_for_structure_spec_with_evidence(
        spec,
        width=width,
        height=height,
        render_samples=render_samples,
        force_fallback=force_fallback,
        occlusion_band=occlusion_band,
        lighting_intensity_scale=lighting_intensity_scale,
        asset_paths=asset_paths,
        geometry_profile=geometry_profile,
        attachment_density=attachment_density,
        camera_recipe=camera_recipe,
        daylight_profile=daylight_profile,
        daylight_condition=daylight_condition,
        urban_context=urban_context,
        vehicle_occlusion_target=vehicle_occlusion_target,
        vehicle_max_attempts=vehicle_max_attempts,
        vegetation_max_attempts=vegetation_max_attempts,
        occlusion_scenario_level=occlusion_scenario_level,
        occlusion_scenario_max_attempts=occlusion_scenario_max_attempts,
    ).rgb


def _render_rgb_for_structure_spec_with_evidence(
    spec: FacadeStructureSpec,
    *,
    width: int,
    height: int,
    render_samples: int,
    force_fallback: bool = False,
    occlusion_band: str = "clear",
    lighting_intensity_scale: float = 1.0,
    asset_paths: tuple[str, ...] = (),
    geometry_profile: GeometryProfile = "detailed_v1",
    attachment_density: str = "none",
    camera_recipe: CameraRecipe | None = None,
    daylight_profile: str = "daylight_diverse",
    daylight_condition: str | None = None,
    urban_context: UrbanContextSpec | None = None,
    vehicle_occlusion_target: float | None = None,
    vehicle_max_attempts: int = 12,
    vegetation_max_attempts: int = 12,
    occlusion_scenario_level: str | None = None,
    occlusion_scenario_max_attempts: int = 12,
) -> _RenderResult:
    if force_fallback:
        raise ValueError("projection fallback is disabled for trainable generation")
    try:
        urban_block = None
        street_network = None
        if urban_context is not None and urban_context.block_id != "legacy_unset":
            camera_to_world = np.linalg.inv(np.asarray(spec.label_scene_spec.camera_world_to_camera, dtype=np.float64))
            camera_position = tuple(float(value) for value in camera_to_world[:3, 3])
            urban_block = UrbanBlockGenerator(spec.seed).generate(
                {
                    "width_m": spec.label_scene_spec.width_m,
                    "depth_m": spec.label_scene_spec.depth_m,
                    "height_m": spec.label_scene_spec.total_height_m,
                },
                urban_context,
                camera_position=camera_position,
            )
            if urban_context.street_width is not None:
                street_network = StreetNetworkGenerator(spec.seed).generate(
                    urban_block,
                    camera_position,
                    spec.label_scene_spec.camera_recipe.source,
                    urban_context.street_width,
                    urban_context.environment_type,
                )
        if vehicle_occlusion_target is not None and street_network is None:
            raise ValueError("vehicle occlusion requires an explicit urban block and street network")
        if vehicle_occlusion_target is not None and occlusion_band != "clear":
            raise ValueError("vehicle occlusion cannot be combined with the abstract foreground occluder")
        use_combined_occlusion = occlusion_scenario_level is not None
        if use_combined_occlusion:
            _validate_combined_occlusion_camera_context(spec, urban_context)
        if use_combined_occlusion and vehicle_occlusion_target is not None:
            raise ValueError(
                "combined occlusion scenarios cannot use the legacy vehicle target"
            )
        if use_combined_occlusion and occlusion_band != "clear":
            raise ValueError(
                "combined occlusion scenarios cannot use the abstract foreground occluder"
            )
        if use_combined_occlusion and street_network is None:
            raise ValueError(
                "combined occlusion scenarios require an explicit urban block and street network"
            )
        if not 1 <= vehicle_max_attempts <= 100:
            raise ValueError("vehicle_max_attempts must be between 1 and 100")
        if not 1 <= vegetation_max_attempts <= 100:
            raise ValueError("vegetation_max_attempts must be between 1 and 100")
        if not 1 <= occlusion_scenario_max_attempts <= 100:
            raise ValueError("occlusion_scenario_max_attempts must be between 1 and 100")
        use_vegetation = (
            urban_context is not None
            and urban_context.vegetation_density > 0.0
        )
        if use_vegetation and street_network is None:
            raise ValueError("vegetation requires an explicit urban block and street network")
        if use_vegetation and occlusion_band != "clear":
            raise ValueError("vegetation cannot be combined with the abstract foreground occluder")

        projected_floorlines = _projected_floorlines(spec, width=width, height=height)
        attempts = max(
            vehicle_max_attempts if vehicle_occlusion_target is not None else 1,
            vegetation_max_attempts if use_vegetation else 1,
            occlusion_scenario_max_attempts if use_combined_occlusion else 1,
        )
        best_result: _RenderResult | None = None
        best_distance = float("inf")
        for attempt_index in range(attempts):
            vehicle_layout = None
            if use_combined_occlusion:
                vehicle_layout, vegetation_layout, street_furniture_layout = (
                    _combined_occlusion_layouts(
                        spec.seed,
                        occlusion_scenario_level,
                        attempt_index,
                        street_network,
                        urban_block,
                        camera_position,
                        urban_context,
                        target_floorline_height=spec.label_scene_spec.floors[0].floor_top,
                    )
                )
            elif vehicle_occlusion_target is not None:
                vehicle_layout = VehicleGenerator(spec.seed).generate(
                    street_network,
                    urban_block,
                    camera_position,
                    attempt_index=attempt_index,
                    max_vehicles=_vehicle_count_for_attempt(
                        vehicle_occlusion_target, attempt_index
                    ),
                    preferred_vehicle_types=_vehicle_type_priority(
                        vehicle_occlusion_target, attempt_index
                    ),
                    preferred_placements=("lane", "parking", "intersection"),
                    preferred_target_offset_ratios=_vehicle_target_offsets(
                        vehicle_occlusion_target, attempt_index
                    ),
                    preferred_camera_distance=_vehicle_camera_distance(
                        vehicle_occlusion_target, attempt_index
                    ),
                )
                vegetation_layout = None
                street_furniture_layout = None
            else:
                vegetation_layout = None
                street_furniture_layout = None
            if use_vegetation and not use_combined_occlusion:
                vegetation_layout = VegetationGenerator(spec.seed).generate(
                    urban_block,
                    street_network,
                    camera_position,
                    urban_context.vegetation_density,
                    attempt_index=attempt_index,
                )
            build_blender_structure_scene(
                spec,
                width=width,
                height=height,
                render_samples=render_samples,
                occlusion_band=occlusion_band,
                lighting_intensity_scale=lighting_intensity_scale,
                asset_paths=asset_paths,
                geometry_profile=geometry_profile,
                attachment_density=attachment_density,
                urban_block=urban_block,
                street_network=street_network,
                vehicle_layout=vehicle_layout,
                vegetation_layout=vegetation_layout,
                street_furniture_layout=street_furniture_layout,
            )
            truth = render_visible_component_scene_truth(
                width=width,
                height=height,
                projected_floorlines=(
                    projected_floorlines
                    if vehicle_layout is not None or vegetation_layout is not None
                    or street_furniture_layout is not None
                    else None
                ),
                vehicle_occlusion_target=vehicle_occlusion_target,
                vehicle_attempt_count=attempt_index + 1,
                vegetation_attempt_count=attempt_index + 1,
                occlusion_scenario_level=occlusion_scenario_level,
                occlusion_scenario_attempt_index=attempt_index,
            )
            if use_combined_occlusion:
                scenario = truth.occlusion_scenario or {"status": "failed"}
                distance = _occlusion_scenario_distance(
                    occlusion_scenario_level, scenario
                ) + _vegetation_safety_distance(
                    truth.vegetation_safety or {}
                )
                if distance < best_distance:
                    best_distance = distance
                    best_result = _RenderResult(
                        rgb=np.zeros((height, width, 3), dtype=np.uint8),
                        scene_truth=truth,
                        used_projection_fallback=False,
                    )
                if (
                    scenario.get("status") == "passed"
                    and (truth.vegetation_safety or {}).get("status") == "passed"
                ):
                    return _RenderResult(
                        rgb=_render_rgb_after_scene_truth(width=width, height=height),
                        scene_truth=truth,
                        used_projection_fallback=False,
                    )
                continue
            if vehicle_occlusion_target is None and not use_vegetation:
                return _RenderResult(
                    rgb=render_current_scene_rgb_array(width=width, height=height),
                    scene_truth=truth,
                    used_projection_fallback=False,
                )
            if vehicle_occlusion_target is not None:
                truth = _apply_vehicle_attempt_contract(truth, vehicle_occlusion_target)
            vehicle_assessment = truth.vehicle_occlusion or {"status": "passed"}
            vegetation_assessment = truth.vegetation_safety or {"status": "passed"}
            vehicle_distance = (
                abs(
                    float(vehicle_assessment.get("achieved_floorline_occlusion_ratio", 0.0))
                    - float(vehicle_occlusion_target)
                )
                if vehicle_occlusion_target is not None
                else 0.0
            )
            vegetation_distance = _vegetation_safety_distance(vegetation_assessment)
            distance = vehicle_distance + vegetation_distance
            if distance < best_distance:
                best_distance = distance
                best_result = _RenderResult(
                    rgb=np.zeros((height, width, 3), dtype=np.uint8),
                    scene_truth=truth,
                    used_projection_fallback=False,
                )
            if (
                vehicle_assessment.get("status") == "passed"
                and vegetation_assessment.get("status") == "passed"
            ):
                return _RenderResult(
                    rgb=_render_rgb_after_scene_truth(width=width, height=height),
                    scene_truth=truth,
                    used_projection_fallback=False,
                )
        if best_result is None:
            raise RuntimeError("environment occlusion search produced no render attempts")
        if use_combined_occlusion:
            selected_attempt = int(
                (best_result.scene_truth.occlusion_scenario or {}).get(
                    "attempt_index", 0
                )
            )
            vehicle_layout, vegetation_layout, street_furniture_layout = (
                _combined_occlusion_layouts(
                    spec.seed,
                    occlusion_scenario_level,
                    selected_attempt,
                    street_network,
                    urban_block,
                    camera_position,
                    urban_context,
                    target_floorline_height=spec.label_scene_spec.floors[0].floor_top,
                )
            )
            build_blender_structure_scene(
                spec,
                width=width,
                height=height,
                render_samples=render_samples,
                occlusion_band="clear",
                lighting_intensity_scale=lighting_intensity_scale,
                asset_paths=asset_paths,
                geometry_profile=geometry_profile,
                attachment_density=attachment_density,
                urban_block=urban_block,
                street_network=street_network,
                vehicle_layout=vehicle_layout,
                vegetation_layout=vegetation_layout,
                street_furniture_layout=street_furniture_layout,
            )
            final_truth = render_visible_component_scene_truth(
                width=width,
                height=height,
                projected_floorlines=projected_floorlines,
                vehicle_attempt_count=selected_attempt + 1,
                vegetation_attempt_count=selected_attempt + 1,
                occlusion_scenario_level=occlusion_scenario_level,
                occlusion_scenario_attempt_index=selected_attempt,
            )
            diagnostic = dict(final_truth.occlusion_scenario or {})
            diagnostic["status"] = "failed"
            diagnostic["sample_kind"] = "diagnostic"
            diagnostic["failure_reasons"] = list(
                dict.fromkeys(
                    (*diagnostic.get("failure_reasons", []), "maximum_attempts_exhausted")
                )
            )
            final_truth = replace(final_truth, occlusion_scenario=diagnostic)
            return _RenderResult(
                rgb=_render_rgb_after_scene_truth(width=width, height=height),
                scene_truth=final_truth,
                used_projection_fallback=False,
            )
        selected_attempt = _selected_attempt(best_result.scene_truth)
        vehicle_diagnostic = None
        if vehicle_occlusion_target is not None:
            controller = OcclusionController(vehicle_occlusion_target, max_attempts=attempts)
            assessment = best_result.scene_truth.vehicle_occlusion or {}
            vehicle_diagnostic = dict(assessment)
            vehicle_diagnostic["status"] = "failed"
            vehicle_diagnostic["sample_kind"] = "diagnostic"
            vehicle_diagnostic["attempt_count"] = attempts
            vehicle_diagnostic["failure_reasons"] = list(
                dict.fromkeys((*vehicle_diagnostic.get("failure_reasons", []), "maximum_attempts_exhausted"))
            )
        vegetation_diagnostic = None
        if use_vegetation:
            vegetation_diagnostic = dict(best_result.scene_truth.vegetation_safety or {})
            if vegetation_diagnostic.get("status") != "passed":
                vegetation_diagnostic["status"] = "failed"
                vegetation_diagnostic["sample_kind"] = "diagnostic"
                vegetation_diagnostic["attempt_count"] = attempts
                vegetation_diagnostic["failure_reasons"] = list(
                    dict.fromkeys((*vegetation_diagnostic.get("failure_reasons", []), "maximum_attempts_exhausted"))
                )
        # Rebuild the selected deterministic attempt so RGB and all label passes
        # come from the same scene; failed output remains diagnostic-only.
        vehicle_layout = None
        if vehicle_occlusion_target is not None:
            vehicle_layout = VehicleGenerator(spec.seed).generate(
                street_network,
                urban_block,
                camera_position,
                attempt_index=selected_attempt,
                max_vehicles=_vehicle_count_for_attempt(vehicle_occlusion_target, selected_attempt),
                preferred_vehicle_types=_vehicle_type_priority(
                    vehicle_occlusion_target, selected_attempt
                ),
                preferred_placements=("lane", "parking", "intersection"),
                preferred_target_offset_ratios=_vehicle_target_offsets(
                    vehicle_occlusion_target, selected_attempt
                ),
                preferred_camera_distance=_vehicle_camera_distance(
                    vehicle_occlusion_target, selected_attempt
                ),
            )
        vegetation_layout = None
        if use_vegetation:
            vegetation_layout = VegetationGenerator(spec.seed).generate(
                urban_block,
                street_network,
                camera_position,
                urban_context.vegetation_density,
                attempt_index=selected_attempt,
            )
        build_blender_structure_scene(
            spec,
            width=width,
            height=height,
            render_samples=render_samples,
            occlusion_band="clear",
            lighting_intensity_scale=lighting_intensity_scale,
            asset_paths=asset_paths,
            geometry_profile=geometry_profile,
            attachment_density=attachment_density,
            urban_block=urban_block,
            street_network=street_network,
            vehicle_layout=vehicle_layout,
            vegetation_layout=vegetation_layout,
        )
        final_truth = render_visible_component_scene_truth(
            width=width,
            height=height,
            projected_floorlines=projected_floorlines,
            vehicle_occlusion_target=vehicle_occlusion_target,
            vehicle_attempt_count=selected_attempt + 1,
            vegetation_attempt_count=selected_attempt + 1,
        )
        final_truth = replace(
            final_truth,
            vehicle_occlusion=(vehicle_diagnostic or final_truth.vehicle_occlusion),
            vegetation_safety=(vegetation_diagnostic or final_truth.vegetation_safety),
        )
        return _RenderResult(
            rgb=_render_rgb_after_scene_truth(width=width, height=height),
            scene_truth=final_truth,
            used_projection_fallback=False,
        )
    except ModuleNotFoundError as exc:
        if exc.name == "bpy":
            raise RuntimeError("BlenderProc Blender runtime is required for trainable generation") from exc
        raise


def generate_dataset_v3(
    *,
    output_dir: Path | str,
    count: int,
    width: int,
    height: int,
    seed: int,
    structure_variants: list[str] | None = None,
    render_samples: int = 64,
    force_fallback: bool = False,
    view_band: str | None = None,
    lighting_variant: str | None = None,
    material_variant: str | None = None,
    building_use: str | None = None,
    occlusion_band: str = "clear",
    lighting_intensity_scale: float = 1.0,
    asset_paths: tuple[str, ...] = (),
    geometry_profile: GeometryProfile = "detailed_v1",
    attachment_density: str = "none",
    camera_recipe: CameraRecipe | None = None,
    daylight_profile: str = "daylight_diverse",
    daylight_condition: str | None = None,
    urban_context: UrbanContextSpec | None = None,
    vehicle_occlusion_target: float | None = None,
    vehicle_max_attempts: int = 12,
    vegetation_max_attempts: int = 12,
    occlusion_scenario_level: str | None = None,
    occlusion_scenario_max_attempts: int = 12,
) -> list[GeneratedSample]:
    return _generate_dataset_v3_with_evidence(
        output_dir=output_dir,
        count=count,
        width=width,
        height=height,
        seed=seed,
        structure_variants=structure_variants,
        render_samples=render_samples,
        force_fallback=force_fallback,
        view_band=view_band,
        lighting_variant=lighting_variant,
        material_variant=material_variant,
        building_use=building_use,
        occlusion_band=occlusion_band,
        lighting_intensity_scale=lighting_intensity_scale,
        asset_paths=asset_paths,
        geometry_profile=geometry_profile,
        attachment_density=attachment_density,
        camera_recipe=camera_recipe,
        daylight_profile=daylight_profile,
        daylight_condition=daylight_condition,
        urban_context=urban_context,
        vehicle_occlusion_target=vehicle_occlusion_target,
        vehicle_max_attempts=vehicle_max_attempts,
        vegetation_max_attempts=vegetation_max_attempts,
        occlusion_scenario_level=occlusion_scenario_level,
        occlusion_scenario_max_attempts=occlusion_scenario_max_attempts,
    ).samples


def _generate_dataset_v3_with_evidence(
    *,
    output_dir: Path | str,
    count: int,
    width: int,
    height: int,
    seed: int,
    structure_variants: list[str] | None = None,
    render_samples: int = 64,
    force_fallback: bool = False,
    view_band: str | None = None,
    lighting_variant: str | None = None,
    material_variant: str | None = None,
    building_use: str | None = None,
    occlusion_band: str = "clear",
    lighting_intensity_scale: float = 1.0,
    asset_paths: tuple[str, ...] = (),
    geometry_profile: GeometryProfile = "detailed_v1",
    attachment_density: str = "none",
    camera_recipe: CameraRecipe | None = None,
    daylight_profile: str = "daylight_diverse",
    daylight_condition: str | None = None,
    urban_context: UrbanContextSpec | None = None,
    vehicle_occlusion_target: float | None = None,
    vehicle_max_attempts: int = 12,
    vegetation_max_attempts: int = 12,
    occlusion_scenario_level: str | None = None,
    occlusion_scenario_max_attempts: int = 12,
) -> _DatasetGenerationResult:
    if count < 0:
        raise ValueError("count must be non-negative")
    if width < 32 or height < 32:
        raise ValueError("width and height must be at least 32 pixels")
    if render_samples < 1:
        raise ValueError("render_samples must be positive")
    if not 0.1 <= lighting_intensity_scale <= 4.0:
        raise ValueError("lighting_intensity_scale must be within 0.1?4.0")

    if geometry_profile not in {"legacy_v3", "detailed_v1"}:
        raise ValueError("geometry_profile must be legacy_v3 or detailed_v1")

    selected_variants = _normalize_structure_variants(structure_variants)
    root = prepare_output_dir(output_dir)
    samples: list[GeneratedSample] = []
    projection_fallback_count = 0
    for index in range(count):
        sample_id = f"facade_{index:06d}"
        structure_variant = (
            selected_variants[index % len(selected_variants)]
            if selected_variants is not None
            else None
        )
        spec = sample_structure_scene_spec(
            sample_id=sample_id,
            seed=seed + index,
            structure_variant=structure_variant,
            width_px=width,
            height_px=height,
            view_band=view_band,
            lighting_variant=lighting_variant,
            material_variant=material_variant,
            building_use=building_use,
            attachment_density=attachment_density,
            camera_recipe=camera_recipe,
            daylight_profile=daylight_profile,
            daylight_condition=daylight_condition,
        )
        render_result = _render_rgb_for_structure_spec_with_evidence(
            spec,
            width=width,
            height=height,
            render_samples=render_samples,
            force_fallback=force_fallback,
            occlusion_band=occlusion_band,
            lighting_intensity_scale=lighting_intensity_scale,
            asset_paths=asset_paths,
            geometry_profile=geometry_profile,
            attachment_density=attachment_density,
            camera_recipe=camera_recipe,
            daylight_profile=daylight_profile,
            daylight_condition=daylight_condition,
            urban_context=urban_context,
            vehicle_occlusion_target=vehicle_occlusion_target,
            vehicle_max_attempts=vehicle_max_attempts,
            vegetation_max_attempts=vegetation_max_attempts,
            occlusion_scenario_level=occlusion_scenario_level,
            occlusion_scenario_max_attempts=occlusion_scenario_max_attempts,
        )
        if render_result.used_projection_fallback:
            projection_fallback_count += 1
        sample = build_projected_structure_sample(
            spec,
            width=width,
            height=height,
            rgb=render_result.rgb,
            component_semantic_mask=render_result.scene_truth.component_mask,
            scene_truth=render_result.scene_truth,
            asset_fingerprints=tuple(_asset_fingerprint_for_metadata(Path(path)) for path in asset_paths),
        )
        write_sample(root, sample)
        component_path = root / sample.metadata["labels"]["component_semantic_mask_path"]
        component_path.parent.mkdir(parents=True, exist_ok=True)
        from PIL import Image

        Image.fromarray(render_result.scene_truth.component_mask, mode="L").save(component_path)
        samples.append(sample)

    write_manifest(root, samples)
    return _DatasetGenerationResult(
        samples=samples,
        rendered_with_blender_count=len(samples) - projection_fallback_count,
        projection_fallback_count=projection_fallback_count,
    )


def _parse_structure_variants(value: str | None) -> list[str] | None:
    if value is None or not value.strip():
        return None
    variants = [item.strip() for item in value.split(",") if item.strip()]
    normalized = _normalize_structure_variants(variants)
    return list(normalized) if normalized is not None else None


def _script_args(argv: list[str] | None) -> list[str] | None:
    if argv is not None:
        return argv
    if "--" not in sys.argv:
        return None

    separator_index = sys.argv.index("--")
    forwarded = sys.argv[separator_index + 1 :]
    if len(forwarded) >= 2 and not forwarded[0].startswith("-") and not forwarded[1].startswith("-"):
        return forwarded[2:]
    return forwarded


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the synthetic facade V3 structure dataset.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--width", type=int, default=768)
    parser.add_argument("--height", type=int, default=576)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--structure-variants")
    parser.add_argument("--render-samples", type=int, default=64)
    parser.add_argument("--force-fallback", action="store_true")
    parser.add_argument(
        "--view-band",
        choices=(
            "frontal",
            "light_medium_oblique",
            "strong_oblique",
            "high_oblique_overhead",
        ),
    )
    parser.add_argument("--lighting-variant", choices=("overcast", "morning_side", "late_afternoon", "soft_front"))
    parser.add_argument("--material-variant", choices=("concrete_light", "brick_warm", "stucco_cool", "painted_panel"))
    parser.add_argument("--building-use", choices=("residential", "office", "commercial", "mixed_use"))
    parser.add_argument("--occlusion-band", choices=("clear", "light_0_15", "moderate_15_30"), default="clear")
    parser.add_argument("--lighting-intensity-scale", type=float, default=1.0)
    parser.add_argument("--asset-path", action="append", default=[])
    parser.add_argument("--geometry-profile", choices=("legacy_v3", "detailed_v1"), default="detailed_v1")
    parser.add_argument("--attachment-density", choices=("none", "low", "medium", "high"), default="none")
    parser.add_argument("--camera-recipe-json", default="{}")
    parser.add_argument("--daylight-profile", choices=("daylight_diverse", "controlled_daylight"), default="daylight_diverse")
    parser.add_argument("--daylight-condition", choices=("clear", "overcast", "warm_low_angle", "backlit"))
    parser.add_argument("--urban-context-json", default="{}")
    parser.add_argument("--vehicle-occlusion-target", type=float, choices=(0.0, 0.1, 0.3, 0.5))
    parser.add_argument("--vehicle-max-attempts", type=int, default=12)
    parser.add_argument("--vegetation-max-attempts", type=int, default=12)
    parser.add_argument(
        "--occlusion-scenario-level",
        choices=("Level0", "Level1", "Level2", "Level3"),
    )
    parser.add_argument("--occlusion-scenario-max-attempts", type=int, default=12)
    args = parser.parse_args(_script_args(argv))

    try:
        structure_variants = _parse_structure_variants(args.structure_variants)
        camera_recipe = CameraRecipe.from_dict(json.loads(args.camera_recipe_json))
        urban_context = UrbanContextSpec.from_dict(json.loads(args.urban_context_json))
        generation_result = _generate_dataset_v3_with_evidence(
            output_dir=args.output_dir,
            count=args.count,
            width=args.width,
            height=args.height,
            seed=args.seed,
            structure_variants=structure_variants,
            render_samples=args.render_samples,
            force_fallback=args.force_fallback,
            view_band=args.view_band,
            lighting_variant=args.lighting_variant,
            material_variant=args.material_variant,
            building_use=args.building_use,
            occlusion_band=args.occlusion_band,
            lighting_intensity_scale=args.lighting_intensity_scale,
            asset_paths=tuple(args.asset_path),
            geometry_profile=args.geometry_profile,
            attachment_density=args.attachment_density,
            camera_recipe=camera_recipe,
            daylight_profile=args.daylight_profile,
            daylight_condition=args.daylight_condition,
            urban_context=urban_context,
            vehicle_occlusion_target=args.vehicle_occlusion_target,
            vehicle_max_attempts=args.vehicle_max_attempts,
            vegetation_max_attempts=args.vegetation_max_attempts,
            occlusion_scenario_level=args.occlusion_scenario_level,
            occlusion_scenario_max_attempts=args.occlusion_scenario_max_attempts,
        )
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    samples = generation_result.samples
    generated_variants = sorted(
        {sample.metadata["generation_params"]["structure_variant"] for sample in samples}
    )
    if generation_result.projection_fallback_count:
        raise RuntimeError("projection fallback output is not publishable")
    render_backend = "blenderproc_blender"
    summary = {
        "output_dir": str(args.output_dir),
        "sample_count": len(samples),
        "seed": args.seed,
        "structure_variants": generated_variants,
        "force_fallback": args.force_fallback,
        "render_backend": render_backend,
        "rendered_with_blender_count": generation_result.rendered_with_blender_count,
        "projection_fallback_count": generation_result.projection_fallback_count,
        "used_projection_fallback": generation_result.projection_fallback_count > 0,
        "occlusion_band": args.occlusion_band,
        "asset_count": len(args.asset_path),
        "geometry_profile": args.geometry_profile,
        "attachment_density": args.attachment_density,
        "camera_recipe": camera_recipe.to_dict(),
        "daylight_profile": args.daylight_profile,
        "daylight_condition": args.daylight_condition,
        "vehicle_occlusion_target": args.vehicle_occlusion_target,
        "vehicle_max_attempts": args.vehicle_max_attempts,
        "vegetation_density": urban_context.vegetation_density,
        "vegetation_max_attempts": args.vegetation_max_attempts,
        "street_furniture_density": urban_context.street_furniture_density,
        "occlusion_scenario_level": args.occlusion_scenario_level,
        "occlusion_scenario_max_attempts": args.occlusion_scenario_max_attempts,
    }
    (args.output_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(summary, sort_keys=True))
    return 0


def _projected_floorlines(
    spec: FacadeStructureSpec,
    *,
    width: int,
    height: int,
) -> tuple[tuple[tuple[int, int], ...], ...]:
    metadata = build_projected_sample(
        spec.label_scene_spec, width=width, height=height
    ).metadata
    return tuple(
        tuple((int(point[0]), int(point[1])) for point in boundary["projected_polyline_px"])
        for boundary in metadata["geometry"]["floorline_boundaries"]
    )


def _vehicle_count_for_attempt(target: float, attempt_index: int) -> int:
    schedules = {
        0.0: (0,),
        0.1: (1, 1, 1, 2, 2, 3),
        0.3: (1, 1, 1, 2, 2, 3),
        0.5: (6, 8, 10, 12, 14, 16),
    }
    for supported, schedule in schedules.items():
        if abs(float(target) - supported) <= 1e-9:
            return schedule[attempt_index % len(schedule)]
    raise ValueError("vehicle occlusion target must be one of 0.0, 0.1, 0.3, 0.5")


def _combined_occlusion_layouts(
    seed: int,
    level: str,
    attempt_index: int,
    street_network,
    urban_block,
    camera_position: tuple[float, float, float],
    urban_context: UrbanContextSpec,
    *,
    target_floorline_height: float | None = None,
):
    if level not in {"Level0", "Level1", "Level2", "Level3"}:
        raise ValueError("occlusion_scenario_level must be Level0, Level1, Level2, or Level3")
    active_sets = {
        "Level0": ((),),
        "Level1": (("street_object",), ("vehicle",), ("vegetation",)),
        "Level2": (
            ("vehicle",),
            ("vehicle",),
            ("vehicle",),
            ("vehicle",),
        ),
        "Level3": (("vehicle", "vegetation", "street_object"),),
    }
    active = active_sets[level][attempt_index % len(active_sets[level])]
    if level == "Level1":
        density_scale = (0.20, 0.28, 0.36, 0.44)[attempt_index % 4]
        max_vehicles = 1
        target_offsets = (0.0,)
        vehicle_types = ("truck", "SUV", "sedan", "bus")
        preferred_camera_distance = 11.0
    elif level == "Level2":
        density_scale = (0.35, 0.48, 0.62, 0.75)[attempt_index % 4]
        max_vehicles = 2
        target_offsets = (
            (-0.22, 0.22),
            (-0.18, 0.18),
            (-0.26, 0.26),
            (-0.14, 0.14),
        )[attempt_index % 4]
        vehicle_types = ("bus", "truck", "SUV", "sedan")
        preferred_camera_distance = 11.0
    elif level == "Level3":
        density_scale = (0.52, 0.62, 0.72, 0.82)[attempt_index % 4]
        max_vehicles = 1
        target_offsets = (0.0,)
        vehicle_types = ("bus", "truck", "SUV", "sedan")
        preferred_camera_distance = 11.0
    else:
        density_scale = 0.0
        max_vehicles = 0
        target_offsets = (0.0,)
        vehicle_types = ("sedan", "SUV", "truck", "bus")
        preferred_camera_distance = 11.0

    vehicle_layout = VehicleGenerator(seed).generate(
        street_network,
        urban_block,
        camera_position,
        attempt_index=attempt_index,
        max_vehicles=max_vehicles if "vehicle" in active else 0,
        preferred_vehicle_types=vehicle_types,
        preferred_placements=("lane", "parking", "intersection"),
        preferred_target_offset_ratios=target_offsets,
        preferred_camera_distance=preferred_camera_distance,
    )
    vegetation_density = (
        min(1.0, max(0.05, urban_context.vegetation_density * density_scale))
        if "vegetation" in active
        else 0.0
    )
    vegetation_layout = VegetationGenerator(seed).generate(
        urban_block,
        street_network,
        camera_position,
        vegetation_density,
        attempt_index=attempt_index,
    )
    if "vegetation" in active:
        vegetation_layout = _calibrate_combined_vegetation(
            vegetation_layout,
            street_network,
            urban_block,
            target_offset_ratio=-0.42,
        )
    reserved = tuple(vehicle.bbox3d for vehicle in vehicle_layout.vehicles) + tuple(
        item.bbox3d for item in vegetation_layout.instances
    )
    furniture_density = (
        min(1.0, max(0.05, urban_context.street_furniture_density * density_scale))
        if "street_object" in active
        else 0.0
    )
    street_furniture_layout = StreetFurnitureGenerator(seed).generate(
        street_network,
        urban_block,
        camera_position,
        furniture_density,
        attempt_index=attempt_index,
        reserved_bboxes=reserved,
    )
    if "street_object" in active:
        street_furniture_layout = _calibrate_combined_street_furniture(
            street_furniture_layout,
            street_network,
            urban_block,
            target_offset_ratio=0.0 if level == "Level1" else 0.32,
            object_type="sign",
            scenario_only=level == "Level1",
            target_floorline_height=(
                target_floorline_height if level == "Level1" else None
            ),
            scenario_tag="level1" if level == "Level1" else "default",
        )
    return vehicle_layout, vegetation_layout, street_furniture_layout


def _validate_combined_occlusion_camera_context(
    spec: FacadeStructureSpec,
    urban_context: UrbanContextSpec | None,
) -> None:
    if urban_context is None:
        return
    context_source = urban_context.camera_source
    recipe_source = spec.label_scene_spec.camera_recipe.source
    if context_source != "unspecified" and recipe_source != context_source:
        raise ValueError(
            "combined occlusion camera source must match the sampled CameraRecipe"
        )


def _calibrate_combined_vegetation(
    layout: VegetationLayout,
    street_network,
    urban_block,
    *,
    target_offset_ratio: float,
) -> VegetationLayout:
    """Add one compact street tree to a deterministic BR-13 sight corridor."""

    sidewalk = next(
        (item for item in street_network.sidewalks if item.side == "building_side"),
        None,
    )
    if sidewalk is None or not layout.instances:
        return layout
    target = next(
        item
        for item in urban_block.buildings
        if item.building_id == urban_block.target_building_id
    )
    xs = [float(point[0]) for point in sidewalk.polygon]
    ys = [float(point[1]) for point in sidewalk.polygon]
    scale = 0.75
    height = 4.60
    footprint = 3.20 * scale
    half = footprint / 2.0
    desired_x = target.position[0] + target_offset_ratio * target.footprint[0]
    position = (
        min(max(desired_x, min(xs) + half), max(xs) - half),
        (min(ys) + max(ys)) / 2.0,
        0.0,
    )
    bbox = (
        position[0] - half,
        position[1] - half,
        0.0,
        position[0] + half,
        position[1] + half,
        height,
    )
    road_clear = all(
        not _bbox_overlaps_road(bbox, road) for road in street_network.road_segments
    )
    building_clear = all(
        not _bbox_overlaps_building(bbox, building)
        for building in urban_block.buildings
    )
    if not road_clear or not building_clear:
        return layout
    tree = VegetationSpec(
        vegetation_id=f"{layout.layout_id}_scenario_tree",
        species_type="tree",
        position=position,
        scale=scale,
        height=height,
        distance_to_target=round(math.dist(position, target.position), 6),
        placement_zone="building_side_green_strip",
        bbox3d=bbox,
    )
    remaining = tuple(
        item
        for item in layout.instances
        if not _bbox_overlap_3d(tree.bbox3d, item.bbox3d, gap=0.35)
    )
    return replace(layout, instances=(tree, *remaining))


def _calibrate_combined_street_furniture(
    layout: StreetFurnitureLayout,
    street_network,
    urban_block,
    *,
    target_offset_ratio: float,
    object_type: str = "sign",
    scenario_only: bool = False,
    target_floorline_height: float | None = None,
    scenario_tag: str = "default",
) -> StreetFurnitureLayout:
    """Add one traceable facility that intersects a controlled floorline band."""

    if object_type not in {"lamp", "sign"}:
        raise ValueError("combined street furniture must be a lamp or sign")
    if not isinstance(scenario_tag, str) or not scenario_tag.strip():
        raise ValueError("scenario_tag must be a non-empty string")

    sidewalk = next(
        (item for item in street_network.sidewalks if item.side == "building_side"),
        None,
    )
    if sidewalk is None:
        return layout
    target = next(
        item
        for item in urban_block.buildings
        if item.building_id == urban_block.target_building_id
    )
    xs = [float(point[0]) for point in sidewalk.polygon]
    ys = [float(point[1]) for point in sidewalk.polygon]
    if target_floorline_height is not None:
        if not math.isfinite(float(target_floorline_height)) or target_floorline_height <= 0.0:
            raise ValueError("target_floorline_height must be a positive finite number")
        scenario_height = min(8.50, max(2.40, float(target_floorline_height) / 0.80))
    else:
        scenario_height = 8.50 if object_type == "lamp" else 3.20
    scenario_width = 2.40 if target_floorline_height is not None else 0.80
    dimensions = (
        (0.82, 0.46, scenario_height)
        if object_type == "lamp"
        else (scenario_width, 0.24, scenario_height)
    )
    desired_x = target.position[0] + target_offset_ratio * target.footprint[0]
    position = (
        min(max(desired_x, min(xs) + dimensions[0] / 2.0), max(xs) - dimensions[0] / 2.0),
        (min(ys) + max(ys)) / 2.0,
        0.0,
    )
    bbox = (
        position[0] - dimensions[0] / 2.0,
        position[1] - dimensions[1] / 2.0,
        0.0,
        position[0] + dimensions[0] / 2.0,
        position[1] + dimensions[1] / 2.0,
        dimensions[2],
    )
    scenario_object = StreetObjectSpec(
        street_object_id=(
            f"{layout.layout_id}_scenario_{object_type}"
            if scenario_tag == "default"
            else f"{layout.layout_id}_scenario_{scenario_tag}_{object_type}"
        ),
        object_type=object_type,
        position=position,
        rotation=0.0,
        dimensions=dimensions,
        bbox3d=bbox,
        host_surface_id=sidewalk.sidewalk_id,
        placement_zone="building_side_sidewalk",
        distance_to_target=round(math.dist(position, target.position), 6),
        material_id="metal_v1" if object_type == "lamp" else "aluminum_panel_v1",
    )
    remaining = tuple(
        item
        for item in layout.instances
        if not _bbox_overlap_3d(scenario_object.bbox3d, item.bbox3d, gap=0.30)
    )
    return replace(
        layout,
        instances=(scenario_object,) if scenario_only else (scenario_object, *remaining),
    )


def _bbox_overlap_3d(first, second, *, gap: float) -> bool:
    return (
        first[0] < second[3] + gap
        and first[3] > second[0] - gap
        and first[1] < second[4] + gap
        and first[4] > second[1] - gap
        and first[2] < second[5] + gap
        and first[5] > second[2] - gap
    )


def _bbox_overlaps_road(bbox, road) -> bool:
    (x0, y0), (x1, y1) = road.centerline
    half = road.width / 2.0
    bounds = (
        (min(x0, x1), y0 - half, max(x0, x1), y0 + half)
        if math.isclose(y0, y1, abs_tol=1e-9)
        else (x0 - half, min(y0, y1), x0 + half, max(y0, y1))
    )
    return (
        bbox[0] < bounds[2]
        and bbox[3] > bounds[0]
        and bbox[1] < bounds[3]
        and bbox[4] > bounds[1]
    )


def _bbox_overlaps_building(bbox, building) -> bool:
    building_bbox = (
        building.position[0] - building.footprint[0] / 2.0,
        building.position[1] - building.footprint[1] / 2.0,
        0.0,
        building.position[0] + building.footprint[0] / 2.0,
        building.position[1] + building.footprint[1] / 2.0,
        building.height,
    )
    return _bbox_overlap_3d(bbox, building_bbox, gap=0.0)


def _occlusion_scenario_distance(level: str, scenario: dict[str, object]) -> float:
    target = {"Level0": 0.0, "Level1": 0.08, "Level2": 0.22, "Level3": 0.22}[level]
    ratio = float(scenario.get("combined_floorline_occlusion_ratio", 0.0))
    source_penalty = 0.0
    active = set(cast(list[str], scenario.get("active_source_types", [])))
    if level == "Level0":
        source_penalty = float(bool(active))
    elif level == "Level1":
        source_penalty = 1.0 if not active else 0.0
    elif level == "Level2":
        source_penalty = 1.0 if not 1 <= len(active) <= 2 else 0.0
    else:
        source_penalty = 1.0 if active != {"vehicle", "vegetation", "street_object"} else 0.0
    limit_penalty = max(0.0, ratio - 0.30) * 10.0
    return abs(ratio - target) + source_penalty + limit_penalty


def _vehicle_type_priority(target: float, attempt_index: int) -> tuple[str, ...]:
    if abs(float(target)) <= 1e-9:
        return ("sedan", "SUV", "truck", "bus")
    if abs(float(target) - 0.1) <= 1e-9:
        variants = (
            ("truck", "SUV", "sedan", "bus"),
            ("truck", "sedan", "SUV", "bus"),
            ("truck", "SUV", "truck", "sedan", "bus"),
        )
    elif abs(float(target) - 0.3) <= 1e-9:
        variants = (
            ("bus", "truck", "SUV", "sedan"),
            ("truck", "bus", "SUV", "sedan"),
            ("truck", "sedan", "SUV", "bus"),
        )
    elif abs(float(target) - 0.5) <= 1e-9:
        variants = (
            ("bus", "truck", "bus", "SUV", "sedan"),
            ("truck", "bus", "truck", "bus", "SUV"),
        )
    else:
        raise ValueError("vehicle occlusion target must be one of 0.0, 0.1, 0.3, 0.5")
    return variants[attempt_index % len(variants)]


def _vehicle_target_offsets(target: float, attempt_index: int) -> tuple[float, ...]:
    if abs(float(target)) <= 1e-9:
        return (0.0,)
    if abs(float(target) - 0.1) <= 1e-9:
        variants = ((0.42,), (-0.42,), (0.34,), (-0.34,), (0.26,), (-0.26,))
    elif abs(float(target) - 0.3) <= 1e-9:
        variants = (
            (0.10,),
            (-0.10,),
            (0.0,),
            (-0.22, 0.22),
            (-0.34, 0.0, 0.34),
        )
    elif abs(float(target) - 0.5) <= 1e-9:
        variants = ((-0.42, -0.20, 0.0, 0.20, 0.42),)
    else:
        raise ValueError("vehicle occlusion target must be one of 0.0, 0.1, 0.3, 0.5")
    return variants[attempt_index % len(variants)]


def _vehicle_camera_distance(target: float, attempt_index: int) -> float | None:
    if abs(float(target) - 0.3) <= 1e-9:
        return (10.5, 8.0, 6.5)[attempt_index % 3]
    if abs(float(target) - 0.5) <= 1e-9:
        return (4.5, 5.5)[attempt_index % 2]
    return None


def _apply_vehicle_attempt_contract(
    truth: SceneTruthRender,
    target: float,
) -> SceneTruthRender:
    assessment = dict(truth.vehicle_occlusion or {})
    if not assessment:
        return truth
    ratio = float(truth.occlusion_ratio)
    if target == 0.0:
        facade_passed = ratio <= 0.001
    elif target == 0.1:
        facade_passed = 0.001 < ratio <= 0.15
    elif target == 0.3:
        facade_passed = 0.15 < ratio <= 0.30
    else:
        facade_passed = True
    if not facade_passed:
        assessment["status"] = "failed"
        assessment["sample_kind"] = "diagnostic"
        assessment["failure_reasons"] = list(
            dict.fromkeys((*assessment.get("failure_reasons", []), "facade_occlusion_outside_frozen_band"))
        )
    assessment["total_facade_occlusion_ratio"] = round(ratio, 6)
    return replace(
        truth,
        vehicle_occlusion=assessment,
        occluder_variant=f"vehicle_floorline_{int(round(target * 100)):02d}",
    )


def _vegetation_safety_distance(assessment: dict[str, object]) -> float:
    return (
        max(0.0, float(assessment.get("vegetation_facade_occlusion_ratio", 0.0)) - 0.15)
        + max(0.0, float(assessment.get("vegetation_floorline_occlusion_ratio", 0.0)) - 0.15)
        + max(0.0, float(assessment.get("max_window_occlusion_ratio", 0.0)) - 0.30)
    )


def _selected_attempt(truth: SceneTruthRender) -> int:
    attempts = []
    if truth.vehicle_occlusion:
        attempts.append(int(truth.vehicle_occlusion.get("attempt_count", 1)))
    if truth.vegetation_safety:
        attempts.append(int(truth.vegetation_safety.get("attempt_count", 1)))
    return max(max(attempts, default=1) - 1, 0)


def _render_rgb_after_scene_truth(*, width: int, height: int) -> np.ndarray:
    import bpy

    # Object-index evidence uses a temporary compositor graph. RGB is the raw
    # camera render and must not inherit that diagnostic graph.
    bpy.context.scene.use_nodes = False
    return render_current_scene_rgb_array(width=width, height=height)


def _normalize_structure_variants(variants: list[str] | None) -> list[StructureVariant] | None:
    if variants is None:
        return None
    if not variants:
        raise ValueError("structure_variants must contain at least one value")

    normalized: list[StructureVariant] = []
    for variant in variants:
        if not isinstance(variant, str) or not variant.strip():
            raise ValueError("structure_variants must be non-empty strings")
        value = variant.strip()
        if value not in STRUCTURE_VARIANTS:
            supported = ", ".join(STRUCTURE_VARIANTS)
            raise ValueError(f"unsupported structure variant: {value}; supported: {supported}")
        normalized.append(cast(StructureVariant, value))
    return normalized


def _asset_fingerprint_for_metadata(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
