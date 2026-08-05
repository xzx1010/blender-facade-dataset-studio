from __future__ import annotations

import json
import copy
import math
import tempfile
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

from facade_synth.contracts import (
    CameraRecipe,
    FloorSpec,
    GenerationBrief,
    GenerationJob,
    JobState,
    TaskKind,
    UrbanContextSpec,
)
from facade_synth.urban_block import UrbanBlockGenerator
from facade_synth.seed_v31.blender_scene import sample_scene_spec
from facade_synth.seed_v31.material_library import build_material_library
from facade_synth.seed_v31.render_outputs import build_projected_sample
from facade_synth.seed_v31.schema import ValidationError, validate_metadata
from facade_synth.seed_v31.render_outputs_v3 import build_projected_structure_sample
from facade_synth.seed_v31.structure_scene import sample_structure_scene_spec
from facade_synth.seed_v31.validate_dataset import DatasetValidationError, parse_manifest_entry
from facade_synth.packages import (
    RuntimeGateError,
    _validate_manifest_contract,
    build_task_record,
    plan_samples,
)
from facade_synth.studio import StudioService


class UrbanSchemaContractTests(unittest.TestCase):
    def test_urban_block_metadata_requires_consistent_target_building_id(self) -> None:
        spec = sample_structure_scene_spec(sample_id="urban_target", seed=1001, width_px=96, height_px=72)
        layout = UrbanBlockGenerator(1001).generate(
            {
                "width_m": spec.label_scene_spec.width_m,
                "depth_m": spec.label_scene_spec.depth_m,
                "height_m": spec.label_scene_spec.total_height_m,
            },
            UrbanContextSpec(block_id="urban_target_block", density=0.5),
        )

        class _Truth:
            lighting_recipe = {
                "sun_elevation_deg": 45.0,
                "relative_azimuth_deg": 0.0,
                "energy": 2.0,
                "world_strength": 0.7,
                "exposure_ev": 0.4,
                "colour_temperature_k": 5700.0,
                "intensity_scale": 1.0,
            }
            occluder_variant = "clear"
            occlusion_ratio = 0.0
            urban_occlusion_ratio = 0.0
            visibility = {"facade_components": 1.0}
            urban_block = layout.to_dict()
            floor_boundary_id_mask = None

        metadata = build_projected_structure_sample(
            spec,
            width=96,
            height=72,
            scene_truth=_Truth(),
        ).metadata
        self.assertEqual(layout.target_building_id, metadata["building"]["target_building_id"])
        self.assertEqual(layout.target_building_id, metadata["scene_truth"]["urban_block"]["target_building_id"])
        validate_metadata(metadata)

        missing = copy.deepcopy(metadata)
        missing["building"].pop("target_building_id")
        with self.assertRaisesRegex(ValidationError, "building.target_building_id is required"):
            validate_metadata(missing)

        mismatched = copy.deepcopy(metadata)
        mismatched["building"]["target_building_id"] = "wrong"
        with self.assertRaisesRegex(ValidationError, "must match"):
            validate_metadata(mismatched)

    def test_seed_manifest_target_building_id_is_optional_for_legacy_and_validated_when_present(self) -> None:
        legacy = parse_manifest_entry('{"sample_id":"legacy","metadata_path":"metadata/legacy.json"}')
        self.assertNotIn("target_building_id", legacy)
        parsed = parse_manifest_entry(
            '{"sample_id":"urban","metadata_path":"metadata/urban.json","target_building_id":"block_primary"}'
        )
        self.assertEqual("block_primary", parsed["target_building_id"])
        with self.assertRaisesRegex(DatasetValidationError, "target_building_id"):
            parse_manifest_entry(
                '{"sample_id":"urban","metadata_path":"metadata/urban.json","target_building_id":""}'
            )
    def test_material_library_metadata_extension_round_trips_and_validates(self) -> None:
        spec = sample_scene_spec(sample_id="material_schema", seed=1001, width_px=64, height_px=64)
        metadata = build_projected_sample(spec, width=64, height=64).metadata
        metadata["generation_params"]["material_library"] = build_material_library(
            scene_seed=1001,
            material_variant=spec.material_variant,
        ).to_dict()

        validate_metadata(metadata)
        self.assertEqual("procedural_materials/v1", metadata["generation_params"]["material_library"]["schema_version"])

    def test_material_library_metadata_rejects_out_of_range_parameters(self) -> None:
        spec = sample_scene_spec(sample_id="invalid_material_schema", seed=1001, width_px=64, height_px=64)
        metadata = build_projected_sample(spec, width=64, height=64).metadata
        metadata["generation_params"]["material_library"] = build_material_library(
            scene_seed=1001,
            material_variant=spec.material_variant,
        ).to_dict()
        metadata["generation_params"]["material_library"]["materials"][0]["parameters"]["roughness"] = 1.5
        with self.assertRaisesRegex(ValidationError, "roughness"):
            validate_metadata(metadata)

    def test_schema_defaults_and_round_trips_are_stable(self) -> None:
        floor = FloorSpec()
        context = UrbanContextSpec()
        camera = CameraRecipe()

        self.assertEqual(floor, FloorSpec.from_dict(floor.to_dict()))
        self.assertEqual(context, UrbanContextSpec.from_dict(context.to_dict()))
        self.assertEqual(camera, CameraRecipe.from_dict(camera.to_dict()))

    def test_new_schema_objects_are_immutable(self) -> None:
        floor = FloorSpec()
        context = UrbanContextSpec()
        camera = CameraRecipe()

        for value, attribute in (
            (floor, "height"),
            (context, "density"),
            (camera, "angle"),
        ):
            with self.subTest(schema=type(value).__name__), self.assertRaises(FrozenInstanceError):
                setattr(value, attribute, 1.0)

    def test_generation_brief_deep_freezes_and_synchronizes_nested_contracts(self) -> None:
        brief = _brief(camera_recipe=CameraRecipe(source="mobile_ground"))

        self.assertEqual("mobile_ground", brief.urban_context.camera_source)
        self.assertEqual("mobile_ground", brief.camera_recipe.source)
        self.assertEqual(dict(brief.occlusion_distribution), dict(brief.urban_context.occlusion_distribution))
        with self.assertRaises(TypeError):
            brief.urban_context.occlusion_distribution["clear"] = 0.0  # type: ignore[index]

    def test_generation_brief_round_trip_preserves_new_fields(self) -> None:
        brief = _brief(
            urban_context=UrbanContextSpec(
                environment_type="urban_secondary_arterial",
                density=0.75,
                camera_source="vehicle_mounted",
            ),
            camera_recipe=CameraRecipe(
                source="vehicle_mounted",
                height=2.4,
                focal_length=28.0,
                angle=-20.0,
            ),
            procedural_asset_version="urban_foundation_v1.0",
        )

        self.assertEqual(brief, GenerationBrief.from_dict(brief.to_dict()))

    def test_schema_rejects_invalid_types_ranges_and_vocabulary(self) -> None:
        invalid_cases = (
            (lambda: FloorSpec(floor_id=True), "floor_id"),
            (lambda: FloorSpec(floor_type="penthouse"), "floor_type"),
            (lambda: FloorSpec(height=0.0), "height"),
            (lambda: FloorSpec(elevation=1000.1), "elevation"),
            (lambda: UrbanContextSpec(environment_type="suburb"), "environment_type"),
            (lambda: UrbanContextSpec(density=1.1), "density"),
            (lambda: UrbanContextSpec(camera_source="drone"), "camera_source"),
            (lambda: UrbanContextSpec(occlusion_distribution=[]), "occlusion_distribution"),
            (lambda: CameraRecipe(source="drone"), "source"),
            (lambda: CameraRecipe(height=0.4), "height"),
            (lambda: CameraRecipe(focal_length=201.0), "focal_length"),
            (lambda: CameraRecipe(angle=86.0), "angle"),
            (lambda: CameraRecipe(angle=math.nan), "finite"),
            (lambda: _brief(procedural_asset_version="Urban Version"), "procedural_asset_version"),
        )
        for constructor, message in invalid_cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                constructor()

    def test_generation_brief_rejects_conflicting_camera_and_occlusion_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "camera_source must match"):
            _brief(
                urban_context=UrbanContextSpec(camera_source="mobile_ground"),
                camera_recipe=CameraRecipe(source="vehicle_mounted"),
            )
        with self.assertRaisesRegex(ValueError, "occlusion_distribution must match"):
            _brief(
                urban_context=UrbanContextSpec(
                    occlusion_distribution={"clear": 1.0, "light_0_15": 0.0, "moderate_15_30": 0.0}
                )
            )

    def test_old_brief_and_job_payloads_remain_readable(self) -> None:
        original = _brief()
        old_brief = original.to_dict()
        for key in ("urban_context", "camera_recipe", "procedural_asset_version"):
            old_brief.pop(key)
        loaded = GenerationBrief.from_dict(old_brief)

        self.assertTrue(loaded.supports_legacy_brief_hash)
        payload = GenerationJob.new(original).to_dict()
        payload["brief"] = old_brief
        payload["state"] = JobState.QUEUED.value
        payload["confirmed_brief_hash"] = loaded.legacy_brief_hash
        loaded_job = GenerationJob.from_dict(payload)

        StudioService._assert_confirmed_brief_integrity(loaded_job)

    def test_legacy_hash_cannot_authorize_non_default_new_fields(self) -> None:
        brief = _brief(camera_recipe=CameraRecipe(source="mobile_ground", height=1.6))
        job = GenerationJob.new(brief)
        job.confirmed_brief_hash = brief.legacy_brief_hash

        self.assertFalse(brief.supports_legacy_brief_hash)
        with self.assertRaisesRegex(ValueError, "immutable confirmed"):
            StudioService._assert_confirmed_brief_integrity(job)

    def test_old_job_file_loads_without_rewriting_its_confirmed_hash(self) -> None:
        brief = _brief()
        old_brief = brief.to_dict()
        for key in ("urban_context", "camera_recipe", "procedural_asset_version"):
            old_brief.pop(key)
        old_hash = brief.legacy_brief_hash
        with tempfile.TemporaryDirectory() as temp_dir:
            workspace = Path(temp_dir)
            jobs = workspace / "jobs"
            jobs.mkdir(parents=True)
            payload = GenerationJob.new(brief).to_dict()
            payload["brief"] = old_brief
            payload["state"] = JobState.QUEUED.value
            payload["confirmed_brief_hash"] = old_hash
            job_path = jobs / f"{payload['id']}.json"
            job_path.write_text(json.dumps(payload), encoding="utf-8")

            studio = StudioService(workspace=workspace, renderer=_owned_renderer())
            loaded = studio.list_jobs()[0]

            self.assertEqual(old_hash, loaded.confirmed_brief_hash)

    def test_manifest_version_1_1_requires_confirmed_contract_fields(self) -> None:
        brief = _brief()
        record = _manifest_contract_record(brief)

        _validate_manifest_contract(record, brief)
        for key in ("urban_context", "camera_recipe", "occlusion_contract", "procedural_asset_version"):
            invalid = dict(record)
            invalid.pop(key)
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeGateError, key):
                _validate_manifest_contract(invalid, brief)

    def test_build_task_record_writes_versioned_manifest_contract(self) -> None:
        brief = _brief(
            task=TaskKind.BUILDING_USE,
            urban_context=UrbanContextSpec(
                environment_type="commercial_frontage_street",
                density=0.6,
                camera_source="mobile_ground",
            ),
            camera_recipe=CameraRecipe(source="mobile_ground", height=1.7, focal_length=35.0, angle=10.0),
            procedural_asset_version="urban_foundation_v1",
        )
        planned = plan_samples(brief)[0]
        with tempfile.TemporaryDirectory() as temp_dir:
            package_dir = Path(temp_dir) / "package"
            seed_root = package_dir / "seed_samples" / planned.sample_id
            metadata_path = seed_root / "metadata" / "facade_000000_metadata.json"
            metadata_path.parent.mkdir(parents=True)
            metadata_path.write_text(
                json.dumps(
                    {
                        "image": {"rgb_path": "images/facade_000000.png"},
                        "labels": {
                            "window_instance_mask_path": "labels/window_instance.png",
                            "floorline_heatmap_path": "labels/floorline_heatmap.png",
                        },
                        "building": {"floor_count_visible": 3, "occlusion_ratio": 0.0},
                        "windows": {"instance_count": 12},
                        "geometry": {},
                        "generation_params": {"seed": planned.seed},
                        "scene_truth": {"visibility": {"facade_wall": 1.0}},
                    }
                ),
                encoding="utf-8",
            )
            (seed_root / "run_summary.json").write_text(
                json.dumps(
                    {
                        "sample_count": 1,
                        "rendered_with_blender_count": 1,
                        "projection_fallback_count": 0,
                        "used_projection_fallback": False,
                        "render_backend": "blenderproc_blender",
                    }
                ),
                encoding="utf-8",
            )

            record = build_task_record(package_dir, seed_root, planned, brief)

        self.assertEqual("1.1", record["manifest_schema_version"])
        self.assertEqual(brief.urban_context.to_dict(), record["urban_context"])
        self.assertEqual(brief.camera_recipe.to_dict(), record["camera_recipe"])
        self.assertEqual(brief.procedural_asset_version, record["procedural_asset_version"])
        self.assertEqual(planned.occlusion_band, record["occlusion_contract"]["planned_band"])

    def test_build_task_record_writes_street_network_to_manifest_1_4(self) -> None:
        target_building_id = "package_block_primary"
        brief = _brief(
            task=TaskKind.BUILDING_USE,
            urban_context=UrbanContextSpec(
                block_id="package_block",
                density=0.5,
                building_distribution={"adjacent": 0.6, "background": 0.4},
                street_width=12.0,
            ),
        )
        planned = plan_samples(brief)[0]
        urban_block = {
            "target_building_id": target_building_id,
            "buildings": [
                {"building_id": target_building_id, "role": "primary"},
                {"building_id": "package_block_adjacent_001", "role": "adjacent"},
            ],
        }
        street_network = {
            "network_id": "package_block_street_1001",
            "profile": "standard",
            "road_segments": [
                {
                    "road_id": "package_block_road_main",
                    "centerline": [[-50.0, -8.5], [50.0, -8.5]],
                    "width": 12.0,
                    "lane_count": 4,
                    "sidewalk_width": 2.5,
                    "material_id": "road_v1",
                }
            ],
            "sidewalks": [],
            "curbs": [],
            "intersections": [],
            "camera_view_mode": "curb_view",
            "camera_to_road_distance": 0.0,
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            package_dir = Path(temp_dir) / "package"
            seed_root = package_dir / "seed_samples" / planned.sample_id
            metadata_path = seed_root / "metadata" / "facade_000000_metadata.json"
            metadata_path.parent.mkdir(parents=True)
            metadata_path.write_text(
                json.dumps(
                    {
                        "image": {"rgb_path": "images/facade_000000.png"},
                        "labels": {
                            "window_instance_mask_path": "labels/window_instance.png",
                            "floorline_heatmap_path": "labels/floorline_heatmap.png",
                        },
                        "building": {
                            "floor_count_visible": 3,
                            "occlusion_ratio": 0.0,
                            "target_building_id": target_building_id,
                        },
                        "windows": {"instance_count": 12},
                        "geometry": {},
                        "generation_params": {"seed": planned.seed},
                        "scene_truth": {
                            "visibility": {"facade_wall": 1.0},
                            "urban_block": urban_block,
                            "street_network": street_network,
                        },
                    }
                ),
                encoding="utf-8",
            )
            (seed_root / "run_summary.json").write_text(
                json.dumps(
                    {
                        "sample_count": 1,
                        "rendered_with_blender_count": 1,
                        "projection_fallback_count": 0,
                        "used_projection_fallback": False,
                        "render_backend": "blenderproc_blender",
                    }
                ),
                encoding="utf-8",
            )

            record = build_task_record(package_dir, seed_root, planned, brief)

        self.assertEqual("1.4", record["manifest_schema_version"])
        self.assertEqual(target_building_id, record["target_building_id"])
        self.assertEqual(target_building_id, record["urban_block"]["target_building_id"])
        self.assertEqual(target_building_id, record["scene_truth"]["urban_block"]["target_building_id"])
        self.assertEqual(street_network, record["street_network"])
        self.assertEqual(street_network, record["scene_truth"]["street_network"])
        _validate_manifest_contract(record, brief)

        invalid = copy.deepcopy(record)
        invalid["street_network"]["road_segments"][0]["width"] = 8.0
        with self.assertRaisesRegex(RuntimeGateError, "street width"):
            _validate_manifest_contract(invalid, brief)

        invalid = copy.deepcopy(record)
        invalid["street_network"]["road_segments"][0] = "invalid"
        invalid["scene_truth"]["street_network"] = invalid["street_network"]
        with self.assertRaisesRegex(RuntimeGateError, "main road record"):
            _validate_manifest_contract(invalid, brief)

    def test_manifest_legacy_records_remain_accepted(self) -> None:
        _validate_manifest_contract({"occlusion_band": "clear"}, _brief())

    def test_manifest_version_1_5_accepts_trainable_vehicle_truth_and_rejects_diagnostic(self) -> None:
        brief = _brief(
            urban_context=UrbanContextSpec(
                environment_type="urban_secondary_arterial",
                block_id="vehicle_manifest",
                density=0.5,
                building_distribution={"adjacent": 0.6, "background": 0.4},
                street_width=12.0,
            )
        )
        target_building_id = "vehicle_manifest_primary"
        urban_block = {"target_building_id": target_building_id}
        street_network = {
            "road_segments": [{"width": 12.0}],
        }
        vehicles = {
            "schema_version": "procedural_vehicles/v1",
            "version": "1.0.0",
            "seed": 1001,
            "layout_id": "vehicle_layout_001",
            "attempt_index": 0,
            "vehicles": [],
        }
        vehicle_occlusion = {
            "controller_version": "vehicle_occlusion/v1",
            "requested_floorline_occlusion_ratio": 0.1,
            "achieved_floorline_occlusion_ratio": 0.1,
            "vehicle_facade_occlusion_ratio": 0.1,
            "attempt_count": 1,
            "status": "passed",
            "sample_kind": "trainable",
            "failure_reasons": [],
            "per_vehicle": [],
            "baseline_floorline_length": 100.0,
            "visible_floorline_length": 90.0,
            "total_facade_occlusion_ratio": 0.1,
        }
        record = _manifest_contract_record(brief)
        record.update(
            {
                "manifest_schema_version": "1.5",
                "target_building_id": target_building_id,
                "urban_block": urban_block,
                "street_network": street_network,
                "vehicles": vehicles,
                "vehicle_occlusion": vehicle_occlusion,
                "occlusion_ratio": 0.1,
                "scene_truth": {
                    "urban_block": copy.deepcopy(urban_block),
                    "street_network": copy.deepcopy(street_network),
                    "vehicles": copy.deepcopy(vehicles),
                    "vehicle_occlusion": copy.deepcopy(vehicle_occlusion),
                },
            }
        )
        _validate_manifest_contract(record, brief)

        diagnostic = copy.deepcopy(record)
        diagnostic["vehicle_occlusion"]["status"] = "passed"
        diagnostic["vehicle_occlusion"]["sample_kind"] = "diagnostic"
        diagnostic["scene_truth"]["vehicle_occlusion"] = copy.deepcopy(diagnostic["vehicle_occlusion"])
        with self.assertRaisesRegex(RuntimeGateError, "diagnostic"):
            _validate_manifest_contract(diagnostic, brief)

        heavy = copy.deepcopy(record)
        heavy["occlusion_ratio"] = 0.5
        with self.assertRaisesRegex(RuntimeGateError, "30%"):
            _validate_manifest_contract(heavy, brief)

    def test_manifest_legacy_record_cannot_drop_non_default_contract_fields(self) -> None:
        brief = _brief(camera_recipe=CameraRecipe(source="mobile_ground", height=1.6))

        with self.assertRaisesRegex(RuntimeGateError, "legacy package record"):
            _validate_manifest_contract({"occlusion_band": "clear"}, brief)

    def test_manifest_rejects_unsupported_version_and_occlusion_conflict(self) -> None:
        brief = _brief()
        record = _manifest_contract_record(brief)
        record["manifest_schema_version"] = "2.0"
        with self.assertRaisesRegex(RuntimeGateError, "manifest_schema_version"):
            _validate_manifest_contract(record, brief)

        record = _manifest_contract_record(brief)
        record["occlusion_contract"] = dict(record["occlusion_contract"])
        record["occlusion_contract"]["planned_band"] = "moderate_15_30"
        with self.assertRaisesRegex(RuntimeGateError, "occlusion_contract"):
            _validate_manifest_contract(record, brief)

    def test_manifest_version_1_3_requires_consistent_target_building_identity(self) -> None:
        brief = _brief(
            urban_context=UrbanContextSpec(
                block_id="manifest_block",
                density=0.5,
                building_distribution={"adjacent": 0.6, "background": 0.4},
                street_width=12.0,
            )
        )
        target_building_id = "manifest_block_primary"
        urban_block = {"target_building_id": target_building_id}
        record = _manifest_contract_record(brief)
        record.update(
            {
                "manifest_schema_version": "1.3",
                "target_building_id": target_building_id,
                "urban_block": urban_block,
                "scene_truth": {"urban_block": dict(urban_block)},
            }
        )

        _validate_manifest_contract(record, brief)
        for location in ("record", "urban_block", "scene_truth"):
            invalid = copy.deepcopy(record)
            if location == "record":
                invalid["target_building_id"] = "wrong"
            elif location == "urban_block":
                invalid["urban_block"]["target_building_id"] = "wrong"
            else:
                invalid["scene_truth"]["urban_block"]["target_building_id"] = "wrong"
            with self.subTest(location=location), self.assertRaisesRegex(RuntimeGateError, "target_building_id"):
                _validate_manifest_contract(invalid, brief)


def _brief(**changes: object) -> GenerationBrief:
    values: dict[str, object] = {
        "task": TaskKind.FLOORLINE_HEATMAP,
        "output_target": 3,
        "split_ratio": {"train": 1.0, "validation": 0.0, "test": 0.0},
        "building_use_distribution": {"residential": 1.0},
        "render_width": 64,
        "render_height": 64,
    }
    values.update(changes)
    return GenerationBrief(**values)  # type: ignore[arg-type]


def _manifest_contract_record(brief: GenerationBrief) -> dict[str, object]:
    return {
        "manifest_schema_version": "1.1",
        "occlusion_band": "clear",
        "urban_context": brief.urban_context.to_dict(),
        "camera_recipe": brief.camera_recipe.to_dict(),
        "occlusion_contract": {
            "profile": brief.occlusion_profile,
            "distribution": dict(brief.occlusion_distribution),
            "planned_band": "clear",
        },
        "procedural_asset_version": brief.procedural_asset_version,
    }


def _owned_renderer() -> object:
    from facade_synth.packages import BlenderProcRenderer

    return BlenderProcRenderer()


if __name__ == "__main__":
    unittest.main()
