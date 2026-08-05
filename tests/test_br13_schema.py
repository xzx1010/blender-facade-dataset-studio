from __future__ import annotations

import copy
import unittest

import numpy as np

from facade_synth.contracts import GenerationBrief, TaskKind, UrbanContextSpec
from facade_synth.occlusion_scenario import (
    OcclusionScenarioController,
    CombinedOcclusionMeasurement,
)
from facade_synth.packages import RuntimeGateError, _validate_manifest_contract
from facade_synth.packages import plan_samples
from facade_synth.seed_v31.blender_scene_v3 import SceneTruthRender
from facade_synth.seed_v31.render_outputs_v3 import build_projected_structure_sample
from facade_synth.seed_v31.schema import ValidationError, validate_metadata
from facade_synth.seed_v31.structure_scene import sample_structure_scene_spec
from facade_synth.street_furniture import StreetFurnitureGenerator
from facade_synth.street_network import StreetNetworkGenerator
from facade_synth.urban_block import UrbanBlockGenerator
from facade_synth.vegetation_generator import VegetationGenerator


def _brief(*, furniture_density: float = 0.6) -> GenerationBrief:
    return GenerationBrief(
        task=TaskKind.BUILDING_USE,
        output_target=3,
        split_ratio={"train": 1.0, "validation": 0.0, "test": 0.0},
        building_use_distribution={"residential": 1.0},
        occlusion_distribution={
            "clear": 1.0 / 3.0,
            "light_0_15": 1.0 / 3.0,
            "moderate_15_30": 1.0 / 3.0,
        },
        urban_context=UrbanContextSpec(
            environment_type="urban_secondary_arterial",
            block_id="br13_schema",
            density=0.5,
            vegetation_density=0.5,
            street_furniture_density=furniture_density,
            camera_source="vehicle_mounted",
            occlusion_scenario_distribution={
                "Level0": 1.0 / 3.0,
                "Level1": 1.0 / 3.0,
                "Level2": 0.0,
                "Level3": 1.0 / 3.0,
            },
            building_distribution={"adjacent": 0.6, "background": 0.4},
            street_width=18.0,
        ),
    )


def _scenario() -> dict[str, object]:
    measurement = CombinedOcclusionMeasurement(
        facade_visible_ratio=0.79,
        floorline_visible_ratio=0.79,
        combined_facade_occlusion_ratio=0.21,
        combined_floorline_occlusion_ratio=0.21,
        baseline_floorline_length=100.0,
        visible_floorline_length=79.0,
        sources=(
            {
                "source_type": "vehicle",
                "object_count": 1,
                "facade_occlusion_contribution": 0.07,
                "floorline_occlusion_contribution": 0.07,
            },
            {
                "source_type": "vegetation",
                "object_count": 1,
                "facade_occlusion_contribution": 0.07,
                "floorline_occlusion_contribution": 0.07,
            },
            {
                "source_type": "street_object",
                "object_count": 1,
                "facade_occlusion_contribution": 0.07,
                "floorline_occlusion_contribution": 0.07,
            },
        ),
        per_object=(
            {
                "object_id": "vehicle_001",
                "source_type": "vehicle",
                "object_index": 1,
                "facade_occlusion_contribution": 0.07,
                "floorline_occlusion_contribution": 0.07,
            },
            {
                "object_id": "tree_001",
                "source_type": "vegetation",
                "object_index": 2,
                "facade_occlusion_contribution": 0.07,
                "floorline_occlusion_contribution": 0.07,
            },
            {
                "object_id": "lamp_001",
                "source_type": "street_object",
                "object_index": 3,
                "facade_occlusion_contribution": 0.07,
                "floorline_occlusion_contribution": 0.07,
            },
        ),
    )
    return OcclusionScenarioController("Level3", seed=1001).assess(
        measurement,
        attempt_index=0,
        source_layout_ids={
            "vehicle": "vehicles",
            "vegetation": "vegetation",
            "street_object": "street_furniture",
        },
    ).to_dict()


class BR13SchemaTests(unittest.TestCase):
    def _scene_truth(self):
        brief = _brief()
        camera = (0.0, -10.0, 1.8)
        block = UrbanBlockGenerator(1001).generate(
            {"width_m": 24.0, "depth_m": 12.0, "height_m": 48.0},
            brief.urban_context,
            camera_position=camera,
        )
        network = StreetNetworkGenerator(1001).generate(
            block,
            camera,
            brief.urban_context.camera_source,
            brief.urban_context.street_width,
            brief.urban_context.environment_type,
        )
        vegetation = VegetationGenerator(1001).generate(
            block, network, camera, brief.urban_context.vegetation_density
        )
        furniture = StreetFurnitureGenerator(1001).generate(
            network,
            block,
            camera,
            brief.urban_context.street_furniture_density,
            reserved_bboxes=tuple(item.bbox3d for item in vegetation.instances),
        )
        scenario = _scenario()
        truth = SceneTruthRender(
            component_mask=np.full((72, 96), 8, dtype=np.uint8),
            occlusion_ratio=0.21,
            occluder_variant="Level3",
            visibility={"facade_components": 0.79},
            lighting_recipe={
                "sun_elevation_deg": 45.0,
                "relative_azimuth_deg": 0.0,
                "energy": 2.0,
                "world_strength": 0.7,
                "exposure_ev": 0.4,
                "colour_temperature_k": 5700.0,
                "intensity_scale": 1.0,
            },
            street_furniture=furniture.to_dict(),
            occlusion_scenario=scenario,
            scenario_id=str(scenario["scenario_id"]),
            street_object_facade_occlusion_ratio=0.07,
            street_object_floorline_occlusion_ratio=0.07,
        )
        return brief, block, network, vegetation, furniture, truth

    def test_context_defaults_validation_and_distribution_mapping(self) -> None:
        default = UrbanContextSpec()
        self.assertEqual(0.0, default.street_furniture_density)
        self.assertEqual({}, dict(default.occlusion_scenario_distribution))
        with self.assertRaisesRegex(ValueError, "street_furniture_density"):
            UrbanContextSpec(street_furniture_density=1.1)
        with self.assertRaisesRegex(ValueError, "Level3"):
            UrbanContextSpec(
                vegetation_density=0.5,
                street_furniture_density=0.0,
                occlusion_scenario_distribution={
                    "Level0": 0.0,
                    "Level1": 0.0,
                    "Level2": 0.0,
                    "Level3": 1.0,
                },
            )
        with self.assertRaisesRegex(ValueError, "must map"):
            GenerationBrief(
                task=TaskKind.BUILDING_USE,
                output_target=3,
                split_ratio={"train": 1.0, "validation": 0.0, "test": 0.0},
                building_use_distribution={"residential": 1.0},
                urban_context=UrbanContextSpec(
                    vegetation_density=0.5,
                    street_furniture_density=0.5,
                    occlusion_scenario_distribution={
                        "Level0": 0.0,
                        "Level1": 0.0,
                        "Level2": 0.0,
                        "Level3": 1.0,
                    },
                ),
            )

    def test_old_br12_payload_and_hash_remain_readable_only_with_defaults(self) -> None:
        brief = GenerationBrief(
            task=TaskKind.BUILDING_USE,
            output_target=3,
            split_ratio={"train": 1.0, "validation": 0.0, "test": 0.0},
            building_use_distribution={"residential": 1.0},
            urban_context=UrbanContextSpec(
                environment_type="urban_secondary_arterial",
                block_id="br12_legacy_schema",
                density=0.5,
                vegetation_density=0.5,
                camera_source="vehicle_mounted",
                building_distribution={"adjacent": 0.6, "background": 0.4},
                street_width=18.0,
            ),
        )
        payload = brief.to_dict()
        payload["urban_context"].pop("street_furniture_density")
        payload["urban_context"].pop("occlusion_scenario_distribution")
        loaded = GenerationBrief.from_dict(payload)
        self.assertTrue(loaded.supports_pre_street_furniture_brief_hash)
        self.assertEqual(
            brief.pre_street_furniture_brief_hash,
            loaded.pre_street_furniture_brief_hash,
        )
        current = _brief()
        self.assertFalse(current.supports_pre_street_furniture_brief_hash)

    def test_metadata_accepts_complete_truth_and_rejects_invalid_values(self) -> None:
        _brief_value, _block, _network, _vegetation, furniture, truth = self._scene_truth()
        spec = sample_structure_scene_spec(
            sample_id="br13_schema", seed=1001, width_px=96, height_px=72
        )
        metadata = build_projected_structure_sample(
            spec, width=96, height=72, scene_truth=truth
        ).metadata
        validate_metadata(metadata)
        self.assertEqual(furniture.to_dict(), metadata["scene_truth"]["street_furniture"])
        self.assertEqual(
            metadata["scene_truth"]["scenario_id"],
            metadata["scene_truth"]["occlusion_scenario"]["scenario_id"],
        )

        invalid = copy.deepcopy(metadata)
        invalid["scene_truth"]["street_furniture"]["instances"][0]["object_type"] = "bench"
        with self.assertRaisesRegex(ValidationError, "object_type"):
            validate_metadata(invalid)
        invalid = copy.deepcopy(metadata)
        invalid["scene_truth"]["scenario_id"] = "wrong"
        with self.assertRaisesRegex(ValidationError, "scenario_id"):
            validate_metadata(invalid)

    def test_generation_plan_maps_scenario_levels_to_legacy_bands(self) -> None:
        brief = GenerationBrief(
            task=TaskKind.BUILDING_USE,
            output_target=12,
            split_ratio={"train": 1.0, "validation": 0.0, "test": 0.0},
            building_use_distribution={"residential": 1.0},
            occlusion_distribution={
                "clear": 0.25,
                "light_0_15": 0.25,
                "moderate_15_30": 0.50,
            },
            urban_context=UrbanContextSpec(
                vegetation_density=0.5,
                street_furniture_density=0.5,
                occlusion_scenario_distribution={
                    "Level0": 0.25,
                    "Level1": 0.25,
                    "Level2": 0.25,
                    "Level3": 0.25,
                },
            ),
        )
        by_level = {}
        for sample in plan_samples(brief):
            by_level.setdefault(sample.occlusion_scenario_level, sample.occlusion_band)
        self.assertEqual(
            {
                "Level0": "clear",
                "Level1": "light_0_15",
                "Level2": "moderate_15_30",
                "Level3": "moderate_15_30",
            },
            by_level,
        )
    def test_manifest_1_7_accepts_trainable_and_rejects_diagnostic_or_heavy(self) -> None:
        brief, block, network, vegetation, furniture, truth = self._scene_truth()
        urban_block = block.to_dict()
        vehicles = {
            "schema_version": "procedural_vehicles/v1",
            "version": "1.0.0",
            "seed": 1001,
            "layout_id": "vehicles",
            "attempt_index": 0,
            "vehicles": [],
        }
        vehicle_occlusion = {
            "controller_version": "vehicle_occlusion/v1",
            "requested_floorline_occlusion_ratio": 0.0,
            "achieved_floorline_occlusion_ratio": 0.0,
            "vehicle_facade_occlusion_ratio": 0.0,
            "attempt_count": 1,
            "status": "passed",
            "sample_kind": "trainable",
            "failure_reasons": [],
            "per_vehicle": [],
            "baseline_floorline_length": 100.0,
            "visible_floorline_length": 100.0,
            "total_facade_occlusion_ratio": 0.21,
        }
        vegetation_safety = {
            "controller_version": "vegetation_safety/v1",
            "attempt_count": 1,
            "vegetation_facade_occlusion_ratio": 0.07,
            "vegetation_floorline_occlusion_ratio": 0.07,
            "vegetation_window_occlusion_ratio": 0.07,
            "max_window_occlusion_ratio": 0.07,
            "assessed_window_count": 1,
            "status": "passed",
            "sample_kind": "trainable",
            "failure_reasons": [],
            "per_vegetation": [],
            "baseline_floorline_length": 100.0,
            "visible_floorline_length": 93.0,
        }
        scene_truth = {
            "urban_block": copy.deepcopy(urban_block),
            "street_network": network.to_dict(),
            "vehicles": copy.deepcopy(vehicles),
            "vehicle_occlusion": copy.deepcopy(vehicle_occlusion),
            "vegetation": vegetation.to_dict(),
            "vegetation_safety": copy.deepcopy(vegetation_safety),
            "street_furniture": furniture.to_dict(),
            "occlusion_scenario": copy.deepcopy(truth.occlusion_scenario),
            "scenario_id": truth.scenario_id,
        }
        record = {
            "manifest_schema_version": "1.7",
            "task": brief.task.value,
            "occlusion_band": "moderate_15_30",
            "occlusion_ratio": 0.21,
            "urban_context": brief.urban_context.to_dict(),
            "camera_recipe": brief.camera_recipe.to_dict(),
            "occlusion_contract": {
                "profile": brief.occlusion_profile,
                "distribution": dict(brief.occlusion_distribution),
                "planned_band": "moderate_15_30",
            },
            "procedural_asset_version": brief.procedural_asset_version,
            "target_building_id": urban_block["target_building_id"],
            "urban_block": urban_block,
            "street_network": network.to_dict(),
            "vehicles": vehicles,
            "vehicle_occlusion": vehicle_occlusion,
            "vegetation": vegetation.to_dict(),
            "vegetation_safety": vegetation_safety,
            "street_furniture": furniture.to_dict(),
            "occlusion_scenario": copy.deepcopy(truth.occlusion_scenario),
            "scenario_id": truth.scenario_id,
            "scene_truth": scene_truth,
        }
        _validate_manifest_contract(record, brief)

        diagnostic = copy.deepcopy(record)
        diagnostic["occlusion_scenario"]["status"] = "failed"
        diagnostic["occlusion_scenario"]["sample_kind"] = "diagnostic"
        diagnostic["occlusion_scenario"]["failure_reasons"] = ["failed"]
        diagnostic["scene_truth"]["occlusion_scenario"] = copy.deepcopy(
            diagnostic["occlusion_scenario"]
        )
        with self.assertRaisesRegex(RuntimeGateError, "diagnostic"):
            _validate_manifest_contract(diagnostic, brief)

        heavy = copy.deepcopy(record)
        heavy["occlusion_scenario"]["combined_floorline_occlusion_ratio"] = 0.31
        heavy["scene_truth"]["occlusion_scenario"] = copy.deepcopy(
            heavy["occlusion_scenario"]
        )
        with self.assertRaisesRegex(RuntimeGateError, "30%"):
            _validate_manifest_contract(heavy, brief)


if __name__ == "__main__":
    unittest.main()
