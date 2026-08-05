from __future__ import annotations

import copy
import unittest

import numpy as np

from facade_synth.contracts import GenerationBrief, TaskKind, UrbanContextSpec
from facade_synth.packages import RuntimeGateError, _validate_manifest_contract
from facade_synth.seed_v31.blender_scene_v3 import SceneTruthRender
from facade_synth.seed_v31.render_outputs_v3 import build_projected_structure_sample
from facade_synth.seed_v31.schema import ValidationError, validate_metadata
from facade_synth.seed_v31.structure_scene import sample_structure_scene_spec
from facade_synth.street_network import StreetNetworkGenerator
from facade_synth.urban_block import UrbanBlockGenerator
from facade_synth.vegetation_generator import VegetationGenerator


def _brief(density: float = 0.5) -> GenerationBrief:
    return GenerationBrief(
        task=TaskKind.BUILDING_USE,
        output_target=3,
        split_ratio={"train": 1.0, "validation": 0.0, "test": 0.0},
        building_use_distribution={"residential": 1.0},
        urban_context=UrbanContextSpec(
            environment_type="urban_secondary_arterial",
            block_id="br12_schema",
            density=0.5,
            vegetation_density=density,
            camera_source="vehicle_mounted",
            building_distribution={"adjacent": 0.6, "background": 0.4},
            street_width=18.0,
        ),
    )


def _safety(layout) -> dict[str, object]:
    return {
        "controller_version": "vegetation_safety/v1",
        "attempt_count": 1,
        "vegetation_facade_occlusion_ratio": 0.05,
        "vegetation_floorline_occlusion_ratio": 0.04,
        "vegetation_window_occlusion_ratio": 0.03,
        "max_window_occlusion_ratio": 0.10,
        "assessed_window_count": 12,
        "status": "passed",
        "sample_kind": "trainable",
        "failure_reasons": [],
        "per_vegetation": [
            {
                "vegetation_id": item.vegetation_id,
                "facade_occlusion_contribution": 0.01,
                "floorline_occlusion_contribution": 0.01,
                "window_occlusion_contribution": 0.01,
            }
            for item in layout.instances
        ],
        "baseline_floorline_length": 100.0,
        "visible_floorline_length": 96.0,
    }


class BR12VegetationSchemaTests(unittest.TestCase):
    def _truth(self):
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
        layout = VegetationGenerator(1001).generate(block, network, camera, 0.5)
        truth = SceneTruthRender(
            component_mask=np.full((72, 96), 8, dtype=np.uint8),
            occlusion_ratio=0.05,
            occluder_variant="vegetation_medium",
            visibility={"facade_components": 0.95},
            lighting_recipe={
                "sun_elevation_deg": 45.0,
                "relative_azimuth_deg": 0.0,
                "energy": 2.0,
                "world_strength": 0.7,
                "exposure_ev": 0.4,
                "colour_temperature_k": 5700.0,
                "intensity_scale": 1.0,
            },
            urban_block=block.to_dict(),
            street_network=network.to_dict(),
            vegetation=layout.to_dict(),
            vegetation_safety=_safety(layout),
            vegetation_facade_occlusion_ratio=0.05,
            vegetation_floorline_occlusion_ratio=0.04,
        )
        return brief, layout, truth

    def test_metadata_round_trip_and_invalid_values(self) -> None:
        _brief_value, layout, truth = self._truth()
        spec = sample_structure_scene_spec(sample_id="br12_schema", seed=1001, width_px=96, height_px=72)
        metadata = build_projected_structure_sample(spec, width=96, height=72, scene_truth=truth).metadata
        validate_metadata(metadata)
        self.assertEqual(layout.to_dict(), metadata["scene_truth"]["vegetation"])

        invalid = copy.deepcopy(metadata)
        invalid["scene_truth"]["vegetation"]["instances"][0]["species_type"] = "palm"
        with self.assertRaisesRegex(ValidationError, "species_type"):
            validate_metadata(invalid)

        invalid = copy.deepcopy(metadata)
        invalid["scene_truth"]["vegetation_safety"]["max_window_occlusion_ratio"] = 1.1
        with self.assertRaisesRegex(ValidationError, "max_window"):
            validate_metadata(invalid)

    def test_old_context_and_confirmed_hash_remain_readable(self) -> None:
        brief = _brief(0.0)
        old_payload = brief.to_dict()
        old_payload["urban_context"].pop("vegetation_density")
        loaded = GenerationBrief.from_dict(old_payload)
        self.assertEqual(0.0, loaded.urban_context.vegetation_density)
        self.assertTrue(loaded.supports_pre_vegetation_brief_hash)

    def test_manifest_1_6_accepts_trainable_and_rejects_unsafe_vegetation(self) -> None:
        brief, layout, truth = self._truth()
        block = copy.deepcopy(truth.urban_block)
        block["occlusion_ratio"] = 0.05
        vehicles = {
            "schema_version": "procedural_vehicles/v1",
            "version": "1.0.0",
            "seed": 1001,
            "layout_id": "empty_vehicles",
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
            "total_facade_occlusion_ratio": 0.05,
        }
        record = {
            "manifest_schema_version": "1.6",
            "task": brief.task.value,
            "occlusion_band": "light_0_15",
            "occlusion_ratio": 0.05,
            "urban_context": brief.urban_context.to_dict(),
            "camera_recipe": brief.camera_recipe.to_dict(),
            "occlusion_contract": {
                "profile": brief.occlusion_profile,
                "distribution": dict(brief.occlusion_distribution),
                "planned_band": "light_0_15",
            },
            "procedural_asset_version": brief.procedural_asset_version,
            "target_building_id": block["target_building_id"],
            "urban_block": block,
            "street_network": truth.street_network,
            "vehicles": vehicles,
            "vehicle_occlusion": vehicle_occlusion,
            "vegetation": layout.to_dict(),
            "vegetation_safety": truth.vegetation_safety,
            "scene_truth": {
                "urban_block": copy.deepcopy(block),
                "street_network": copy.deepcopy(truth.street_network),
                "vehicles": copy.deepcopy(vehicles),
                "vehicle_occlusion": copy.deepcopy(vehicle_occlusion),
                "vegetation": layout.to_dict(),
                "vegetation_safety": copy.deepcopy(truth.vegetation_safety),
            },
        }
        _validate_manifest_contract(record, brief)
        unsafe = copy.deepcopy(record)
        unsafe["vegetation_safety"]["max_window_occlusion_ratio"] = 0.31
        unsafe["scene_truth"]["vegetation_safety"] = copy.deepcopy(unsafe["vegetation_safety"])
        with self.assertRaisesRegex(RuntimeGateError, "window"):
            _validate_manifest_contract(unsafe, brief)


if __name__ == "__main__":
    unittest.main()
