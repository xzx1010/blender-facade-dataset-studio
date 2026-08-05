from __future__ import annotations

import os
import unittest

import numpy as np

from facade_synth.contracts import UrbanContextSpec
from facade_synth.seed_v31.blender_scene_v3 import (
    _component_pass_index,
    build_blender_structure_scene,
    render_visible_component_scene_truth,
)
from facade_synth.seed_v31.render_outputs import build_projected_sample
from facade_synth.seed_v31.render_outputs_v3 import build_projected_structure_sample
from facade_synth.seed_v31.schema import validate_metadata
from facade_synth.seed_v31.structure_scene import sample_structure_scene_spec
from facade_synth.street_furniture import StreetFurnitureGenerator
from facade_synth.street_network import StreetNetworkGenerator
from facade_synth.urban_block import UrbanBlockGenerator
from facade_synth.vegetation_generator import VegetationGenerator
from facade_synth.vehicle_generator import VehicleGenerator


@unittest.skipUnless(
    os.environ.get("BR13_BLENDER_ACCEPTANCE") == "1",
    "set BR13_BLENDER_ACCEPTANCE=1 inside BlenderProc to run BR-13 acceptance",
)
class BR13BlenderAcceptanceTests(unittest.TestCase):
    def test_facilities_are_background_and_combined_truth_is_traceable(self) -> None:
        import bpy

        context = UrbanContextSpec(
            environment_type="urban_secondary_arterial",
            block_id="br13_blender",
            density=0.5,
            vegetation_density=0.65,
            street_furniture_density=0.85,
            camera_source="vehicle_mounted",
            building_distribution={"adjacent": 0.6, "background": 0.4},
            street_width=18.0,
        )
        spec = sample_structure_scene_spec(
            sample_id="br13_blender",
            seed=1001,
            structure_variant="residential_recessed",
            building_use="residential",
            width_px=192,
            height_px=144,
        )
        camera_to_world = np.linalg.inv(
            np.asarray(spec.label_scene_spec.camera_world_to_camera)
        )
        camera = tuple(float(value) for value in camera_to_world[:3, 3])
        block = UrbanBlockGenerator(1001).generate(
            {
                "width_m": spec.label_scene_spec.width_m,
                "depth_m": spec.label_scene_spec.depth_m,
                "height_m": spec.label_scene_spec.total_height_m,
            },
            context,
            camera_position=camera,
        )
        network = StreetNetworkGenerator(1001).generate(
            block,
            camera,
            context.camera_source,
            context.street_width,
            context.environment_type,
        )
        vehicles = VehicleGenerator(1001).generate(
            network,
            block,
            camera,
            max_vehicles=2,
            preferred_vehicle_types=("truck", "SUV"),
            preferred_target_offset_ratios=(-0.22, 0.22),
        )
        vegetation = VegetationGenerator(1001).generate(
            block, network, camera, context.vegetation_density
        )
        furniture = StreetFurnitureGenerator(1001).generate(
            network,
            block,
            camera,
            context.street_furniture_density,
            reserved_bboxes=tuple(item.bbox3d for item in vehicles.vehicles)
            + tuple(item.bbox3d for item in vegetation.instances),
        )
        self.assertTrue(furniture.instances)
        build_blender_structure_scene(
            spec,
            width=192,
            height=144,
            render_samples=1,
            urban_block=block,
            street_network=network,
            vehicle_layout=vehicles,
            vegetation_layout=vegetation,
            street_furniture_layout=furniture,
        )
        street_objects = [
            obj
            for obj in bpy.context.scene.objects
            if obj.get("semantic_label") == "street_object"
            and obj.get("street_object_id")
        ]
        self.assertTrue(street_objects)
        self.assertEqual(
            {item.street_object_id for item in furniture.instances},
            {str(obj["street_object_id"]) for obj in street_objects},
        )
        self.assertTrue(
            all(obj.get("semantic_label") == "street_object" for obj in street_objects)
        )
        self.assertTrue(all(_component_pass_index(obj) == 0 for obj in street_objects))
        self.assertTrue(all(obj.get("target_building_id") is None for obj in street_objects))
        self.assertGreaterEqual(
            min(obj.location.z - obj.dimensions.z / 2.0 for obj in street_objects),
            -0.01,
        )

        base = build_projected_sample(spec.label_scene_spec, width=192, height=144)
        projected = tuple(
            tuple(
                (int(point[0]), int(point[1]))
                for point in boundary["projected_polyline_px"]
            )
            for boundary in base.metadata["geometry"]["floorline_boundaries"]
        )
        truth = render_visible_component_scene_truth(
            width=192,
            height=144,
            projected_floorlines=projected,
            occlusion_scenario_level="Level3",
            occlusion_scenario_attempt_index=0,
        )
        self.assertEqual(furniture.to_dict(), truth.street_furniture)
        self.assertIsNotNone(truth.occlusion_scenario)
        self.assertEqual("Level3", truth.occlusion_scenario["level"])
        self.assertEqual(truth.scenario_id, truth.occlusion_scenario["scenario_id"])
        self.assertLessEqual(
            truth.occlusion_scenario["combined_floorline_occlusion_ratio"], 1.0
        )
        self.assertEqual(
            {"vehicle", "vegetation", "street_object"},
            {item["source_type"] for item in truth.occlusion_scenario["sources"]},
        )
        per_object_ids = {
            item["object_id"] for item in truth.occlusion_scenario["per_object"]
        }
        self.assertTrue(
            {item.street_object_id for item in furniture.instances} <= per_object_ids
        )
        self.assertTrue(set(np.unique(truth.component_mask)).issubset(set(range(9))))
        metadata = build_projected_structure_sample(
            spec,
            width=192,
            height=144,
            component_semantic_mask=truth.component_mask,
            scene_truth=truth,
        ).metadata
        validate_metadata(metadata)


if __name__ == "__main__":
    unittest.main()
