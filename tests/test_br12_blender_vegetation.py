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
from facade_synth.street_network import StreetNetworkGenerator
from facade_synth.urban_block import UrbanBlockGenerator
from facade_synth.vegetation_generator import VegetationGenerator


@unittest.skipUnless(
    os.environ.get("BR12_BLENDER_ACCEPTANCE") == "1",
    "set BR12_BLENDER_ACCEPTANCE=1 inside BlenderProc to run BR-12 vegetation acceptance",
)
class BR12BlenderVegetationTests(unittest.TestCase):
    def test_vegetation_is_grounded_background_traceable_and_safe(self) -> None:
        import bpy

        context = UrbanContextSpec(
            environment_type="urban_secondary_arterial",
            block_id="br12_blender",
            density=0.5,
            vegetation_density=0.55,
            camera_source="vehicle_mounted",
            building_distribution={"adjacent": 0.6, "background": 0.4},
            street_width=18.0,
        )
        spec = sample_structure_scene_spec(
            sample_id="br12_blender",
            seed=1001,
            structure_variant="residential_recessed",
            building_use="residential",
            width_px=160,
            height_px=120,
        )
        camera_to_world = np.linalg.inv(np.asarray(spec.label_scene_spec.camera_world_to_camera))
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
            block, camera, context.camera_source, context.street_width, context.environment_type
        )
        layout = VegetationGenerator(1001).generate(
            block, network, camera, context.vegetation_density
        )
        self.assertTrue(layout.instances)
        build_blender_structure_scene(
            spec,
            width=160,
            height=120,
            render_samples=1,
            urban_block=block,
            street_network=network,
            vegetation_layout=layout,
        )
        objects = [obj for obj in bpy.context.scene.objects if obj.get("vegetation_id")]
        self.assertTrue(objects)
        self.assertEqual({item.vegetation_id for item in layout.instances}, {obj["vegetation_id"] for obj in objects})
        self.assertTrue(all(obj.get("semantic_label") == "vegetation" for obj in objects))
        self.assertTrue(all(_component_pass_index(obj) == 0 for obj in objects))
        self.assertTrue(all(obj.get("target_building_id") is None for obj in objects))
        trunks = [obj for obj in objects if obj.get("vegetation_part") == "trunk"]
        grass = [obj for obj in objects if obj.get("vegetation_part") == "grass_patch"]
        self.assertTrue(trunks)
        self.assertTrue(grass)
        self.assertGreaterEqual(min(obj.location.z - obj.dimensions.z / 2.0 for obj in trunks + grass), -0.01)

        base = build_projected_sample(spec.label_scene_spec, width=160, height=120)
        projected = tuple(
            tuple((int(point[0]), int(point[1])) for point in boundary["projected_polyline_px"])
            for boundary in base.metadata["geometry"]["floorline_boundaries"]
        )
        truth = render_visible_component_scene_truth(
            width=160,
            height=120,
            projected_floorlines=projected,
            vegetation_attempt_count=1,
        )
        self.assertEqual(layout.to_dict(), truth.vegetation)
        self.assertIsNotNone(truth.vegetation_safety)
        self.assertEqual("passed", truth.vegetation_safety["status"])
        self.assertLessEqual(truth.vegetation_facade_occlusion_ratio, 0.15)
        self.assertLessEqual(truth.vegetation_floorline_occlusion_ratio, 0.15)
        self.assertLessEqual(truth.vegetation_safety["max_window_occlusion_ratio"], 0.30)
        self.assertTrue(set(np.unique(truth.component_mask)).issubset(set(range(9))))
        metadata = build_projected_structure_sample(
            spec,
            width=160,
            height=120,
            component_semantic_mask=truth.component_mask,
            scene_truth=truth,
        ).metadata
        validate_metadata(metadata)


if __name__ == "__main__":
    unittest.main()
