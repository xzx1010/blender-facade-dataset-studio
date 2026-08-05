from __future__ import annotations

import os
import unittest

import numpy as np

from facade_synth.seed_v31.blender_scene_v3 import (
    COMPONENT_CLASSES,
    build_blender_structure_scene,
    render_visible_component_scene_truth,
)
from facade_synth.seed_v31.structure_scene import sample_structure_scene_spec


@unittest.skipUnless(
    os.environ.get("BR05_BLENDER_ACCEPTANCE") == "1",
    "set BR05_BLENDER_ACCEPTANCE=1 inside BlenderProc to run BR-05 geometry acceptance",
)
class BR05BlenderGeometryTests(unittest.TestCase):
    def test_detailed_geometry_has_stable_objects_and_valid_component_truth(self) -> None:
        import bpy

        spec = sample_structure_scene_spec(
            sample_id="br05_blender_geometry",
            seed=1514,
            structure_variant="balcony_residential",
            building_use="residential",
            width_px=192,
            height_px=144,
        )
        build_blender_structure_scene(
            spec,
            width=192,
            height=144,
            render_samples=1,
            occlusion_band="clear",
            geometry_profile="detailed_v1",
        )

        details = [obj for obj in bpy.context.scene.objects if obj.get("stable_id")]
        stable_ids = [str(obj["stable_id"]) for obj in details]
        self.assertTrue(details)
        self.assertEqual(len(stable_ids), len(set(stable_ids)))
        self.assertEqual("detailed_v1", bpy.context.scene["facade_geometry_profile"])
        self.assertEqual(len(details), int(bpy.context.scene["facade_geometry_part_count"]))

        truth = render_visible_component_scene_truth(width=192, height=144)
        self.assertEqual((144, 192), truth.component_mask.shape)
        self.assertTrue(set(np.unique(truth.component_mask)).issubset(set(range(len(COMPONENT_CLASSES)))))
        self.assertGreater(np.count_nonzero(truth.component_mask == COMPONENT_CLASSES.index("facade_wall")), 0)
        self.assertGreater(np.count_nonzero(truth.component_mask == COMPONENT_CLASSES.index("window_glass")), 0)
        self.assertGreater(np.count_nonzero(truth.component_mask == COMPONENT_CLASSES.index("window_frame")), 0)
        self.assertGreater(np.count_nonzero(truth.component_mask == COMPONENT_CLASSES.index("background")), 0)


if __name__ == "__main__":
    unittest.main()
