from __future__ import annotations

import os
import unittest

import numpy as np

from facade_synth.seed_v31.blender_scene_v3 import (
    COMPONENT_CLASSES,
    build_blender_structure_scene,
    render_visible_component_scene_truth,
)
from facade_synth.seed_v31.material_library import MATERIAL_IDS, MATERIAL_LIBRARY_VERSION, validate_blender_material
from facade_synth.seed_v31.structure_scene import sample_structure_scene_spec


@unittest.skipUnless(
    os.environ.get("BR06_BLENDER_ACCEPTANCE") == "1",
    "set BR06_BLENDER_ACCEPTANCE=1 inside BlenderProc to run BR-06 material acceptance",
)
class BR06BlenderMaterialTests(unittest.TestCase):
    def test_procedural_materials_are_traceable_and_do_not_change_masks(self) -> None:
        import bpy

        spec = sample_structure_scene_spec(
            sample_id="br06_materials",
            seed=1601,
            structure_variant="podium_mixed_use",
            building_use="mixed_use",
            width_px=96,
            height_px=72,
        )
        build_blender_structure_scene(
            spec,
            width=96,
            height=72,
            render_samples=1,
            occlusion_band="clear",
            geometry_profile="detailed_v1",
            asset_paths=(),
        )
        materials = [material for material in bpy.data.materials if material.get("material_id")]
        self.assertGreaterEqual(len(materials), 8)
        for material in materials:
            validate_blender_material(material)
            self.assertIn(material["material_id"], MATERIAL_IDS)
            self.assertEqual(MATERIAL_LIBRARY_VERSION, material["material_version"])
            self.assertIsInstance(material["material_seed"], int)
            self.assertIn("MetricCoordinates", {node.name for node in material.node_tree.nodes})
            self.assertFalse(any(node.type == "TEX_IMAGE" for node in material.node_tree.nodes))

        if os.environ.get("BR06_MATERIAL_BUILD_ONLY") != "1":
            truth = render_visible_component_scene_truth(width=96, height=72)
            self.assertTrue(set(np.unique(truth.component_mask)).issubset(set(range(len(COMPONENT_CLASSES)))))


if __name__ == "__main__":
    unittest.main()
