import unittest

from facade_synth.seed_v31.attachment_geometry import plan_attachments
from facade_synth.seed_v31.blender_scene_v3 import _component_pass_index
from facade_synth.seed_v31.facade_geometry import plan_facade_geometry
from facade_synth.seed_v31.schema import ValidationError, validate_metadata
from facade_synth.seed_v31.structure_scene import sample_structure_scene_spec
from facade_synth.seed_v31.render_outputs import build_projected_sample
from facade_synth.seed_v31.render_outputs_v3 import build_projected_structure_sample


class AttachmentGeometryTests(unittest.TestCase):
    def test_density_none_is_empty(self):
        spec = sample_structure_scene_spec(sample_id="x", seed=1001, structure_variant="residential_recessed")
        self.assertEqual((), plan_attachments(spec).attachments)

    def test_seed_repeat_and_supported_types(self):
        kwargs = dict(sample_id="x", seed=1001, structure_variant="commercial_curtain_wall", attachment_density="high")
        first = plan_attachments(sample_structure_scene_spec(**kwargs), plan_facade_geometry(sample_structure_scene_spec(**kwargs)))
        second = plan_attachments(sample_structure_scene_spec(**kwargs), plan_facade_geometry(sample_structure_scene_spec(**kwargs)))
        self.assertEqual(first, second)
        self.assertTrue({item.attachment_type for item in first.attachments} <= {"air_conditioner", "pipe", "signage", "awning"})

    def test_schema_accepts_attachments_and_rejects_invalid(self):
        spec = sample_structure_scene_spec(sample_id="x", seed=1001, structure_variant="residential_recessed")
        metadata = build_projected_structure_sample(spec, width=768, height=576).metadata
        validate_metadata(metadata)  # old metadata without attachments remains readable
        metadata["scene_truth"] = {
            "component_mask_origin": "blender_object_index_pass",
            "component_class_ids": {name: index for index, name in enumerate(("facade_wall", "window_glass", "window_frame", "door", "balcony", "floor_band", "podium_storefront", "roof_parapet", "background"))},
            "visibility": {"facade_components": 1.0},
            "attachments": [{"attachment_id": "a", "attachment_type": "pipe", "density": "low", "host_object": "wall_core", "floor_id": 0, "position": [0.0, 0.0, 1.0], "orientation": [0.0, 0.0, 0.0]}],
        }
        validate_metadata(metadata)
        metadata["scene_truth"]["attachments"][0]["attachment_type"] = "tree"
        with self.assertRaises(ValidationError):
            validate_metadata(metadata)

    def test_attachment_component_maps_to_background(self):
        class Obj:
            def get(self, key, default=None):
                return "attachment" if key == "semantic_label" else default

        self.assertEqual(0, _component_pass_index(Obj()))


if __name__ == "__main__":
    unittest.main()
