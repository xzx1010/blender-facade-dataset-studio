from __future__ import annotations

import unittest

from facade_synth.seed_v31.material_library import (
    MATERIAL_LIBRARY_SCHEMA_VERSION,
    MATERIAL_LIBRARY_VERSION,
    MaterialSpec,
    build_material_library,
)


class MaterialLibraryTests(unittest.TestCase):
    def test_library_is_seed_repeatable_and_serializable(self) -> None:
        first = build_material_library(scene_seed=1001, material_variant="concrete_light")
        second = build_material_library(scene_seed=1001, material_variant="concrete_light")
        self.assertEqual(first, second)
        self.assertEqual(first.to_dict(), second.to_dict())
        self.assertEqual(MATERIAL_LIBRARY_SCHEMA_VERSION, first.schema_version)
        self.assertEqual(MATERIAL_LIBRARY_VERSION, first.version)

    def test_seed_only_changes_controlled_micro_surface_parameters(self) -> None:
        first = build_material_library(scene_seed=1001, material_variant="concrete_light")
        second = build_material_library(scene_seed=1002, material_variant="concrete_light")
        first_concrete = next(item for item in first.materials if item.material_id == "concrete_v1")
        second_concrete = next(item for item in second.materials if item.material_id == "concrete_v1")
        self.assertEqual(first_concrete.parameters["base_color"], second_concrete.parameters["base_color"])
        self.assertNotEqual(first_concrete.seed, second_concrete.seed)

    def test_all_required_materials_and_bindings_are_declared(self) -> None:
        library = build_material_library(scene_seed=1001, material_variant="painted_panel")
        material_ids = {item.material_id for item in library.materials}
        self.assertEqual(12, len(material_ids))
        self.assertIn("aluminum_panel_v1", material_ids)
        self.assertEqual("aluminum_panel_v1", library.bindings["facade"])
        self.assertEqual("glass_v1", library.bindings["glass"])
        self.assertEqual("road_v1", library.bindings["road"])
        self.assertEqual("tree_bark_v1", library.bindings["vegetation_bark"])

    def test_invalid_material_parameters_fail_with_field_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "roughness"):
            MaterialSpec(
                material_id="concrete_v1",
                version=MATERIAL_LIBRARY_VERSION,
                seed=1,
                parameters={
                    "base_color": (0.5, 0.5, 0.5, 1.0),
                    "roughness": 1.5,
                    "metallic": 0.0,
                    "normal_strength": 0.1,
                    "scale_m": 0.5,
                    "node_family": "noise_bump",
                },
            )

    def test_unsupported_variant_fails_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "material_variant"):
            build_material_library(scene_seed=1001, material_variant="random_rgb")

    def test_material_specs_are_immutable(self) -> None:
        library = build_material_library(scene_seed=1001, material_variant="concrete_light")
        material = library.materials[0]
        with self.assertRaises(TypeError):
            material.parameters["roughness"] = 0.1  # type: ignore[index]


if __name__ == "__main__":
    unittest.main()
