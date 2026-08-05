from __future__ import annotations

import os
import unittest
from dataclasses import FrozenInstanceError

from facade_synth.contracts import UrbanBlockLayout, UrbanBuildingPlacement, UrbanContextSpec
from facade_synth.urban_block import UrbanBlockGenerator
from facade_synth.seed_v31.blender_scene_v3 import build_blender_structure_scene
from facade_synth.seed_v31.structure_scene import sample_structure_scene_spec


class BR09UrbanBlockTests(unittest.TestCase):
    def test_low_medium_high_density_have_primary_and_stable_layout(self) -> None:
        for density in (0.2, 0.5, 0.9):
            context = UrbanContextSpec(
                block_id=f"block_{density}",
                density=density,
                building_distribution={"adjacent": 0.6, "background": 0.4},
                street_width=12.0,
            )
            first = UrbanBlockGenerator(1001).generate(
                {"width_m": 20.0, "depth_m": 10.0, "height_m": 60.0}, context
            )
            second = UrbanBlockGenerator(1001).generate(
                {"width_m": 20.0, "depth_m": 10.0, "height_m": 60.0}, context
            )
            self.assertEqual(first, second)
            self.assertEqual("primary", first.buildings[0].role)
            self.assertEqual(first.buildings[0].building_id, first.target_building_id)
            self.assertEqual(
                [first.target_building_id],
                [building.building_id for building in first.buildings if building.role == "primary"],
            )
            self.assertFalse(
                any(
                    building.building_id == first.target_building_id
                    for building in first.buildings
                    if building.role != "primary"
                )
            )
            self.assertGreaterEqual(len(first.buildings), 2)
            self.assertEqual(first, UrbanBlockLayout.from_dict(first.to_dict()))

    def test_layout_rejects_missing_mismatched_or_duplicate_primary_identity(self) -> None:
        primary = UrbanBuildingPlacement(
            building_id="target",
            role="primary",
            position=(0.0, 0.0, 10.0),
            rotation=0.0,
            footprint=(20.0, 10.0),
            height=20.0,
            distance_to_camera=40.0,
        )
        other_primary = UrbanBuildingPlacement(
            building_id="other",
            role="primary",
            position=(30.0, 0.0, 10.0),
            rotation=0.0,
            footprint=(10.0, 10.0),
            height=20.0,
            distance_to_camera=50.0,
        )
        values = {
            "block_id": "block",
            "boundary": ((-50.0, -50.0), (50.0, -50.0), (50.0, 50.0), (-50.0, 50.0)),
            "density": 0.5,
            "street_width": 12.0,
            "building_distribution": {"adjacent": 1.0},
            "buildings": (primary,),
        }
        with self.assertRaisesRegex(ValueError, "target_building_id"):
            UrbanBlockLayout(target_building_id="", **values)
        with self.assertRaisesRegex(ValueError, "identify exactly one"):
            UrbanBlockLayout(target_building_id="missing", **values)
        with self.assertRaisesRegex(ValueError, "exactly one primary"):
            UrbanBlockLayout(target_building_id="target", **{**values, "buildings": (primary, other_primary)})

    def test_placements_do_not_overlap(self) -> None:
        context = UrbanContextSpec(
            block_id="dense",
            density=1.0,
            building_distribution={"adjacent": 0.5, "background": 0.5},
        )
        layout = UrbanBlockGenerator(7).generate(
            {"width_m": 24.0, "depth_m": 12.0, "height_m": 80.0}, context
        )
        for index, first in enumerate(layout.buildings):
            for second in layout.buildings[index + 1 :]:
                self.assertFalse(
                    abs(first.position[0] - second.position[0])
                    < (first.footprint[0] + second.footprint[0]) / 2.0 + 0.5
                    and abs(first.position[1] - second.position[1])
                    < (first.footprint[1] + second.footprint[1]) / 2.0 + 0.5
                )

    def test_density_increases_building_count_and_reduces_spacing(self) -> None:
        low = UrbanBlockGenerator(9).generate(
            {"width_m": 20, "depth_m": 10, "height_m": 40},
            UrbanContextSpec(block_id="low", density=0.1),
        )
        high = UrbanBlockGenerator(9).generate(
            {"width_m": 20, "depth_m": 10, "height_m": 40},
            UrbanContextSpec(block_id="high", density=0.9),
        )
        self.assertGreater(len(high.buildings), len(low.buildings))
        self.assertLess(abs(high.buildings[1].position[0]), abs(low.buildings[1].position[0]))

    def test_urban_context_rejects_invalid_block_fields(self) -> None:
        invalid = (
            (lambda: UrbanContextSpec(block_id=""), "block_id"),
            (lambda: UrbanContextSpec(building_distribution={"vehicle": 1.0}), "building_distribution"),
            (lambda: UrbanContextSpec(building_distribution={"adjacent": 0.8}), "building_distribution"),
            (lambda: UrbanContextSpec(street_width=2.9), "street_width"),
        )
        for constructor, message in invalid:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                constructor()

    def test_new_contracts_are_immutable(self) -> None:
        context = UrbanContextSpec(block_id="b1", building_distribution={"adjacent": 1.0})
        layout = UrbanBlockGenerator(1).generate({"width_m": 20, "depth_m": 10, "height_m": 30}, context)
        with self.assertRaises(FrozenInstanceError):
            layout.block_id = "changed"  # type: ignore[misc]
        with self.assertRaises(TypeError):
            layout.building_distribution["adjacent"] = 0.0  # type: ignore[index]


@unittest.skipUnless(
    os.environ.get("BR09_BLENDER_ACCEPTANCE") == "1",
    "set BR09_BLENDER_ACCEPTANCE=1 inside BlenderProc to run BR-09 identity acceptance",
)
class BR09BlenderIdentityTests(unittest.TestCase):
    def test_target_components_and_context_proxies_have_distinct_building_identity(self) -> None:
        import bpy

        spec = sample_structure_scene_spec(
            sample_id="br09_target_identity",
            seed=1001,
            structure_variant="residential_recessed",
            building_use="residential",
            width_px=96,
            height_px=72,
        )
        layout = UrbanBlockGenerator(1001).generate(
            {
                "width_m": spec.label_scene_spec.width_m,
                "depth_m": spec.label_scene_spec.depth_m,
                "height_m": spec.label_scene_spec.total_height_m,
            },
            UrbanContextSpec(block_id="br09_identity", density=0.5),
        )
        build_blender_structure_scene(
            spec,
            width=96,
            height=72,
            render_samples=1,
            urban_block=layout,
        )

        target_objects = [
            obj for obj in bpy.context.scene.objects
            if obj.get("urban_building_role") == "primary"
        ]
        proxies = [
            obj for obj in bpy.context.scene.objects
            if obj.get("urban_building_role") in {"adjacent", "background"}
        ]
        self.assertTrue(target_objects)
        self.assertTrue(proxies)
        self.assertEqual(layout.target_building_id, bpy.context.scene["target_building_id"])
        self.assertTrue(all(obj.get("target_building_id") == layout.target_building_id for obj in target_objects))
        self.assertTrue(all(obj.get("urban_building_id") == layout.target_building_id for obj in target_objects))
        self.assertTrue(all(obj.get("urban_building_id") != layout.target_building_id for obj in proxies))
        self.assertTrue(all(obj.get("target_building_id") is None for obj in proxies))


if __name__ == "__main__":
    unittest.main()
