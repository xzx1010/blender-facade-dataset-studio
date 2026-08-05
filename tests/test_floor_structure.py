from __future__ import annotations

import math
import copy
import unittest

from facade_synth.seed_v31.blender_scene import sample_scene_spec
from facade_synth.seed_v31.render_outputs import build_projected_sample
from facade_synth.seed_v31.schema import ValidationError, validate_metadata
from facade_synth.seed_v31.structure_scene import sample_structure_scene_spec


class FloorStructureTests(unittest.TestCase):
    def test_floor_height_sum(self) -> None:
        for building_use, archetype in _BUILDINGS:
            with self.subTest(building_use=building_use):
                spec = sample_scene_spec(
                    sample_id=f"{building_use}_sample",
                    seed=1201,
                    archetype=archetype,
                    building_use=building_use,
                )

                self.assertTrue(
                    math.isclose(
                        spec.total_height_m,
                        sum(floor.floor_height for floor in spec.resolved_floors),
                        abs_tol=1e-9,
                    )
                )
                self.assertTrue(
                    math.isclose(
                        spec.total_height_m,
                        spec.resolved_floors[-1].floor_top,
                        abs_tol=1e-9,
                    )
                )

    def test_floor_order(self) -> None:
        for building_use, archetype in _BUILDINGS:
            with self.subTest(building_use=building_use):
                spec = sample_scene_spec(
                    sample_id=f"{building_use}_sample",
                    seed=1202,
                    archetype=archetype,
                    building_use=building_use,
                )

                self.assertEqual(tuple(range(spec.floor_count)), tuple(f.floor_id for f in spec.resolved_floors))
                self.assertEqual(0.0, spec.resolved_floors[0].floor_bottom)
                for lower, upper in zip(spec.resolved_floors, spec.resolved_floors[1:]):
                    self.assertEqual(lower.floor_top, upper.floor_bottom)
                    self.assertLess(lower.floor_bottom, lower.floor_top)

    def test_seed_repeat(self) -> None:
        first = sample_scene_spec(
            sample_id="office_sample",
            seed=1203,
            archetype="commercial_grid",
            building_use="office",
        )
        second = sample_scene_spec(
            sample_id="office_sample",
            seed=1203,
            archetype="commercial_grid",
            building_use="office",
        )

        self.assertEqual(first, second)

    def test_all_required_floor_types_are_generated(self) -> None:
        generated: set[str] = set()
        for building_use, archetype in _BUILDINGS:
            for seed in range(1200, 1220):
                spec = sample_scene_spec(
                    sample_id=f"{building_use}_{seed}",
                    seed=seed,
                    archetype=archetype,
                    building_use=building_use,
                )
                generated.update(floor.floor_type for floor in spec.resolved_floors)

        self.assertTrue(
            {"standard", "commercial_ground", "double_height", "mechanical", "transfer"}.issubset(generated)
        )

    def test_windows_remain_inside_their_floor(self) -> None:
        for building_use, archetype in _BUILDINGS:
            spec = sample_scene_spec(
                sample_id=f"{building_use}_sample",
                seed=1204,
                archetype=archetype,
                building_use=building_use,
            )
            floors = {floor.floor_id: floor for floor in spec.resolved_floors}
            for window in spec.windows:
                floor = floors[window.floor_index]
                zs = [point[2] for point in window.corners_world]
                self.assertGreaterEqual(min(zs), floor.floor_bottom)
                self.assertLessEqual(max(zs), floor.floor_top)

    def test_uniform_legacy_mode_remains_available(self) -> None:
        spec = sample_scene_spec(
            sample_id="legacy_sample",
            seed=1205,
            archetype="slab_flat_roof",
            building_use="residential",
            floor_mode="uniform_legacy",
        )

        self.assertEqual("uniform_legacy", spec.floor_mode)
        self.assertEqual(1, len({floor.floor_height for floor in spec.resolved_floors}))

    def test_structure_entry_accepts_all_building_uses(self) -> None:
        variants = {
            "residential": "residential_recessed",
            "office": "commercial_curtain_wall",
            "commercial": "commercial_curtain_wall",
            "mixed_use": "podium_mixed_use",
        }
        for building_use, variant in variants.items():
            with self.subTest(building_use=building_use):
                spec = sample_structure_scene_spec(
                    sample_id=f"{building_use}_structure",
                    seed=1206,
                    structure_variant=variant,
                    building_use=building_use,
                    width_px=192,
                    height_px=144,
                )
                self.assertEqual(building_use, spec.label_scene_spec.building_use)

    def test_balconies_remain_inside_standard_floors(self) -> None:
        spec = sample_structure_scene_spec(
            sample_id="balcony_structure",
            seed=1207,
            structure_variant="balcony_residential",
            building_use="residential",
        )
        floors = {floor.floor_id: floor for floor in spec.label_scene_spec.resolved_floors}
        for balcony in spec.balconies:
            floor = floors[balcony.floor_index]
            bottom = balcony.center_world[2] - balcony.height_m / 2.0
            top = balcony.center_world[2] + balcony.height_m / 2.0
            self.assertEqual("standard", floor.floor_type)
            self.assertGreaterEqual(bottom, floor.floor_bottom)
            self.assertLessEqual(top, floor.floor_top)

    def test_metadata_records_floor_truth_and_accepts_legacy_payload(self) -> None:
        spec = sample_scene_spec(
            sample_id="metadata_sample",
            seed=1208,
            archetype="podium_tower",
            building_use="mixed_use",
            width_px=192,
            height_px=144,
        )
        metadata = build_projected_sample(spec, width=192, height=144).metadata

        self.assertEqual(spec.total_height_m, metadata["building"]["total_height_m"])
        self.assertEqual(spec.floor_count, len(metadata["building"]["floors"]))
        legacy = copy.deepcopy(metadata)
        for key in ("total_height_m", "building_use", "floor_mode", "floors"):
            legacy["building"].pop(key)
        validate_metadata(legacy)

    def test_metadata_rejects_noncontiguous_floor_truth(self) -> None:
        spec = sample_scene_spec(
            sample_id="invalid_metadata_sample",
            seed=1209,
            archetype="commercial_grid",
            building_use="commercial",
            width_px=192,
            height_px=144,
        )
        metadata = build_projected_sample(spec, width=192, height=144).metadata
        metadata["building"]["floors"][1]["floor_bottom"] += 0.25

        with self.assertRaisesRegex(ValidationError, "elevation must equal floor_bottom"):
            validate_metadata(metadata)


_BUILDINGS = (
    ("residential", "slab_flat_roof"),
    ("office", "commercial_grid"),
    ("commercial", "commercial_grid"),
    ("mixed_use", "podium_tower"),
)


if __name__ == "__main__":
    unittest.main()
