from __future__ import annotations

import unittest

import numpy as np

from facade_synth.seed_v31.facade_geometry import (
    boxes_overlap_volume,
    plan_facade_geometry,
)
from facade_synth.seed_v31.blender_scene_v3 import (
    COMPONENT_CLASSES,
    _OBJECT_COMPONENTS,
    _component_pass_index,
)
from facade_synth.seed_v31.render_outputs import build_projected_sample
from facade_synth.seed_v31.render_outputs_v3 import build_projected_structure_sample
from facade_synth.seed_v31.structure_scene import sample_structure_scene_spec


class FacadeGeometryTests(unittest.TestCase):
    def test_geometry_plan_is_seed_repeatable_with_stable_unique_ids(self) -> None:
        first = _plan("balcony_residential", "residential", seed=1501)
        second = _plan("balcony_residential", "residential", seed=1501)

        self.assertEqual(first, second)
        stable_ids = [part.stable_id for part in first.parts]
        self.assertEqual(len(stable_ids), len(set(stable_ids)))

    def test_detail_seed_does_not_change_window_instances_across_view_family(self) -> None:
        identities = []
        for view_band in ("frontal", "light_medium_oblique", "strong_oblique"):
            spec = sample_structure_scene_spec(
                sample_id=f"geometry_{view_band}",
                seed=1502,
                structure_variant="commercial_curtain_wall",
                building_use="office",
                view_band=view_band,
            )
            plan = plan_facade_geometry(spec)
            identities.append(
                tuple(
                    (part.stable_id, part.window_instance_id, part.floor_index, part.column_index)
                    for part in plan.window_parts
                )
            )

        self.assertEqual(identities[0], identities[1])
        self.assertEqual(identities[1], identities[2])

    def test_all_floor_owned_parts_stay_inside_their_floor(self) -> None:
        for variant, building_use in _VARIANTS:
            with self.subTest(variant=variant):
                spec = sample_structure_scene_spec(
                    sample_id=f"{variant}_floor_bounds",
                    seed=1503,
                    structure_variant=variant,
                    building_use=building_use,
                )
                plan = plan_facade_geometry(spec)
                floors = {floor.floor_id: floor for floor in spec.label_scene_spec.resolved_floors}
                for part in plan.parts:
                    if part.floor_index is None:
                        continue
                    floor = floors[part.floor_index]
                    bottom = part.location[2] - part.dimensions[2] / 2.0
                    top = part.location[2] + part.dimensions[2] / 2.0
                    self.assertGreaterEqual(bottom, floor.floor_bottom - 1e-6)
                    self.assertLessEqual(top, floor.floor_top + 1e-6)

    def test_window_glass_does_not_intersect_wall_panels(self) -> None:
        for variant, building_use in _VARIANTS:
            with self.subTest(variant=variant):
                plan = _plan(variant, building_use, seed=1504)
                glass_parts = [part for part in plan.window_parts if part.family == "window_glass"]
                self.assertTrue(glass_parts)
                for glass in glass_parts:
                    self.assertFalse(
                        any(boxes_overlap_volume(glass, wall, tolerance=1e-5) for wall in plan.wall_parts)
                    )

    def test_window_glass_is_recessed_behind_the_facade_plane(self) -> None:
        for variant, building_use in _VARIANTS:
            with self.subTest(variant=variant):
                spec = sample_structure_scene_spec(
                    sample_id=f"{variant}_recess",
                    seed=1515,
                    structure_variant=variant,
                    building_use=building_use,
                )
                plan = plan_facade_geometry(spec)
                glass_by_id = {
                    part.window_instance_id: part
                    for part in plan.window_parts
                    if part.family == "window_glass"
                }
                for window in spec.windows:
                    glass = glass_by_id[window.instance_id]
                    opening_y = window.opening_corners_world[0][1]
                    self.assertGreater(glass.location[1], opening_y + 0.04)

    def test_balcony_structure_is_attached_and_complete(self) -> None:
        spec = None
        for seed in range(1505, 1525):
            candidate = sample_structure_scene_spec(
                sample_id="balcony_attachment",
                seed=seed,
                structure_variant="balcony_residential",
                building_use="residential",
            )
            if candidate.balconies:
                spec = candidate
                break
        self.assertIsNotNone(spec)
        plan = plan_facade_geometry(spec)
        slabs = [part for part in plan.balcony_parts if part.family == "balcony_slab"]
        self.assertTrue(slabs)
        for slab in slabs:
            prefix = slab.stable_id.removesuffix("_slab")
            related = [part for part in plan.balcony_parts if part.stable_id.startswith(prefix)]
            self.assertGreaterEqual(len(related), 4)
            self.assertGreaterEqual(slab.location[1] + slab.dimensions[1] / 2.0, -0.02)

    def test_existing_floor_boundaries_are_not_changed_by_detail_plan(self) -> None:
        spec = sample_structure_scene_spec(
            sample_id="floorline_stability",
            seed=1506,
            structure_variant="podium_mixed_use",
            building_use="mixed_use",
        )
        before = spec.label_scene_spec.resolved_floor_boundaries
        plan_facade_geometry(spec)
        self.assertEqual(before, spec.label_scene_spec.resolved_floor_boundaries)

    def test_new_detail_families_map_to_the_frozen_component_vocabulary(self) -> None:
        expected = (
            "facade_wall",
            "window_glass",
            "window_frame",
            "door",
            "balcony",
            "floor_band",
            "podium_storefront",
            "roof_parapet",
            "background",
        )
        self.assertEqual(expected, COMPONENT_CLASSES)
        for variant, building_use in _VARIANTS:
            plan = _plan(variant, building_use, seed=1507)
            for part in plan.parts:
                self.assertIn(part.semantic_label, _OBJECT_COMPONENTS)
                self.assertIn(_OBJECT_COMPONENTS[part.semantic_label], COMPONENT_CLASSES)

    def test_window_and_wall_labels_preserve_existing_task_meaning(self) -> None:
        plan = _plan("commercial_curtain_wall", "office", seed=1508)
        glass = [part for part in plan.window_parts if part.family == "window_glass"]
        reveals = [part for part in plan.window_parts if part.family == "window_reveal"]
        frames = [part for part in plan.window_parts if part.family != "window_glass" and part.family != "window_reveal"]
        self.assertTrue(glass and reveals and frames)
        self.assertTrue(all(part.semantic_label == "window" for part in glass))
        self.assertTrue(all(part.semantic_label == "facade" for part in reveals))
        self.assertTrue(all(part.semantic_label == "window_detail" for part in frames))
        self.assertTrue(all(part.semantic_label in {"facade", "podium_storefront"} for part in plan.wall_parts))

    def test_only_explicit_non_target_detail_uses_background_mapping(self) -> None:
        plan = _plan("podium_mixed_use", "mixed_use", seed=1509)
        background_parts = [
            part for part in plan.parts if _OBJECT_COMPONENTS[part.semantic_label] == "background"
        ]
        self.assertEqual(["entrance_canopy"], [part.stable_id for part in background_parts])

    def test_unknown_semantic_labels_fail_closed(self) -> None:
        class _Object(dict):
            pass

        with self.assertRaisesRegex(ValueError, "unmapped semantic_label"):
            _component_pass_index(_Object(semantic_label="unexpected_detail"))

    def test_entrance_does_not_intersect_window_openings(self) -> None:
        for variant, building_use in _VARIANTS:
            with self.subTest(variant=variant):
                spec = sample_structure_scene_spec(
                    sample_id=f"{variant}_entrance",
                    seed=1510,
                    structure_variant=variant,
                    building_use=building_use,
                )
                plan = plan_facade_geometry(spec)
                door = next(part for part in plan.entrance_parts if part.family == "entrance_door")
                for window in spec.windows:
                    if window.floor_index != 0:
                        continue
                    xs = [point[0] for point in window.opening_corners_world]
                    zs = [point[2] for point in window.opening_corners_world]
                    door_x0 = door.location[0] - door.dimensions[0] / 2.0
                    door_x1 = door.location[0] + door.dimensions[0] / 2.0
                    door_z0 = door.location[2] - door.dimensions[2] / 2.0
                    door_z1 = door.location[2] + door.dimensions[2] / 2.0
                    overlap = min(door_x1, max(xs)) > max(door_x0, min(xs)) and min(door_z1, max(zs)) > max(door_z0, min(zs))
                    self.assertFalse(overlap)

    def test_dense_commercial_ground_floor_reserves_an_entrance_bay(self) -> None:
        spec = sample_structure_scene_spec(
            sample_id="facade_000033_frontal",
            seed=31034,
            structure_variant="commercial_curtain_wall",
            building_use="commercial",
            view_band="frontal",
        )

        plan = plan_facade_geometry(spec)

        self.assertEqual(
            tuple(range(1, len(spec.windows) + 1)),
            tuple(window.instance_id for window in spec.windows),
        )
        door = next(part for part in plan.entrance_parts if part.family == "entrance_door")
        door_x0 = door.location[0] - door.dimensions[0] / 2.0
        door_x1 = door.location[0] + door.dimensions[0] / 2.0
        for window in spec.windows:
            if window.floor_index != 0:
                continue
            xs = [point[0] for point in window.opening_corners_world]
            self.assertFalse(min(door_x1, max(xs)) > max(door_x0, min(xs)))

    def test_roof_details_do_not_change_total_height_or_floor_truth(self) -> None:
        spec = sample_structure_scene_spec(
            sample_id="roof_details",
            seed=1511,
            structure_variant="residential_recessed",
            building_use="residential",
        )
        height = spec.label_scene_spec.total_height_m
        floors = spec.label_scene_spec.resolved_floors
        plan = plan_facade_geometry(spec)
        self.assertEqual(height, spec.label_scene_spec.total_height_m)
        self.assertEqual(floors, spec.label_scene_spec.resolved_floors)
        self.assertTrue(all(part.location[2] + part.dimensions[2] / 2.0 > height for part in plan.roof_parts))

    def test_br00_floorline_heatmap_and_polylines_are_unchanged_without_visibility_pass(self) -> None:
        spec = sample_structure_scene_spec(
            sample_id="br00_floorline_regression",
            seed=1512,
            structure_variant="podium_mixed_use",
            building_use="mixed_use",
            width_px=192,
            height_px=144,
        )
        before = build_projected_sample(spec.label_scene_spec, width=192, height=144)
        plan_facade_geometry(spec)
        after = build_projected_structure_sample(spec, width=192, height=144)

        self.assertEqual(
            before.metadata["geometry"]["floorline_polylines_px"],
            after.metadata["geometry"]["floorline_polylines_px"],
        )
        self.assertEqual(
            before.metadata["geometry"]["floorline_boundaries"],
            after.metadata["geometry"]["floorline_boundaries"],
        )
        self.assertTrue(np.array_equal(before.floorline_heatmap, after.floorline_heatmap))

    def test_window_mask_identity_remains_tied_to_existing_window_ids(self) -> None:
        spec = sample_structure_scene_spec(
            sample_id="br00_window_regression",
            seed=1513,
            structure_variant="commercial_curtain_wall",
            building_use="commercial",
            width_px=192,
            height_px=144,
        )
        expected_ids = tuple(window.instance_id for window in spec.windows)
        plan_facade_geometry(spec)
        sample = build_projected_structure_sample(spec, width=192, height=144)
        metadata_ids = tuple(instance["id"] for instance in sample.metadata["windows"]["instances"])
        mask_ids = tuple(int(value) for value in np.unique(sample.window_instance_mask) if value)

        self.assertEqual(expected_ids, metadata_ids)
        self.assertEqual(expected_ids, mask_ids)
        self.assertEqual(np.uint8, sample.window_semantic_mask.dtype)
        self.assertTrue(set(np.unique(sample.window_semantic_mask)).issubset({0, 255}))


def _plan(variant: str, building_use: str, *, seed: int):
    return plan_facade_geometry(
        sample_structure_scene_spec(
            sample_id=f"{variant}_{seed}",
            seed=seed,
            structure_variant=variant,
            building_use=building_use,
        )
    )


_VARIANTS = (
    ("residential_recessed", "residential"),
    ("balcony_residential", "residential"),
    ("commercial_curtain_wall", "office"),
    ("podium_mixed_use", "mixed_use"),
)


if __name__ == "__main__":
    unittest.main()
