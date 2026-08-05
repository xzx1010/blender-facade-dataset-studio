from __future__ import annotations

import unittest

import numpy as np

from facade_synth.contracts import CameraRecipe, UrbanContextSpec
from facade_synth.occlusion_scenario import (
    CombinedOcclusionMeasurement,
    OcclusionObject,
    OcclusionScenario,
    OcclusionScenarioController,
    measure_combined_occlusion,
)
from facade_synth.seed_v31.blenderproc_facade_v3 import (
    _combined_occlusion_layouts,
    _render_rgb_for_structure_spec_with_evidence,
)
from facade_synth.seed_v31.structure_scene import sample_structure_scene_spec
from facade_synth.street_network import StreetNetworkGenerator
from facade_synth.urban_block import UrbanBlockGenerator


class BR13OcclusionScenarioTests(unittest.TestCase):
    def _measurement(self, bands):
        width, height = 1001, 40
        projected = (((0, 20), (1000, 20)),)
        baseline_boundary = np.zeros((height, width), dtype=np.uint16)
        baseline_boundary[20, :] = 1
        visible_boundary = baseline_boundary.copy()
        baseline_component = np.full((height, width), 8, dtype=np.uint8)
        baseline_component[5:35, :] = 0
        instances = np.zeros((height, width), dtype=np.uint16)
        objects = []
        for index, (source_type, start, end) in enumerate(bands, start=1):
            visible_boundary[20, start:end] = 0
            instances[5:35, start:end] = index
            objects.append(OcclusionObject(index, f"{source_type}_{index:03d}", source_type))
        return measure_combined_occlusion(
            projected,
            baseline_boundary_id_mask=baseline_boundary,
            visible_boundary_id_mask=visible_boundary,
            baseline_component_mask=baseline_component,
            occluder_instance_mask=instances,
            objects=objects,
        )

    def test_frontmost_object_pass_gives_unique_source_and_object_contributions(self) -> None:
        measurement = self._measurement(
            (
                ("vehicle", 100, 160),
                ("vegetation", 300, 370),
                ("street_object", 600, 680),
            )
        )
        self.assertAlmostEqual(0.21, measurement.combined_floorline_occlusion_ratio, places=2)
        self.assertAlmostEqual(0.79, measurement.floorline_visible_ratio, places=2)
        self.assertEqual(3, len(measurement.per_object))
        self.assertEqual(3, len(measurement.sources))
        self.assertLessEqual(
            sum(item["floorline_occlusion_contribution"] for item in measurement.sources),
            measurement.combined_floorline_occlusion_ratio + 0.01,
        )
        self.assertEqual(
            {"vehicle", "vegetation", "street_object"},
            {
                item["source_type"]
                for item in measurement.sources
                if item["floorline_occlusion_contribution"] >= 0.001
            },
        )

    def test_level0_level1_level2_and_level3_pass_only_frozen_rules(self) -> None:
        cases = (
            ("Level0", (), ()),
            ("Level1", (("vehicle", 100, 200),), ("vehicle",)),
            ("Level2", (("vehicle", 100, 200), ("vegetation", 300, 400)), ("vehicle", "vegetation")),
            (
                "Level3",
                (
                    ("vehicle", 100, 160),
                    ("vegetation", 300, 370),
                    ("street_object", 600, 680),
                ),
                ("vehicle", "vegetation", "street_object"),
            ),
        )
        for level, bands, active in cases:
            measurement = self._measurement(bands)
            scenario = OcclusionScenarioController(level, seed=1001).assess(
                measurement,
                attempt_index=0,
                source_layout_ids={source: f"{source}_layout" for source in active},
            )
            with self.subTest(level=level):
                self.assertEqual("passed", scenario.status)
                self.assertEqual("trainable", scenario.sample_kind)
                self.assertEqual(active, scenario.active_source_types)
                self.assertEqual(scenario, OcclusionScenario.from_dict(scenario.to_dict()))

    def test_level3_requires_each_source_to_contribute_at_least_point_one_percent(self) -> None:
        measurement = self._measurement(
            (
                ("vehicle", 100, 210),
                ("vegetation", 300, 410),
                ("street_object", 600, 601),
            )
        )
        scenario = OcclusionScenarioController("Level3", seed=1001).assess(
            measurement,
            attempt_index=0,
            source_layout_ids={
                "vehicle": "vehicles",
                "vegetation": "vegetation",
                "street_object": "furniture",
            },
        )
        self.assertEqual("failed", scenario.status)
        self.assertEqual("diagnostic", scenario.sample_kind)
        self.assertNotIn("street_object", scenario.active_source_types)
        self.assertIn("level3_requires_three_effective_sources", scenario.failure_reasons)

    def test_over_thirty_percent_is_diagnostic_for_every_training_level(self) -> None:
        measurement = self._measurement(
            (
                ("vehicle", 0, 150),
                ("vegetation", 200, 350),
                ("street_object", 400, 550),
            )
        )
        for level in ("Level1", "Level2", "Level3"):
            scenario = OcclusionScenarioController(level, seed=1001).assess(
                measurement,
                attempt_index=1,
                source_layout_ids={
                    "vehicle": "vehicles",
                    "vegetation": "vegetation",
                    "street_object": "furniture",
                },
            )
            with self.subTest(level=level):
                self.assertEqual("failed", scenario.status)
                self.assertEqual("diagnostic", scenario.sample_kind)
                self.assertIn(
                    "combined_floorline_occlusion_above_training_limit",
                    scenario.failure_reasons,
                )

    def test_over_thirty_percent_facade_occlusion_is_always_diagnostic(self) -> None:
        base = self._measurement((('vehicle', 100, 300),))
        measurement = CombinedOcclusionMeasurement(
            facade_visible_ratio=0.69,
            floorline_visible_ratio=base.floorline_visible_ratio,
            combined_facade_occlusion_ratio=0.31,
            combined_floorline_occlusion_ratio=base.combined_floorline_occlusion_ratio,
            baseline_floorline_length=base.baseline_floorline_length,
            visible_floorline_length=base.visible_floorline_length,
            sources=base.sources,
            per_object=base.per_object,
        )
        scenario = OcclusionScenarioController("Level2", seed=1001).assess(
            measurement,
            attempt_index=0,
            source_layout_ids={"vehicle": "vehicles"},
        )
        self.assertEqual("failed", scenario.status)
        self.assertEqual("diagnostic", scenario.sample_kind)
        self.assertIn(
            "combined_facade_occlusion_above_training_limit",
            scenario.failure_reasons,
        )

    def test_failed_attempts_select_closest_and_record_exhaustion(self) -> None:
        controller = OcclusionScenarioController("Level1", seed=1001, max_attempts=2)
        below = controller.assess(
            self._measurement(()), attempt_index=0, source_layout_ids={}
        )
        above = controller.assess(
            self._measurement((("vehicle", 100, 300),)),
            attempt_index=1,
            source_layout_ids={"vehicle": "vehicles"},
        )
        selected = controller.closest((below, above))
        self.assertEqual("diagnostic", selected.sample_kind)
        self.assertIn("maximum_attempts_exhausted", selected.failure_reasons)

    def test_invalid_masks_indices_and_contributions_fail_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "unknown object index"):
            measure_combined_occlusion(
                (((0, 0), (1, 0)),),
                baseline_boundary_id_mask=np.zeros((2, 2), dtype=np.uint16),
                visible_boundary_id_mask=np.zeros((2, 2), dtype=np.uint16),
                baseline_component_mask=np.zeros((2, 2), dtype=np.uint8),
                occluder_instance_mask=np.ones((2, 2), dtype=np.uint16),
                objects=(),
            )
        with self.assertRaisesRegex(ValueError, "sum to 1.0"):
            CombinedOcclusionMeasurement(
                facade_visible_ratio=0.5,
                floorline_visible_ratio=1.0,
                combined_facade_occlusion_ratio=0.4,
                combined_floorline_occlusion_ratio=0.0,
                baseline_floorline_length=1.0,
                visible_floorline_length=1.0,
                sources=tuple(
                    {
                        "source_type": source,
                        "object_count": 0,
                        "facade_occlusion_contribution": 0.0,
                        "floorline_occlusion_contribution": 0.0,
                    }
                    for source in ("vehicle", "vegetation", "street_object")
                ),
                per_object=(),
            )

    def test_combined_layout_calibration_is_deterministic_and_traceable(self) -> None:
        camera_recipe = CameraRecipe(
            source="vehicle_mounted",
            vehicle_height=1.8,
            focal_length=32.0,
            pitch=-3.0,
            distance=15.5,
            view_angle=4.0,
        )
        spec = sample_structure_scene_spec(
            sample_id="br13_layout_calibration",
            seed=4001,
            width_px=96,
            height_px=72,
            camera_recipe=camera_recipe,
        )
        context = UrbanContextSpec(
            environment_type="residential_community_access_road",
            block_id="br13_layout_calibration",
            density=0.25,
            vegetation_density=0.80,
            street_furniture_density=0.90,
            camera_source="vehicle_mounted",
            building_distribution={"adjacent": 0.6, "background": 0.4},
            street_width=8.0,
        )
        camera_to_world = np.linalg.inv(
            np.asarray(spec.label_scene_spec.camera_world_to_camera, dtype=np.float64)
        )
        camera = tuple(float(value) for value in camera_to_world[:3, 3])
        block = UrbanBlockGenerator(4001).generate(
            {
                "width_m": spec.label_scene_spec.width_m,
                "depth_m": spec.label_scene_spec.depth_m,
                "height_m": spec.label_scene_spec.total_height_m,
            },
            context,
            camera_position=camera,
        )
        network = StreetNetworkGenerator(4001).generate(
            block,
            camera,
            camera_recipe.source,
            context.street_width,
            context.environment_type,
        )
        first = _combined_occlusion_layouts(
            4001, "Level3", 0, network, block, camera, context
        )
        second = _combined_occlusion_layouts(
            4001, "Level3", 0, network, block, camera, context
        )
        self.assertEqual(first, second)
        vehicles, vegetation, furniture = first
        self.assertEqual("bus", vehicles.vehicles[0].vehicle_type)
        self.assertTrue(
            any(item.species_type == "tree" for item in vegetation.instances)
        )
        self.assertTrue(
            any(
                item.street_object_id.endswith("_scenario_sign")
                for item in furniture.instances
            )
        )

        light_first = _combined_occlusion_layouts(
            4001,
            "Level1",
            0,
            network,
            block,
            camera,
            context,
            target_floorline_height=7.65,
        )
        light_second = _combined_occlusion_layouts(
            4001,
            "Level1",
            0,
            network,
            block,
            camera,
            context,
            target_floorline_height=7.65,
        )
        self.assertEqual(light_first, light_second)
        light_vehicles, light_vegetation, light_furniture = light_first
        self.assertFalse(light_vehicles.vehicles)
        self.assertFalse(light_vegetation.instances)
        self.assertEqual(1, len(light_furniture.instances))
        self.assertEqual("sign", light_furniture.instances[0].object_type)
        self.assertEqual(2.4, light_furniture.instances[0].dimensions[0])
        self.assertEqual(8.5, light_furniture.instances[0].dimensions[2])

        level2_first = _combined_occlusion_layouts(
            4001,
            "Level2",
            1,
            network,
            block,
            camera,
            context,
            target_floorline_height=7.65,
        )
        level2_second = _combined_occlusion_layouts(
            4001,
            "Level2",
            1,
            network,
            block,
            camera,
            context,
            target_floorline_height=7.65,
        )
        self.assertEqual(level2_first, level2_second)
        level2_vehicles, level2_vegetation, level2_furniture = level2_first
        self.assertEqual(2, len(level2_vehicles.vehicles))
        self.assertEqual("bus", level2_vehicles.vehicles[0].vehicle_type)
        self.assertEqual("truck", level2_vehicles.vehicles[1].vehicle_type)
        self.assertFalse(level2_vegetation.instances)
        self.assertFalse(level2_furniture.instances)

    def test_combined_occlusion_rejects_camera_source_mismatch(self) -> None:
        spec = sample_structure_scene_spec(
            sample_id="br13_camera_mismatch",
            seed=1001,
            width_px=96,
            height_px=72,
        )
        context = UrbanContextSpec(
            environment_type="urban_secondary_arterial",
            block_id="br13_camera_mismatch",
            density=0.5,
            vegetation_density=0.5,
            street_furniture_density=0.5,
            camera_source="vehicle_mounted",
            building_distribution={"adjacent": 0.6, "background": 0.4},
            street_width=18.0,
        )
        with self.assertRaisesRegex(ValueError, "camera source"):
            _render_rgb_for_structure_spec_with_evidence(
                spec,
                width=96,
                height=72,
                render_samples=1,
                urban_context=context,
                occlusion_scenario_level="Level1",
            )


if __name__ == "__main__":
    unittest.main()
