from __future__ import annotations

import math
import os
import unittest
from dataclasses import FrozenInstanceError
import copy
import numpy as np

from facade_synth.contracts import UrbanContextSpec
from facade_synth.street_network import (
    Curb,
    Intersection,
    RoadSegment,
    Sidewalk,
    StreetNetwork,
    StreetNetworkGenerator,
)
from facade_synth.urban_block import UrbanBlockGenerator
from facade_synth.seed_v31.blender_scene_v3 import SceneTruthRender
from facade_synth.seed_v31.blender_scene_v3 import build_blender_structure_scene
from facade_synth.seed_v31.render_outputs_v3 import build_projected_structure_sample
from facade_synth.seed_v31.schema import ValidationError, validate_metadata
from facade_synth.seed_v31.structure_scene import sample_structure_scene_spec


class BR10StreetNetworkTests(unittest.TestCase):
    def _network(
        self,
        street_width: float,
        *,
        seed: int = 1001,
        camera_source: str = "mobile_ground",
        camera_position: tuple[float, float, float] = (0.0, -20.0, 1.6),
    ) -> tuple[object, StreetNetwork]:
        context = UrbanContextSpec(
            environment_type="urban_secondary_arterial",
            block_id=f"street_{street_width}",
            density=0.7,
            building_distribution={"adjacent": 0.6, "background": 0.4},
            street_width=street_width,
            camera_source=camera_source,
        )
        layout = UrbanBlockGenerator(seed).generate(
            {"width_m": 24.0, "depth_m": 12.0, "height_m": 60.0},
            context,
            camera_position=camera_position,
        )
        network = StreetNetworkGenerator(seed).generate(
            layout,
            camera_position,
            camera_source,
            street_width,
            context.environment_type,
        )
        return layout, network

    def test_narrow_standard_and_wide_profiles_are_deterministic(self) -> None:
        expected = ((6.0, "narrow"), (12.0, "standard"), (24.0, "wide"))
        for width, profile in expected:
            first_layout, first = self._network(width)
            second_layout, second = self._network(width)
            with self.subTest(width=width):
                self.assertEqual(first_layout, second_layout)
                self.assertEqual(first, second)
                self.assertEqual(profile, first.profile)
                self.assertEqual(first, StreetNetwork.from_dict(first.to_dict()))
                self.assertTrue(first.road_segments)
                self.assertTrue(first.sidewalks)
                self.assertTrue(first.curbs)
                self.assertTrue(first.intersections)

    def test_ids_references_and_ranges_are_valid(self) -> None:
        _layout, network = self._network(12.0)
        road_ids = {road.road_id for road in network.road_segments}
        self.assertEqual(len(network.road_segments), len(road_ids))
        self.assertTrue(all(3.0 <= road.width <= 40.0 for road in network.road_segments))
        self.assertTrue(all(1 <= road.lane_count <= 8 for road in network.road_segments))
        self.assertTrue(all(0.8 <= road.sidewalk_width <= 8.0 for road in network.road_segments))
        self.assertTrue(all(sidewalk.road_id in road_ids for sidewalk in network.sidewalks))
        self.assertTrue(all(curb.road_id in road_ids for curb in network.curbs))
        self.assertTrue(all(set(item.connected_road_ids) <= road_ids for item in network.intersections))

    def test_road_segments_are_continuous_at_intersection(self) -> None:
        _layout, network = self._network(12.0)
        intersection = network.intersections[0]
        xs = [point[0] for point in intersection.polygon]
        ys = [point[1] for point in intersection.polygon]
        for road in network.road_segments:
            (x0, y0), (x1, y1) = road.centerline
            overlaps = (
                min(ys) <= y0 <= max(ys) and max(min(x0, x1), min(xs)) <= min(max(x0, x1), max(xs))
                if y0 == y1
                else min(xs) <= x0 <= max(xs) and max(min(y0, y1), min(ys)) <= min(max(y0, y1), max(ys))
            )
            self.assertTrue(overlaps)

    def test_building_footprints_do_not_enter_main_road(self) -> None:
        layout, network = self._network(24.0)
        main = network.road_segments[0]
        road_y = main.centerline[0][1]
        road_top = road_y + main.width / 2.0
        for building in layout.buildings:
            building_front = building.position[1] - building.footprint[1] / 2.0
            self.assertGreaterEqual(building_front, road_top)

    def test_camera_distance_and_internal_view_mapping(self) -> None:
        _layout, curb = self._network(12.0, camera_source="mobile_ground", camera_position=(0.0, -1.0, 1.6))
        _layout, street = self._network(12.0, camera_source="vehicle_mounted", camera_position=(0.0, -8.0, 1.8))
        self.assertEqual("curb_view", curb.camera_view_mode)
        self.assertEqual("street_view", street.camera_view_mode)
        self.assertAlmostEqual(1.5, curb.camera_to_road_distance)
        self.assertAlmostEqual(0.0, street.camera_to_road_distance)

    def test_contracts_are_immutable_and_reject_invalid_values(self) -> None:
        _layout, network = self._network(12.0)
        with self.assertRaises(FrozenInstanceError):
            network.profile = "wide"  # type: ignore[misc]
        invalid = (
            (lambda: RoadSegment("road", ((0.0, 0.0), (1.0, 1.0)), 6.0, 2, 1.5), "axis-aligned"),
            (lambda: Sidewalk("walk", "missing", "roof", ((0, 0), (1, 0), (1, 1), (0, 1)), 1.0), "side"),
            (lambda: Curb("curb", "road", "left", ((0, 0), (0, 1)), height=math.nan), "finite"),
            (lambda: Intersection("crossing", ("road",), ((0, 0), (1, 0), (1, 1), (0, 1))), "at least two"),
        )
        for constructor, message in invalid:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                constructor()

    def test_legacy_urban_context_still_uses_no_public_street_contract(self) -> None:
        context = UrbanContextSpec(block_id="legacy_block", density=0.5)
        layout = UrbanBlockGenerator(1001).generate(
            {"width_m": 20.0, "depth_m": 10.0, "height_m": 40.0}, context
        )
        self.assertIsNone(context.street_width)
        self.assertEqual(12.0, layout.street_width)

    def test_metadata_round_trip_validates_street_truth_and_rejects_bad_references(self) -> None:
        _layout, network = self._network(12.0)
        spec = sample_structure_scene_spec(
            sample_id="br10_schema",
            seed=1001,
            width_px=96,
            height_px=72,
        )
        truth = SceneTruthRender(
            component_mask=np.full((72, 96), 8, dtype=np.uint8),
            occlusion_ratio=0.0,
            occluder_variant="clear",
            visibility={"facade_components": 1.0},
            lighting_recipe={
                "sun_elevation_deg": 45.0,
                "relative_azimuth_deg": 0.0,
                "energy": 2.0,
                "world_strength": 0.7,
                "exposure_ev": 0.4,
                "colour_temperature_k": 5700.0,
                "intensity_scale": 1.0,
            },
            street_network=network.to_dict(),
        )
        metadata = build_projected_structure_sample(
            spec,
            width=96,
            height=72,
            scene_truth=truth,
        ).metadata
        validate_metadata(metadata)
        self.assertEqual(network.to_dict(), metadata["scene_truth"]["street_network"])

        invalid = copy.deepcopy(metadata)
        invalid["scene_truth"]["street_network"]["sidewalks"][0]["road_id"] = "missing"
        with self.assertRaisesRegex(ValidationError, "reference"):
            validate_metadata(invalid)

@unittest.skipUnless(
    os.environ.get("BR10_BLENDER_ACCEPTANCE") == "1",
    "set BR10_BLENDER_ACCEPTANCE=1 inside BlenderProc to run BR-10 street acceptance",
)
class BR10BlenderStreetTests(unittest.TestCase):
    def test_street_geometry_is_grounded_background_and_keeps_target_identity(self) -> None:
        import bpy
        from facade_synth.seed_v31.blender_scene_v3 import _component_pass_index

        context = UrbanContextSpec(
            environment_type="urban_secondary_arterial",
            block_id="br10_blender",
            density=0.5,
            building_distribution={"adjacent": 0.6, "background": 0.4},
            street_width=12.0,
            camera_source="vehicle_mounted",
        )
        spec = sample_structure_scene_spec(
            sample_id="br10_blender",
            seed=1001,
            structure_variant="residential_recessed",
            building_use="residential",
            width_px=160,
            height_px=120,
        )
        camera_to_world = np.linalg.inv(np.asarray(spec.label_scene_spec.camera_world_to_camera))
        camera_position = tuple(float(value) for value in camera_to_world[:3, 3])
        layout = UrbanBlockGenerator(1001).generate(
            {
                "width_m": spec.label_scene_spec.width_m,
                "depth_m": spec.label_scene_spec.depth_m,
                "height_m": spec.label_scene_spec.total_height_m,
            },
            context,
            camera_position=camera_position,
        )
        network = StreetNetworkGenerator(1001).generate(
            layout,
            camera_position,
            context.camera_source,
            context.street_width,
            context.environment_type,
        )
        build_blender_structure_scene(
            spec,
            width=160,
            height=120,
            render_samples=1,
            urban_block=layout,
            street_network=network,
        )

        street_objects = [obj for obj in bpy.context.scene.objects if obj.get("street_object_type")]
        self.assertEqual(
            len(network.road_segments) + len(network.sidewalks) + len(network.curbs) + len(network.intersections),
            len(street_objects),
        )
        self.assertEqual(
            {"road", "sidewalk", "curb", "intersection"},
            {obj.get("street_object_type") for obj in street_objects},
        )
        self.assertTrue(all(obj.get("semantic_label") == "environment" for obj in street_objects))
        self.assertTrue(all(_component_pass_index(obj) == 0 for obj in street_objects))
        self.assertTrue(all(obj.get("target_building_id") is None for obj in street_objects))
        self.assertNotIn("v3_road_strip", bpy.context.scene.objects)
        self.assertNotIn("v3_sidewalk_strip", bpy.context.scene.objects)
        self.assertEqual(layout.target_building_id, bpy.context.scene["target_building_id"])
        target = [obj for obj in bpy.context.scene.objects if obj.get("urban_building_role") == "primary"]
        self.assertTrue(target)
        self.assertLessEqual(min(obj.location.z - obj.dimensions.z / 2.0 for obj in target), 0.1)


if __name__ == "__main__":
    unittest.main()
