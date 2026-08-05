from __future__ import annotations

import math
import unittest
from dataclasses import FrozenInstanceError

from facade_synth.contracts import UrbanContextSpec
from facade_synth.street_network import StreetNetworkGenerator
from facade_synth.urban_block import UrbanBlockGenerator
from facade_synth.vegetation_generator import (
    VEGETATION_TYPES,
    VegetationGenerator,
    VegetationLayout,
    VegetationSpec,
)


class BR12VegetationGeneratorTests(unittest.TestCase):
    def _scene(self):
        camera = (0.0, -10.0, 1.8)
        context = UrbanContextSpec(
            environment_type="urban_secondary_arterial",
            block_id="br12_layout",
            density=0.55,
            camera_source="vehicle_mounted",
            building_distribution={"adjacent": 0.6, "background": 0.4},
            street_width=18.0,
        )
        block = UrbanBlockGenerator(1001).generate(
            {"width_m": 24.0, "depth_m": 12.0, "height_m": 48.0},
            context,
            camera_position=camera,
        )
        network = StreetNetworkGenerator(1001).generate(
            block, camera, context.camera_source, context.street_width, context.environment_type
        )
        return camera, block, network

    def test_seed_repeat_round_trip_and_explicit_zero_density(self) -> None:
        camera, block, network = self._scene()
        first = VegetationGenerator(1001).generate(block, network, camera, 0.6)
        second = VegetationGenerator(1001).generate(block, network, camera, 0.6)
        self.assertEqual(first, second)
        self.assertEqual(first, VegetationLayout.from_dict(first.to_dict()))
        self.assertTrue(first.instances)
        empty = VegetationGenerator(1001).generate(block, network, camera, 0.0)
        self.assertEqual((), empty.instances)

    def test_density_increases_instance_count_and_supports_all_types(self) -> None:
        camera, block, network = self._scene()
        counts = []
        types = set()
        for density in (0.2, 0.5, 0.9):
            layout = VegetationGenerator(1001).generate(block, network, camera, density)
            counts.append(len(layout.instances))
            types.update(item.species_type for item in layout.instances)
        self.assertEqual(sorted(counts), counts)
        self.assertEqual(set(VEGETATION_TYPES), types)

    def test_instances_are_grounded_clear_of_buildings_roads_camera_and_each_other(self) -> None:
        camera, block, network = self._scene()
        layout = VegetationGenerator(1001).generate(block, network, camera, 1.0)
        self.assertTrue(layout.instances)
        for index, item in enumerate(layout.instances):
            x0, y0, z0, x1, y1, z1 = item.bbox3d
            self.assertAlmostEqual(0.0, item.position[2])
            self.assertAlmostEqual(0.0, z0)
            self.assertAlmostEqual(item.height, z1)
            self.assertFalse(x0 - 1.0 <= camera[0] <= x1 + 1.0 and y0 - 1.0 <= camera[1] <= y1 + 1.0)
            for building in block.buildings:
                bx0 = building.position[0] - building.footprint[0] / 2.0
                bx1 = building.position[0] + building.footprint[0] / 2.0
                by0 = building.position[1] - building.footprint[1] / 2.0
                by1 = building.position[1] + building.footprint[1] / 2.0
                self.assertFalse(x0 < bx1 and x1 > bx0 and y0 < by1 and y1 > by0)
            for road in network.road_segments:
                (rx0, ry0), (rx1, ry1) = road.centerline
                half = road.width / 2.0
                bounds = (
                    (min(rx0, rx1), ry0 - half, max(rx0, rx1), ry0 + half)
                    if math.isclose(ry0, ry1)
                    else (rx0 - half, min(ry0, ry1), rx0 + half, max(ry0, ry1))
                )
                self.assertFalse(x0 < bounds[2] and x1 > bounds[0] and y0 < bounds[3] and y1 > bounds[1])
            for other in layout.instances[index + 1 :]:
                ox0, oy0, _oz0, ox1, oy1, _oz1 = other.bbox3d
                self.assertFalse(x0 < ox1 and x1 > ox0 and y0 < oy1 and y1 > oy0)

    def test_positive_density_places_view_relevant_greenery_near_target_edges(self) -> None:
        camera, block, network = self._scene()
        target = next(
            item for item in block.buildings if item.building_id == block.target_building_id
        )
        layout = VegetationGenerator(1001).generate(block, network, camera, 0.2)
        self.assertTrue(layout.instances)
        view_x = target.position[0] - camera[0]
        view_y = target.position[1] - camera[1]
        view_length_sq = view_x * view_x + view_y * view_y
        forward = []
        for item in layout.instances:
            relative_x = item.position[0] - camera[0]
            relative_y = item.position[1] - camera[1]
            forward.append((relative_x * view_x + relative_y * view_y) / view_length_sq)
        self.assertTrue(all(0.05 <= fraction <= 1.15 for fraction in forward))
        self.assertTrue(
            any(
                abs(item.position[0] - target.position[0])
                <= target.footprint[0] / 2.0 + 5.0
                for item in layout.instances
            )
        )
        self.assertLess(
            min(math.dist(item.position[:2], target.position[:2]) for item in layout.instances),
            target.footprint[0],
        )

    def test_generator_has_no_building_use_input(self) -> None:
        self.assertNotIn("building_use", VegetationGenerator.generate.__annotations__)

    def test_contracts_are_immutable_and_reject_invalid_values(self) -> None:
        camera, block, network = self._scene()
        layout = VegetationGenerator(1001).generate(block, network, camera, 0.5)
        with self.assertRaises(FrozenInstanceError):
            layout.density = 0.9  # type: ignore[misc]
        item = layout.instances[0]
        invalid = (
            (lambda: VegetationGenerator(-1), "non-negative"),
            (lambda: VegetationGenerator(1).generate(block, network, camera, 1.1), "density"),
            (
                lambda: VegetationSpec.from_dict({**item.to_dict(), "species_type": "palm"}),
                "species_type",
            ),
            (
                lambda: VegetationSpec.from_dict({**item.to_dict(), "scale": math.nan}),
                "finite",
            ),
            (
                lambda: VegetationSpec.from_dict({**item.to_dict(), "position": [0.0, 0.0, 0.2]}),
                "touches the ground",
            ),
        )
        for constructor, message in invalid:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                constructor()


if __name__ == "__main__":
    unittest.main()
