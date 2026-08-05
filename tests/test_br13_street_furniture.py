from __future__ import annotations

import math
import unittest
from dataclasses import FrozenInstanceError

from facade_synth.contracts import UrbanContextSpec
from facade_synth.street_furniture import (
    STREET_OBJECT_TYPES,
    StreetFurnitureGenerator,
    StreetFurnitureLayout,
    StreetObjectSpec,
)
from facade_synth.street_network import StreetNetworkGenerator
from facade_synth.urban_block import UrbanBlockGenerator


class BR13StreetFurnitureTests(unittest.TestCase):
    def _scene(self):
        camera = (0.0, -10.0, 1.8)
        context = UrbanContextSpec(
            environment_type="urban_secondary_arterial",
            block_id="br13_furniture_block",
            density=0.6,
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
            block,
            camera,
            context.camera_source,
            context.street_width,
            context.environment_type,
        )
        return camera, block, network

    def test_same_seed_attempt_and_round_trip_repeat_exactly(self) -> None:
        camera, block, network = self._scene()
        first = StreetFurnitureGenerator(1001).generate(
            network, block, camera, 0.6, attempt_index=2
        )
        second = StreetFurnitureGenerator(1001).generate(
            network, block, camera, 0.6, attempt_index=2
        )
        self.assertEqual(first, second)
        self.assertEqual(first, StreetFurnitureLayout.from_dict(first.to_dict()))
        self.assertTrue(first.instances)
        empty = StreetFurnitureGenerator(1001).generate(
            network, block, camera, 0.0
        )
        self.assertEqual((), empty.instances)

    def test_density_is_monotonic_and_all_types_are_supported(self) -> None:
        camera, block, network = self._scene()
        layouts = [
            StreetFurnitureGenerator(1001).generate(network, block, camera, density)
            for density in (0.2, 0.5, 1.0)
        ]
        counts = [len(layout.instances) for layout in layouts]
        self.assertEqual(sorted(counts), counts)
        self.assertGreater(counts[-1], counts[0])
        self.assertEqual(
            set(STREET_OBJECT_TYPES),
            {item.object_type for item in layouts[-1].instances},
        )

    def test_objects_are_grounded_on_host_sidewalk_and_clear_of_scene(self) -> None:
        camera, block, network = self._scene()
        reserved = ((-1.5, -2.7, 0.0, 1.5, -1.2, 2.0),)
        layout = StreetFurnitureGenerator(1001).generate(
            network,
            block,
            camera,
            1.0,
            reserved_bboxes=reserved,
        )
        sidewalk_by_id = {item.sidewalk_id: item for item in network.sidewalks}
        self.assertTrue(layout.instances)
        target = next(
            item for item in block.buildings if item.building_id == block.target_building_id
        )
        entrance_half = max(2.0, target.footprint[0] * 0.12)
        for index, item in enumerate(layout.instances):
            x0, y0, z0, x1, y1, z1 = item.bbox3d
            self.assertAlmostEqual(0.0, item.position[2])
            self.assertAlmostEqual(0.0, z0)
            self.assertAlmostEqual(item.dimensions[2], z1)
            sidewalk = sidewalk_by_id[item.host_surface_id]
            xs = [point[0] for point in sidewalk.polygon]
            ys = [point[1] for point in sidewalk.polygon]
            self.assertGreaterEqual(x0, min(xs))
            self.assertGreaterEqual(y0, min(ys))
            self.assertLessEqual(x1, max(xs))
            self.assertLessEqual(y1, max(ys))
            self.assertFalse(
                x0 - 0.75 <= camera[0] <= x1 + 0.75
                and y0 - 0.75 <= camera[1] <= y1 + 0.75
            )
            self.assertFalse(
                x0 < reserved[0][3]
                and x1 > reserved[0][0]
                and y0 < reserved[0][4]
                and y1 > reserved[0][1]
            )
            if item.placement_zone == "building_side_sidewalk":
                self.assertTrue(
                    x1 <= target.position[0] - entrance_half
                    or x0 >= target.position[0] + entrance_half
                )
            for building in block.buildings:
                bx0 = building.position[0] - building.footprint[0] / 2.0
                bx1 = building.position[0] + building.footprint[0] / 2.0
                by0 = building.position[1] - building.footprint[1] / 2.0
                by1 = building.position[1] + building.footprint[1] / 2.0
                self.assertFalse(x0 < bx1 and x1 > bx0 and y0 < by1 and y1 > by0)
            for other in layout.instances[index + 1 :]:
                ox0, oy0, _oz0, ox1, oy1, _oz1 = other.bbox3d
                self.assertFalse(
                    x0 < ox1 and x1 > ox0 and y0 < oy1 and y1 > oy0
                )

    def test_reserved_vehicle_and_vegetation_boxes_are_respected(self) -> None:
        camera, block, network = self._scene()
        baseline = StreetFurnitureGenerator(1001).generate(
            network, block, camera, 0.5
        )
        blocked = baseline.instances[0].bbox3d
        updated = StreetFurnitureGenerator(1001).generate(
            network, block, camera, 0.5, reserved_bboxes=(blocked,)
        )
        self.assertNotEqual(baseline, updated)
        for item in updated.instances:
            self.assertFalse(
                item.bbox3d[0] < blocked[3]
                and item.bbox3d[3] > blocked[0]
                and item.bbox3d[1] < blocked[4]
                and item.bbox3d[4] > blocked[1]
            )

    def test_generator_has_no_building_use_input(self) -> None:
        self.assertNotIn("building_use", StreetFurnitureGenerator.generate.__annotations__)

    def test_contracts_are_immutable_and_reject_invalid_values(self) -> None:
        camera, block, network = self._scene()
        layout = StreetFurnitureGenerator(1001).generate(
            network, block, camera, 0.5
        )
        with self.assertRaises(FrozenInstanceError):
            layout.density = 0.9  # type: ignore[misc]
        item = layout.instances[0]
        invalid = (
            (lambda: StreetFurnitureGenerator(-1), "non-negative"),
            (
                lambda: StreetFurnitureGenerator(1).generate(
                    network, block, camera, math.nan
                ),
                "finite",
            ),
            (
                lambda: StreetObjectSpec.from_dict(
                    {**item.to_dict(), "object_type": "bench"}
                ),
                "object_type",
            ),
            (
                lambda: StreetObjectSpec.from_dict(
                    {**item.to_dict(), "position": [0.0, 0.0, 0.2]}
                ),
                "touches the ground",
            ),
            (
                lambda: StreetFurnitureGenerator(1).generate(
                    network, block, camera, 0.5, reserved_bboxes=((0.0,) * 6,)
                ),
                "ordered",
            ),
        )
        for constructor, message in invalid:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                constructor()


if __name__ == "__main__":
    unittest.main()
