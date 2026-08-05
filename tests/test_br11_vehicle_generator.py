from __future__ import annotations

import math
import unittest
from dataclasses import FrozenInstanceError

from facade_synth.contracts import UrbanContextSpec
from facade_synth.street_network import StreetNetworkGenerator
from facade_synth.urban_block import UrbanBlockGenerator
from facade_synth.vehicle_generator import (
    VEHICLE_PLACEMENTS,
    VEHICLE_STATES,
    VEHICLE_TYPES,
    VehicleGenerator,
    VehicleLayout,
    VehicleSpec,
)


class BR11VehicleGeneratorTests(unittest.TestCase):
    def _scene(self, *, seed: int = 1001):
        context = UrbanContextSpec(
            environment_type="urban_secondary_arterial",
            block_id="br11_vehicle_block",
            density=0.6,
            camera_source="vehicle_mounted",
            building_distribution={"adjacent": 0.6, "background": 0.4},
            street_width=18.0,
        )
        camera = (0.0, -9.5, 1.8)
        block = UrbanBlockGenerator(seed).generate(
            {"width_m": 24.0, "depth_m": 12.0, "height_m": 48.0},
            context,
            camera_position=camera,
        )
        network = StreetNetworkGenerator(seed).generate(
            block,
            camera,
            context.camera_source,
            context.street_width,
            context.environment_type,
        )
        return camera, block, network

    def test_same_seed_and_attempt_repeat_exactly(self) -> None:
        camera, block, network = self._scene()
        first = VehicleGenerator(1001).generate(
            network, block, camera, attempt_index=3, max_vehicles=8
        )
        second = VehicleGenerator(1001).generate(
            network, block, camera, attempt_index=3, max_vehicles=8
        )
        self.assertEqual(first, second)
        self.assertEqual(first, VehicleLayout.from_dict(first.to_dict()))
        self.assertTrue(first.vehicles)

    def test_zero_vehicle_layout_is_explicit_and_reproducible(self) -> None:
        camera, block, network = self._scene()
        layout = VehicleGenerator(1001).generate(
            network, block, camera, attempt_index=0, max_vehicles=0
        )
        self.assertEqual((), layout.vehicles)
        self.assertEqual(0, layout.attempt_index)
        self.assertIn("vehicles_000", layout.layout_id)

    def test_layout_supports_all_types_states_and_placements_across_attempts(self) -> None:
        camera, block, network = self._scene()
        layouts = [
            VehicleGenerator(1001).generate(
                network, block, camera, attempt_index=index, max_vehicles=12
            )
            for index in range(8)
        ]
        vehicles = [vehicle for layout in layouts for vehicle in layout.vehicles]
        self.assertEqual(set(VEHICLE_TYPES), {vehicle.vehicle_type for vehicle in vehicles})
        self.assertEqual(set(VEHICLE_STATES), {vehicle.state for vehicle in vehicles})
        self.assertEqual(set(VEHICLE_PLACEMENTS), {vehicle.placement for vehicle in vehicles})

    def test_vehicles_do_not_overlap_buildings_camera_or_each_other(self) -> None:
        camera, block, network = self._scene()
        layout = VehicleGenerator(1001).generate(
            network, block, camera, attempt_index=5, max_vehicles=14
        )
        for index, vehicle in enumerate(layout.vehicles):
            x0, y0, z0, x1, y1, z1 = vehicle.bbox3d
            self.assertAlmostEqual(0.0, z0)
            self.assertGreater(z1, 1.0)
            self.assertFalse(x0 - 0.8 <= camera[0] <= x1 + 0.8 and y0 - 0.8 <= camera[1] <= y1 + 0.8)
            for other in layout.vehicles[index + 1 :]:
                ox0, oy0, _oz0, ox1, oy1, _oz1 = other.bbox3d
                overlap = x0 < ox1 and x1 > ox0 and y0 < oy1 and y1 > oy0
                self.assertFalse(overlap)
            for building in block.buildings:
                bx0 = building.position[0] - building.footprint[0] / 2.0
                bx1 = building.position[0] + building.footprint[0] / 2.0
                by0 = building.position[1] - building.footprint[1] / 2.0
                by1 = building.position[1] + building.footprint[1] / 2.0
                self.assertFalse(x0 < bx1 and x1 > bx0 and y0 < by1 and y1 > by0)

    def test_generator_has_no_building_use_input_or_fixed_use_binding(self) -> None:
        camera, block, network = self._scene()
        layout = VehicleGenerator(1001).generate(
            network, block, camera, attempt_index=2, max_vehicles=8
        )
        self.assertTrue(layout.vehicles)
        self.assertNotIn("building_use", VehicleGenerator.generate.__annotations__)

    def test_contracts_are_immutable_and_reject_invalid_values(self) -> None:
        camera, block, network = self._scene()
        layout = VehicleGenerator(1001).generate(network, block, camera, max_vehicles=2)
        with self.assertRaises(FrozenInstanceError):
            layout.attempt_index = 2  # type: ignore[misc]
        vehicle = layout.vehicles[0]
        invalid = (
            (lambda: VehicleGenerator(-1), "non-negative"),
            (
                lambda: VehicleSpec(
                    vehicle_id="vehicle",
                    vehicle_type="motorcycle",
                    state="parked",
                    placement="parking",
                    road_id="road",
                    position=(0.0, 0.0, 0.75),
                    rotation=0.0,
                    dimensions=(4.0, 2.0, 1.5),
                    bbox3d=(-2.0, -1.0, 0.0, 2.0, 1.0, 1.5),
                    distance_to_target=1.0,
                ),
                "vehicle_type",
            ),
            (
                lambda: VehicleSpec.from_dict({**vehicle.to_dict(), "rotation": math.nan}),
                "finite",
            ),
            (
                lambda: VehicleGenerator(1001).generate(
                    network, block, camera, attempt_index=-1
                ),
                "attempt_index",
            ),
        )
        for constructor, message in invalid:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                constructor()


if __name__ == "__main__":
    unittest.main()
