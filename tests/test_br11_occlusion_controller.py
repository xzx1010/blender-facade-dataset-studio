from __future__ import annotations

import unittest

import numpy as np

from facade_synth.occlusion_controller import (
    OcclusionController,
    measure_vehicle_occlusion,
    occlusion_target,
)


class BR11OcclusionControllerTests(unittest.TestCase):
    def _measurement(self, hidden_start: int, hidden_end: int):
        width, height = 101, 24
        projected = (((0, 10), (100, 10)),)
        baseline_boundary = np.zeros((height, width), dtype=np.uint16)
        baseline_boundary[10, :] = 1
        visible_boundary = baseline_boundary.copy()
        visible_boundary[10, hidden_start:hidden_end] = 0
        baseline_component = np.full((height, width), 8, dtype=np.uint8)
        baseline_component[4:18, :] = 0
        vehicle_instances = np.zeros((height, width), dtype=np.uint16)
        vehicle_instances[4:18, hidden_start:hidden_end] = 1
        return measure_vehicle_occlusion(
            projected,
            baseline_boundary_id_mask=baseline_boundary,
            visible_boundary_id_mask=visible_boundary,
            baseline_component_mask=baseline_component,
            vehicle_instance_mask=vehicle_instances,
            vehicle_ids=("vehicle_001",),
        )

    def test_exact_zero_ten_thirty_and_fifty_band_decisions(self) -> None:
        cases = (
            (0.0, 0, 0, "trainable"),
            (0.10, 40, 50, "trainable"),
            (0.30, 35, 65, "trainable"),
            (0.50, 25, 75, "diagnostic"),
        )
        for requested, start, end, sample_kind in cases:
            assessment = OcclusionController(requested).assess(
                self._measurement(start, end), attempt_count=1
            )
            with self.subTest(requested=requested):
                self.assertEqual("passed", assessment.status)
                self.assertEqual(sample_kind, assessment.sample_kind)
                self.assertFalse(assessment.failure_reasons)

    def test_just_below_just_above_and_exhausted_attempts_are_diagnostic(self) -> None:
        controller = OcclusionController(0.10, max_attempts=3)
        below = controller.assess(self._measurement(40, 47), attempt_count=1)
        above = controller.assess(self._measurement(40, 54), attempt_count=2)
        self.assertEqual("failed", below.status)
        self.assertIn("below_target", below.failure_reasons[0])
        self.assertEqual("failed", above.status)
        self.assertIn("above_target", above.failure_reasons[0])
        closest = controller.closest((below, above))
        self.assertEqual("diagnostic", closest.sample_kind)
        self.assertIn("maximum_attempts_exhausted", closest.failure_reasons)

    def test_measurement_records_vehicle_specific_facade_and_floorline_contribution(self) -> None:
        measurement = self._measurement(40, 50)
        self.assertAlmostEqual(0.09, measurement.vehicle_floorline_occlusion_ratio, places=2)
        self.assertGreater(measurement.vehicle_facade_occlusion_ratio, 0.0)
        self.assertEqual("vehicle_001", measurement.per_vehicle[0]["vehicle_id"])
        self.assertAlmostEqual(
            measurement.vehicle_floorline_occlusion_ratio,
            measurement.per_vehicle[0]["floorline_occlusion_contribution"],
            places=2,
        )

    def test_invalid_targets_masks_and_duplicate_ids_fail_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "one of"):
            occlusion_target(0.2)
        with self.assertRaisesRegex(ValueError, "shape"):
            measure_vehicle_occlusion(
                (((0, 0), (1, 0)),),
                baseline_boundary_id_mask=np.zeros((2, 2), dtype=np.uint16),
                visible_boundary_id_mask=np.zeros((3, 2), dtype=np.uint16),
                baseline_component_mask=np.zeros((2, 2), dtype=np.uint8),
                vehicle_instance_mask=np.zeros((2, 2), dtype=np.uint16),
                vehicle_ids=(),
            )
        with self.assertRaisesRegex(ValueError, "unique"):
            measure_vehicle_occlusion(
                (((0, 0), (1, 0)),),
                baseline_boundary_id_mask=np.zeros((2, 2), dtype=np.uint16),
                visible_boundary_id_mask=np.zeros((2, 2), dtype=np.uint16),
                baseline_component_mask=np.zeros((2, 2), dtype=np.uint8),
                vehicle_instance_mask=np.zeros((2, 2), dtype=np.uint16),
                vehicle_ids=("v", "v"),
            )


if __name__ == "__main__":
    unittest.main()
