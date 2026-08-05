from __future__ import annotations

import unittest

import numpy as np

from facade_synth.vegetation_safety import (
    VegetationSafetyController,
    measure_vegetation_safety,
)


class BR12VegetationSafetyTests(unittest.TestCase):
    def _measurement(self, start: int, end: int):
        width, height = 101, 30
        projected = (((0, 10), (100, 10)),)
        boundary = np.zeros((height, width), dtype=np.uint16)
        boundary[10, :] = 1
        visible_boundary = boundary.copy()
        visible_boundary[10, start:end] = 0
        component = np.full((height, width), 8, dtype=np.uint8)
        component[4:24, :] = 0
        baseline_windows = np.zeros((height, width), dtype=np.uint16)
        baseline_windows[6:22, 20:40] = 1
        baseline_windows[6:22, 60:80] = 2
        visible_windows = baseline_windows.copy()
        visible_windows[:, start:end] = 0
        vegetation = np.zeros((height, width), dtype=np.uint16)
        vegetation[4:24, start:end] = 1
        return measure_vegetation_safety(
            projected,
            baseline_boundary_id_mask=boundary,
            visible_boundary_id_mask=visible_boundary,
            baseline_component_mask=component,
            baseline_window_instance_mask=baseline_windows,
            visible_window_instance_mask=visible_windows,
            vegetation_instance_mask=vegetation,
            vegetation_ids=("vegetation_001",),
        )

    def test_safe_boundary_and_unsafe_facade_floorline_window(self) -> None:
        safe = VegetationSafetyController().assess(self._measurement(45, 55), attempt_count=1)
        self.assertEqual("passed", safe.status)
        self.assertEqual("trainable", safe.sample_kind)
        unsafe = VegetationSafetyController().assess(self._measurement(18, 38), attempt_count=2)
        self.assertEqual("failed", unsafe.status)
        self.assertEqual("diagnostic", unsafe.sample_kind)
        self.assertTrue(unsafe.failure_reasons)

    def test_measurement_records_per_instance_and_window_metrics(self) -> None:
        measurement = self._measurement(20, 30)
        self.assertEqual(2, measurement.assessed_window_count)
        self.assertGreater(measurement.max_window_occlusion_ratio, 0.0)
        self.assertEqual("vegetation_001", measurement.per_vegetation[0]["vegetation_id"])

    def test_closest_failure_stays_diagnostic(self) -> None:
        controller = VegetationSafetyController(max_attempts=2)
        first = controller.assess(self._measurement(18, 38), attempt_count=1)
        second = controller.assess(self._measurement(16, 36), attempt_count=2)
        selected = controller.closest((first, second))
        self.assertEqual("failed", selected.status)
        self.assertIn("maximum_attempts_exhausted", selected.failure_reasons)

    def test_invalid_mask_shape_and_duplicate_ids_fail_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "shape"):
            measure_vegetation_safety(
                (((0, 0), (1, 0)),),
                baseline_boundary_id_mask=np.zeros((2, 2), dtype=np.uint16),
                visible_boundary_id_mask=np.zeros((3, 2), dtype=np.uint16),
                baseline_component_mask=np.zeros((2, 2), dtype=np.uint8),
                baseline_window_instance_mask=np.zeros((2, 2), dtype=np.uint16),
                visible_window_instance_mask=np.zeros((2, 2), dtype=np.uint16),
                vegetation_instance_mask=np.zeros((2, 2), dtype=np.uint16),
                vegetation_ids=(),
            )
        with self.assertRaisesRegex(ValueError, "unique"):
            measure_vegetation_safety(
                (((0, 0), (1, 0)),),
                baseline_boundary_id_mask=np.zeros((2, 2), dtype=np.uint16),
                visible_boundary_id_mask=np.zeros((2, 2), dtype=np.uint16),
                baseline_component_mask=np.zeros((2, 2), dtype=np.uint8),
                baseline_window_instance_mask=np.zeros((2, 2), dtype=np.uint16),
                visible_window_instance_mask=np.zeros((2, 2), dtype=np.uint16),
                vegetation_instance_mask=np.zeros((2, 2), dtype=np.uint16),
                vegetation_ids=("v", "v"),
            )


if __name__ == "__main__":
    unittest.main()
