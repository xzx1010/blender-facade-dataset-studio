from __future__ import annotations

import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_br13_showcase_samples.py"


class BR13ShowcaseSampleRecipeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.source = SCRIPT.read_text(encoding="utf-8")

    def test_showcase_covers_all_four_building_uses(self) -> None:
        for building_use in ("residential", "office", "commercial", "mixed_use"):
            self.assertIn(f'"{building_use}"', self.source)

    def test_camera_and_occluders_preserve_showcase_composition(self) -> None:
        self.assertIn('source="vehicle_mounted"', self.source)
        self.assertIn('vehicle_height=1.8', self.source)
        self.assertIn('focal_length=42.0', self.source)
        self.assertIn('distance=30.0', self.source)
        self.assertIn('preferred_vehicle_types=("sedan", "SUV")', self.source)
        self.assertIn('preferred_target_offset_ratios=(-0.42, 0.42)', self.source)

    def test_showcase_uses_existing_occlusion_levels_without_threshold_changes(self) -> None:
        self.assertIn('"occlusion_scenario_level": "Level0"', self.source)
        self.assertIn('"occlusion_scenario_level": "Level1"', self.source)
        self.assertIn(
            'occlusion_scenario_level=recipe["occlusion_scenario_level"]', self.source
        )
        self.assertNotIn("combined_floorline_occlusion_below_level1", self.source)

    def test_showcase_lighting_defaults_are_explicit(self) -> None:
        self.assertIn('"--exposure-ev", type=float, default=1.0', self.source)
        self.assertIn('"--world-strength", type=float, default=1.18', self.source)
        self.assertIn('"--fill-light-scale", type=float, default=1.5', self.source)
        self.assertIn('scene.view_settings.exposure = float(exposure_ev)', self.source)
        self.assertIn('background.inputs["Strength"].default_value = float(world_strength)', self.source)
        self.assertIn('fill_lights[0].data.energy *= float(fill_light_scale)', self.source)

    def test_showcase_lighting_is_recorded_and_fail_closed(self) -> None:
        self.assertIn('"showcase_lighting"', self.source)
        self.assertIn('raise RuntimeError("showcase lighting requires a node-based Blender world")', self.source)
        self.assertIn('"facade_showcase_lighting"', self.source)

    def test_script_keeps_full_training_inspection_outputs(self) -> None:
        self.assertIn('write_sample(root, sample)', self.source)
        self.assertIn('write_manifest(root, [sample])', self.source)
        self.assertIn('facade_000000_visible_polyline_overlay.png', self.source)
        self.assertIn('facade_000000_floorline_heatmap_rgb.png', self.source)


if __name__ == "__main__":
    unittest.main()
