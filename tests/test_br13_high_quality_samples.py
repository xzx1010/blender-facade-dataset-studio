from __future__ import annotations

import ast
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_br13_high_quality_samples.py"


class BR13HighQualitySampleRecipeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
        cls.source = SCRIPT.read_text(encoding="utf-8")

    def test_recipes_cover_all_four_building_uses(self) -> None:
        self.assertIn('"residential"', self.source)
        self.assertIn('"office"', self.source)
        self.assertIn('"commercial"', self.source)
        self.assertIn('"mixed_use"', self.source)
        self.assertIn('"residential_recessed"', self.source)
        self.assertIn('"commercial_curtain_wall"', self.source)
        self.assertIn('"podium_mixed_use"', self.source)

    def test_quality_and_scene_defaults_are_frozen(self) -> None:
        self.assertIn('default=1024', self.source)
        self.assertIn('default=768', self.source)
        self.assertIn('default=64', self.source)
        self.assertIn('default="Level3"', self.source)
        self.assertIn('"controlled_daylight"', self.source)
        self.assertIn('"clear"', self.source)
        self.assertIn('"detailed_v1"', self.source)
        self.assertIn('"street_furniture_density": 0.90', self.source)
        self.assertIn('"vegetation_density": 0.85', self.source)

    def test_camera_recipe_is_shared_and_vehicle_mounted(self) -> None:
        self.assertIn('"source": "vehicle_mounted"', self.source)
        self.assertIn('"vehicle_height": 1.8', self.source)
        self.assertIn('"focal_length": 32.0', self.source)
        self.assertIn('"distance": 15.5', self.source)
        self.assertIn('"pitch": -3.0', self.source)

    def test_script_writes_visible_polyline_overlay(self) -> None:
        self.assertIn('facade_000000_visible_polyline_overlay.png', self.source)
        self.assertIn('"visible_polylines_px"', self.source)


if __name__ == "__main__":
    unittest.main()
