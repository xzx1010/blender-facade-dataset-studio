from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_br13_showcase_samples.py"
BATCH_SCRIPT = ROOT / "scripts" / "generate_oblique_street_showcase_100.py"
POWERSHELL_SCRIPT = ROOT / "scripts" / "start_oblique_street_floorline_100.ps1"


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

    def test_batch_generator_is_portable_and_resumable(self) -> None:
        source = BATCH_SCRIPT.read_text(encoding="utf-8")

        self.assertIn('parser.add_argument("--count", type=int, default=100)', source)
        self.assertIn('("wslpath", "-a", str(path.resolve()))', source)
        self.assertIn("def _resolve_blenderproc", source)
        self.assertIn('manifest.progress.jsonl', source)
        self.assertIn('visible_vehicle_pixel_count', source)
        self.assertIn('visible_tree_pixel_count', source)
        for machine_specific_path in (
            "C:/Users/thinkpad",
            "C:\\\\Users\\\\thinkpad",
            "/home/xzx",
            "/mnt/c/Users/thinkpad",
            "codex-runtimes",
        ):
            self.assertNotIn(machine_specific_path, source)

    def test_batch_generator_balances_small_and_full_view_sets(self) -> None:
        spec = importlib.util.spec_from_file_location("oblique_batch", BATCH_SCRIPT)
        self.assertIsNotNone(spec)
        self.assertIsNotNone(spec.loader)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        self.assertEqual("light_medium_oblique", module._view_band_for_sample(1, 1))
        self.assertEqual(
            50,
            sum(
                module._view_band_for_sample(index, 100) == "light_medium_oblique"
                for index in range(1, 101)
            ),
        )
        self.assertEqual(
            50,
            sum(
                module._view_band_for_sample(index, 100) == "strong_oblique"
                for index in range(1, 101)
            ),
        )
        self.assertEqual(51001, module._attempt_seed(51001, 1, 0))
        self.assertEqual(51101, module._attempt_seed(51001, 2, 0))

    def test_powershell_launcher_supports_other_machines(self) -> None:
        source = POWERSHELL_SCRIPT.read_text(encoding="utf-8-sig")

        self.assertIn("[int]$Count = 100", source)
        self.assertIn("$env:FACADE_WSL_DISTRO", source)
        self.assertIn("$env:FACADE_BLENDERPROC", source)
        self.assertIn('.venv\\Scripts\\python.exe', source)
        self.assertNotIn("C:\\Users\\thinkpad", source)
        self.assertNotIn("/home/xzx", source)


if __name__ == "__main__":
    unittest.main()
