from __future__ import annotations

import unittest

from facade_synth.contracts import CameraRecipe, GenerationBrief, TaskKind
from facade_synth.seed_v31.blender_scene import resolve_daylight_recipe, sample_scene_spec
from facade_synth.seed_v31.render_outputs import build_projected_sample
from facade_synth.seed_v31.render_outputs_v3 import build_projected_structure_sample
from facade_synth.seed_v31.schema import ValidationError, validate_metadata
from facade_synth.seed_v31.structure_scene import sample_structure_scene_spec


class BR08CameraContractTests(unittest.TestCase):
    def test_mobile_and_vehicle_recipe_fields_round_trip_through_brief(self) -> None:
        mobile = CameraRecipe(
            source="mobile_ground",
            camera_height=1.65,
            focal_length=35.0,
            pitch=-4.0,
            distance=42.0,
            view_angle=8.0,
        )
        brief = _brief(camera_recipe=mobile)
        loaded = GenerationBrief.from_dict(brief.to_dict())
        self.assertEqual(mobile, loaded.camera_recipe)

        vehicle = CameraRecipe(
            source="vehicle_mounted",
            vehicle_height=1.85,
            focal_length=28.0,
            pitch=-2.0,
            distance=55.0,
            view_angle=-12.0,
        )
        self.assertEqual(vehicle, GenerationBrief.from_dict(_brief(camera_recipe=vehicle).to_dict()).camera_recipe)

    def test_camera_recipe_rejects_cross_source_height(self) -> None:
        with self.assertRaisesRegex(ValueError, "vehicle_height"):
            CameraRecipe(source="mobile_ground", vehicle_height=1.8)
        with self.assertRaisesRegex(ValueError, "camera_height"):
            CameraRecipe(source="vehicle_mounted", camera_height=1.6)

    def test_same_seed_and_recipe_produce_identical_camera_and_metadata(self) -> None:
        recipe = CameraRecipe(source="mobile_ground", camera_height=1.6, focal_length=32.0, pitch=-3.0, distance=40.0, view_angle=6.0)
        first = sample_scene_spec(
            sample_id="br08_repeat",
            seed=1808,
            width_px=96,
            height_px=72,
            view_band="frontal",
            camera_recipe=recipe,
            daylight_profile="daylight_diverse",
            daylight_condition="clear",
        )
        second = sample_scene_spec(
            sample_id="br08_repeat",
            seed=1808,
            width_px=96,
            height_px=72,
            view_band="frontal",
            camera_recipe=recipe,
            daylight_profile="daylight_diverse",
            daylight_condition="clear",
        )
        self.assertEqual(first.camera_world_to_camera, second.camera_world_to_camera)
        self.assertEqual(first.camera_intrinsics, second.camera_intrinsics)
        self.assertEqual(first.camera_view, second.camera_view)
        sample = build_projected_sample(first, width=96, height=72)
        validate_metadata(sample.metadata)
        self.assertEqual("mobile_ground", sample.metadata["camera"]["source"])
        self.assertEqual("clear", sample.metadata["generation_params"]["daylight_condition"])

    def test_high_oblique_overhead_retains_projected_floor_evidence(self) -> None:
        spec = sample_structure_scene_spec(
            sample_id="high_oblique_floor_count",
            seed=1818,
            width_px=1024,
            height_px=768,
            view_band="high_oblique_overhead",
            camera_recipe=CameraRecipe(focal_length=42.0, distance=52.0),
            building_use="residential",
        )
        sample = build_projected_structure_sample(spec, width=1024, height=768)

        self.assertGreater(spec.label_scene_spec.camera_view.elevation_deg, 25.0)
        self.assertGreater(sample.metadata["building"]["floor_count_visible"], 0)
        self.assertEqual(
            spec.floor_count,
            len(sample.metadata["geometry"]["floor_visibility_fraction"]),
        )

    def test_daylight_profiles_are_deterministic_and_controlled_range_is_closed(self) -> None:
        self.assertEqual(resolve_daylight_recipe("daylight_diverse", "warm_low_angle"), resolve_daylight_recipe("daylight_diverse", "warm_low_angle"))
        self.assertNotEqual(resolve_daylight_recipe("daylight_diverse", "clear"), resolve_daylight_recipe("daylight_diverse", "overcast"))
        with self.assertRaisesRegex(ValueError, "controlled_daylight"):
            resolve_daylight_recipe("controlled_daylight", "backlit")

    def test_fill_light_is_deterministic_and_schema_extension_is_optional(self) -> None:
        clear = resolve_daylight_recipe("controlled_daylight", "clear")
        self.assertEqual(clear["exposure"], 0.45)
        self.assertEqual(clear["fill_energy"], 180.0)
        self.assertEqual(clear, resolve_daylight_recipe("controlled_daylight", "clear"))
        recipe = {
            "sun_elevation_deg": 50.0,
            "relative_azimuth_deg": -28.0,
            "energy": 2.35,
            "world_strength": 0.72,
            "exposure_ev": 0.45,
            "colour_temperature_k": 5700.0,
            "intensity_scale": 1.0,
        }
        spec = sample_scene_spec(sample_id="legacy_lighting", seed=1001, width_px=64, height_px=64)
        sample = build_projected_sample(spec, width=64, height=64)
        sample.metadata["generation_params"]["lighting_recipe"] = recipe
        validate_metadata(sample.metadata)
        recipe["fill_light"] = {
            "enabled": True,
            "type": "AREA",
            "energy": 180.0,
            "size_m": 28.0,
            "position_m": [0.0, -18.0, 12.0],
            "rotation_deg": [90.0, 0.0, 0.0],
        }
        validate_metadata(sample.metadata)
        recipe["fill_light"]["energy"] = -1.0
        with self.assertRaisesRegex(ValidationError, "fill_light.energy"):
            validate_metadata(sample.metadata)


def _brief(**changes: object) -> GenerationBrief:
    values: dict[str, object] = {
        "task": TaskKind.FLOORLINE_HEATMAP,
        "output_target": 3,
        "split_ratio": {"train": 1.0, "validation": 0.0, "test": 0.0},
        "building_use_distribution": {"residential": 1.0},
        "render_width": 64,
        "render_height": 64,
    }
    values.update(changes)
    return GenerationBrief(**values)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
