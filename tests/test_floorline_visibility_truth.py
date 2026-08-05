from __future__ import annotations

import unittest
import copy
from dataclasses import dataclass

import numpy as np

from facade_synth.seed_v31.blender_scene import sample_scene_spec
from facade_synth.seed_v31.projection import (
    clip_segment_to_image,
    draw_line_heatmap,
    extract_visible_polyline_segments,
    polyline_length,
)
from facade_synth.seed_v31.render_outputs import build_projected_sample
from facade_synth.seed_v31.render_outputs_v3 import build_projected_structure_sample
from facade_synth.seed_v31.schema import ValidationError, validate_metadata
from facade_synth.seed_v31.structure_scene import sample_structure_scene_spec


class FloorlineVisibilityTruthTests(unittest.TestCase):
    def test_stable_boundary_ids_are_repeatable_across_view_family(self) -> None:
        identifiers = []
        for view_band in ("frontal", "light_medium_oblique", "strong_oblique"):
            spec = sample_scene_spec(
                sample_id=f"sample_{view_band}",
                seed=1301,
                archetype="podium_tower",
                building_use="mixed_use",
                view_band=view_band,
            )
            identifiers.append(tuple(boundary.stable_id for boundary in spec.resolved_floor_boundaries))
            self.assertEqual(spec.floor_count - 1, len(spec.resolved_floor_boundaries))

        self.assertEqual(identifiers[0], identifiers[1])
        self.assertEqual(identifiers[1], identifiers[2])

    def test_segment_clipping_handles_partial_and_empty_lines(self) -> None:
        self.assertEqual(
            ((0.0, 5.0), (9.0, 5.0)),
            clip_segment_to_image((-5.0, 5.0), (15.0, 5.0), width=10, height=10),
        )
        self.assertIsNone(clip_segment_to_image((-5.0, -2.0), (-1.0, -2.0), width=10, height=10))

    def test_visible_segments_preserve_order_and_drop_degenerate_fragments(self) -> None:
        mask = np.zeros((8, 12), dtype=bool)
        mask[4, 1:5] = True
        mask[4, 7:11] = True

        segments = extract_visible_polyline_segments(
            [(1.0, 4.0), (10.0, 4.0)],
            mask,
            tolerance_px=0,
        )

        self.assertEqual([[(1, 4), (2, 4), (3, 4), (4, 4)], [(7, 4), (8, 4), (9, 4), (10, 4)]], segments)
        self.assertEqual(6.0, sum(polyline_length(segment) for segment in segments))

    def test_projection_helpers_reject_non_finite_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "finite"):
            clip_segment_to_image((float("nan"), 0.0), (1.0, 1.0), width=10, height=10)
        with self.assertRaisesRegex(ValueError, "finite"):
            polyline_length([(0.0, 0.0), (float("inf"), 1.0)])

    def test_three_view_family_outputs_finite_in_bounds_boundary_truth(self) -> None:
        for view_band in ("frontal", "light_medium_oblique", "strong_oblique"):
            with self.subTest(view_band=view_band):
                spec = sample_scene_spec(
                    sample_id=f"projected_{view_band}",
                    seed=1302,
                    archetype="podium_tower",
                    building_use="mixed_use",
                    view_band=view_band,
                    width_px=192,
                    height_px=144,
                )
                sample = build_projected_sample(spec, width=192, height=144)
                boundaries = sample.metadata["geometry"]["floorline_boundaries"]
                self.assertTrue(boundaries)
                self.assertTrue(np.isfinite(sample.floorline_heatmap).all())
                for boundary in boundaries:
                    for polyline in boundary["visible_polylines_px"]:
                        self.assertGreaterEqual(polyline_length(polyline), 1.0)
                        for x, y in polyline:
                            self.assertGreaterEqual(x, 0)
                            self.assertLess(x, 192)
                            self.assertGreaterEqual(y, 0)
                            self.assertLess(y, 144)

    def test_heatmap_is_rebuilt_from_visible_boundary_segments(self) -> None:
        spec = sample_structure_scene_spec(
            sample_id="visible_truth",
            seed=1303,
            structure_variant="commercial_curtain_wall",
            building_use="office",
            view_band="strong_oblique",
            width_px=192,
            height_px=144,
        )
        base = build_projected_sample(spec.label_scene_spec, width=192, height=144)
        id_mask = np.zeros((144, 192), dtype=np.uint16)
        for boundary_index, polyline in enumerate(base.metadata["geometry"]["floorline_polylines_px"], start=1):
            start, end = polyline
            steps = max(abs(end[0] - start[0]), abs(end[1] - start[1])) + 1
            xs = np.rint(np.linspace(start[0], end[0], steps)).astype(np.int32)
            ys = np.rint(np.linspace(start[1], end[1], steps)).astype(np.int32)
            keep = np.arange(steps) < max(2, steps // 2)
            id_mask[ys[keep], xs[keep]] = boundary_index
        scene_truth = _SceneTruth(floor_boundary_id_mask=id_mask)

        sample = build_projected_structure_sample(
            spec,
            width=192,
            height=144,
            scene_truth=scene_truth,
        )
        visible = sample.metadata["geometry"]["floorline_polylines_px"]
        self.assertTrue(visible)
        self.assertTrue(any(boundary["visibility_ratio"] < 1.0 for boundary in sample.metadata["geometry"]["floorline_boundaries"]))
        expected = draw_line_heatmap(192, 144, visible, sigma=2.0)
        self.assertTrue(np.array_equal(expected, sample.floorline_heatmap))

    def test_old_metadata_without_boundary_audit_records_remains_valid(self) -> None:
        spec = sample_scene_spec(
            sample_id="legacy_floorline_metadata",
            seed=1304,
            archetype="slab_flat_roof",
            building_use="residential",
            width_px=192,
            height_px=144,
        )
        metadata = copy.deepcopy(build_projected_sample(spec, width=192, height=144).metadata)
        metadata["geometry"].pop("floorline_boundaries")

        validate_metadata(metadata)

    def test_boundary_audit_rejects_inconsistent_lengths(self) -> None:
        spec = sample_scene_spec(
            sample_id="invalid_floorline_metadata",
            seed=1305,
            archetype="commercial_grid",
            building_use="office",
            width_px=192,
            height_px=144,
        )
        metadata = copy.deepcopy(build_projected_sample(spec, width=192, height=144).metadata)
        metadata["geometry"]["floorline_boundaries"][0]["visible_length"] += 10.0

        with self.assertRaisesRegex(ValidationError, "visibility lengths"):
            validate_metadata(metadata)


@dataclass(frozen=True)
class _SceneTruth:
    floor_boundary_id_mask: np.ndarray
    component_mask: np.ndarray | None = None
    occlusion_ratio: float = 0.0
    occluder_variant: str = "clear"
    visibility: dict[str, float] | None = None
    lighting_recipe: dict[str, float] | None = None

    def __post_init__(self) -> None:
        if self.component_mask is None:
            object.__setattr__(self, "component_mask", np.full(self.floor_boundary_id_mask.shape, 8, dtype=np.uint8))
        if self.visibility is None:
            object.__setattr__(self, "visibility", {"facade_components": 1.0})
        if self.lighting_recipe is None:
            object.__setattr__(
                self,
                "lighting_recipe",
                {
                    "sun_elevation_deg": 30.0,
                    "relative_azimuth_deg": 0.0,
                    "energy": 1.0,
                    "world_strength": 1.0,
                    "exposure_ev": 0.0,
                    "colour_temperature_k": 6500.0,
                    "intensity_scale": 1.0,
                },
            )


if __name__ == "__main__":
    unittest.main()
