from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from facade_synth.contracts import GenerationBrief, TaskKind, TaskVisibilityGate
from facade_synth.packages import PlannedSample, _write_visibility_diagnostic
from facade_synth.seed_v31.schema import ValidationError, validate_metadata
from facade_synth.visibility import VisibilityAssessment, evaluate_task_visibility, quality_metadata


class VisibilityGateTests(unittest.TestCase):
    def test_exact_boundary_values_pass(self) -> None:
        gate = TaskVisibilityGate()
        with tempfile.TemporaryDirectory() as temp_dir:
            metadata = _write_sample(
                Path(temp_dir),
                target_pixels=2000,
                heatmap_pixels=20,
                boundaries=[_boundary() for _ in range(3)],
            )

            assessment = evaluate_task_visibility(metadata, temp_dir, gate)

        self.assertTrue(assessment.passed)
        self.assertEqual(3.0, assessment.metrics["valid_boundary_count"])
        self.assertEqual(0.45, assessment.metrics["total_visible_ratio"])
        self.assertEqual([], quality_metadata(assessment)["failed_checks"])

    def test_just_below_each_threshold_fails_with_reasons(self) -> None:
        gate = TaskVisibilityGate()
        with tempfile.TemporaryDirectory() as temp_dir:
            metadata = _write_sample(
                Path(temp_dir),
                target_pixels=1999,
                heatmap_pixels=19,
                boundaries=[
                    _boundary(visibility_ratio=0.249999, visible_length=63.999, longest_segment=63.999)
                    for _ in range(3)
                ],
            )

            assessment = evaluate_task_visibility(metadata, temp_dir, gate)

        self.assertFalse(assessment.passed)
        self.assertEqual(
            {
                "target_area_ratio_below_min",
                "valid_boundary_count_below_min",
                "total_visible_ratio_below_min",
                "heatmap_valid_ratio_below_min",
            },
            {str(check["code"]) for check in assessment.failed_checks},
        )

    def test_severe_failure_is_diagnostic_and_metadata_validates(self) -> None:
        gate = TaskVisibilityGate()
        with tempfile.TemporaryDirectory() as temp_dir:
            metadata = _write_sample(Path(temp_dir), target_pixels=1, heatmap_pixels=0, boundaries=[])
            assessment = evaluate_task_visibility(metadata, temp_dir, gate)
            schema_metadata = _schema_metadata()
            schema_metadata["quality"] = quality_metadata(assessment)

            validate_metadata(schema_metadata)

        self.assertEqual("diagnostic", schema_metadata["quality"]["sample_kind"])
        self.assertGreaterEqual(len(schema_metadata["quality"]["failed_checks"]), 3)

    def test_invalid_quality_relationship_is_rejected(self) -> None:
        metadata = _schema_metadata()
        metadata["quality"] = {
            "sample_kind": "trainable",
            "visibility_status": "failed",
            "gate_version": "floorline_v1",
            "metrics": {
                "target_area_ratio": 1.0,
                "valid_boundary_count": 3,
                "total_visible_ratio": 1.0,
                "heatmap_valid_ratio": 1.0,
                "boundary_count": 3,
                "full_boundary_length_px": 192.0,
                "visible_boundary_length_px": 192.0,
            },
            "failed_checks": [{"code": "bad", "metric": "bad", "actual": 0.0, "expected": 1.0}],
        }

        with self.assertRaisesRegex(ValidationError, "trainable quality"):
            validate_metadata(metadata)

    def test_old_metadata_without_quality_remains_valid(self) -> None:
        metadata = _schema_metadata()

        validate_metadata(metadata)

    def test_gate_cannot_be_lowered_below_first_release_minimums(self) -> None:
        cases = (
            {"min_target_area_ratio": 0.19},
            {"max_target_area_ratio": 0.81},
            {"min_valid_boundary_count": 2},
            {"min_boundary_visibility_ratio": 0.24},
            {"min_boundary_visible_length_px": 63.0},
            {"min_longest_segment_px": 63.0},
            {"min_total_visible_ratio": 0.44},
            {"min_heatmap_valid_ratio": 0.009},
        )
        for changes in cases:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                TaskVisibilityGate(**changes)

    def test_failed_sample_is_preserved_as_diagnostic(self) -> None:
        assessment = VisibilityAssessment(
            passed=False,
            metrics={
                "target_area_ratio": 0.1,
                "valid_boundary_count": 0.0,
                "total_visible_ratio": 0.0,
                "heatmap_valid_ratio": 0.0,
                "boundary_count": 0.0,
                "full_boundary_length_px": 0.0,
                "visible_boundary_length_px": 0.0,
            },
            failed_checks=(
                {"code": "target_area_ratio_below_min", "metric": "target_area_ratio", "actual": 0.1, "expected": 0.2},
            ),
            gate_version="floorline_v1",
        )
        planned = PlannedSample(
            sample_id="facade_000000_frontal",
            recipe_id="recipe_1",
            seed=1,
            split="train",
            building_use="residential",
            structure_variant="residential_recessed",
            view_band="frontal",
            daylight_condition="clear",
            lighting_intensity_scale=1.0,
            occlusion_band="clear",
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            package_dir = Path(temp_dir)
            sample_root = package_dir / "seed_samples" / planned.sample_id
            (sample_root / "metadata").mkdir(parents=True)
            (sample_root / "metadata" / "facade_000000_metadata.json").write_text("{}", encoding="utf-8")
            _write_visibility_diagnostic(
                package_dir,
                sample_root,
                planned,
                {"generation_params": {"seed": 1}},
                assessment,
                {"render_backend": "blenderproc_blender"},
                task=TaskKind.FLOORLINE_HEATMAP,
            )
            diagnostic = json.loads((package_dir / "diagnostics" / f"{planned.sample_id}.json").read_text())
            self.assertFalse(sample_root.exists())
            self.assertTrue((package_dir / "diagnostics" / "seed_samples" / planned.sample_id).exists())
            self.assertEqual("diagnostic", diagnostic["quality"]["sample_kind"])
            self.assertEqual("target_area_ratio_below_min", diagnostic["quality"]["failed_checks"][0]["code"])


def _boundary(
    *,
    visibility_ratio: float = 0.45,
    visible_length: float = 64.0,
    longest_segment: float = 64.0,
) -> dict[str, object]:
    full_length = visible_length / visibility_ratio
    return {
        "stable_id": "unused",
        "full_length": full_length,
        "visible_length": visible_length,
        "visibility_ratio": visibility_ratio,
        "longest_segment": longest_segment,
    }


def _write_sample(
    root: Path,
    *,
    target_pixels: int,
    heatmap_pixels: int,
    boundaries: list[dict[str, object]],
) -> dict[str, object]:
    width = height = 100
    facade = np.zeros((height, width), dtype=np.uint8)
    facade.flat[:target_pixels] = 255
    heatmap = np.zeros((height, width), dtype=np.uint8)
    heatmap.flat[:heatmap_pixels] = 255
    masks = root / "masks"
    heatmaps = root / "heatmaps"
    masks.mkdir(parents=True)
    heatmaps.mkdir(parents=True)
    Image.fromarray(facade, mode="L").save(masks / "facade.png")
    Image.fromarray(heatmap, mode="L").save(heatmaps / "floorline.png")

    metadata = _schema_metadata()
    metadata["image"]["width"] = width
    metadata["image"]["height"] = height
    metadata["labels"]["facade_mask_path"] = "masks/facade.png"
    metadata["labels"]["floorline_heatmap_path"] = "heatmaps/floorline.png"
    metadata["geometry"]["floorline_boundaries"] = boundaries
    return metadata


def _schema_metadata() -> dict[str, object]:
    from facade_synth.seed_v31.blender_scene import sample_scene_spec
    from facade_synth.seed_v31.render_outputs import build_projected_sample

    spec = sample_scene_spec(
        sample_id="visibility_gate",
        seed=1901,
        archetype="commercial_grid",
        building_use="office",
        width_px=64,
        height_px=64,
    )
    return copy.deepcopy(build_projected_sample(spec, width=64, height=64).metadata)


if __name__ == "__main__":
    unittest.main()
