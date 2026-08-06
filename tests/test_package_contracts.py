from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from facade_synth.contracts import (
    EXTENDED_FLOOR_COUNT_VIEW_BANDS,
    CameraRecipe,
    GenerationBrief,
    GenerationJob,
    TaskKind,
)
from facade_synth.packages import (
    BlenderProcRenderer,
    RuntimeGateError,
    _validate_manifest_contract,
    _cancel_requested_at_sample_boundary,
    fingerprint_local_asset,
    plan_samples,
    validate_local_assets,
    write_contact_sheet,
)
from facade_synth.seed_v31.validate_dataset import DatasetValidationError
from facade_synth.seed_v31.facade_geometry import plan_facade_geometry
from facade_synth.seed_v31.structure_scene import sample_structure_scene_spec


class PackageContractTests(unittest.TestCase):
    def test_recipe_owns_all_confirmed_views_and_one_split(self) -> None:
        brief = _brief(output_target=6)

        plan = plan_samples(brief)

        self.assertEqual(6, len(plan))
        by_recipe: dict[str, list] = {}
        for sample in plan:
            by_recipe.setdefault(sample.recipe_id, []).append(sample)
        self.assertEqual(2, len(by_recipe))
        for samples in by_recipe.values():
            self.assertEqual(set(brief.view_family), {sample.view_band for sample in samples})
            self.assertEqual(1, len({sample.split for sample in samples}))

    def test_target_must_include_the_complete_view_family(self) -> None:
        with self.assertRaisesRegex(ValueError, "divisible"):
            _brief(output_target=4)

    def test_partial_view_family_is_not_a_first_release_brief(self) -> None:
        with self.assertRaisesRegex(ValueError, "complete first-release view_family"):
            GenerationBrief(
                task=TaskKind.FACADE_COMPONENT_SEGMENTATION,
                output_target=1,
                split_ratio={"train": 1.0, "validation": 0.0, "test": 0.0},
                building_use_distribution={"residential": 1.0},
                render_width=64,
                render_height=64,
                view_family=("frontal",),
            )

    def test_independent_floor_count_plan_honours_configured_view_distribution(self) -> None:
        camera_recipes = {
            "frontal": CameraRecipe(height=1.8, focal_length=42.0, distance=30.0),
            "light_medium_oblique": CameraRecipe(height=1.8, focal_length=42.0, distance=34.0),
            "strong_oblique": CameraRecipe(height=2.0, focal_length=42.0, distance=38.0),
            "high_oblique_overhead": CameraRecipe(focal_length=42.0, distance=52.0),
        }
        brief = GenerationBrief(
            task=TaskKind.VISIBLE_FLOOR_COUNT,
            output_target=20,
            split_ratio={"train": 0.7, "validation": 0.15, "test": 0.15},
            building_use_distribution={
                "residential": 0.25,
                "office": 0.25,
                "commercial": 0.25,
                "mixed_use": 0.25,
            },
            render_width=64,
            render_height=64,
            view_family=EXTENDED_FLOOR_COUNT_VIEW_BANDS,
            view_distribution={
                "frontal": 0.2,
                "light_medium_oblique": 0.3,
                "strong_oblique": 0.4,
                "high_oblique_overhead": 0.1,
            },
            view_sampling_mode="independent_samples",
            view_camera_recipes=camera_recipes,
            occlusion_distribution={
                "clear": 0.70,
                "light_0_15": 0.30,
                "moderate_15_30": 0.0,
            },
        )

        plan = plan_samples(brief)

        self.assertEqual(20, len(plan))
        self.assertEqual(20, len({sample.recipe_id for sample in plan}))
        self.assertEqual(
            {
                "frontal": 4,
                "light_medium_oblique": 6,
                "strong_oblique": 8,
                "high_oblique_overhead": 2,
            },
            {
                view_band: sum(sample.view_band == view_band for sample in plan)
                for view_band in EXTENDED_FLOOR_COUNT_VIEW_BANDS
            },
        )
        self.assertEqual(
            {"train": 14, "validation": 3, "test": 3},
            {
                split: sum(sample.split == split for sample in plan)
                for split in ("train", "validation", "test")
            },
        )
        self.assertTrue(
            all(
                sample.occlusion_band == "clear"
                for sample in plan
                if sample.view_band == "high_oblique_overhead"
            )
        )
        self.assertEqual(6, sum(sample.occlusion_band == "light_0_15" for sample in plan))

    def test_confirmed_floor_count_plan_has_valid_facade_geometry_for_every_sample(self) -> None:
        brief = _independent_floor_count_brief(seed=31001)

        for planned in plan_samples(brief):
            with self.subTest(sample_id=planned.sample_id, seed=planned.seed):
                spec = sample_structure_scene_spec(
                    sample_id=planned.sample_id,
                    seed=planned.seed,
                    structure_variant=planned.structure_variant,
                    building_use=planned.building_use,
                    view_band=planned.view_band,
                    width_px=brief.render_width,
                    height_px=brief.render_height,
                    camera_recipe=brief.camera_recipe_for_view(planned.view_band),
                    daylight_profile=brief.daylight_profile,
                    daylight_condition=planned.daylight_condition,
                )
                plan_facade_geometry(spec)

    def test_independent_view_sampling_is_restricted_to_visible_floor_count(self) -> None:
        with self.assertRaisesRegex(ValueError, "only supported for visible_floor_count"):
            GenerationBrief(
                task=TaskKind.BUILDING_USE,
                output_target=4,
                split_ratio={"train": 1.0, "validation": 0.0, "test": 0.0},
                building_use_distribution={"residential": 1.0},
                render_width=64,
                render_height=64,
                view_family=EXTENDED_FLOOR_COUNT_VIEW_BANDS,
                view_distribution={view: 0.25 for view in EXTENDED_FLOOR_COUNT_VIEW_BANDS},
                view_sampling_mode="independent_samples",
                view_camera_recipes={
                    view: CameraRecipe() for view in EXTENDED_FLOOR_COUNT_VIEW_BANDS
                },
            )

    def test_manifest_1_8_does_not_require_urban_block_evidence(self) -> None:
        brief = _independent_floor_count_brief()
        record = {
            "manifest_schema_version": "1.8",
            "view_sampling_mode": brief.view_sampling_mode,
            "view_distribution": dict(brief.view_distribution),
            "urban_context": brief.urban_context.to_dict(),
            "camera_recipe": brief.camera_recipe_for_view("frontal").to_dict(),
            "view_band": "frontal",
            "occlusion_band": "clear",
            "occlusion_contract": {
                "profile": brief.occlusion_profile,
                "distribution": dict(brief.occlusion_distribution),
                "planned_band": "clear",
            },
            "procedural_asset_version": brief.procedural_asset_version,
        }

        _validate_manifest_contract(record, brief)

    def test_contact_sheet_contains_every_record(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            package_dir = Path(temp_dir)
            rgb_path = package_dir / "sample.png"
            from PIL import Image

            Image.new("RGB", (16, 12), "white").save(rgb_path)
            records = [
                {
                    "sample_id": f"sample-{index:03d}",
                    "visible_floor_count": 8,
                    "view_band": "frontal",
                    "split": "train",
                    "rgb_path": rgb_path.name,
                }
                for index in range(7)
            ]

            output = write_contact_sheet(package_dir, records)

            with Image.open(output) as contact_sheet:
                self.assertEqual((4 * 192, 2 * 184), contact_sheet.size)

    def test_changed_confirmed_asset_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            asset = Path(temp_dir) / "facade.png"
            asset.write_bytes(b"original")
            brief = _brief(
                output_target=3,
                asset_paths=(str(asset),),
                asset_fingerprints=(fingerprint_local_asset(asset),),
            )
            validate_local_assets(brief)
            asset.write_bytes(b"changed")
            with self.assertRaisesRegex(RuntimeGateError, "changed"):
                validate_local_assets(brief)

    def test_sample_boundary_observes_the_durable_cancellation_callback(self) -> None:
        job = GenerationJob.new(_brief(output_target=3))

        self.assertFalse(_cancel_requested_at_sample_boundary(job, lambda: False))
        self.assertTrue(_cancel_requested_at_sample_boundary(job, lambda: True))

    def test_invalid_resume_cache_is_quarantined_and_rerendered(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            package_dir = Path(temp_dir) / "package"
            job = GenerationJob.new(_brief(output_target=3))
            planned = plan_samples(job.brief)[0]
            sample_root = package_dir / "seed_samples" / planned.sample_id
            sample_root.mkdir(parents=True)
            provenance = {
                "brief_hash": job.brief.brief_hash,
                "renderer_identity": BlenderProcRenderer.identity,
                "code_revision": "0123456789abcdef",
                "blender_version": "4.2.1",
                "blenderproc_version": "2.8.0",
            }
            cached_record = {"sample_id": planned.sample_id, "recipe_id": planned.recipe_id}
            (sample_root / "validated_record.json").write_text(
                json.dumps(
                    {"provenance": provenance, "planned_sample": asdict(planned), "record": cached_record}
                ),
                encoding="utf-8",
            )
            runtime = _RerenderingRuntime()
            replacement_record = {"sample_id": planned.sample_id, "recipe_id": planned.recipe_id}
            renderer = BlenderProcRenderer(runtime=runtime)

            with (
                patch("facade_synth.packages._code_revision", return_value="0123456789abcdef"),
                patch("facade_synth.packages.plan_samples", return_value=[planned]),
                patch(
                    "facade_synth.packages.validate_dataset",
                    side_effect=[DatasetValidationError("stale cached sample"), None],
                ),
                patch("facade_synth.packages.build_task_record", return_value=replacement_record),
                patch("facade_synth.packages.validate_task_records"),
                patch("facade_synth.packages.validate_task_annotations"),
                patch("facade_synth.packages.write_contact_sheet"),
                patch("facade_synth.packages.write_qa_summary"),
            ):
                renderer.render(job, package_dir)

            self.assertEqual(1, runtime.generate_calls)
            self.assertEqual("rerendered", (sample_root / "stale-marker.txt").read_text(encoding="utf-8"))
            self.assertTrue((sample_root / "validated_record.json").exists())
            self.assertTrue(any((package_dir / "invalid_samples").iterdir()))

    def test_confirmed_assets_are_revalidated_before_each_facade_sample(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            package_dir = Path(temp_dir) / "package"
            job = GenerationJob.new(_brief(output_target=3))
            plan = plan_samples(job.brief)[:2]
            runtime = _RerenderingRuntime()
            renderer = BlenderProcRenderer(runtime=runtime)

            with (
                patch("facade_synth.packages._code_revision", return_value="0123456789abcdef"),
                patch("facade_synth.packages.plan_samples", return_value=plan),
                patch("facade_synth.packages.validate_local_assets") as validate_assets,
                patch("facade_synth.packages.validate_dataset"),
                patch(
                    "facade_synth.packages.build_task_record",
                    side_effect=[
                        {"sample_id": sample.sample_id, "recipe_id": sample.recipe_id}
                        for sample in plan
                    ],
                ),
                patch("facade_synth.packages.validate_task_records"),
                patch("facade_synth.packages.validate_task_annotations"),
                patch("facade_synth.packages.write_contact_sheet"),
                patch("facade_synth.packages.write_qa_summary"),
            ):
                renderer.render(job, package_dir)

            self.assertEqual(1 + len(plan), validate_assets.call_count)
            self.assertEqual(len(plan), runtime.generate_calls)


def _brief(
    *,
    output_target: int,
    asset_paths: tuple[str, ...] = (),
    asset_fingerprints: tuple[str, ...] = (),
) -> GenerationBrief:
    return GenerationBrief(
        task=TaskKind.FACADE_COMPONENT_SEGMENTATION,
        output_target=output_target,
        split_ratio={"train": 0.5, "validation": 0.5, "test": 0.0},
        building_use_distribution={"residential": 1.0},
        render_width=64,
        render_height=64,
        asset_paths=asset_paths,
        asset_fingerprints=asset_fingerprints,
    )


def _independent_floor_count_brief(*, seed: int = 2026) -> GenerationBrief:
    return GenerationBrief(
        task=TaskKind.VISIBLE_FLOOR_COUNT,
        output_target=12,
        split_ratio={"train": 0.7, "validation": 0.15, "test": 0.15},
        building_use_distribution={
            "residential": 0.25,
            "office": 0.25,
            "commercial": 0.25,
            "mixed_use": 0.25,
        },
        render_width=64,
        render_height=64,
        seed=seed,
        view_family=EXTENDED_FLOOR_COUNT_VIEW_BANDS,
        view_distribution={
            "frontal": 0.25,
            "light_medium_oblique": 0.25,
            "strong_oblique": 0.25,
            "high_oblique_overhead": 0.25,
        },
        view_sampling_mode="independent_samples",
        view_camera_recipes={
            "frontal": CameraRecipe(height=1.8, focal_length=42.0, distance=30.0),
            "light_medium_oblique": CameraRecipe(height=1.8, focal_length=42.0, distance=34.0),
            "strong_oblique": CameraRecipe(height=2.0, focal_length=42.0, distance=38.0),
            "high_oblique_overhead": CameraRecipe(focal_length=42.0, distance=52.0),
        },
        occlusion_distribution={
            "clear": 0.70,
            "light_0_15": 0.30,
            "moderate_15_30": 0.0,
        },
    )


class _RerenderingRuntime:
    def __init__(self) -> None:
        self.generate_calls = 0

    def preflight(self) -> dict[str, str]:
        return {"blender_version": "4.2.1", "blenderproc_version": "2.8.0"}

    def run_generator(self, arguments: tuple[str, ...]) -> dict[str, object]:
        self.generate_calls += 1
        output_dir = Path(arguments[arguments.index("--output-dir") + 1])
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "stale-marker.txt").write_text("rerendered", encoding="utf-8")
        return {
            "sample_count": 1,
            "rendered_with_blender_count": 1,
            "projection_fallback_count": 0,
            "used_projection_fallback": False,
            "render_backend": "blenderproc_blender",
        }


if __name__ == "__main__":
    unittest.main()
