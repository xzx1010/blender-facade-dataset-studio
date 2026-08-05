import blenderproc as bproc

bproc.init()

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from facade_synth.contracts import CameraRecipe, UrbanContextSpec
from facade_synth.seed_v31.blenderproc_facade_v3 import (
    _render_rgb_for_structure_spec_with_evidence,
)
from facade_synth.seed_v31.structure_scene import sample_structure_scene_spec


def _percentile(values, percentile):
    if not values:
        return 0.0
    ordered = sorted(values)
    index = (len(ordered) - 1) * percentile
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = index - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _summary(values):
    return {
        "minimum": round(min(values), 6) if values else 0.0,
        "p25": round(_percentile(values, 0.25), 6),
        "median": round(_percentile(values, 0.50), 6),
        "p75": round(_percentile(values, 0.75), 6),
        "maximum": round(max(values), 6) if values else 0.0,
        "mean": round(sum(values) / len(values), 6) if values else 0.0,
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-level", type=int, default=25)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--height", type=int, default=72)
    parser.add_argument("--max-attempts", type=int, default=1)
    parser.add_argument(
        "--levels",
        nargs="+",
        choices=("Level0", "Level1", "Level2", "Level3"),
        default=("Level0", "Level1", "Level2", "Level3"),
    )
    args = parser.parse_args(argv)
    if args.start_index < 0:
        parser.error("--start-index must be non-negative")
    if args.per_level <= 0:
        parser.error("--per-level must be positive")

    records = []
    started = time.perf_counter()
    level_seed_offsets = {"Level0": 0, "Level1": 1000, "Level2": 2000, "Level3": 3000}
    for level in args.levels:
        level_index = level_seed_offsets[level] // 1000
        for sample_index in range(args.start_index, args.start_index + args.per_level):
            seed = 1001 + level_index * 1000 + sample_index
            camera_recipe = CameraRecipe(
                source="vehicle_mounted",
                vehicle_height=1.8,
                focal_length=32.0,
                pitch=-3.0,
                distance=15.5,
                view_angle=4.0,
            )
            spec = sample_structure_scene_spec(
                sample_id=f"br13_stats_{level.lower()}_{sample_index:03d}",
                seed=seed,
                width_px=args.width,
                height_px=args.height,
                structure_variant=(
                    "residential_recessed",
                    "commercial_curtain_wall",
                    "commercial_curtain_wall",
                    "podium_mixed_use",
                )[sample_index % 4],
                building_use=(
                    "residential",
                    "office",
                    "commercial",
                    "mixed_use",
                )[sample_index % 4],
                daylight_profile="controlled_daylight",
                daylight_condition="clear",
                camera_recipe=camera_recipe,
            )
            context = UrbanContextSpec(
                environment_type=(
                    "residential_community_access_road",
                    "urban_secondary_arterial",
                    "commercial_frontage_street",
                    "building_entrance_plaza",
                )[sample_index % 4],
                block_id=f"br13_stats_{seed}",
                density=(0.25, 0.55, 0.85)[sample_index % 3],
                vegetation_density=0.80,
                street_furniture_density=0.90,
                camera_source="vehicle_mounted",
                building_distribution={"adjacent": 0.6, "background": 0.4},
                street_width=(8.0, 14.0, 22.0)[sample_index % 3],
            )
            sample_started = time.perf_counter()
            error = None
            try:
                result = _render_rgb_for_structure_spec_with_evidence(
                    spec,
                    width=args.width,
                    height=args.height,
                    render_samples=1,
                    urban_context=context,
                    occlusion_scenario_level=level,
                    occlusion_scenario_max_attempts=args.max_attempts,
                    vehicle_max_attempts=args.max_attempts,
                    vegetation_max_attempts=args.max_attempts,
                    camera_recipe=camera_recipe,
                )
                scenario = result.scene_truth.occlusion_scenario or {}
                fallback = bool(result.used_projection_fallback)
                facade_visible = float(scenario.get("facade_visible_ratio", 0.0))
                floorline_visible = float(scenario.get("floorline_visible_ratio", 0.0))
                status = str(scenario.get("status", "failed"))
                sample_kind = str(scenario.get("sample_kind", "diagnostic"))
                reasons = list(scenario.get("failure_reasons", []))
                attempt_index = int(scenario.get("attempt_index", 0))
                sources = list(scenario.get("sources", []))
                total_occlusion = float(result.scene_truth.occlusion_ratio)
                passed = (
                    status == "passed"
                    and sample_kind == "trainable"
                    and total_occlusion <= 0.30
                    and not fallback
                )
            except Exception as exc:
                facade_visible = 0.0
                floorline_visible = 0.0
                status = "generation_failed"
                sample_kind = "diagnostic"
                reasons = [type(exc).__name__]
                attempt_index = 0
                sources = []
                total_occlusion = 0.0
                fallback = False
                passed = False
                error = str(exc)
            record = {
                "seed": seed,
                "level": level,
                "status": status,
                "sample_kind": sample_kind,
                "passed": passed,
                "facade_visible_ratio": round(facade_visible, 6),
                "floorline_visible_ratio": round(floorline_visible, 6),
                "total_foreground_occlusion_ratio": round(total_occlusion, 6),
                "attempt_index": attempt_index,
                "failure_reasons": reasons,
                "sources": sources,
                "used_projection_fallback": fallback,
                "elapsed_seconds": round(time.perf_counter() - sample_started, 6),
            }
            if error is not None:
                record["error"] = error
            records.append(record)
            print(json.dumps(record, sort_keys=True), flush=True)

    facade_values = [item["facade_visible_ratio"] for item in records]
    floorline_values = [item["floorline_visible_ratio"] for item in records]
    generation_failures = [item for item in records if item["status"] == "generation_failed"]
    diagnostics = [item for item in records if not item["passed"] and item["status"] != "generation_failed"]
    exhausted = [
        item
        for item in records
        if "maximum_attempts_exhausted" in item["failure_reasons"]
    ]
    source_totals = {"vehicle": [], "vegetation": [], "street_object": []}
    for item in records:
        by_source = {entry["source_type"]: entry for entry in item["sources"]}
        for source_type in source_totals:
            source_totals[source_type].append(
                float(by_source.get(source_type, {}).get("floorline_occlusion_contribution", 0.0))
            )
    report = {
        "scene_count": len(records),
        "per_level": args.per_level,
        "resolution": [args.width, args.height],
        "render_samples": 1,
        "max_attempts": args.max_attempts,
        "elapsed_seconds": round(time.perf_counter() - started, 6),
        "trainable_pass_count": sum(item["passed"] for item in records),
        "trainable_pass_rate": round(sum(item["passed"] for item in records) / len(records), 6),
        "diagnostic_failure_count": len(diagnostics),
        "diagnostic_failure_rate": round(len(diagnostics) / len(records), 6),
        "generation_failure_count": len(generation_failures),
        "generation_failure_rate": round(len(generation_failures) / len(records), 6),
        "maximum_attempts_exhausted_count": len(exhausted),
        "maximum_attempts_exhausted_rate": round(len(exhausted) / len(records), 6),
        "fallback_count": sum(item["used_projection_fallback"] for item in records),
        "fallback_rate": round(sum(item["used_projection_fallback"] for item in records) / len(records), 6),
        "facade_visible_ratio": _summary(facade_values),
        "floorline_visible_ratio": _summary(floorline_values),
        "source_floorline_contribution": {
            key: _summary(values) for key, values in source_totals.items()
        },
        "levels": {
            level: {
                "count": len(subset),
                "pass_count": sum(item["passed"] for item in subset),
                "facade_visible_ratio": _summary([item["facade_visible_ratio"] for item in subset]),
                "floorline_visible_ratio": _summary([item["floorline_visible_ratio"] for item in subset]),
            }
            for level in ("Level0", "Level1", "Level2", "Level3")
            for subset in ([item for item in records if item["level"] == level],)
        },
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "records"}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
