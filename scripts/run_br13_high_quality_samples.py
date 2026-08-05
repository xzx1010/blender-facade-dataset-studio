import blenderproc as bproc

bproc.init()

import argparse
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from facade_synth.seed_v31.blenderproc_facade_v3 import main as generate_main


BUILDING_RECIPES = (
    {
        "name": "residential",
        "building_use": "residential",
        "structure_variant": "residential_recessed",
        "environment_type": "residential_community_access_road",
        "material_variant": "brick_warm",
        "attachment_density": "high",
    },
    {
        "name": "office",
        "building_use": "office",
        "structure_variant": "commercial_curtain_wall",
        "environment_type": "urban_secondary_arterial",
        "material_variant": "painted_panel",
        "attachment_density": "low",
    },
    {
        "name": "commercial",
        "building_use": "commercial",
        "structure_variant": "commercial_curtain_wall",
        "environment_type": "commercial_frontage_street",
        "material_variant": "stucco_cool",
        "attachment_density": "high",
    },
    {
        "name": "mixed_use",
        "building_use": "mixed_use",
        "structure_variant": "podium_mixed_use",
        "environment_type": "building_entrance_plaza",
        "material_variant": "concrete_light",
        "attachment_density": "medium",
    },
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render four high-quality BR-13 urban facade samples."
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("outputs/br13_high_quality_samples"),
    )
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--render-samples", type=int, default=64)
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--lighting-intensity-scale", type=float, default=1.35)
    parser.add_argument("--occlusion-scenario-level", default="Level3")
    parser.add_argument("--max-attempts", type=int, default=4)
    parser.add_argument(
        "--building-use",
        choices=tuple(recipe["name"] for recipe in BUILDING_RECIPES),
    )
    return parser.parse_args(_forwarded_args())


def _forwarded_args() -> list[str] | None:
    if "--" not in sys.argv:
        return None
    forwarded = sys.argv[sys.argv.index("--") + 1 :]
    if len(forwarded) >= 2 and not forwarded[0].startswith("-") and not forwarded[1].startswith("-"):
        return forwarded[2:]
    return forwarded


def _camera_recipe() -> dict:
    return {
        "source": "vehicle_mounted",
        "vehicle_height": 1.8,
        "focal_length": 32.0,
        "pitch": -3.0,
        "distance": 15.5,
        "view_angle": 4.0,
    }


def _urban_context(recipe: dict, seed: int) -> dict:
    return {
        "environment_type": recipe["environment_type"],
        "block_id": f"br13_hq_{recipe['name']}_{seed}",
        "density": 0.62,
        "vegetation_density": 0.85,
        "street_furniture_density": 0.90,
        "camera_source": "vehicle_mounted",
        "building_distribution": {"adjacent": 0.6, "background": 0.4},
        "street_width": 18.0,
    }


def _write_polyline_overlay(sample_dir: Path) -> None:
    image_path = sample_dir / "images" / "facade_000000_rgb.png"
    metadata_path = sample_dir / "metadata" / "facade_000000_metadata.json"
    if not image_path.exists() or not metadata_path.exists():
        raise RuntimeError(f"sample output is incomplete: {sample_dir}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    image = Image.open(image_path).convert("RGB")
    overlay = image.copy()
    draw = ImageDraw.Draw(overlay)
    for boundary in metadata["geometry"]["floorline_boundaries"]:
        for polyline in boundary.get("visible_polylines_px", ()):
            points = [tuple(int(value) for value in point) for point in polyline]
            if len(points) >= 2:
                draw.line(points, fill=(0, 255, 90), width=4)
    preview_dir = sample_dir / "preview"
    preview_dir.mkdir(parents=True, exist_ok=True)
    overlay.save(preview_dir / "facade_000000_visible_polyline_overlay.png")


def main() -> int:
    args = _parse_args()
    if args.width < 1024 or args.height < 768:
        raise ValueError("high-quality samples require at least 1024x768")
    if args.render_samples < 16:
        raise ValueError("high-quality samples require at least 16 render samples")
    selected = [
        recipe
        for recipe in BUILDING_RECIPES
        if args.building_use is None or recipe["name"] == args.building_use
    ]
    camera = _camera_recipe()
    summaries = []
    for recipe in selected:
        sample_dir = args.output_root / recipe["name"]
        result = generate_main(
            [
                "--output-dir",
                str(sample_dir),
                "--count",
                "1",
                "--width",
                str(args.width),
                "--height",
                str(args.height),
                "--seed",
                str(args.seed),
                "--structure-variants",
                recipe["structure_variant"],
                "--building-use",
                recipe["building_use"],
                "--view-band",
                "frontal",
                "--lighting-variant",
                "soft_front",
                "--daylight-profile",
                "controlled_daylight",
                "--daylight-condition",
                "clear",
                "--lighting-intensity-scale",
                str(args.lighting_intensity_scale),
                "--material-variant",
                recipe["material_variant"],
                "--occlusion-band",
                "clear",
                "--render-samples",
                str(args.render_samples),
                "--geometry-profile",
                "detailed_v1",
                "--attachment-density",
                recipe["attachment_density"],
                "--camera-recipe-json",
                json.dumps(camera, sort_keys=True),
                "--urban-context-json",
                json.dumps(_urban_context(recipe, args.seed), sort_keys=True),
                "--vehicle-max-attempts",
                str(args.max_attempts),
                "--vegetation-max-attempts",
                str(args.max_attempts),
                "--occlusion-scenario-level",
                args.occlusion_scenario_level,
                "--occlusion-scenario-max-attempts",
                str(args.max_attempts),
            ]
        )
        if result:
            return result
        _write_polyline_overlay(sample_dir)
        summary = json.loads((sample_dir / "run_summary.json").read_text(encoding="utf-8"))
        summary["building_use"] = recipe["building_use"]
        summary["structure_variant"] = recipe["structure_variant"]
        summaries.append(summary)
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "samples_summary.json").write_text(
        json.dumps(summaries, indent=2, sort_keys=True), encoding="utf-8"
    )
    return 0


raise SystemExit(main())
