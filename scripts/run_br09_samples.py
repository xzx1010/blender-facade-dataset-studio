import blenderproc as bproc

"""Render deterministic BR-09 low/medium/high density comparison samples."""

import json
import os
import sys
from pathlib import Path

bproc.init()
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from facade_synth.seed_v31.blenderproc_facade_v3 import main  # noqa: E402


if __name__ == "__main__":
    quality = os.environ.get("BR09_QUALITY", "high")
    width, height, samples = (256, 192, 1) if quality == "smoke" else (1024, 768, 16)
    output_root = os.environ.get("BR09_OUTPUT_ROOT", "outputs/br09_real_samples")
    camera = {
        "source": "mobile_ground",
        "camera_height": 1.6,
        "focal_length": 32.0,
        "pitch": -3.0,
        "distance": 40.0,
        "view_angle": 6.0,
    }
    profiles = (
        ("low_density", "br09_low", 0.2, 16.0),
        ("medium_density", "br09_medium", 0.5, 12.0),
        ("high_density", "br09_high", 0.9, 8.0),
    )
    selected_profile = os.environ.get("BR09_DENSITY")
    for name, block_id, density, street_width in profiles:
        if selected_profile and name != selected_profile:
            continue
        result = main(
            [
                "--output-dir", f"{output_root}/{name}",
                "--count", "1",
                "--width", str(width),
                "--height", str(height),
                "--seed", "1001",
                "--structure-variants", "residential_recessed",
                "--building-use", "residential",
                "--view-band", "frontal",
                "--lighting-variant", "morning_side",
                "--daylight-profile", "controlled_daylight",
                "--daylight-condition", "clear",
                "--lighting-intensity-scale", "1.0",
                "--material-variant", "concrete_light",
                "--occlusion-band", "clear",
                "--render-samples", str(samples),
                "--geometry-profile", "detailed_v1",
                "--attachment-density", "medium",
                "--camera-recipe-json", json.dumps(camera, sort_keys=True),
                "--urban-context-json",
                json.dumps(
                    {
                        "environment_type": "urban_secondary_arterial",
                        "density": density,
                        "camera_source": "mobile_ground",
                        "block_id": block_id,
                        "building_distribution": {"adjacent": 0.6, "background": 0.4},
                        "street_width": street_width,
                    },
                    sort_keys=True,
                ),
            ]
        )
        if result:
            raise SystemExit(result)
