import blenderproc as bproc

"""Render deterministic BR-10 narrow, standard and wide street samples."""

import json
import os
import sys
from pathlib import Path

bproc.init()
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from facade_synth.seed_v31.blenderproc_facade_v3 import main  # noqa: E402


if __name__ == "__main__":
    quality = os.environ.get("BR10_QUALITY", "high")
    width, height, samples = (256, 192, 1) if quality == "smoke" else (1024, 768, 16)
    output_root = os.environ.get("BR10_OUTPUT_ROOT", "outputs/br10_real_samples")
    profiles = (
        ("narrow", 6.0, "mobile_ground", 10.0, 1.6),
        ("standard", 12.0, "vehicle_mounted", 8.5, 1.8),
        ("wide", 24.0, "vehicle_mounted", 15.5, 1.8),
    )
    selected_profile = os.environ.get("BR10_STREET_PROFILE")
    for name, street_width, source, distance, camera_height in profiles:
        if selected_profile and name != selected_profile:
            continue
        camera = {
            "source": source,
            "focal_length": 32.0,
            "pitch": -3.0,
            "distance": distance,
            "view_angle": 4.0,
        }
        camera["camera_height" if source == "mobile_ground" else "vehicle_height"] = camera_height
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
                        "density": 0.5,
                        "camera_source": source,
                        "block_id": f"br10_{name}",
                        "building_distribution": {"adjacent": 0.6, "background": 0.4},
                        "street_width": street_width,
                    },
                    sort_keys=True,
                ),
            ]
        )
        if result:
            raise SystemExit(result)
