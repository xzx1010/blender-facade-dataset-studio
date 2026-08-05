import blenderproc as bproc

"""Render deterministic BR-11 0%, 10%, 30%, and 50% vehicle comparisons."""

import json
import os
import sys
from pathlib import Path

bproc.init()
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from facade_synth.seed_v31.blenderproc_facade_v3 import main  # noqa: E402


if __name__ == "__main__":
    quality = os.environ.get("BR11_QUALITY", "high")
    width, height, samples = (256, 192, 1) if quality == "smoke" else (1024, 768, 16)
    output_root = os.environ.get("BR11_OUTPUT_ROOT", "outputs/br11_real_samples")
    selected = os.environ.get("BR11_OCCLUSION_TARGET")
    for name, target in (("clear_00", 0.0), ("light_10", 0.1), ("moderate_30", 0.3), ("diagnostic_50", 0.5)):
        if selected is not None and abs(float(selected) - target) > 1e-9:
            continue
        result = main(
            [
                "--output-dir", f"{output_root}/{name}",
                "--count", "1",
                "--width", str(width),
                "--height", str(height),
                "--seed", os.environ.get("BR11_SEED", "1002"),
                "--structure-variants", "residential_recessed",
                "--building-use", "residential",
                "--view-band", "frontal",
                "--lighting-variant", "morning_side",
                "--daylight-profile", "controlled_daylight",
                "--daylight-condition", "clear",
                "--lighting-intensity-scale", "1.0",
                "--material-variant", "concrete_light",
                "--occlusion-band", "clear",
                "--vehicle-occlusion-target", str(target),
                "--vehicle-max-attempts", os.environ.get("BR11_MAX_ATTEMPTS", "12"),
                "--render-samples", str(samples),
                "--geometry-profile", "detailed_v1",
                "--attachment-density", "medium",
                "--camera-recipe-json",
                json.dumps(
                    {
                        "source": "vehicle_mounted",
                        "vehicle_height": 1.8,
                        "focal_length": 32.0,
                        "pitch": -3.0,
                        "distance": float(os.environ.get("BR11_CAMERA_DISTANCE", "15.5")),
                        "view_angle": 4.0,
                    },
                    sort_keys=True,
                ),
                "--urban-context-json",
                json.dumps(
                    {
                        "environment_type": "urban_secondary_arterial",
                        "density": 0.5,
                        "camera_source": "vehicle_mounted",
                        "block_id": f"br11_{name}",
                        "building_distribution": {"adjacent": 0.6, "background": 0.4},
                        "street_width": 18.0,
                    },
                    sort_keys=True,
                ),
            ]
        )
        if result:
            raise SystemExit(result)
