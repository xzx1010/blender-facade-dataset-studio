import blenderproc as bproc

bproc.init()

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from facade_synth.seed_v31.blenderproc_facade_v3 import main


def run() -> int:
    output_root = Path(os.environ.get("BR12_OUTPUT_ROOT", "outputs/br12_samples"))
    profiles = (("low", 0.2), ("medium", 0.55), ("high", 0.9))
    for name, density in profiles:
        context = {
            "environment_type": "urban_secondary_arterial",
            "density": 0.55,
            "vegetation_density": density,
            "camera_source": "vehicle_mounted",
            "occlusion_distribution": {},
            "block_id": f"br12_{name}",
            "building_distribution": {"adjacent": 0.6, "background": 0.4},
            "street_width": 18.0,
        }
        result = main(
            [
                "--output-dir", str(output_root / name),
                "--count", "1",
                "--width", os.environ.get("BR12_WIDTH", "256"),
                "--height", os.environ.get("BR12_HEIGHT", "192"),
                "--seed", os.environ.get("BR12_SEED", "1001"),
                "--structure-variants", "residential_recessed",
                "--building-use", "residential",
                "--render-samples", os.environ.get("BR12_RENDER_SAMPLES", "1"),
                "--occlusion-band", "clear",
                "--daylight-profile", "controlled_daylight",
                "--daylight-condition", "clear",
                "--camera-recipe-json", json.dumps(
                    {
                        "source": "vehicle_mounted",
                        "vehicle_height": 1.8,
                        "focal_length": 32.0,
                        "pitch": -3.0,
                        "distance": 15.5,
                        "view_angle": 4.0,
                    },
                    sort_keys=True,
                ),
                "--urban-context-json", json.dumps(context, sort_keys=True),
                "--vegetation-max-attempts", os.environ.get("BR12_MAX_ATTEMPTS", "12"),
            ]
        )
        if result:
            return result
    return 0


raise SystemExit(run())
