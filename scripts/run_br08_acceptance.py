import blenderproc as bproc

"""Run one deterministic BR-08 BlenderProc sample inside Blender."""

import sys
import os
from pathlib import Path

bproc.init()
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from facade_synth.seed_v31.blenderproc_facade_v3 import main  # noqa: E402


if __name__ == "__main__":
    vehicle = os.environ.get("BR08_CAMERA_MODE") == "vehicle"
    condition = os.environ.get("BR08_LIGHTING") or "clear"
    profile = os.environ.get("BR08_PROFILE") or "daylight_diverse"
    lighting_variant = {
        "clear": "morning_side",
        "overcast": "overcast",
        "warm_low_angle": "late_afternoon",
        "backlit": "soft_front",
    }[condition]
    suffix = "vehicle" if vehicle else "mobile"
    output_dir = f"outputs/br08_{suffix}_{condition}"
    recipe = (
        '{"source":"vehicle_mounted","vehicle_height":1.85,"focal_length":28.0,"pitch":-2.0,"distance":55.0,"view_angle":-12.0}'
        if vehicle
        else '{"source":"mobile_ground","camera_height":1.6,"focal_length":32.0,"pitch":-3.0,"distance":40.0,"view_angle":6.0}'
    )
    raise SystemExit(
        main(
            [
                "--output-dir",
                output_dir,
                "--count",
                "1",
                "--width",
                "192",
                "--height",
                "144",
                "--seed",
                "1808",
                "--structure-variants",
                "residential_recessed",
                "--building-use",
                "residential",
                "--view-band",
                "frontal",
                "--lighting-variant",
                lighting_variant,
                "--daylight-profile",
                profile,
                "--daylight-condition",
                condition,
                "--camera-recipe-json",
                recipe,
                "--geometry-profile",
                "detailed_v1",
                "--render-samples",
                "1",
            ]
        )
    )
