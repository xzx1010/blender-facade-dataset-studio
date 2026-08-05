import blenderproc as bproc

"""Run BR-11 Blender vehicle object, label, and occlusion acceptance tests."""

import os
import sys
import unittest
from pathlib import Path

bproc.init()
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))
os.environ["BR11_BLENDER_ACCEPTANCE"] = "1"


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromName(
        "tests.test_br11_blender_vehicle.BR11BlenderVehicleTests"
    )
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    raise SystemExit(not result.wasSuccessful())
