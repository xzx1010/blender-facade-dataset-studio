import blenderproc as bproc

bproc.init()

import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
os.environ["BR12_BLENDER_ACCEPTANCE"] = "1"

suite = unittest.defaultTestLoader.loadTestsFromName(
    "tests.test_br12_blender_vegetation.BR12BlenderVegetationTests"
)
result = unittest.TextTestRunner(verbosity=2).run(suite)
raise SystemExit(0 if result.wasSuccessful() else 1)
