import blenderproc as bproc

bproc.init()

import os  # noqa: E402
import sys  # noqa: E402
import unittest  # noqa: E402
from pathlib import Path  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))
os.environ["BR09_BLENDER_ACCEPTANCE"] = "1"

suite = unittest.defaultTestLoader.loadTestsFromName(
    "tests.test_br09_urban_block.BR09BlenderIdentityTests"
)
result = unittest.TextTestRunner(verbosity=2).run(suite)
raise SystemExit(0 if result.wasSuccessful() else 1)
