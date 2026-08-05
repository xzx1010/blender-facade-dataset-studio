from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MERGE_SCRIPT = ROOT / "scripts" / "merge_br13_statistics.py"


def _record(level: str, seed: int) -> dict:
    return {
        "attempt_index": 0,
        "elapsed_seconds": 1.0,
        "facade_visible_ratio": 1.0,
        "failure_reasons": [],
        "floorline_visible_ratio": 1.0,
        "level": level,
        "passed": True,
        "sample_kind": "trainable",
        "seed": seed,
        "sources": [
            {
                "facade_occlusion_contribution": 0.0,
                "floorline_occlusion_contribution": 0.0,
                "object_count": 0,
                "source_type": source_type,
            }
            for source_type in ("vehicle", "vegetation", "street_object")
        ],
        "status": "passed",
        "total_foreground_occlusion_ratio": 0.0,
        "used_projection_fallback": False,
    }


class BR13StatisticsScriptTests(unittest.TestCase):
    def test_merge_requires_exactly_twenty_five_unique_records_per_level(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            level01 = temp / "level01.log"
            level2 = temp / "level2.log"
            level3 = temp / "level3.json"
            output = temp / "statistics.json"
            level01.write_text(
                "\n".join(
                    json.dumps(_record(level, offset + index))
                    for level, offset in (("Level0", 1001), ("Level1", 2001))
                    for index in range(25)
                ),
                encoding="utf-8",
            )
            level2.write_text(
                "\n".join(
                    json.dumps(_record("Level2", 3001 + index))
                    for index in range(25)
                ),
                encoding="utf-8",
            )
            level3.write_text(
                json.dumps(
                    {
                        "records": [
                            _record("Level3", 4001 + index) for index in range(25)
                        ]
                    }
                ),
                encoding="utf-8",
            )
            completed = subprocess.run(
                [
                    sys.executable,
                    str(MERGE_SCRIPT),
                    "--level01-log",
                    str(level01),
                    "--level2-log",
                    str(level2),
                    "--level3-report",
                    str(level3),
                    "--output",
                    str(output),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(0, completed.returncode, completed.stderr)
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(100, report["scene_count"])
            self.assertEqual(100, report["trainable_pass_count"])
            self.assertEqual(0, report["fallback_count"])
            self.assertEqual(
                {level: 25 for level in ("Level0", "Level1", "Level2", "Level3")},
                {level: report["levels"][level]["count"] for level in report["levels"]},
            )

    def test_merge_fails_closed_on_duplicate_level_seed(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            level01 = temp / "level01.log"
            level2 = temp / "level2.log"
            level3 = temp / "level3.json"
            output = temp / "statistics.json"
            level01.write_text(
                json.dumps(_record("Level0", 1001)), encoding="utf-8"
            )
            duplicate = _record("Level2", 3001)
            level2.write_text(
                "\n".join((json.dumps(duplicate), json.dumps(duplicate))),
                encoding="utf-8",
            )
            level3.write_text(json.dumps({"records": []}), encoding="utf-8")
            completed = subprocess.run(
                [
                    sys.executable,
                    str(MERGE_SCRIPT),
                    "--level01-log",
                    str(level01),
                    "--level2-log",
                    str(level2),
                    "--level3-report",
                    str(level3),
                    "--output",
                    str(output),
                ],
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(0, completed.returncode)
            self.assertIn("duplicate BR-13 statistics record", completed.stderr)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
