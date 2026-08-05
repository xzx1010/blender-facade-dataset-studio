import json
from pathlib import Path

from facade_synth.seed_v31.schema import validate_metadata

for name in ("br08_mobile", "br08_vehicle"):
    path = Path("outputs") / name / "metadata" / "facade_000000_metadata.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    validate_metadata(metadata)
    glass_states = {item["state"] for item in metadata["scene_truth"]["glass"]["windows"]}
    print(name, metadata["camera"]["source"], metadata["generation_params"]["daylight_condition"], sorted(glass_states))
