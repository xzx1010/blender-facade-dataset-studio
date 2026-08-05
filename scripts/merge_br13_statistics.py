from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


LEVELS = ("Level0", "Level1", "Level2", "Level3")
SOURCE_TYPES = ("vehicle", "vegetation", "street_object")


def _records_from_log(path: Path, levels: set[str]) -> list[dict]:
    records = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith('{"attempt_index"'):
            continue
        record = json.loads(line)
        if record.get("level") in levels:
            records.append(record)
    return records


def _records_from_report(path: Path) -> list[dict]:
    return list(json.loads(path.read_text(encoding="utf-8"))["records"])


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = (len(ordered) - 1) * percentile
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = index - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _summary(values: list[float]) -> dict[str, float]:
    return {
        "minimum": round(min(values), 6) if values else 0.0,
        "p25": round(_percentile(values, 0.25), 6),
        "median": round(_percentile(values, 0.50), 6),
        "p75": round(_percentile(values, 0.75), 6),
        "maximum": round(max(values), 6) if values else 0.0,
        "mean": round(sum(values) / len(values), 6) if values else 0.0,
    }


def _source_values(records: list[dict], metric: str) -> dict[str, list[float]]:
    result = {source_type: [] for source_type in SOURCE_TYPES}
    for record in records:
        by_source = {
            item["source_type"]: item for item in record.get("sources", ())
        }
        for source_type in SOURCE_TYPES:
            result[source_type].append(
                float(by_source.get(source_type, {}).get(metric, 0.0))
            )
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--level01-log", type=Path, required=True)
    parser.add_argument("--level2-log", type=Path, required=True)
    parser.add_argument("--level3-report", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    records = _records_from_log(args.level01_log, {"Level0", "Level1"})
    records.extend(_records_from_log(args.level2_log, {"Level2"}))
    for path in args.level3_report:
        records.extend(_records_from_report(path))

    by_key: dict[tuple[str, int], dict] = {}
    for record in records:
        key = (str(record["level"]), int(record["seed"]))
        if key in by_key:
            raise RuntimeError(f"duplicate BR-13 statistics record: {key}")
        by_key[key] = record
    records = sorted(by_key.values(), key=lambda item: (LEVELS.index(item["level"]), item["seed"]))

    counts = Counter(record["level"] for record in records)
    if len(records) != 100 or any(counts[level] != 25 for level in LEVELS):
        raise RuntimeError(
            f"expected 25 records per level and 100 total, got {dict(counts)}"
        )

    facade_sources = _source_values(records, "facade_occlusion_contribution")
    floorline_sources = _source_values(records, "floorline_occlusion_contribution")
    generation_failures = [record for record in records if record["status"] == "generation_failed"]
    diagnostics = [
        record
        for record in records
        if not record["passed"] and record["status"] != "generation_failed"
    ]
    exhausted = [
        record
        for record in records
        if "maximum_attempts_exhausted" in record.get("failure_reasons", ())
    ]
    failure_reasons = Counter(
        reason for record in records for reason in record.get("failure_reasons", ())
    )
    report = {
        "scene_count": len(records),
        "per_level": 25,
        "resolution": [96, 72],
        "render_samples": 1,
        "max_attempts": 4,
        "recorded_sample_elapsed_seconds": round(
            sum(float(record["elapsed_seconds"]) for record in records), 6
        ),
        "trainable_pass_count": sum(bool(record["passed"]) for record in records),
        "trainable_pass_rate": round(
            sum(bool(record["passed"]) for record in records) / len(records), 6
        ),
        "diagnostic_failure_count": len(diagnostics),
        "diagnostic_failure_rate": round(len(diagnostics) / len(records), 6),
        "generation_failure_count": len(generation_failures),
        "generation_failure_rate": round(len(generation_failures) / len(records), 6),
        "maximum_attempts_exhausted_count": len(exhausted),
        "maximum_attempts_exhausted_rate": round(len(exhausted) / len(records), 6),
        "fallback_count": sum(bool(record["used_projection_fallback"]) for record in records),
        "fallback_rate": round(
            sum(bool(record["used_projection_fallback"]) for record in records) / len(records),
            6,
        ),
        "facade_visible_ratio": _summary(
            [float(record["facade_visible_ratio"]) for record in records]
        ),
        "floorline_visible_ratio": _summary(
            [float(record["floorline_visible_ratio"]) for record in records]
        ),
        "failure_reason_counts": dict(sorted(failure_reasons.items())),
        "source_facade_contribution": {
            source_type: _summary(values)
            for source_type, values in facade_sources.items()
        },
        "source_floorline_contribution": {
            source_type: _summary(values)
            for source_type, values in floorline_sources.items()
        },
        "levels": {},
        "records": records,
    }
    for level in LEVELS:
        subset = [record for record in records if record["level"] == level]
        report["levels"][level] = {
            "count": len(subset),
            "pass_count": sum(bool(record["passed"]) for record in subset),
            "pass_rate": round(
                sum(bool(record["passed"]) for record in subset) / len(subset), 6
            ),
            "diagnostic_count": sum(
                not record["passed"] and record["status"] != "generation_failed"
                for record in subset
            ),
            "generation_failure_count": sum(
                record["status"] == "generation_failed" for record in subset
            ),
            "fallback_count": sum(
                bool(record["used_projection_fallback"]) for record in subset
            ),
            "elapsed_seconds": _summary(
                [float(record["elapsed_seconds"]) for record in subset]
            ),
            "facade_visible_ratio": _summary(
                [float(record["facade_visible_ratio"]) for record in subset]
            ),
            "floorline_visible_ratio": _summary(
                [float(record["floorline_visible_ratio"]) for record in subset]
            ),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in report.items() if key != "records"}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
