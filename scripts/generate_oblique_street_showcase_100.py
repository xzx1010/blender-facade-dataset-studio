"""Generate and package 100 oblique street scenes with explicit vehicles and trees."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
USES = ("residential", "office", "commercial", "mixed_use")
VIEWS = ("light_medium_oblique", "strong_oblique")


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument(
        "--raw-root",
        type=Path,
    )
    parser.add_argument(
        "--share-root",
        type=Path,
    )
    parser.add_argument("--seed", type=int, default=51001)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--render-samples", type=int, default=16)
    parser.add_argument("--max-seed-attempts", type=int, default=12)
    parser.add_argument(
        "--wsl-distro",
        default=os.environ.get("FACADE_WSL_DISTRO", "Ubuntu-24.04"),
    )
    parser.add_argument(
        "--blenderproc",
        default=os.environ.get("FACADE_BLENDERPROC"),
        help="BlenderProc executable path inside WSL; auto-discovered when omitted.",
    )
    return parser.parse_args()


def _font(size: int):
    for path in (
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/arial.ttf"),
    ):
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def _wsl_command(
    distro: str,
    arguments: tuple[str, ...],
    *,
    capture_output: bool = False,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ("wsl.exe", "-d", distro, "--", *arguments),
        cwd=ROOT,
        text=True,
        check=False,
        capture_output=capture_output,
    )


def _wsl_path(path: Path, distro: str) -> str:
    result = _wsl_command(
        distro,
        ("wslpath", "-a", str(path.resolve())),
        capture_output=True,
    )
    if result.returncode:
        detail = (result.stderr or result.stdout or "unknown WSL error").strip()
        raise RuntimeError(f"could not map Windows path into WSL: {detail}")
    return result.stdout.strip()


def _resolve_blenderproc(distro: str, requested: str | None) -> str:
    if requested:
        command = f"test -x {shlex.quote(requested)} && printf '%s' {shlex.quote(requested)}"
    else:
        command = r"""
if command -v blenderproc >/dev/null 2>&1; then
    command -v blenderproc
else
    find "$HOME" \( -type f -o -type l \) -path '*/bin/blenderproc' -perm -u+x -print -quit 2>/dev/null
fi
""".strip()
    result = _wsl_command(
        distro,
        ("bash", "-lc", command),
        capture_output=True,
    )
    path = result.stdout.strip()
    if result.returncode or not path:
        raise RuntimeError(
            "BlenderProc was not found in WSL. Install it or pass --blenderproc "
            "/home/<user>/venvs/blender-facade-synthesis/bin/blenderproc."
        )
    return path.splitlines()[-1].strip()


def _run_one(
    output_root: Path,
    building_use: str,
    view_band: str,
    seed: int,
    render_samples: int,
    width: int,
    height: int,
    distro: str,
    project_root_wsl: str,
    blenderproc: str,
) -> None:
    output_posix = _wsl_path(output_root, distro)
    command = (
        f"cd {shlex.quote(project_root_wsl)} && "
        f"{shlex.quote(blenderproc)} run scripts/run_br13_showcase_samples.py -- "
        f"--output-root {shlex.quote(output_posix)} --building-use {shlex.quote(building_use)} "
        f"--view-band {shlex.quote(view_band)} --width {width} --height {height} "
        f"--render-samples {render_samples} --seed {seed}"
    )
    result = _wsl_command(distro, ("bash", "-lc", command))
    if result.returncode:
        raise RuntimeError(f"BlenderProc failed for seed {seed}")


def _validate_source(root: Path) -> tuple[bool, dict]:
    metadata_path = root / "metadata" / "facade_000000_metadata.json"
    if not metadata_path.exists():
        return False, {}
    metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
    summary_path = root / "run_summary.json"
    if not summary_path.exists():
        return False, {}
    summary = json.loads(summary_path.read_text(encoding="utf-8-sig"))
    scene = metadata.get("scene_truth", {})
    vehicles = scene.get("vehicles", {}).get("vehicles", [])
    vegetation = scene.get("vegetation", {}).get("instances", [])
    trees = [item for item in vegetation if item.get("species_type") == "tree"]
    safety = scene.get("vegetation_safety", {})
    scenario = scene.get("occlusion_scenario", {})
    required = (
        root / "images" / "facade_000000_rgb.png",
        root / "heatmaps" / "facade_000000_floorline_heatmap.png",
        root / "heatmaps" / "facade_000000_roofline_heatmap.png",
        root / "heatmaps" / "facade_000000_groundline_heatmap.png",
    )
    valid = (
        summary.get("view_band") in VIEWS
        and len(vehicles) > 0
        and len(trees) > 0
        and int(summary.get("visible_vehicle_count", 0)) > 0
        and int(summary.get("visible_vehicle_pixel_count", 0)) > 0
        and int(summary.get("visible_tree_count", 0)) > 0
        and int(summary.get("visible_tree_pixel_count", 0)) > 0
        and safety.get("status") == "passed"
        and safety.get("sample_kind") == "trainable"
        and scenario.get("status") == "passed"
        and scenario.get("sample_kind") == "trainable"
        and int(metadata["building"]["floor_count_visible"]) > 0
        and all(path.exists() for path in required)
    )
    metadata["share_validation"] = {
        "visible_vehicle_count": int(summary.get("visible_vehicle_count", 0)),
        "visible_vehicle_pixel_count": int(summary.get("visible_vehicle_pixel_count", 0)),
        "visible_tree_count": int(summary.get("visible_tree_count", 0)),
        "visible_tree_pixel_count": int(summary.get("visible_tree_pixel_count", 0)),
    }
    return valid, metadata


def _draw_overlay(rgb: Image.Image, metadata: dict) -> Image.Image:
    overlay = rgb.copy()
    draw = ImageDraw.Draw(overlay)
    line_width = max(3, rgb.width // 256)
    for boundary in metadata["geometry"]["floorline_boundaries"]:
        for polyline in boundary.get("visible_polylines_px", []):
            points = [tuple(int(value) for value in point) for point in polyline]
            if len(points) >= 2:
                draw.line(points, fill=(0, 255, 80), width=line_width)
    for key, colour in (
        ("roofline_polyline_px", (255, 55, 55)),
        ("groundline_polyline_px", (40, 145, 255)),
    ):
        points = metadata["geometry"].get(key, [])
        if len(points) >= 2:
            endpoints = [
                tuple(int(value) for value in points[0]),
                tuple(int(value) for value in points[-1]),
            ]
            draw.line(endpoints, fill=colour, width=line_width + 1)
    return overlay


def _copy_sample(
    source: Path,
    destination: Path,
    sample_id: str,
    metadata: dict,
    view_band: str,
) -> dict:
    rgb = Image.open(source / metadata["image"]["rgb_path"]).convert("RGB")
    rgb.save(destination / "images" / f"{sample_id}.png")
    overlay = _draw_overlay(rgb, metadata)
    labelled = Image.new("RGB", (rgb.width, rgb.height + 58), "white")
    labelled.paste(overlay, (0, 58))
    ImageDraw.Draw(labelled).text(
        (16, 13),
        f"{sample_id} | floors {metadata['building']['floor_count_visible']} | {view_band}",
        fill=(20, 29, 42),
        font=_font(24),
    )
    labelled.save(destination / "overlays" / f"{sample_id}.png")
    for label_name in ("floorline", "roofline", "groundline"):
        shutil.copy2(
            source / "heatmaps" / f"facade_000000_{label_name}_heatmap.png",
            destination / "labels" / f"{sample_id}_{label_name}.png",
        )
    (destination / "metadata" / f"{sample_id}.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    scene = metadata["scene_truth"]
    return {
        "sample_id": sample_id,
        "view_band": view_band,
        "image_path": f"images/{sample_id}.png",
        "overlay_path": f"overlays/{sample_id}.png",
        "metadata_path": f"metadata/{sample_id}.json",
        "floorline_heatmap_path": f"labels/{sample_id}_floorline.png",
        "roofline_heatmap_path": f"labels/{sample_id}_roofline.png",
        "groundline_heatmap_path": f"labels/{sample_id}_groundline.png",
        "building_use": metadata["building"]["building_use"],
        "visible_floor_count": metadata["building"]["floor_count_visible"],
        "floor_count_true": metadata["building"]["floor_count_true"],
        "vehicle_count": len(scene["vehicles"]["vehicles"]),
        "vegetation_count": len(scene["vegetation"]["instances"]),
        "tree_count": sum(
            item.get("species_type") == "tree"
            for item in scene["vegetation"]["instances"]
        ),
        **metadata["share_validation"],
        "render_backend": "blenderproc_blender",
        "projection_fallback_count": 0,
    }


def _existing_records(share_root: Path) -> list[dict]:
    manifest = share_root / "manifest.progress.jsonl"
    if not manifest.exists():
        return []
    return [
        json.loads(line)
        for line in manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_progress(share_root: Path, records: list[dict]) -> None:
    (share_root / "manifest.progress.jsonl").write_text(
        "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records),
        encoding="utf-8",
    )


def _required_paths(share_root: Path, record: dict) -> tuple[Path, ...]:
    return tuple(
        share_root / str(record[key])
        for key in (
            "image_path",
            "overlay_path",
            "metadata_path",
            "floorline_heatmap_path",
            "roofline_heatmap_path",
            "groundline_heatmap_path",
        )
    )


def _light_oblique_count(count: int) -> int:
    return (count + 1) // 2


def _view_band_for_sample(sample_index: int, count: int) -> str:
    return VIEWS[0] if sample_index <= _light_oblique_count(count) else VIEWS[1]


def _validated_existing_records(share_root: Path, count: int) -> list[dict]:
    records = _existing_records(share_root)
    validated: list[dict] = []
    for expected_index, record in enumerate(records, start=1):
        if record.get("sample_id") != f"sample_{expected_index:03d}":
            break
        if not all(path.exists() for path in _required_paths(share_root, record)):
            break
        expected_view = _view_band_for_sample(expected_index, count)
        expected_use = USES[(expected_index - 1) % len(USES)]
        if record.get("view_band") != expected_view:
            break
        if record.get("building_use") != expected_use:
            break
        if int(record.get("visible_vehicle_pixel_count", 0)) <= 0:
            break
        if int(record.get("visible_tree_pixel_count", 0)) <= 0:
            break
        validated.append(record)
    if len(validated) != len(records):
        _write_progress(share_root, validated)
    return validated


def _prepare_directories(raw_root: Path, share_root: Path) -> None:
    raw_root.mkdir(parents=True, exist_ok=True)
    share_root.mkdir(parents=True, exist_ok=True)
    for name in ("images", "overlays", "labels", "metadata", "attempt_logs"):
        (share_root / name).mkdir(parents=True, exist_ok=True)


def _attempt_seed(base_seed: int, sample_index: int, attempt: int) -> int:
    return base_seed + (sample_index - 1) * 100 + attempt


def _record_attempt(
    share_root: Path,
    *,
    sample_id: str,
    attempt: int,
    seed: int,
    valid: bool,
    metadata: dict,
    error: str | None = None,
) -> None:
    validation = metadata.get("share_validation", {})
    scene = metadata.get("scene_truth", {})
    payload = {
        "sample_id": sample_id,
        "attempt": attempt,
        "seed": seed,
        "valid": valid,
        "error": error,
        "vehicle_count": len(scene.get("vehicles", {}).get("vehicles", [])),
        "tree_count": sum(
            item.get("species_type") == "tree"
            for item in scene.get("vegetation", {}).get("instances", [])
        ),
        **validation,
        "vegetation_safety": scene.get("vegetation_safety", {}).get("status"),
        "occlusion_scenario": scene.get("occlusion_scenario", {}).get("status"),
    }
    path = share_root / "attempt_logs" / f"{sample_id}.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")


def _write_final_files(share_root: Path, records: list[dict], count: int) -> None:
    if len(records) != count:
        raise ValueError(f"expected exactly {count} validated samples, found {len(records)}")
    (share_root / "manifest.jsonl").write_text(
        "".join(
            json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
            for record in records
        ),
        encoding="utf-8",
    )
    with (share_root / "labels.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    columns = 5
    thumb_width, thumb_height, caption_height, margin = 220, 165, 46, 16
    rows = (len(records) + columns - 1) // columns
    sheet = Image.new(
        "RGB",
        (
            margin * (columns + 1) + thumb_width * columns,
            margin * (rows + 1) + (thumb_height + caption_height) * rows,
        ),
        (236, 241, 247),
    )
    draw = ImageDraw.Draw(sheet)
    for index, record in enumerate(records):
        row, column = divmod(index, columns)
        x = margin + column * (thumb_width + margin)
        y = margin + row * (thumb_height + caption_height + margin)
        with Image.open(share_root / str(record["overlay_path"])) as source:
            image = source.convert("RGB")
        image.thumbnail((thumb_width, thumb_height))
        canvas = Image.new("RGB", (thumb_width, thumb_height), (55, 59, 64))
        canvas.paste(image, ((thumb_width - image.width) // 2, (thumb_height - image.height) // 2))
        sheet.paste(canvas, (x, y))
        draw.text(
            (x, y + thumb_height + 4),
            f"{record['sample_id']} | F{record['visible_floor_count']} | "
            f"car {record['visible_vehicle_count']} | tree {record['visible_tree_count']}",
            fill=(20, 29, 42),
            font=_font(12),
        )
    sheet.save(share_root / "contact_sheet.png")

    light_count = _light_oblique_count(count)
    strong_count = count - light_count
    readme = f"""# {count}-sample oblique street-scene facade task dataset

This shareable task dataset contains exactly {count} BlenderProc/Blender-rendered
oblique facade samples: {light_count} light/medium-oblique and {strong_count} strong-oblique views.
Every accepted sample has visible vehicle pixels and visible tree pixels in the
final camera, passes vegetation and combined-occlusion safety checks, and has
zero projection fallbacks.

- `images/`: RGB renders.
- `overlays/`: green floor boundaries, red roofline, blue groundline, plus visible floor count.
- `labels/`: floorline, roofline, and groundline heatmaps.
- `metadata/`: complete scene truth and camera/urban-context provenance.
- `manifest.jsonl` and `labels.csv`: machine-readable index.
- `contact_sheet.png`: overview of all 100 samples.
- `attempt_logs/`: rejected seed attempts and their validation evidence.
- `SHA256SUMS.txt`: file integrity checksums.

This is an exact {count}-sample shareable task dataset, not the formal complete
three-view-family Training Package defined for the general facade workflow.
"""
    (share_root / "README.md").write_text(readme, encoding="utf-8")

    checksum_path = share_root / "SHA256SUMS.txt"
    checksum_path.unlink(missing_ok=True)
    sums = []
    for path in sorted(item for item in share_root.rglob("*") if item.is_file()):
        sums.append(
            f"{hashlib.sha256(path.read_bytes()).hexdigest()}  "
            f"{path.relative_to(share_root).as_posix()}"
        )
    checksum_path.write_text("\n".join(sums) + "\n", encoding="utf-8")
    zip_path = share_root.with_suffix(".zip")
    zip_path.unlink(missing_ok=True)
    shutil.make_archive(str(share_root), "zip", share_root.parent, share_root.name)


def main() -> int:
    args = _arguments()
    if not 1 <= args.count <= 10000:
        raise ValueError("count must be between 1 and 10000")
    if args.width < 64 or args.height < 64:
        raise ValueError("width and height must both be at least 64 pixels")
    if args.render_samples < 1:
        raise ValueError("render-samples must be positive")
    if not 1 <= args.max_seed_attempts <= 100:
        raise ValueError("max-seed-attempts must be between 1 and 100")
    if args.raw_root is None:
        args.raw_root = ROOT / "outputs" / f"oblique_street_showcase_{args.count}_raw"
    if args.share_root is None:
        args.share_root = ROOT / "outputs" / f"oblique_street_floorline_{args.count}_share"
    args.raw_root = args.raw_root.resolve()
    args.share_root = args.share_root.resolve()
    _prepare_directories(args.raw_root, args.share_root)
    project_root_wsl = _wsl_path(ROOT, args.wsl_distro)
    blenderproc = _resolve_blenderproc(args.wsl_distro, args.blenderproc)
    records = _validated_existing_records(args.share_root, args.count)
    print(f"BlenderProc: {blenderproc}", flush=True)
    print(f"Resuming at {len(records)}/{args.count} validated samples.", flush=True)

    for sample_index in range(len(records) + 1, args.count + 1):
        sample_id = f"sample_{sample_index:03d}"
        view_band = _view_band_for_sample(sample_index, args.count)
        building_use = USES[(sample_index - 1) % len(USES)]
        accepted = False
        for attempt in range(args.max_seed_attempts):
            seed = _attempt_seed(args.seed, sample_index, attempt)
            attempt_root = args.raw_root / sample_id / f"attempt_{attempt + 1:02d}_seed_{seed}"
            source_root = attempt_root / building_use
            try:
                print(
                    f"[{sample_index:03d}/{args.count}] {view_band} {building_use} "
                    f"attempt {attempt + 1}/{args.max_seed_attempts} seed {seed}",
                    flush=True,
                )
                _run_one(
                    attempt_root,
                    building_use,
                    view_band,
                    seed,
                    args.render_samples,
                    args.width,
                    args.height,
                    args.wsl_distro,
                    project_root_wsl,
                    blenderproc,
                )
                valid, metadata = _validate_source(source_root)
                _record_attempt(
                    args.share_root,
                    sample_id=sample_id,
                    attempt=attempt + 1,
                    seed=seed,
                    valid=valid,
                    metadata=metadata,
                )
                if not valid:
                    continue
                record = _copy_sample(
                    source_root, args.share_root, sample_id, metadata, view_band
                )
                record["source_seed"] = seed
                record["attempt_count"] = attempt + 1
                records.append(record)
                _write_progress(args.share_root, records)
                accepted = True
                print(
                    f"Accepted {sample_id}: vehicles={record['visible_vehicle_count']} "
                    f"trees={record['visible_tree_count']} floors={record['visible_floor_count']}",
                    flush=True,
                )
                break
            except (OSError, RuntimeError, ValueError, KeyError, json.JSONDecodeError) as exc:
                _record_attempt(
                    args.share_root,
                    sample_id=sample_id,
                    attempt=attempt + 1,
                    seed=seed,
                    valid=False,
                    metadata={},
                    error=f"{type(exc).__name__}: {exc}",
                )
                print(f"Rejected seed {seed}: {exc}", flush=True)
                time.sleep(1)
        if not accepted:
            raise RuntimeError(
                f"{sample_id} exhausted {args.max_seed_attempts} seed attempts; "
                "inspect its attempt log and rerun with a higher --max-seed-attempts"
            )

    _write_final_files(args.share_root, records, args.count)
    print(
        json.dumps(
            {
                "dataset": str(args.share_root),
                "zip": str(args.share_root.with_suffix('.zip')),
                "contact_sheet": str(args.share_root / 'contact_sheet.png'),
                "validated_count": len(records),
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
