from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np

from facade_synth.seed_v31.blender_scene import Point3D
from facade_synth.seed_v31.structure_scene import (
    ENTRANCE_TARGET_X_RATIO,
    MIN_ENTRANCE_WALL_BAY_M,
    FacadeStructureSpec,
    StructuredWindow3D,
)


GeometryProfile = Literal["legacy_v3", "detailed_v1"]
DETAIL_GEOMETRY_VERSION = "facade_geometry_v1"


@dataclass(frozen=True)
class DetailPart3D:
    stable_id: str
    family: str
    location: Point3D
    dimensions: Point3D
    material_key: str
    semantic_label: str
    floor_index: int | None = None
    column_index: int | None = None
    window_instance_id: int | None = None
    rotation_euler: Point3D = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class FacadeGeometryPlan:
    version: str
    wall_parts: tuple[DetailPart3D, ...]
    window_parts: tuple[DetailPart3D, ...]
    balcony_parts: tuple[DetailPart3D, ...]
    entrance_parts: tuple[DetailPart3D, ...]
    roof_parts: tuple[DetailPart3D, ...]
    facade_parts: tuple[DetailPart3D, ...]

    @property
    def parts(self) -> tuple[DetailPart3D, ...]:
        return (
            self.wall_parts
            + self.window_parts
            + self.balcony_parts
            + self.entrance_parts
            + self.roof_parts
            + self.facade_parts
        )


@dataclass(frozen=True)
class _OpeningRect:
    stable_id: str
    x0: float
    x1: float
    z0: float
    z1: float
    floor_index: int
    kind: str


def plan_facade_geometry(spec: FacadeStructureSpec) -> FacadeGeometryPlan:
    entrance = _entrance_opening(spec)
    grooves = _groove_openings(spec, entrance)
    plan = FacadeGeometryPlan(
        version=DETAIL_GEOMETRY_VERSION,
        wall_parts=tuple(_wall_parts(spec, entrance, grooves)),
        window_parts=tuple(_window_parts(spec)),
        balcony_parts=tuple(_balcony_parts(spec)),
        entrance_parts=tuple(_entrance_parts(spec, entrance)),
        roof_parts=tuple(_roof_parts(spec)),
        facade_parts=tuple(_facade_parts(spec, grooves)),
    )
    validate_facade_geometry_plan(spec, plan)
    return plan


def validate_facade_geometry_plan(spec: FacadeStructureSpec, plan: FacadeGeometryPlan) -> None:
    if plan.version != DETAIL_GEOMETRY_VERSION:
        raise ValueError(f"geometry plan version must be {DETAIL_GEOMETRY_VERSION}")
    stable_ids: set[str] = set()
    floors = {floor.floor_id: floor for floor in spec.label_scene_spec.resolved_floors}
    windows = {window.instance_id: window for window in spec.windows}
    for part in plan.parts:
        _validate_part(part)
        if part.stable_id in stable_ids:
            raise ValueError(f"duplicate geometry stable_id: {part.stable_id}")
        stable_ids.add(part.stable_id)
        if part.floor_index is not None:
            floor = floors.get(part.floor_index)
            if floor is None:
                raise ValueError(f"{part.stable_id} references an unknown floor")
            z0, z1 = _axis_bounds(part.location[2], part.dimensions[2])
            if z0 < floor.floor_bottom - 1e-6 or z1 > floor.floor_top + 1e-6:
                raise ValueError(f"{part.stable_id} crosses its FloorSpec bounds")
        if part.window_instance_id is not None:
            window = windows.get(part.window_instance_id)
            if window is None:
                raise ValueError(f"{part.stable_id} references an unknown window instance")
            if part.floor_index != window.floor_index or part.column_index != window.column_index:
                raise ValueError(f"{part.stable_id} does not match its window floor/column identity")

    glass_parts = [part for part in plan.window_parts if part.family == "window_glass"]
    for glass in glass_parts:
        for wall in plan.wall_parts:
            if boxes_overlap_volume(glass, wall, tolerance=1e-5):
                raise ValueError(f"{glass.stable_id} intersects wall geometry {wall.stable_id}")

    slabs = [part for part in plan.balcony_parts if part.family == "balcony_slab"]
    for slab in slabs:
        back_y = slab.location[1] + slab.dimensions[1] / 2.0
        if not -0.02 <= back_y <= 0.04:
            raise ValueError(f"{slab.stable_id} is not attached to the facade")


def boxes_overlap_volume(first: DetailPart3D, second: DetailPart3D, *, tolerance: float = 0.0) -> bool:
    if any(abs(value) > 1e-9 for value in first.rotation_euler + second.rotation_euler):
        return False
    first_bounds = part_bounds(first)
    second_bounds = part_bounds(second)
    return all(
        min(first_bounds[index + 1], second_bounds[index + 1])
        - max(first_bounds[index], second_bounds[index])
        > tolerance
        for index in (0, 2, 4)
    )


def part_bounds(part: DetailPart3D) -> tuple[float, float, float, float, float, float]:
    x0, x1 = _axis_bounds(part.location[0], part.dimensions[0])
    y0, y1 = _axis_bounds(part.location[1], part.dimensions[1])
    z0, z1 = _axis_bounds(part.location[2], part.dimensions[2])
    return x0, x1, y0, y1, z0, z1


def _wall_parts(
    spec: FacadeStructureSpec,
    entrance: _OpeningRect,
    grooves: Sequence[_OpeningRect],
) -> list[DetailPart3D]:
    label_spec = spec.label_scene_spec
    shell_depth = 0.16
    core_start_y = 0.36
    parts = [
        DetailPart3D(
            stable_id="wall_core",
            family="wall_core",
            location=(0.0, core_start_y + (label_spec.depth_m - core_start_y) / 2.0, label_spec.total_height_m / 2.0),
            dimensions=(label_spec.width_m, label_spec.depth_m - core_start_y, label_spec.total_height_m),
            material_key="facade",
            semantic_label="facade",
        )
    ]
    left_x = -label_spec.width_m / 2.0
    right_x = label_spec.width_m / 2.0
    for floor in label_spec.resolved_floors:
        openings = [
            _window_opening(window)
            for window in spec.windows
            if window.floor_index == floor.floor_id
        ]
        if entrance.floor_index == floor.floor_id:
            openings.append(entrance)
        openings.extend(groove for groove in grooves if groove.floor_index == floor.floor_id)
        rectangles = _rectangle_complement(
            x0=left_x,
            x1=right_x,
            z0=floor.floor_bottom,
            z1=floor.floor_top,
            openings=openings,
        )
        is_podium = floor.floor_id < spec.podium_floor_count
        for index, (x0, x1, z0, z1) in enumerate(rectangles, start=1):
            parts.append(
                DetailPart3D(
                    stable_id=f"wall_f{floor.floor_id:03d}_panel_{index:03d}",
                    family="facade_wall_panel",
                    floor_index=floor.floor_id,
                    location=((x0 + x1) / 2.0, shell_depth / 2.0, (z0 + z1) / 2.0),
                    dimensions=(x1 - x0, shell_depth, z1 - z0),
                    material_key="podium" if is_podium else "facade",
                    semantic_label="podium_storefront" if is_podium else "facade",
                )
            )
        for side, x in (("left", left_x - shell_depth / 2.0), ("right", right_x + shell_depth / 2.0)):
            parts.append(
                DetailPart3D(
                    stable_id=f"wall_f{floor.floor_id:03d}_side_{side}",
                    family="facade_side_wall",
                    floor_index=floor.floor_id,
                    location=(x, (shell_depth + core_start_y) / 2.0, (floor.floor_bottom + floor.floor_top) / 2.0),
                    dimensions=(shell_depth, core_start_y - shell_depth, floor.floor_height),
                    material_key="facade",
                    semantic_label="facade",
                )
            )
    return parts


def _window_parts(spec: FacadeStructureSpec) -> list[DetailPart3D]:
    parts: list[DetailPart3D] = []
    for window in spec.windows:
        parts.extend(_parts_for_window(spec, window))
    return parts


def _parts_for_window(spec: FacadeStructureSpec, window: StructuredWindow3D) -> list[DetailPart3D]:
    x0, _y0, z0, x1, _y1, z1 = _bounds(window.opening_corners_world)
    gx0, gy0, gz0, gx1, _gy1, gz1 = _bounds(window.glass_window.corners_world)
    opening_width = x1 - x0
    opening_height = z1 - z0
    glass_width = gx1 - gx0
    glass_height = gz1 - gz0
    opening_depth = max(float(window.opening_depth_m), 0.06)
    glass_y = float(gy0)
    frame_depth = max(min(opening_depth * 0.35, 0.08), 0.04)
    frame_y = max(0.02, glass_y - frame_depth / 2.0 - 0.01)
    frame_thickness = max(
        min(float(window.frame_thickness_m), opening_width * 0.18, opening_height * 0.18),
        0.025,
    )
    common = {
        "floor_index": window.floor_index,
        "column_index": window.column_index,
        "window_instance_id": window.instance_id,
    }
    prefix = f"window_{window.instance_id:03d}"
    parts = [
        _part(
            f"{prefix}_glass",
            "window_glass",
            ((gx0 + gx1) / 2.0, glass_y, (gz0 + gz1) / 2.0),
            (glass_width, 0.035, glass_height),
            "glass",
            "window",
            **common,
        ),
        _part(
            f"{prefix}_return_left",
            "window_reveal",
            ((x0 + gx0) / 2.0, opening_depth / 2.0, (z0 + z1) / 2.0),
            (gx0 - x0, opening_depth, opening_height),
            "facade",
            "facade",
            **common,
        ),
        _part(
            f"{prefix}_return_right",
            "window_reveal",
            ((gx1 + x1) / 2.0, opening_depth / 2.0, (z0 + z1) / 2.0),
            (x1 - gx1, opening_depth, opening_height),
            "facade",
            "facade",
            **common,
        ),
        _part(
            f"{prefix}_return_top",
            "window_reveal",
            ((x0 + x1) / 2.0, opening_depth / 2.0, (gz1 + z1) / 2.0),
            (opening_width, opening_depth, z1 - gz1),
            "facade",
            "facade",
            **common,
        ),
        _part(
            f"{prefix}_return_bottom",
            "window_reveal",
            ((x0 + x1) / 2.0, opening_depth / 2.0, (z0 + gz0) / 2.0),
            (opening_width, opening_depth, gz0 - z0),
            "facade",
            "facade",
            **common,
        ),
        _part(
            f"{prefix}_frame_left",
            "window_frame",
            ((x0 + gx0) / 2.0, frame_y, (z0 + z1) / 2.0),
            (max(gx0 - x0, frame_thickness), frame_depth, opening_height),
            "frame",
            "window_detail",
            **common,
        ),
        _part(
            f"{prefix}_frame_right",
            "window_frame",
            ((gx1 + x1) / 2.0, frame_y, (z0 + z1) / 2.0),
            (max(x1 - gx1, frame_thickness), frame_depth, opening_height),
            "frame",
            "window_detail",
            **common,
        ),
        _part(
            f"{prefix}_frame_top",
            "window_frame",
            ((x0 + x1) / 2.0, frame_y, (gz1 + z1) / 2.0),
            (opening_width, frame_depth, max(z1 - gz1, frame_thickness)),
            "frame",
            "window_detail",
            **common,
        ),
        _part(
            f"{prefix}_frame_bottom",
            "window_frame",
            ((x0 + x1) / 2.0, frame_y, (z0 + gz0) / 2.0),
            (opening_width, frame_depth, max(gz0 - z0, frame_thickness)),
            "frame",
            "window_detail",
            **common,
        ),
        _part(
            f"{prefix}_sill",
            "window_sill",
            ((x0 + x1) / 2.0, -float(window.sill_depth_m) / 2.0, z0 + frame_thickness / 2.0),
            (opening_width + frame_thickness * 1.2, float(window.sill_depth_m), frame_thickness),
            "sill",
            "window_detail",
            **common,
        ),
    ]
    for index in range(max(int(window.mullion_count), 0)):
        x = gx0 + glass_width * float(index + 1) / float(window.mullion_count + 1)
        parts.append(
            _part(
                f"{prefix}_mullion_{index + 1:02d}",
                "window_mullion",
                (x, frame_y, (gz0 + gz1) / 2.0),
                (min(frame_thickness * 0.55, glass_width / 8.0), frame_depth, glass_height),
                "frame",
                "window_detail",
                **common,
            )
        )

    detail_rng = _detail_rng(spec.seed, prefix)
    transom_count = 1 if spec.structure_variant == "commercial_curtain_wall" or detail_rng.random() < 0.42 else 0
    for index in range(transom_count):
        z = gz0 + glass_height * (0.58 + 0.08 * index)
        parts.append(
            _part(
                f"{prefix}_transom_{index + 1:02d}",
                "window_transom",
                ((gx0 + gx1) / 2.0, frame_y, z),
                (glass_width, frame_depth, min(frame_thickness * 0.55, glass_height / 10.0)),
                "frame",
                "window_detail",
                **common,
            )
        )
    if detail_rng.random() < (0.24 if spec.structure_variant != "commercial_curtain_wall" else 0.12):
        parts.extend(
            _operable_sash_parts(
                window,
                gx0=gx0,
                gx1=gx1,
                gy=frame_y - 0.015,
                gz0=gz0,
                gz1=gz1,
                frame_depth=frame_depth * 0.7,
                frame_thickness=frame_thickness * 0.7,
                angle_deg=detail_rng.uniform(4.0, 8.0),
                hinge_left=detail_rng.random() < 0.5,
            )
        )
    return parts


def _operable_sash_parts(
    window: StructuredWindow3D,
    *,
    gx0: float,
    gx1: float,
    gy: float,
    gz0: float,
    gz1: float,
    frame_depth: float,
    frame_thickness: float,
    angle_deg: float,
    hinge_left: bool,
) -> list[DetailPart3D]:
    sash_width = (gx1 - gx0) * 0.46
    sx0, sx1 = (gx0, gx0 + sash_width) if hinge_left else (gx1 - sash_width, gx1)
    hinge_x = sx0 if hinge_left else sx1
    signed_angle = angle_deg if hinge_left else -angle_deg
    angle = math.radians(signed_angle)
    prefix = f"window_{window.instance_id:03d}_operable"
    common = {
        "floor_index": window.floor_index,
        "column_index": window.column_index,
        "window_instance_id": window.instance_id,
        "rotation_euler": (0.0, 0.0, angle),
    }
    rail_specs = (
        ("left", (sx0, gy, (gz0 + gz1) / 2.0), (frame_thickness, frame_depth, gz1 - gz0)),
        ("right", (sx1, gy, (gz0 + gz1) / 2.0), (frame_thickness, frame_depth, gz1 - gz0)),
        ("bottom", ((sx0 + sx1) / 2.0, gy, gz0), (sash_width, frame_depth, frame_thickness)),
        ("top", ((sx0 + sx1) / 2.0, gy, gz1), (sash_width, frame_depth, frame_thickness)),
    )
    parts = []
    for name, center, dimensions in rail_specs:
        dx = center[0] - hinge_x
        rotated = (
            hinge_x + dx * math.cos(angle),
            gy + dx * math.sin(angle),
            center[2],
        )
        parts.append(
            _part(
                f"{prefix}_{name}",
                "window_operable_sash",
                rotated,
                dimensions,
                "frame",
                "window_detail",
                **common,
            )
        )
    return parts


def _balcony_parts(spec: FacadeStructureSpec) -> list[DetailPart3D]:
    parts: list[DetailPart3D] = []
    for balcony in spec.balconies:
        floor = spec.label_scene_spec.resolved_floors[balcony.floor_index]
        prefix = f"balcony_f{balcony.floor_index:03d}_c{balcony.column_index:03d}"
        slab_height = max(float(balcony.height_m), 0.10)
        slab_z = float(balcony.center_world[2])
        depth = float(balcony.depth_m)
        width = float(balcony.width_m)
        x = float(balcony.center_world[0])
        slab_y = -depth / 2.0
        common = {"floor_index": balcony.floor_index, "column_index": balcony.column_index}
        parts.append(
            _part(
                f"{prefix}_slab",
                "balcony_slab",
                (x, slab_y, slab_z),
                (width, depth, slab_height),
                "balcony",
                "balcony",
                **common,
            )
        )
        rail_bottom = slab_z + slab_height / 2.0
        available_height = max(floor.floor_top - rail_bottom - 0.12, 0.55)
        detail_rng = _detail_rng(spec.seed, prefix)
        enclosed = detail_rng.random() < 0.28
        rail_height = min(1.15, available_height)
        front_y = -depth + 0.04
        if enclosed:
            enclosure_height = min(available_height, max(rail_height, floor.floor_height * 0.62))
            parts.append(
                _part(
                    f"{prefix}_enclosure_front",
                    "balcony_enclosure",
                    (x, front_y, rail_bottom + enclosure_height / 2.0),
                    (width, 0.055, enclosure_height),
                    "balcony",
                    "balcony",
                    **common,
                )
            )
        else:
            parts.append(
                _part(
                    f"{prefix}_rail_front",
                    "balcony_railing",
                    (x, front_y, rail_bottom + rail_height / 2.0),
                    (width, 0.055, rail_height),
                    "balcony",
                    "balcony",
                    **common,
                )
            )
        side_height = min(available_height, rail_height if not enclosed else max(rail_height, floor.floor_height * 0.62))
        for side, side_x in (("left", x - width / 2.0 + 0.035), ("right", x + width / 2.0 - 0.035)):
            parts.append(
                _part(
                    f"{prefix}_side_{side}",
                    "balcony_side_wall" if enclosed else "balcony_side_railing",
                    (side_x, -depth / 2.0 + 0.02, rail_bottom + side_height / 2.0),
                    (0.07, depth, side_height),
                    "balcony",
                    "balcony",
                    **common,
                )
            )
    return parts


def _entrance_parts(spec: FacadeStructureSpec, opening: _OpeningRect) -> list[DetailPart3D]:
    floor = spec.label_scene_spec.resolved_floors[opening.floor_index]
    x = (opening.x0 + opening.x1) / 2.0
    width = opening.x1 - opening.x0
    height = opening.z1 - opening.z0
    canopy_z = min(opening.z1 + 0.24, floor.floor_top - 0.14)
    column_height = canopy_z - floor.floor_bottom
    parts = [
        _part(
            "entrance_door",
            "entrance_door",
            (x, -0.03, (opening.z0 + opening.z1) / 2.0),
            (width * 0.92, 0.06, height),
            "door",
            "door",
            floor_index=opening.floor_index,
        ),
        _part(
            "entrance_canopy",
            "entrance_canopy",
            (x, -0.59, canopy_z),
            (width + 1.0, 1.18, 0.14),
            "frame",
            "non_target_detail",
            floor_index=opening.floor_index,
        ),
    ]
    column_offset = width / 2.0 + 0.28
    for side, column_x in (("left", x - column_offset), ("right", x + column_offset)):
        parts.append(
            _part(
                f"entrance_porch_column_{side}",
                "entrance_porch_column",
                (column_x, -0.11, floor.floor_bottom + column_height / 2.0),
                (0.22, 0.22, column_height),
                "facade",
                "facade",
                floor_index=opening.floor_index,
            )
        )
    return parts


def _roof_parts(spec: FacadeStructureSpec) -> list[DetailPart3D]:
    label_spec = spec.label_scene_spec
    height = label_spec.total_height_m
    width = label_spec.width_m
    return [
        _part(
            "roof_cornice",
            "roof_cornice",
            (0.0, -0.08, height + 0.07),
            (width * 1.035, 0.32, 0.14),
            "roof_parapet",
            "roof_parapet",
        ),
        _part(
            "roof_parapet_front",
            "roof_parapet",
            (0.0, 0.0, height + 0.31),
            (width * 1.015, 0.16, 0.48),
            "roof_parapet",
            "roof_parapet",
        ),
        _part(
            "roof_equipment_screen",
            "roof_equipment_proxy",
            (width * 0.18, 0.78, height + 0.86),
            (width * 0.28, 0.20, 1.18),
            "roof_parapet",
            "roof_parapet",
        ),
    ]


def _facade_parts(spec: FacadeStructureSpec, grooves: Sequence[_OpeningRect]) -> list[DetailPart3D]:
    parts = [
        _part(
            f"{groove.stable_id}_back",
            "facade_groove",
            ((groove.x0 + groove.x1) / 2.0, 0.055, (groove.z0 + groove.z1) / 2.0),
            (groove.x1 - groove.x0, 0.035, groove.z1 - groove.z0),
            "floor_band",
            "facade",
            floor_index=groove.floor_index,
        )
        for groove in grooves
    ]
    if spec.structure_variant == "commercial_curtain_wall":
        label_spec = spec.label_scene_spec
        cell_width = label_spec.width_m / label_spec.columns
        for floor in label_spec.resolved_floors:
            for boundary in range(1, label_spec.columns):
                x = -label_spec.width_m / 2.0 + cell_width * boundary
                parts.append(
                    _part(
                        f"curtain_mullion_f{floor.floor_id:03d}_{boundary:03d}",
                        "curtain_wall_mullion",
                        (x, -0.035, (floor.floor_bottom + floor.floor_top) / 2.0),
                        (0.045, 0.07, floor.floor_height),
                        "frame",
                        "window_detail",
                        floor_index=floor.floor_id,
                        column_index=boundary,
                    )
                )
    return parts


def _entrance_opening(spec: FacadeStructureSpec) -> _OpeningRect:
    floor = spec.label_scene_spec.resolved_floors[0]
    left_x = -spec.label_scene_spec.width_m / 2.0
    right_x = spec.label_scene_spec.width_m / 2.0
    intervals = sorted(
        (_bounds(window.opening_corners_world)[0], _bounds(window.opening_corners_world)[3])
        for window in spec.windows
        if window.floor_index == floor.floor_id
    )
    gaps: list[tuple[float, float]] = []
    cursor = left_x
    for x0, x1 in intervals:
        if x0 > cursor:
            gaps.append((cursor, x0))
        cursor = max(cursor, x1)
    if cursor < right_x:
        gaps.append((cursor, right_x))
    usable = [gap for gap in gaps if gap[1] - gap[0] >= MIN_ENTRANCE_WALL_BAY_M]
    if not usable:
        raise ValueError("ground floor has no wall bay wide enough for an entrance")
    desired_x = spec.label_scene_spec.width_m * ENTRANCE_TARGET_X_RATIO
    gap = max(usable, key=lambda item: ((item[1] - item[0]), -abs((item[0] + item[1]) / 2.0 - desired_x)))
    gap_width = gap[1] - gap[0]
    width = min(2.4, max(MIN_ENTRANCE_WALL_BAY_M, gap_width * 0.72))
    center = min(max(desired_x, gap[0] + width / 2.0), gap[1] - width / 2.0)
    height = min(2.9, floor.floor_height * 0.72)
    return _OpeningRect(
        stable_id="entrance_opening",
        x0=center - width / 2.0,
        x1=center + width / 2.0,
        z0=floor.floor_bottom,
        z1=floor.floor_bottom + height,
        floor_index=floor.floor_id,
        kind="entrance",
    )


def _groove_openings(spec: FacadeStructureSpec, entrance: _OpeningRect) -> tuple[_OpeningRect, ...]:
    label_spec = spec.label_scene_spec
    cell_width = label_spec.width_m / label_spec.columns
    grooves = []
    for floor in label_spec.resolved_floors:
        window_openings = [
            _window_opening(window)
            for window in spec.windows
            if window.floor_index == floor.floor_id
        ]
        candidates = range(2, label_spec.columns, 3)
        for boundary in candidates:
            x = -label_spec.width_m / 2.0 + cell_width * boundary
            width = 0.055
            groove = _OpeningRect(
                stable_id=f"groove_f{floor.floor_id:03d}_{boundary:03d}",
                x0=x - width / 2.0,
                x1=x + width / 2.0,
                z0=floor.floor_bottom + 0.10,
                z1=floor.floor_top - 0.10,
                floor_index=floor.floor_id,
                kind="groove",
            )
            occupied = window_openings + ([entrance] if floor.floor_id == entrance.floor_index else [])
            if not any(_rectangles_overlap_2d(groove, opening) for opening in occupied):
                grooves.append(groove)
    return tuple(grooves)


def _window_opening(window: StructuredWindow3D) -> _OpeningRect:
    x0, _y0, z0, x1, _y1, z1 = _bounds(window.opening_corners_world)
    return _OpeningRect(
        stable_id=f"window_opening_{window.instance_id:03d}",
        x0=x0,
        x1=x1,
        z0=z0,
        z1=z1,
        floor_index=window.floor_index,
        kind="window",
    )


def _rectangle_complement(
    *,
    x0: float,
    x1: float,
    z0: float,
    z1: float,
    openings: Sequence[_OpeningRect],
) -> list[tuple[float, float, float, float]]:
    x_breaks = {x0, x1}
    for opening in openings:
        x_breaks.add(min(max(opening.x0, x0), x1))
        x_breaks.add(min(max(opening.x1, x0), x1))
    ordered = sorted(x_breaks)
    rectangles: list[tuple[float, float, float, float]] = []
    for slab_x0, slab_x1 in zip(ordered, ordered[1:]):
        if slab_x1 - slab_x0 <= 1e-6:
            continue
        midpoint = (slab_x0 + slab_x1) / 2.0
        intervals = sorted(
            (max(opening.z0, z0), min(opening.z1, z1))
            for opening in openings
            if opening.x0 < midpoint < opening.x1 and opening.z1 > z0 and opening.z0 < z1
        )
        merged: list[tuple[float, float]] = []
        for start, end in intervals:
            if end - start <= 1e-6:
                continue
            if merged and start <= merged[-1][1] + 1e-9:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        cursor = z0
        for start, end in merged:
            if start - cursor > 1e-6:
                rectangles.append((slab_x0, slab_x1, cursor, start))
            cursor = max(cursor, end)
        if z1 - cursor > 1e-6:
            rectangles.append((slab_x0, slab_x1, cursor, z1))
    return rectangles


def _part(
    stable_id: str,
    family: str,
    location: Point3D,
    dimensions: Point3D,
    material_key: str,
    semantic_label: str,
    *,
    floor_index: int | None = None,
    column_index: int | None = None,
    window_instance_id: int | None = None,
    rotation_euler: Point3D = (0.0, 0.0, 0.0),
) -> DetailPart3D:
    return DetailPart3D(
        stable_id=stable_id,
        family=family,
        location=tuple(float(value) for value in location),
        dimensions=tuple(float(value) for value in dimensions),
        material_key=material_key,
        semantic_label=semantic_label,
        floor_index=floor_index,
        column_index=column_index,
        window_instance_id=window_instance_id,
        rotation_euler=tuple(float(value) for value in rotation_euler),
    )


def _validate_part(part: DetailPart3D) -> None:
    if not part.stable_id or not part.family or not part.material_key or not part.semantic_label:
        raise ValueError("geometry parts require stable identity, family, material, and semantic label")
    values = part.location + part.dimensions + part.rotation_euler
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError(f"{part.stable_id} geometry values must be finite")
    if any(value <= 0.0 for value in part.dimensions):
        raise ValueError(f"{part.stable_id} dimensions must be positive")


def _detail_rng(seed: int, stable_id: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{DETAIL_GEOMETRY_VERSION}:{stable_id}".encode("ascii")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _bounds(corners: object) -> tuple[float, float, float, float, float, float]:
    points = np.asarray(corners, dtype=np.float64)
    x0, y0, z0 = np.min(points, axis=0)
    x1, y1, z1 = np.max(points, axis=0)
    return float(x0), float(y0), float(z0), float(x1), float(y1), float(z1)


def _axis_bounds(center: float, size: float) -> tuple[float, float]:
    return center - size / 2.0, center + size / 2.0


def _rectangles_overlap_2d(first: _OpeningRect, second: _OpeningRect) -> bool:
    return min(first.x1, second.x1) > max(first.x0, second.x0) and min(first.z1, second.z1) > max(first.z0, second.z0)
