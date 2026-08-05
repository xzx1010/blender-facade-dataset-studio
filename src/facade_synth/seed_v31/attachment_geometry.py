from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass
from typing import Literal, Sequence

from facade_synth.seed_v31.facade_geometry import DetailPart3D, FacadeGeometryPlan
from facade_synth.seed_v31.structure_scene import FacadeStructureSpec


AttachmentType = Literal["air_conditioner", "pipe", "signage", "awning"]
AttachmentDensity = Literal["none", "low", "medium", "high"]

ATTACHMENT_TYPES: tuple[AttachmentType, ...] = (
    "air_conditioner",
    "pipe",
    "signage",
    "awning",
)
ATTACHMENT_DENSITIES: tuple[AttachmentDensity, ...] = ("none", "low", "medium", "high")
ATTACHMENT_PLAN_VERSION = "attachments/v1"


@dataclass(frozen=True)
class AttachmentSpec:
    attachment_id: str
    attachment_type: AttachmentType
    density: AttachmentDensity
    host_object: str
    floor_id: int
    position: tuple[float, float, float]
    orientation: tuple[float, float, float]


@dataclass(frozen=True)
class AttachmentPart3D:
    attachment_id: str
    family: str
    location: tuple[float, float, float]
    dimensions: tuple[float, float, float]
    rotation_euler: tuple[float, float, float]
    material_key: str
    semantic_label: str = "attachment"
    floor_id: int = 0
    host_object: str = "wall_core"

    def to_detail_part(self) -> DetailPart3D:
        return DetailPart3D(
            stable_id=f"attachment_{self.attachment_id}_{self.family}",
            family=self.family,
            location=self.location,
            dimensions=self.dimensions,
            material_key=self.material_key,
            semantic_label=self.semantic_label,
            floor_index=self.floor_id,
            rotation_euler=self.rotation_euler,
        )


@dataclass(frozen=True)
class AttachmentPlan:
    version: str
    density: AttachmentDensity
    attachments: tuple[AttachmentSpec, ...]
    parts: tuple[AttachmentPart3D, ...]


def plan_attachments(
    spec: FacadeStructureSpec,
    facade_plan: FacadeGeometryPlan | None = None,
    density: AttachmentDensity | None = None,
) -> AttachmentPlan:
    selected = density or spec.attachment_density
    if selected not in ATTACHMENT_DENSITIES:
        raise ValueError(f"unsupported attachment density: {selected}")
    if selected == "none":
        return AttachmentPlan(ATTACHMENT_PLAN_VERSION, selected, (), ())

    label = spec.label_scene_spec
    floors = label.resolved_floors
    windows = tuple(spec.windows)
    candidates: list[tuple[AttachmentType, int, str, tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]] = []
    entrance_floor = 0
    # Candidates are generated from stable facade-local anchors, then selected by a
    # seed-derived RNG that is independent from the structural RNG sequence.
    for window in windows:
        x0 = min(point[0] for point in window.opening_corners_world)
        x1 = max(point[0] for point in window.opening_corners_world)
        z0 = min(point[2] for point in window.opening_corners_world)
        z1 = max(point[2] for point in window.opening_corners_world)
        floor = floors[window.floor_index]
        side = -1.0 if window.column_index % 2 else 1.0
        x = x0 - 0.55 if side < 0 else x1 + 0.55
        if x < -label.width_m / 2.0 + 0.28 or x > label.width_m / 2.0 - 0.28:
            continue
        candidates.append(("air_conditioner", window.floor_index, f"window_{window.instance_id:03d}",
                           (x, -0.17, (z0 + z1) / 2.0), (0.0, 0.0, 0.0), (0.72, 0.34, min(0.46, floor.floor_height * 0.22))))

    for floor in floors:
        x = -label.width_m / 2.0 + 0.34
        z = floor.floor_bottom + floor.floor_height / 2.0
        candidates.append(("pipe", floor.floor_id, "wall_core", (x, -0.06, z), (0.0, 0.0, 0.0),
                           (0.12, 0.12, max(0.45, floor.floor_height * 0.78))))

    # Use entrance proxies already present in the detailed geometry plan when available.
    host = "entrance_canopy"
    if facade_plan is not None and not any(part.stable_id == host for part in facade_plan.parts):
        host = "wall_core"
    first_floor = floors[entrance_floor]
    candidates.extend((
        ("signage", entrance_floor, host, (0.0, -0.05, first_floor.floor_bottom + first_floor.floor_height * 0.72), (0.0, 0.0, 0.0),
         (max(1.2, label.width_m * 0.16), 0.10, 0.42)),
        ("awning", entrance_floor, host, (0.0, -0.40, first_floor.floor_bottom + first_floor.floor_height * 0.82), (math.radians(8.0), 0.0, 0.0),
         (max(1.6, label.width_m * 0.20), 0.80, 0.12)),
    ))

    rng = random.Random(_derive_seed(spec.seed, selected))
    target = {"low": 0.05, "medium": 0.10, "high": 0.18}[selected]
    count = min(len(candidates), max(1 if selected == "low" else 2 if selected == "medium" else 4,
                                    int(round(len(candidates) * target))))
    rng.shuffle(candidates)
    chosen: list[tuple[AttachmentType, int, str, tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]] = []
    accepted_parts: list[DetailPart3D] = []
    for candidate in candidates:
        if len(chosen) >= count:
            break
        kind, floor_id, host_object, position, orientation, dimensions = candidate
        probe = DetailPart3D(
            stable_id=f"attachment_probe_{len(chosen)}",
            family=kind,
            location=position,
            dimensions=dimensions,
            material_key="frame",
            semantic_label="attachment",
            floor_index=floor_id,
            rotation_euler=orientation,
        )
        if any(_parts_overlap(probe, previous, tolerance=1e-4) for previous in accepted_parts):
            continue
        chosen.append(candidate)
        accepted_parts.append(probe)
    attachments: list[AttachmentSpec] = []
    parts: list[AttachmentPart3D] = []
    for index, (kind, floor_id, host_object, position, orientation, dimensions) in enumerate(chosen, start=1):
        attachment_id = f"att_{kind}_f{floor_id:03d}_{index:03d}"
        attachment = AttachmentSpec(attachment_id, kind, selected, host_object, floor_id, tuple(round(v, 6) for v in position), tuple(round(v, 6) for v in orientation))
        attachments.append(attachment)
        parts.append(AttachmentPart3D(attachment_id, kind, attachment.position, dimensions, attachment.orientation,
                                      "frame" if kind in {"air_conditioner", "pipe", "awning"} else "frame",
                                      floor_id=floor_id, host_object=host_object))
    plan = AttachmentPlan(ATTACHMENT_PLAN_VERSION, selected, tuple(attachments), tuple(parts))
    validate_attachment_plan(spec, facade_plan, plan)
    return plan


def validate_attachment_plan(spec: FacadeStructureSpec, facade_plan: FacadeGeometryPlan | None, plan: AttachmentPlan) -> None:
    if plan.version != ATTACHMENT_PLAN_VERSION:
        raise ValueError(f"attachment plan version must be {ATTACHMENT_PLAN_VERSION}")
    if plan.density not in ATTACHMENT_DENSITIES:
        raise ValueError("attachment plan density is unsupported")
    if len(plan.attachments) != len(plan.parts):
        raise ValueError("attachment specs and parts must have matching lengths")
    floor_ids = {floor.floor_id for floor in spec.label_scene_spec.resolved_floors}
    host_ids = {part.stable_id for part in facade_plan.parts} if facade_plan is not None else {"wall_core", "entrance_canopy"}
    host_ids.update(f"window_{window.instance_id:03d}" for window in spec.windows)
    seen: set[str] = set()
    detail_parts: list[DetailPart3D] = []
    for attachment, part in zip(plan.attachments, plan.parts):
        if attachment.attachment_id in seen:
            raise ValueError(f"duplicate attachment_id: {attachment.attachment_id}")
        seen.add(attachment.attachment_id)
        if attachment.attachment_type not in ATTACHMENT_TYPES:
            raise ValueError(f"unsupported attachment_type: {attachment.attachment_type}")
        if attachment.density not in ATTACHMENT_DENSITIES:
            raise ValueError(f"unsupported attachment density: {attachment.density}")
        if attachment.floor_id not in floor_ids:
            raise ValueError(f"{attachment.attachment_id} references an unknown floor")
        if attachment.host_object not in host_ids:
            raise ValueError(f"{attachment.attachment_id} references an unknown host_object")
        if len(attachment.position) != 3 or len(attachment.orientation) != 3:
            raise ValueError(f"{attachment.attachment_id} position and orientation must be 3-vectors")
        if not all(math.isfinite(float(value)) for value in attachment.position + attachment.orientation):
            raise ValueError(f"{attachment.attachment_id} values must be finite")
        if part.attachment_id != attachment.attachment_id or part.floor_id != attachment.floor_id:
            raise ValueError(f"{attachment.attachment_id} part identity does not match spec")
        floor = spec.label_scene_spec.resolved_floors[attachment.floor_id]
        rotated = _rotated_bounds(part.to_detail_part())
        z0, z1 = rotated[4], rotated[5]
        if z0 < floor.floor_bottom - 1e-6 or z1 > floor.floor_top + 1e-6:
            raise ValueError(f"{attachment.attachment_id} crosses its FloorSpec bounds")
        detail_parts.append(part.to_detail_part())
    facade_parts = list(facade_plan.parts) if facade_plan is not None else []
    for index, first in enumerate(detail_parts):
        for second in detail_parts[index + 1:]:
            if _parts_overlap(first, second, tolerance=1e-4):
                raise ValueError(f"attachments overlap: {first.stable_id} and {second.stable_id}")
        for second in facade_parts:
            if (
                second.stable_id == plan.attachments[index].host_object
                or second.stable_id.startswith(f"{plan.attachments[index].host_object}_")
                or second.family.startswith(("window_", "curtain_", "facade_", "wall_", "entrance_"))
            ):
                continue
            if _parts_overlap(first, second, tolerance=1e-4):
                raise ValueError(f"{first.stable_id} intersects facade geometry {second.stable_id}")


def _derive_seed(seed: int, density: str) -> int:
    digest = hashlib.sha256(f"{seed}:attachments:{ATTACHMENT_PLAN_VERSION}:{density}".encode("ascii")).digest()
    return int.from_bytes(digest[:8], "big")


def _parts_overlap(first: DetailPart3D, second: DetailPart3D, *, tolerance: float) -> bool:
    """Conservative AABB overlap after applying Euler rotation to all corners."""
    first_bounds = _rotated_bounds(first)
    second_bounds = _rotated_bounds(second)
    return all(
        min(first_bounds[index + 1], second_bounds[index + 1])
        - max(first_bounds[index], second_bounds[index])
        > tolerance
        for index in (0, 2, 4)
    )


def _rotated_bounds(part: DetailPart3D) -> tuple[float, float, float, float, float, float]:
    cx, cy, cz = part.location
    hx, hy, hz = (float(value) / 2.0 for value in part.dimensions)
    rx, ry, rz = part.rotation_euler
    sx, cxr = math.sin(rx), math.cos(rx)
    sy, cyr = math.sin(ry), math.cos(ry)
    sz, czr = math.sin(rz), math.cos(rz)
    matrix = (
        (cyr * czr, -cyr * sz, sy),
        (cxr * sz + sx * sy * czr, cxr * czr - sx * sy * sz, -sx * cyr),
        (sx * sz - cxr * sy * czr, sx * czr + cxr * sy * sz, cxr * cyr),
    )
    points = []
    for x in (-hx, hx):
        for y in (-hy, hy):
            for z in (-hz, hz):
                points.append((
                    cx + matrix[0][0] * x + matrix[0][1] * y + matrix[0][2] * z,
                    cy + matrix[1][0] * x + matrix[1][1] * y + matrix[1][2] * z,
                    cz + matrix[2][0] * x + matrix[2][1] * y + matrix[2][2] * z,
                ))
    return (
        min(point[0] for point in points), max(point[0] for point in points),
        min(point[1] for point in points), max(point[1] for point in points),
        min(point[2] for point in points), max(point[2] for point in points),
    )
