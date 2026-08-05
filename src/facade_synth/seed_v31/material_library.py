"""Deterministic, file-free procedural material specifications."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping


MATERIAL_LIBRARY_SCHEMA_VERSION = "procedural_materials/v1"
MATERIAL_LIBRARY_VERSION = "1.0.0"

MATERIAL_IDS = (
    "exterior_paint_v1",
    "face_tile_v1",
    "stone_v1",
    "concrete_v1",
    "aluminum_panel_v1",
    "glass_v1",
    "road_v1",
    "sidewalk_v1",
    "curb_v1",
    "metal_v1",
    "vegetation_base_v1",
    "tree_bark_v1",
)

_VARIANT_TO_EXTERIOR = {
    "concrete_light": "concrete_v1",
    "brick_warm": "face_tile_v1",
    "stucco_cool": "exterior_paint_v1",
    "painted_panel": "aluminum_panel_v1",
}


@dataclass(frozen=True)
class MaterialSpec:
    material_id: str
    version: str
    seed: int
    parameters: Mapping[str, Any]

    def __post_init__(self) -> None:
        if self.material_id not in MATERIAL_IDS:
            raise ValueError(f"unsupported material_id: {self.material_id}")
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("material version must be a non-empty string")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or self.seed < 0:
            raise ValueError("material seed must be a non-negative integer")
        if not isinstance(self.parameters, Mapping):
            raise ValueError("material parameters must be a mapping")
        normalized = dict(self.parameters)
        _validate_parameters(self.material_id, normalized)
        object.__setattr__(self, "parameters", MappingProxyType(normalized))

    def to_dict(self) -> dict[str, Any]:
        return {
            "material_id": self.material_id,
            "version": self.version,
            "seed": self.seed,
            "parameters": _json_value(dict(self.parameters)),
        }


@dataclass(frozen=True)
class MaterialLibrary:
    schema_version: str
    version: str
    scene_seed: int
    materials: tuple[MaterialSpec, ...]
    bindings: Mapping[str, str]

    def __post_init__(self) -> None:
        if self.schema_version != MATERIAL_LIBRARY_SCHEMA_VERSION:
            raise ValueError(f"material library schema_version must be {MATERIAL_LIBRARY_SCHEMA_VERSION}")
        if self.version != MATERIAL_LIBRARY_VERSION:
            raise ValueError(f"material library version must be {MATERIAL_LIBRARY_VERSION}")
        if not isinstance(self.scene_seed, int) or isinstance(self.scene_seed, bool) or self.scene_seed < 0:
            raise ValueError("material library scene_seed must be a non-negative integer")
        material_ids = [material.material_id for material in self.materials]
        if len(material_ids) != len(set(material_ids)):
            raise ValueError("material library material_id values must be unique")
        available = set(material_ids)
        normalized_bindings = dict(self.bindings)
        if any(value not in available for value in normalized_bindings.values()):
            raise ValueError("material library bindings must reference declared materials")
        object.__setattr__(self, "materials", tuple(self.materials))
        object.__setattr__(self, "bindings", MappingProxyType(normalized_bindings))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "version": self.version,
            "scene_seed": self.scene_seed,
            "materials": [material.to_dict() for material in self.materials],
            "bindings": dict(self.bindings),
        }


def build_material_library(*, scene_seed: int, material_variant: str) -> MaterialLibrary:
    """Build all foundation materials using stable per-material seed derivation."""

    if not isinstance(scene_seed, int) or isinstance(scene_seed, bool) or scene_seed < 0:
        raise ValueError("scene_seed must be a non-negative integer")
    try:
        exterior_id = _VARIANT_TO_EXTERIOR[material_variant]
    except KeyError as exc:
        supported = ", ".join(sorted(_VARIANT_TO_EXTERIOR))
        raise ValueError(f"unsupported material_variant: {material_variant}; supported: {supported}") from exc

    materials = tuple(
        _make_material(material_id, scene_seed)
        for material_id in MATERIAL_IDS
    )
    bindings = {
        "facade": exterior_id,
        "floor_band": "concrete_v1",
        "opening": "concrete_v1",
        "glass": "glass_v1",
        "frame": "metal_v1",
        "sill": "stone_v1",
        "balcony": "concrete_v1",
        "sidewalk": "sidewalk_v1",
        "road": "road_v1",
        "curb": "curb_v1",
        "ground": "sidewalk_v1",
        "podium": "face_tile_v1",
        "door": "metal_v1",
        "roof_parapet": "concrete_v1",
        "occluder": "vegetation_base_v1",
        "vehicle_body": "aluminum_panel_v1",
        "vehicle_glass": "glass_v1",
        "vehicle_metal": "metal_v1",
        "vehicle_tire": "metal_v1",
        "vegetation_leaf": "vegetation_base_v1",
        "vegetation_grass": "vegetation_base_v1",
        "vegetation_bark": "tree_bark_v1",
        "street_object_metal": "metal_v1",
        "street_object_panel": "aluminum_panel_v1",
        "street_object_concrete": "concrete_v1",
    }
    return MaterialLibrary(
        schema_version=MATERIAL_LIBRARY_SCHEMA_VERSION,
        version=MATERIAL_LIBRARY_VERSION,
        scene_seed=scene_seed,
        materials=materials,
        bindings=bindings,
    )


def _make_material(material_id: str, scene_seed: int) -> MaterialSpec:
    seed = _derive_seed(scene_seed, material_id)
    base = _BASE_PARAMETERS[material_id]
    # Only micro-surface controls vary. Base colors stay fixed to avoid random color realism.
    roughness = _bounded(float(base["roughness"]) + _unit(seed, "roughness") * 0.04 - 0.02, 0.02, 0.98)
    normal_strength = _bounded(float(base["normal_strength"]) + _unit(seed, "normal") * 0.04 - 0.02, 0.0, 1.0)
    scale_m = _bounded(float(base["scale_m"]) * (0.94 + _unit(seed, "scale") * 0.12), 0.02, 10.0)
    parameters = dict(base)
    parameters.update(roughness=round(roughness, 6), normal_strength=round(normal_strength, 6), scale_m=round(scale_m, 6))
    return MaterialSpec(material_id, MATERIAL_LIBRARY_VERSION, seed, parameters)


_BASE_PARAMETERS: dict[str, dict[str, Any]] = {
    "exterior_paint_v1": {"base_color": (0.58, 0.65, 0.67, 1.0), "roughness": 0.78, "metallic": 0.0, "normal_strength": 0.10, "scale_m": 0.35, "node_family": "noise_bump"},
    "face_tile_v1": {"base_color": (0.60, 0.36, 0.28, 1.0), "roughness": 0.62, "metallic": 0.0, "normal_strength": 0.16, "scale_m": 0.30, "node_family": "brick_bump"},
    "stone_v1": {"base_color": (0.52, 0.50, 0.45, 1.0), "roughness": 0.58, "metallic": 0.0, "normal_strength": 0.14, "scale_m": 0.45, "node_family": "voronoi_bump"},
    "concrete_v1": {"base_color": (0.68, 0.66, 0.60, 1.0), "roughness": 0.70, "metallic": 0.0, "normal_strength": 0.13, "scale_m": 0.55, "node_family": "noise_bump"},
    "aluminum_panel_v1": {"base_color": (0.50, 0.57, 0.53, 1.0), "roughness": 0.32, "metallic": 0.88, "normal_strength": 0.05, "scale_m": 0.80, "node_family": "noise_bump"},
    "glass_v1": {"base_color": (0.045, 0.11, 0.16, 1.0), "roughness": 0.14, "metallic": 0.0, "normal_strength": 0.02, "scale_m": 1.0, "ior": 1.5, "transmission": 0.35, "node_family": "glass"},
    "road_v1": {"base_color": (0.15, 0.16, 0.16, 1.0), "roughness": 0.86, "metallic": 0.0, "normal_strength": 0.18, "scale_m": 0.70, "node_family": "noise_bump"},
    "sidewalk_v1": {"base_color": (0.43, 0.43, 0.40, 1.0), "roughness": 0.82, "metallic": 0.0, "normal_strength": 0.12, "scale_m": 0.50, "node_family": "noise_bump"},
    "curb_v1": {"base_color": (0.50, 0.49, 0.45, 1.0), "roughness": 0.76, "metallic": 0.0, "normal_strength": 0.10, "scale_m": 0.40, "node_family": "noise_bump"},
    "metal_v1": {"base_color": (0.14, 0.15, 0.14, 1.0), "roughness": 0.42, "metallic": 0.82, "normal_strength": 0.04, "scale_m": 0.60, "node_family": "noise_bump"},
    "vegetation_base_v1": {"base_color": (0.12, 0.24, 0.10, 1.0), "roughness": 0.90, "metallic": 0.0, "normal_strength": 0.20, "scale_m": 0.25, "node_family": "noise_bump"},
    "tree_bark_v1": {"base_color": (0.20, 0.11, 0.055, 1.0), "roughness": 0.92, "metallic": 0.0, "normal_strength": 0.24, "scale_m": 0.18, "node_family": "noise_bump"},
}


def _derive_seed(scene_seed: int, material_id: str) -> int:
    digest = hashlib.sha256(f"{scene_seed}:{material_id}:{MATERIAL_LIBRARY_VERSION}".encode("ascii")).digest()
    # Blender custom properties use signed C integers on supported releases.
    return int.from_bytes(digest[:8], "big") % (2**31 - 1)


def _unit(seed: int, channel: str) -> float:
    digest = hashlib.sha256(f"{seed}:{channel}".encode("ascii")).digest()
    return int.from_bytes(digest[:8], "big") / float(2**64 - 1)


def _bounded(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def _validate_parameters(material_id: str, parameters: Mapping[str, Any]) -> None:
    required = {"base_color", "roughness", "metallic", "normal_strength", "scale_m", "node_family"}
    if material_id == "glass_v1":
        required |= {"ior", "transmission"}
    missing = sorted(required - set(parameters))
    if missing:
        raise ValueError(f"{material_id} parameters missing: {', '.join(missing)}")
    base_color = parameters["base_color"]
    if not isinstance(base_color, (tuple, list)) or len(base_color) != 4:
        raise ValueError(f"{material_id}.base_color must contain four numeric channels")
    if any(not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0 for value in base_color):
        raise ValueError(f"{material_id}.base_color values must be within 0.0..1.0")
    for key in ("roughness", "metallic", "normal_strength"):
        value = parameters[key]
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)) or not 0.0 <= float(value) <= 1.0:
            raise ValueError(f"{material_id}.{key} must be within 0.0..1.0")
    scale = parameters["scale_m"]
    if not isinstance(scale, (int, float)) or isinstance(scale, bool) or not math.isfinite(float(scale)) or not 0.02 <= float(scale) <= 10.0:
        raise ValueError(f"{material_id}.scale_m must be within 0.02..10.0")
    if not isinstance(parameters["node_family"], str) or not parameters["node_family"]:
        raise ValueError(f"{material_id}.node_family must be a non-empty string")
    if material_id == "glass_v1":
        if not 1.0 <= float(parameters["ior"]) <= 2.5:
            raise ValueError("glass_v1.ior must be within 1.0..2.5")
        if not 0.0 <= float(parameters["transmission"]) <= 1.0:
            raise ValueError("glass_v1.transmission must be within 0.0..1.0")


def _json_value(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    return value


def create_blender_material(bpy, spec: MaterialSpec, *, name: str | None = None):
    """Create one material without external image dependencies."""

    material = bpy.data.materials.new(name or f"procedural_{spec.material_id}")
    material.use_nodes = True
    parameters = dict(spec.parameters)
    material.diffuse_color = tuple(float(value) for value in parameters["base_color"])
    material["material_id"] = spec.material_id
    material["material_version"] = spec.version
    material["material_seed"] = int(spec.seed)
    material["material_parameters"] = json_parameters(spec)

    nodes = material.node_tree.nodes
    links = material.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    output = nodes.get("Material Output")
    if bsdf is None or output is None:
        raise ValueError(f"{spec.material_id} requires Principled BSDF and Material Output nodes")

    geometry = nodes.new("ShaderNodeNewGeometry")
    geometry.name = "MetricCoordinates"
    mapping = nodes.new("ShaderNodeMapping")
    mapping.name = "MaterialScale"
    scale = 1.0 / float(parameters["scale_m"])
    mapping.inputs["Scale"].default_value = (scale, scale, scale)
    links.new(geometry.outputs["Position"], mapping.inputs["Vector"])

    family = parameters["node_family"]
    if family == "brick_bump":
        texture = nodes.new("ShaderNodeTexBrick")
        texture.inputs["Scale"].default_value = scale
        texture.inputs["Mortar Size"].default_value = 0.035
        links.new(mapping.outputs["Vector"], texture.inputs["Vector"])
        height = texture.outputs["Fac"]
        color = texture.outputs["Color"]
    elif family == "voronoi_bump":
        texture = nodes.new("ShaderNodeTexVoronoi")
        texture.inputs["Scale"].default_value = scale
        links.new(mapping.outputs["Vector"], texture.inputs["Vector"])
        height = texture.outputs["Distance"]
        color = texture.outputs["Color"]
    elif family == "glass":
        color = None
        height = None
    else:
        texture = nodes.new("ShaderNodeTexNoise")
        texture.inputs["Scale"].default_value = scale
        texture.inputs["Detail"].default_value = 3.0
        texture.inputs["Roughness"].default_value = 0.55
        links.new(mapping.outputs["Vector"], texture.inputs["Vector"])
        height = texture.outputs["Fac"]
        color = texture.outputs["Fac"]

    if color is not None:
        ramp = nodes.new("ShaderNodeValToRGB")
        base = tuple(float(value) for value in parameters["base_color"])
        ramp.color_ramp.elements[0].color = tuple(max(0.0, value * 0.82) for value in base[:3]) + (1.0,)
        ramp.color_ramp.elements[1].color = tuple(min(1.0, value * 1.08) for value in base[:3]) + (1.0,)
        if color.name == "Fac":
            links.new(color, ramp.inputs["Fac"])
        else:
            links.new(color, ramp.inputs["Fac"])
        links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

    if height is not None:
        bump = nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = float(parameters["normal_strength"])
        bump.inputs["Distance"].default_value = min(float(parameters["scale_m"]) * 0.08, 0.08)
        links.new(height, bump.inputs["Height"])
        links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Roughness"].default_value = float(parameters["roughness"])
    bsdf.inputs["Metallic"].default_value = float(parameters["metallic"])
    if spec.material_id == "glass_v1":
        layer_weight = nodes.new("ShaderNodeLayerWeight")
        layer_weight.name = "GlassFresnel"
        layer_weight.inputs["Blend"].default_value = 0.2
        fresnel_ramp = nodes.new("ShaderNodeValToRGB")
        fresnel_ramp.name = "GlassFresnelTint"
        fresnel_ramp.color_ramp.elements[0].color = (0.018, 0.025, 0.03, 1.0)
        fresnel_ramp.color_ramp.elements[1].color = tuple(float(value) for value in parameters["base_color"])
        links.new(layer_weight.outputs["Facing"], fresnel_ramp.inputs["Fac"])
        links.new(fresnel_ramp.outputs["Color"], bsdf.inputs["Base Color"])
        if "IOR" in bsdf.inputs:
            bsdf.inputs["IOR"].default_value = float(parameters["ior"])
        transmission = bsdf.inputs.get("Transmission Weight")
        if transmission is None:
            transmission = bsdf.inputs.get("Transmission")
        if transmission is not None:
            transmission.default_value = float(parameters["transmission"])
    return material


def json_parameters(spec: MaterialSpec) -> str:
    import json

    return json.dumps(spec.to_dict()["parameters"], ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def validate_blender_material(material) -> None:
    """Fail closed on missing images, pink materials, or incomplete node trees."""

    if not material or not material.use_nodes:
        raise ValueError("material must use nodes")
    material_id = material.get("material_id")
    if not isinstance(material_id, str) or material_id not in MATERIAL_IDS:
        raise ValueError("material is missing a supported material_id")
    if material.get("material_version") != MATERIAL_LIBRARY_VERSION:
        raise ValueError(f"{material_id} has unsupported material_version")
    if material.get("material_seed") is None or material.get("material_parameters") is None:
        raise ValueError(f"{material_id} is missing reproducibility properties")
    nodes = material.node_tree.nodes
    if nodes.get("Principled BSDF") is None or nodes.get("Material Output") is None:
        raise ValueError(f"{material_id} has an incomplete node tree")
    for node in nodes:
        if node.type == "TEX_IMAGE":
            if node.image is None or not node.image.filepath:
                raise ValueError(f"{material_id} contains a missing texture")
            if getattr(node.image, "packed_file", None) is None:
                raise ValueError(f"{material_id} contains an external image texture")
