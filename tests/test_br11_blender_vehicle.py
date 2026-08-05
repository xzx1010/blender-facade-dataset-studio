from __future__ import annotations

import os
import unittest

import numpy as np

from facade_synth.contracts import UrbanContextSpec
from facade_synth.occlusion_controller import OcclusionController
from facade_synth.seed_v31.blender_scene_v3 import (
    _component_pass_index,
    build_blender_structure_scene,
    render_visible_component_scene_truth,
)
from facade_synth.seed_v31.render_outputs import build_projected_sample
from facade_synth.seed_v31.render_outputs_v3 import build_projected_structure_sample
from facade_synth.seed_v31.schema import ValidationError, validate_metadata
from facade_synth.seed_v31.structure_scene import sample_structure_scene_spec
from facade_synth.street_network import StreetNetworkGenerator
from facade_synth.urban_block import UrbanBlockGenerator
from facade_synth.vehicle_generator import VehicleGenerator


class BR11VehicleMetadataTests(unittest.TestCase):
    def test_vehicle_metadata_round_trip_validates_and_rejects_bad_background_contract(self) -> None:
        context = UrbanContextSpec(
            environment_type="urban_secondary_arterial",
            block_id="br11_metadata",
            density=0.5,
            camera_source="vehicle_mounted",
            building_distribution={"adjacent": 0.6, "background": 0.4},
            street_width=16.0,
        )
        camera = (0.0, -8.5, 1.8)
        block = UrbanBlockGenerator(1001).generate(
            {"width_m": 24.0, "depth_m": 12.0, "height_m": 48.0},
            context,
            camera_position=camera,
        )
        network = StreetNetworkGenerator(1001).generate(
            block, camera, context.camera_source, context.street_width, context.environment_type
        )
        layout = VehicleGenerator(1001).generate(
            network, block, camera, attempt_index=1, max_vehicles=2
        )
        measurement = {
            "controller_version": "vehicle_occlusion/v1",
            "requested_floorline_occlusion_ratio": 0.1,
            "achieved_floorline_occlusion_ratio": 0.1,
            "vehicle_facade_occlusion_ratio": 0.08,
            "attempt_count": 2,
            "status": "passed",
            "sample_kind": "trainable",
            "failure_reasons": [],
            "per_vehicle": [
                {
                    "vehicle_id": vehicle.vehicle_id,
                    "facade_occlusion_contribution": 0.04,
                    "floorline_occlusion_contribution": 0.05,
                }
                for vehicle in layout.vehicles
            ],
            "baseline_floorline_length": 100.0,
            "visible_floorline_length": 90.0,
            "total_facade_occlusion_ratio": 0.08,
        }
        spec = sample_structure_scene_spec(
            sample_id="br11_metadata", seed=1001, width_px=96, height_px=72
        )
        from facade_synth.seed_v31.blender_scene_v3 import SceneTruthRender

        truth = SceneTruthRender(
            component_mask=np.full((72, 96), 8, dtype=np.uint8),
            occlusion_ratio=0.08,
            occluder_variant="vehicle_floorline_10",
            visibility={"facade_components": 0.92},
            lighting_recipe={
                "sun_elevation_deg": 45.0,
                "relative_azimuth_deg": 0.0,
                "energy": 2.0,
                "world_strength": 0.7,
                "exposure_ev": 0.4,
                "colour_temperature_k": 5700.0,
                "intensity_scale": 1.0,
            },
            vehicles=layout.to_dict(),
            vehicle_occlusion=measurement,
            vehicle_facade_occlusion_ratio=0.08,
            vehicle_floorline_occlusion_ratio=0.1,
        )
        metadata = build_projected_structure_sample(
            spec, width=96, height=72, scene_truth=truth
        ).metadata
        validate_metadata(metadata)
        self.assertEqual(layout.to_dict(), metadata["scene_truth"]["vehicles"])
        invalid = dict(metadata)
        invalid["scene_truth"] = dict(metadata["scene_truth"])
        invalid["scene_truth"]["vehicle_occlusion"] = dict(measurement)
        invalid["scene_truth"]["vehicle_occlusion"]["sample_kind"] = "training"
        with self.assertRaisesRegex(ValidationError, "sample_kind"):
            validate_metadata(invalid)


@unittest.skipUnless(
    os.environ.get("BR11_BLENDER_ACCEPTANCE") == "1",
    "set BR11_BLENDER_ACCEPTANCE=1 inside BlenderProc to run BR-11 vehicle acceptance",
)
class BR11BlenderVehicleTests(unittest.TestCase):
    def test_vehicle_geometry_is_grounded_background_and_measured(self) -> None:
        import bpy

        context = UrbanContextSpec(
            environment_type="urban_secondary_arterial",
            block_id="br11_blender",
            density=0.5,
            camera_source="vehicle_mounted",
            building_distribution={"adjacent": 0.6, "background": 0.4},
            street_width=18.0,
        )
        spec = sample_structure_scene_spec(
            sample_id="br11_blender",
            seed=1001,
            structure_variant="residential_recessed",
            building_use="residential",
            width_px=160,
            height_px=120,
        )
        camera_to_world = np.linalg.inv(np.asarray(spec.label_scene_spec.camera_world_to_camera))
        camera = tuple(float(value) for value in camera_to_world[:3, 3])
        block = UrbanBlockGenerator(1001).generate(
            {
                "width_m": spec.label_scene_spec.width_m,
                "depth_m": spec.label_scene_spec.depth_m,
                "height_m": spec.label_scene_spec.total_height_m,
            },
            context,
            camera_position=camera,
        )
        network = StreetNetworkGenerator(1001).generate(
            block, camera, context.camera_source, context.street_width, context.environment_type
        )
        layout = VehicleGenerator(1001).generate(
            network, block, camera, attempt_index=2, max_vehicles=6
        )
        build_blender_structure_scene(
            spec,
            width=160,
            height=120,
            render_samples=1,
            urban_block=block,
            street_network=network,
            vehicle_layout=layout,
        )
        vehicle_objects = [obj for obj in bpy.context.scene.objects if obj.get("vehicle_id")]
        self.assertTrue(vehicle_objects)
        self.assertTrue(all(obj.get("semantic_label") == "vehicle" for obj in vehicle_objects))
        self.assertTrue(all(_component_pass_index(obj) == 0 for obj in vehicle_objects))
        self.assertTrue(all(obj.get("target_building_id") is None for obj in vehicle_objects))
        self.assertGreaterEqual(min(obj.location.z - obj.dimensions.z / 2.0 for obj in vehicle_objects), -0.01)
        base = build_projected_sample(spec.label_scene_spec, width=160, height=120)
        projected = tuple(
            tuple((int(point[0]), int(point[1])) for point in boundary["projected_polyline_px"])
            for boundary in base.metadata["geometry"]["floorline_boundaries"]
        )
        truth = render_visible_component_scene_truth(
            width=160,
            height=120,
            projected_floorlines=projected,
            vehicle_occlusion_target=0.3,
            vehicle_attempt_count=3,
        )
        self.assertEqual(layout.to_dict(), truth.vehicles)
        self.assertIsNotNone(truth.vehicle_occlusion)
        self.assertGreaterEqual(truth.vehicle_facade_occlusion_ratio, 0.0)
        self.assertTrue(all(value <= 8 for value in np.unique(truth.component_mask)))


if __name__ == "__main__":
    unittest.main()
