import argparse
import json
from pathlib import Path
import tempfile
import unittest

from bevfusion_pipeline_runner.pipeline import (
    _detection_filter_provenance,
    _ego_filter_provenance,
    completed_detections,
    completed_dataset,
    make_pipeline_paths,
    resolve_input_bag,
    validate_jsonl,
    validate_tracking_json,
)


class TestPipelinePaths(unittest.TestCase):
    def test_resolves_named_bag_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            bag = Path(temporary) / "sample_fastlio"
            bag.mkdir()
            source = bag / "sample_fastlio_0.mcap"
            source.touch()

            resolved, name = resolve_input_bag(str(bag))

            self.assertEqual(resolved, source)
            self.assertEqual(name, "sample_fastlio")

    def test_reuses_only_dataset_for_same_source_bag(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sample_root = root / "sample"
            (sample_root / "bevfusion/model_root").mkdir(parents=True)
            (sample_root / "ros2/bevfusion_bag_converter").mkdir(parents=True)
            source_dir = root / "data/example_fastlio"
            source_dir.mkdir(parents=True)
            source = source_dir / "example_fastlio_0.mcap"
            source.touch()
            options = argparse.Namespace(
                bag=str(source),
                sample_root=str(sample_root),
                dataset=None,
                output_bag=None,
                detections_json=None,
                tracking_json=None,
                tracker_script=None,
                triton_log=None,
            )
            paths = make_pipeline_paths(options)
            self.assertEqual(
                paths.tracking_json.name,
                "example_fastlio_bev_tracking_results_python.json",
            )
            self.assertEqual(
                paths.tracking_associations.name,
                "example_fastlio_bev_tracking_associations.json",
            )
            self.assertEqual(
                paths.tracked_output_bag.name,
                "example_fastlio_bev_tracked",
            )
            self.assertEqual(
                paths.detections_report.name,
                "example_fastlio_bev_detections.jsonl.pipeline_report.json",
            )
            paths.dataset_root.mkdir(parents=True)
            (paths.dataset_root / "bevfusion_calibration.json").write_text("{}")
            (paths.dataset_root / "conversion_report.json").write_text(
                json.dumps(
                    {
                        "status": "complete",
                        "input_bag": str(source),
                    }
                )
            )

            self.assertTrue(completed_dataset(paths))


class TestJsonValidation(unittest.TestCase):
    def test_validates_exporter_schema(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "detections.jsonl"
            record = {
                "timestamp": 0,
                "ground_truth": [],
                "detections": [
                    {
                        "object_id": "bevfusion_000000_000",
                        "object_class": "car",
                        "is_static": True,
                        "center_x": 1.0,
                        "center_y": 2.0,
                        "length": 4.0,
                        "width": 2.0,
                        "yaw_rad": 0.1,
                        "speed_mps": 0.0,
                        "route_name": None,
                    }
                ],
            }
            output.write_text(json.dumps(record) + "\n")

            self.assertEqual(validate_jsonl(output), (1, 1))

    def test_reuses_only_detections_bound_to_current_annotation_report(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            bag = root / "example_fastlio"
            bag.mkdir()
            source = bag / "example_fastlio_0.mcap"
            source.touch()
            sample_root = root / "sample"
            (sample_root / "bevfusion/model_root").mkdir(parents=True)
            (sample_root / "ros2/bevfusion_bag_converter").mkdir(parents=True)
            options = argparse.Namespace(
                bag=str(source),
                sample_root=str(sample_root),
                dataset=None,
                output_bag=None,
                detections_json=None,
                tracking_json=None,
                tracker_script=None,
                triton_log=None,
            )
            paths = make_pipeline_paths(options)
            paths.output_bag.mkdir()
            annotation_report = (
                paths.output_bag / "bevfusion_annotation_report.json"
            )
            annotation_report.write_text('{"status":"complete"}')
            paths.detections_json.write_text(
                '{"timestamp":0,"ground_truth":[],"detections":[]}\n'
            )

            import hashlib

            annotation_sha = hashlib.sha256(
                annotation_report.read_bytes()
            ).hexdigest()
            detection_sha = hashlib.sha256(
                paths.detections_json.read_bytes()
            ).hexdigest()
            paths.detections_report.write_text(
                json.dumps(
                    {
                        "status": "complete",
                        "output_bag": str(paths.output_bag),
                        "annotation_report": str(annotation_report),
                        "annotation_report_sha256": annotation_sha,
                        "detections_json": str(paths.detections_json),
                        "detections_sha256": detection_sha,
                        "frames": 1,
                        "detection_rectangles": 0,
                        "ego_detection_filter": {
                            **_ego_filter_provenance(),
                            "frames": 1,
                            "input_detection_rectangles": 0,
                            "output_detection_rectangles": 0,
                            "removed_ego_detections": 0,
                            "frames_with_removals": 0,
                        },
                        "pedestrian_vehicle_overlap_filter": {
                            **_detection_filter_provenance(),
                            "frames": 1,
                            "input_detection_rectangles": 0,
                            "output_detection_rectangles": 0,
                            "removed_pedestrians": 0,
                            "frames_with_removals": 0,
                        },
                    }
                )
            )
            self.assertTrue(completed_detections(paths))

            annotation_report.write_text('{"status":"changed"}')
            self.assertFalse(completed_detections(paths))

    def test_validates_tracker_schema_and_contiguous_dynamic_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "tracking.json"
            frames = []
            for timestamp in range(2):
                frames.append(
                    {
                        "frame_index": timestamp + 1,
                        "timestamp": timestamp,
                        "objects": [
                            {
                                "track_id": "track_000001",
                                "class": "car",
                                "is_static": False,
                                "translation": [float(timestamp), 2.0],
                                "size": [4.0, 2.0],
                                "yaw_rad": 0.1,
                                "velocity": [1.0, 0.0],
                                "speed_mps": 1.0,
                                "angular_velocity_radps": 0.0,
                            }
                        ],
                    }
                )
            output.write_text(
                json.dumps(
                    {
                        "metadata": {
                            "schema_version": "1.0",
                            "format": "BEV multi-object tracking",
                            "coordinate_system": "BEV Cartesian",
                            "sample_period_s": 0.1,
                            "number_of_frames": 2,
                            "number_of_tracks": 1,
                        },
                        "frames": frames,
                    }
                )
            )

            self.assertEqual(validate_tracking_json(output), (2, 1, 2))

    def test_accepts_sparse_static_track_and_rejects_sparse_dynamic_track(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "tracking.json"
            tracked_object = {
                "track_id": "track_000001",
                "class": "car",
                "is_static": True,
                "translation": [1.0, 2.0],
                "size": [4.0, 2.0],
                "yaw_rad": 0.1,
                "velocity": [0.0, 0.0],
                "speed_mps": 0.0,
                "angular_velocity_radps": 0.0,
            }
            document = {
                "metadata": {
                    "schema_version": "1.0",
                    "format": "BEV multi-object tracking",
                    "coordinate_system": "BEV Cartesian",
                    "sample_period_s": 0.1,
                    "number_of_frames": 3,
                    "number_of_tracks": 1,
                },
                "frames": [
                    {
                        "frame_index": index + 1,
                        "timestamp": index,
                        "objects": [tracked_object] if index != 1 else [],
                    }
                    for index in range(3)
                ],
            }
            output.write_text(json.dumps(document))
            self.assertEqual(validate_tracking_json(output), (3, 1, 2))

            tracked_object["is_static"] = False
            output.write_text(json.dumps(document))
            with self.assertRaisesRegex(
                ValueError, "non-contiguous dynamic track"
            ):
                validate_tracking_json(output)


if __name__ == "__main__":
    unittest.main()
