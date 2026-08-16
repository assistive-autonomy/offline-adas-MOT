import json
from pathlib import Path
import tempfile
import unittest

from bevfusion_pipeline_runner import pipeline


def write_json(path, value):
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


class TestPipelineDetectionCache(unittest.TestCase):
    def test_requires_both_current_filters_and_a_consistent_count_chain(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output_bag = root / "bev"
            output_bag.mkdir()
            annotation = output_bag / "bevfusion_annotation_report.json"
            write_json(annotation, {"status": "complete"})
            detections = root / "detections.jsonl"
            write_json(
                detections,
                {
                    "timestamp": 0,
                    "ground_truth": [],
                    "detections": [
                        {
                            "object_id": "bevfusion_000000_002",
                            "object_class": "car",
                            "is_static": False,
                            "center_x": 3.0,
                            "center_y": 1.0,
                            "length": 4.0,
                            "width": 2.0,
                            "yaw_rad": 0.0,
                            "speed_mps": 0.0,
                            "route_name": None,
                        }
                    ],
                },
            )
            report_path = root / "detections.jsonl.pipeline_report.json"
            paths = pipeline.PipelinePaths(
                input_bag=root / "input.mcap",
                bag_name="input",
                sample_root=root,
                dataset_root=root / "dataset",
                output_bag=output_bag,
                detections_json=detections,
                detections_report=report_path,
                tracking_json=root / "tracking.json",
                tracking_associations=root / "associations.json",
                tracking_report=root / "tracking_report.json",
                tracked_output_bag=root / "tracked",
                tracker_script=root / "tracker.py",
                triton_log=root / "triton.log",
            )
            ego_report = {
                **pipeline._ego_filter_provenance(),
                "frames": 1,
                "input_detection_rectangles": 3,
                "output_detection_rectangles": 2,
                "removed_ego_detections": 1,
                "frames_with_removals": 1,
            }
            overlap_report = {
                **pipeline._detection_filter_provenance(),
                "frames": 1,
                "input_detection_rectangles": 2,
                "output_detection_rectangles": 1,
                "removed_pedestrians": 1,
                "frames_with_removals": 1,
            }
            report = {
                "status": "complete",
                "output_bag": str(output_bag),
                "annotation_report": str(annotation),
                "annotation_report_sha256": pipeline._sha256(annotation),
                "detections_json": str(detections),
                "detections_sha256": pipeline._sha256(detections),
                "frames": 1,
                "detection_rectangles": 1,
                "ego_detection_filter": ego_report,
                "pedestrian_vehicle_overlap_filter": overlap_report,
            }
            write_json(report_path, report)
            self.assertTrue(pipeline.completed_detections(paths))

            stale = dict(report)
            stale.pop("ego_detection_filter")
            write_json(report_path, stale)
            self.assertFalse(pipeline.completed_detections(paths))

            inconsistent = dict(report)
            inconsistent["ego_detection_filter"] = dict(ego_report)
            inconsistent["ego_detection_filter"]["output_detection_rectangles"] = 3
            write_json(report_path, inconsistent)
            self.assertFalse(pipeline.completed_detections(paths))


if __name__ == "__main__":
    unittest.main()
