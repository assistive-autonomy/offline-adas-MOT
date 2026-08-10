import json
import math
from pathlib import Path
import tempfile
import unittest

from bevfusion_pipeline_runner.filter_detection_overlaps import (
    VEHICLE_CLASSES,
    filter_detection_file,
    filter_record,
)


def detection(
    object_id,
    object_class,
    center_x=0.0,
    center_y=0.0,
    length=1.0,
    width=1.0,
    yaw_rad=0.0,
):
    return {
        "object_id": object_id,
        "object_class": object_class,
        "is_static": False,
        "center_x": center_x,
        "center_y": center_y,
        "length": length,
        "width": width,
        "yaw_rad": yaw_rad,
        "speed_mps": 0.0,
        "route_name": None,
    }


def frame(*detections, timestamp=0):
    return {
        "timestamp": timestamp,
        "ground_truth": [],
        "detections": list(detections),
    }


class TestDetectionOverlapFilter(unittest.TestCase):
    def test_contained_pedestrian_is_removed_for_each_vehicle_class(self):
        for vehicle_class in sorted(VEHICLE_CLASSES):
            with self.subTest(vehicle_class=vehicle_class):
                pedestrian = detection(
                    "ped", "pedestrian", length=0.8, width=0.7
                )
                vehicle = detection(
                    "vehicle", vehicle_class, length=4.0, width=2.0
                )

                filtered, removed = filter_record(frame(pedestrian, vehicle))

                self.assertEqual(removed, 1)
                self.assertEqual(filtered["detections"], [vehicle])

    def test_partial_rotated_overlap_is_removed_but_edge_contact_is_not(self):
        vehicle = detection("car", "car", length=4.0, width=2.0)
        crossing = detection(
            "crossing",
            "pedestrian",
            center_x=2.25,
            length=1.0,
            width=0.5,
            yaw_rad=math.pi / 4.0,
        )
        touching = detection(
            "touching",
            "pedestrian",
            center_x=2.5,
            length=1.0,
            width=0.5,
        )

        filtered, removed = filter_record(frame(crossing, touching, vehicle))

        self.assertEqual(removed, 1)
        self.assertEqual(filtered["detections"], [touching, vehicle])

    def test_nonvehicle_overlap_does_not_remove_pedestrian(self):
        for other_class in ("pedestrian", "barrier", "traffic_cone"):
            with self.subTest(other_class=other_class):
                pedestrian = detection("ped", "pedestrian")
                other = detection(
                    "other", other_class, length=4.0, width=2.0
                )

                filtered, removed = filter_record(frame(pedestrian, other))

                self.assertEqual(removed, 0)
                self.assertEqual(filtered["detections"], [pedestrian, other])

    def test_only_pedestrians_are_removed_and_order_is_unchanged(self):
        first_vehicle = detection("car", "car", length=4.0, width=2.0)
        pedestrian = detection("ped", "pedestrian")
        second_vehicle = detection(
            "bike", "bicycle", length=2.0, width=1.0
        )

        filtered, removed = filter_record(
            frame(first_vehicle, pedestrian, second_vehicle)
        )

        self.assertEqual(removed, 1)
        self.assertEqual(filtered["detections"], [first_vehicle, second_vehicle])

    def test_file_filter_is_atomic_preserves_frames_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "detections.jsonl"
            records = [
                frame(
                    detection("ped", "pedestrian"),
                    detection("car", "car", length=4.0, width=2.0),
                ),
                frame(detection("cone", "traffic_cone"), timestamp=1),
                frame(timestamp=2),
            ]
            path.write_text(
                "".join(
                    json.dumps(record, separators=(",", ":")) + "\n"
                    for record in records
                ),
                encoding="utf-8",
            )

            first = filter_detection_file(path)
            filtered_bytes = path.read_bytes()
            second = filter_detection_file(path)

            self.assertEqual(first.frames, 3)
            self.assertEqual(first.input_detections, 3)
            self.assertEqual(first.output_detections, 2)
            self.assertEqual(first.removed_pedestrians, 1)
            self.assertEqual(first.frames_with_removals, 1)
            self.assertEqual(second.removed_pedestrians, 0)
            self.assertEqual(second.input_detections, 2)
            self.assertEqual(second.output_detections, 2)
            self.assertEqual(path.read_bytes(), filtered_bytes)
            self.assertEqual(
                [
                    json.loads(line)["timestamp"]
                    for line in path.read_text().splitlines()
                ],
                [0, 1, 2],
            )

    def test_invalid_geometry_does_not_replace_input(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "detections.jsonl"
            record = frame(
                detection("ped", "pedestrian", length=float("nan")),
                detection("car", "car", length=4.0, width=2.0),
            )
            original = json.dumps(record) + "\n"
            path.write_text(original, encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "non-finite length"):
                filter_detection_file(path)

            self.assertEqual(path.read_text(encoding="utf-8"), original)
