import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from visualization_msgs.msg import Marker

from bevfusion_bag_converter.filter_ego_detection import (
    _select_ego_index,
    filter_detection_file,
)


def rotation_z(angle):
    cosine = math.cos(angle)
    sine = math.sin(angle)
    return np.asarray(
        ((cosine, -sine, 0.0), (sine, cosine, 0.0), (0.0, 0.0, 1.0)),
        dtype=np.float64,
    )


def transform(yaw=0.0, translation=(0.0, 0.0, 0.0)):
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = rotation_z(yaw)
    result[:3, 3] = translation
    return result


def cube_from_bev(index, center, size, yaw, map_from_bev):
    marker = Marker()
    marker.id = index * 3
    marker.type = Marker.CUBE
    marker.action = Marker.ADD
    marker.ns = "bevfusion/car/fill"
    center_map = map_from_bev @ np.asarray((*center, 1.0), dtype=np.float64)
    marker.pose.position.x = float(center_map[0])
    marker.pose.position.y = float(center_map[1])
    marker.pose.position.z = float(center_map[2])
    map_rotation = map_from_bev[:3, :3] @ rotation_z(yaw)
    map_yaw = math.atan2(map_rotation[1, 0], map_rotation[0, 0])
    marker.pose.orientation.z = math.sin(map_yaw / 2.0)
    marker.pose.orientation.w = math.cos(map_yaw / 2.0)
    marker.scale.x, marker.scale.y, marker.scale.z = size
    return marker


class TestEgoDetectionSelector(unittest.TestCase):
    def test_uses_bev_origin_instead_of_global_map_origin(self):
        map_from_bev = transform(0.7, (100.0, -50.0, 2.0))
        ego = cube_from_bev(
            0,
            (0.1, -0.2, -1.0),
            (4.5, 2.0, 1.8),
            0.3,
            map_from_bev,
        )
        other = cube_from_bev(
            1,
            (5.5, 0.0, -1.0),
            (4.5, 2.0, 1.8),
            0.0,
            map_from_bev,
        )

        self.assertEqual(_select_ego_index([ego, other], map_from_bev), 0)

    def test_preserves_frame_when_no_box_contains_origin(self):
        map_from_bev = transform()
        boxes = [
            cube_from_bev(
                0,
                (5.2, 0.0, -1.0),
                (4.0, 2.0, 2.0),
                0.0,
                map_from_bev,
            ),
            cube_from_bev(
                1,
                (0.0, 4.0, -1.0),
                (1.0, 1.0, 1.8),
                0.0,
                map_from_bev,
            ),
        ]

        self.assertIsNone(_select_ego_index(boxes, map_from_bev))

    def test_rotated_containment_and_nearest_3d_tie_break(self):
        map_from_bev = transform()
        first = cube_from_bev(
            0,
            (0.0, 0.0, -1.2),
            (4.0, 2.0, 1.8),
            math.pi / 4.0,
            map_from_bev,
        )
        nearer = cube_from_bev(
            1,
            (0.0, 0.0, -0.9),
            (4.0, 2.0, 1.8),
            -math.pi / 4.0,
            map_from_bev,
        )

        self.assertEqual(_select_ego_index([first, nearer], map_from_bev), 1)
        self.assertEqual(_select_ego_index([nearer, nearer], map_from_bev), 0)

    def test_json_filter_is_atomic_and_preserves_retained_records(self):
        records = [
            {
                "timestamp": 0,
                "ground_truth": [],
                "detections": [
                    {"object_id": "bevfusion_000000_000", "value": "ego"},
                    {"object_id": "bevfusion_000000_001", "value": "keep"},
                ],
            },
            {
                "timestamp": 1,
                "ground_truth": [],
                "detections": [
                    {"object_id": "bevfusion_000001_000", "value": "only"}
                ],
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bag = root / "bag"
            bag.mkdir()
            path = root / "detections.jsonl"
            path.write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )
            with patch(
                "bevfusion_bag_converter.filter_ego_detection._ego_selections_from_bag",
                return_value=[(0, 2), (None, 1)],
            ):
                stats = filter_detection_file(bag, path)

            filtered = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(filtered[0]["detections"], [records[0]["detections"][1]])
            self.assertEqual(filtered[1], records[1])
            self.assertEqual(stats.frames, 2)
            self.assertEqual(stats.input_detections, 3)
            self.assertEqual(stats.output_detections, 2)
            self.assertEqual(stats.removed_ego_detections, 1)

    def test_invalid_raw_order_does_not_replace_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bag = root / "bag"
            bag.mkdir()
            path = root / "detections.jsonl"
            original = json.dumps(
                {
                    "timestamp": 0,
                    "ground_truth": [],
                    "detections": [{"object_id": "already_filtered"}],
                }
            ) + "\n"
            path.write_text(original, encoding="utf-8")
            with patch(
                "bevfusion_bag_converter.filter_ego_detection._ego_selections_from_bag",
                return_value=[(0, 1)],
            ):
                with self.assertRaisesRegex(ValueError, "raw ordered"):
                    filter_detection_file(bag, path)
            self.assertEqual(path.read_text(encoding="utf-8"), original)


if __name__ == "__main__":
    unittest.main()
