import unittest
from unittest.mock import patch

from visualization_msgs.msg import Marker

from bevfusion_full_pipeline import tracking_bag_writer


def detection(object_id, object_class="car"):
    return {
        "object_id": object_id,
        "object_class": object_class,
        "center_x": 0.0,
    }


def record(*detections, timestamp=0):
    return {
        "timestamp": timestamp,
        "ground_truth": [],
        "detections": list(detections),
    }


def cubes(*marker_ids):
    result = []
    for marker_id in marker_ids:
        marker = Marker()
        marker.id = marker_id
        result.append(marker)
    return result


class TestFilteredDetectionCuboids(unittest.TestCase):
    def test_filtered_subset_maps_to_original_cuboids(self):
        first = detection("first")
        removed = detection("removed", "pedestrian")
        last = detection("last", "bicycle")
        with patch.object(
            tracking_bag_writer,
            "_vertical_state",
            side_effect=lambda marker: marker.id,
        ):
            selected = tracking_bag_writer._filtered_detection_cuboids(
                record(first, removed, last),
                record(first, last),
                cubes(0, 3, 6),
                0,
            )

        self.assertEqual(selected, (0, 6))

    def test_empty_filtered_frame_is_valid(self):
        with patch.object(
            tracking_bag_writer,
            "_vertical_state",
            side_effect=lambda marker: marker.id,
        ):
            selected = tracking_bag_writer._filtered_detection_cuboids(
                record(detection("removed", "pedestrian")),
                record(),
                cubes(0),
                4,
            )

        self.assertEqual(selected, ())

    def test_nonexact_or_reordered_subset_is_rejected(self):
        invalid_subsets = [
            record(detection("last"), detection("first")),
            record(detection("first", "truck")),
            record(detection("unknown")),
            record(detection("first"), timestamp=1),
        ]
        source = record(detection("first"), detection("last"))
        with patch.object(
            tracking_bag_writer,
            "_vertical_state",
            side_effect=lambda marker: marker.id,
        ):
            for filtered in invalid_subsets:
                with self.subTest(filtered=filtered):
                    with self.assertRaises(ValueError):
                        tracking_bag_writer._filtered_detection_cuboids(
                            source,
                            filtered,
                            cubes(0, 3),
                            2,
                        )
