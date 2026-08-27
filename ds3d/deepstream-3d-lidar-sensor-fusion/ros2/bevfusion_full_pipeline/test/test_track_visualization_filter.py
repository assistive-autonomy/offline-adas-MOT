import unittest

from visualization_msgs.msg import Marker, MarkerArray

from bevfusion_full_pipeline.track_visualization_filter import (
    DelayedMarkerQueue,
    filter_track_markers,
    marker_ids_for_track,
)


def _marker(marker_id: int, namespace: str, action: int = Marker.ADD) -> Marker:
    marker = Marker()
    marker.id = marker_id
    marker.ns = namespace
    marker.action = action
    return marker


class TestTrackVisualizationFilter(unittest.TestCase):
    def test_delayed_queue_releases_complete_marker_frames_on_time(self):
        first = MarkerArray(markers=[_marker(1, "first")])
        second = MarkerArray(markers=[_marker(2, "second")])
        queue = DelayedMarkerQueue(50.0)
        queue.append(first, 1_000_000_000)
        queue.append(second, 1_010_000_000)

        self.assertEqual(queue.pop_ready(1_049_999_999), [])
        self.assertEqual(queue.pop_ready(1_050_000_000), [first])
        self.assertEqual(queue.pop_ready(1_059_999_999), [])
        self.assertEqual(queue.pop_ready(1_060_000_000), [second])

    def test_delayed_queue_rejects_invalid_delay(self):
        for invalid in (-1.0, float("nan"), float("inf")):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    DelayedMarkerQueue(invalid)

    def test_marker_ids_are_deterministic(self):
        self.assertEqual(marker_ids_for_track(18), frozenset((51, 52, 53)))

    def test_filter_removes_fill_box_and_label_only_for_selected_track(self):
        clear = _marker(0, "", Marker.DELETEALL)
        ego_markers = (
            _marker(51, "bevfusion_tracking/car/fill"),
            _marker(52, "bevfusion_tracking/car/box"),
            _marker(53, "bevfusion_tracking/car/label"),
        )
        other_track = _marker(54, "bevfusion_tracking/car/fill")
        unrelated = _marker(51, "another_marker_source")
        message = MarkerArray(
            markers=[clear, *ego_markers, other_track, unrelated]
        )

        filtered = filter_track_markers(message, 18)

        self.assertEqual(
            [(marker.ns, marker.id, marker.action) for marker in filtered.markers],
            [
                ("", 0, Marker.DELETEALL),
                ("bevfusion_tracking/car/fill", 54, Marker.ADD),
                ("another_marker_source", 51, Marker.ADD),
            ],
        )

    def test_zero_relays_every_marker(self):
        message = MarkerArray(
            markers=[_marker(0, "", Marker.DELETEALL), _marker(0, "track/fill")]
        )

        filtered = filter_track_markers(message, 0)

        self.assertEqual(filtered.markers, message.markers)
        self.assertIsNot(filtered, message)

    def test_track_numbers_must_be_positive(self):
        with self.assertRaises(ValueError):
            marker_ids_for_track(0)


if __name__ == "__main__":
    unittest.main()
