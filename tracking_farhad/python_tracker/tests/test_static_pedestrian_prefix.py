"""Regression tests for retroactive pedestrian removal by late overlap."""

from copy import deepcopy
import unittest

from tracking_farhad.tracker import clear_static_overlap


def box(frame, x=0.0, *, static=True, name="pedestrian", source_frame=None):
    return {
        "center_x": x,
        "center_y": 0.0,
        "length": 0.8,
        "width": 0.8,
        "yaw_rad": 0.0,
        "object_class": name,
        "is_static": int(static),
        "v": 0.0,
        "speed_mps": 0.0,
        "omega": 0.0,
        "_source_frame_index": frame if source_frame is None else source_frame,
        "_source_detection_index": 0 if static else 1,
    }


def static_track(count=6, name="pedestrian"):
    return [box(frame, name=name) for frame in range(count)]


def moving_track(positions):
    return [box(frame, x, static=False) if x is not None else None
            for frame, x in enumerate(positions)]


def frames(track):
    return [frame for frame, value in enumerate(track) if value is not None]


class StaticPedestrianPrefixTest(unittest.TestCase):
    def test_late_conflict_preserves_original_uncontested_prefix(self):
        stationary = static_track()
        moving = moving_track([3, 3, 3, 0, 0, 0])
        result = clear_static_overlap([stationary, moving], threshold=0.25)
        self.assertEqual(len(result), 2)
        self.assertEqual(frames(result[0]), [0, 1, 2])
        self.assertEqual(result[0][:3], stationary[:3])
        self.assertEqual(result[1], moving)

    def test_immediate_conflict_still_removes_static_track(self):
        moving = moving_track([0, 0, 0, 0, 0, 0])
        self.assertEqual(clear_static_overlap([static_track(), moving], threshold=0.25), [moving])

    def test_one_original_prefix_observation_does_not_confirm_track(self):
        moving = moving_track([3, 0, 0, 0, 0, 0])
        self.assertEqual(clear_static_overlap([static_track(), moving], threshold=0.25), [moving])

    def test_interpolated_prefix_rows_are_not_retained_or_counted(self):
        stationary = static_track()
        stationary[1]["_source_frame_index"] = 0
        moving = moving_track([3, 3, 3, 0, 0, 0])
        result = clear_static_overlap([stationary, moving], threshold=0.25)
        self.assertEqual(frames(result[0]), [0, 2])
        self.assertEqual(result[0][2]["_source_frame_index"], 2)
        stationary[2]["_source_frame_index"] = 0
        self.assertEqual(clear_static_overlap([stationary, moving], threshold=0.25), [moving])

    def test_even_small_overlap_with_other_dynamic_track_bounds_prefix(self):
        stationary = static_track()
        conflicting = moving_track([3, 3, 3, 3, 0, 0])
        # This only slightly intersects once, below cumulative suppression,
        # but still makes frame 2 contested and must bound the retained prefix.
        other = moving_track([3, 3, 0.79, 3, 3, 3])
        result = clear_static_overlap([stationary, conflicting, other], threshold=0.25)
        self.assertEqual(frames(result[0]), [0, 1])

    def test_earlier_second_conflict_is_checked_after_first_culprit(self):
        stationary = static_track()
        later = moving_track([3, 3, 3, 3, 0, 0])
        earlier = moving_track([3, 3, 0, 0, 3, 3])
        result = clear_static_overlap([stationary, later, earlier], threshold=0.25)
        self.assertEqual(frames(result[0]), [0, 1])

    def test_static_vehicle_keeps_existing_whole_track_removal(self):
        moving = moving_track([3, 3, 3, 0, 0, 0])
        self.assertEqual(clear_static_overlap([static_track(name="car"), moving], threshold=0.25), [moving])

    def test_no_suppression_leaves_track_unchanged_including_interpolation(self):
        stationary = static_track()
        stationary[1]["_source_frame_index"] = 0
        original = deepcopy(stationary)
        moving = moving_track([3, 3, 3, 3, 3, 3])
        self.assertEqual(clear_static_overlap([stationary, moving], threshold=0.25), [original, moving])


if __name__ == "__main__":
    unittest.main()
