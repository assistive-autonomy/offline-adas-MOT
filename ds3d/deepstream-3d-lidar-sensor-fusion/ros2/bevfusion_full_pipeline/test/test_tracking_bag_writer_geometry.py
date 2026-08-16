import math
import unittest

import numpy as np
from visualization_msgs.msg import Marker

from bevfusion_full_pipeline import tracking_bag_writer as writer


def rotation_z(angle):
    cosine = math.cos(angle)
    sine = math.sin(angle)
    return np.asarray(
        ((cosine, -sine, 0.0), (sine, cosine, 0.0), (0.0, 0.0, 1.0)),
        dtype=np.float64,
    )


def tracked_object(track_id, size, yaw=0.0):
    return {
        "track_id": track_id,
        "class": "car",
        "translation": [1.0, 2.0],
        "size": list(size),
        "yaw_rad": yaw,
        "speed_mps": 0.0,
    }


def frame(index, objects):
    return {"frame_index": index + 1, "objects": list(objects)}


class TestTrackingBagWriterGeometry(unittest.TestCase):
    def test_half_turn_yaw_keeps_the_same_tilted_cuboid(self):
        up = np.asarray((0.08, -0.12, 0.9895), dtype=np.float64)
        up /= np.linalg.norm(up)
        detector_yaw = math.radians(5.0)
        tracker_yaw = math.radians(-175.0)

        detector = writer._rotation_from_planar_yaw_and_up(detector_yaw, up)
        lifted = writer._rotation_from_planar_yaw_and_up(tracker_yaw, up)

        np.testing.assert_allclose(lifted[:, 2], detector[:, 2], atol=1e-12)
        np.testing.assert_allclose(
            lifted,
            detector @ rotation_z(math.pi),
            atol=1e-12,
        )
        self.assertAlmostEqual(
            math.atan2(lifted[1, 0], lifted[0, 0]),
            tracker_yaw,
            places=12,
        )

    def test_vertical_state_is_invariant_to_box_axis_half_turn(self):
        up = np.asarray((0.04, 0.07, 0.9967), dtype=np.float64)
        up /= np.linalg.norm(up)
        rotation = writer._rotation_from_planar_yaw_and_up(0.4, up)

        states = []
        for matrix in (rotation, rotation @ rotation_z(math.pi)):
            cube = Marker()
            cube.id = 6
            cube.pose.position.z = 1.25
            cube.scale.x = 4.0
            cube.scale.y = 2.0
            cube.scale.z = 1.8
            quaternion = writer._matrix_to_quaternion(matrix)
            (
                cube.pose.orientation.x,
                cube.pose.orientation.y,
                cube.pose.orientation.z,
                cube.pose.orientation.w,
            ) = quaternion
            states.append(writer._vertical_state(cube))

        np.testing.assert_allclose(
            states[0].up_vector,
            states[1].up_vector,
            atol=1e-12,
        )

    def test_dimensions_are_averaged_once_per_track(self):
        track_id = "track_000001"
        tracking_frames = [
            frame(0, [tracked_object(track_id, (4.0, 2.0))]),
            frame(1, [tracked_object(track_id, (6.0, 4.0))]),
        ]
        vertical_by_frame = [
            {track_id: writer.VerticalState(1.0, 1.0, (0.0, 0.0, 1.0))},
            {track_id: writer.VerticalState(3.0, 3.0, (0.0, 0.0, 1.0))},
        ]

        dimensions = writer._average_track_dimensions(
            tracking_frames,
            vertical_by_frame,
        )

        self.assertEqual(
            dimensions[track_id],
            writer.TrackDimensions(5.0, 3.0, 2.0),
        )

        messages = []
        for index in range(2):
            detection_frame = writer.DetectionFrame(
                record_ns=index,
                header_ns=index,
                frame_id="map",
                cuboids=(),
            )
            messages.append(
                writer._make_tracking_message(
                    detection_frame,
                    tracking_frames[index]["objects"],
                    vertical_by_frame[index],
                    dimensions,
                )
            )

        cubes = [
            next(marker for marker in message.markers if marker.type == Marker.CUBE)
            for message in messages
        ]
        for cube in cubes:
            self.assertEqual((cube.scale.x, cube.scale.y, cube.scale.z), (5.0, 3.0, 2.0))
        self.assertEqual([cube.pose.position.z for cube in cubes], [1.0, 3.0])

        wires = [
            next(
                marker
                for marker in message.markers
                if marker.type == Marker.LINE_LIST
            )
            for message in messages
        ]
        for wire in wires:
            self.assertEqual(
                (
                    max(point.x for point in wire.points)
                    - min(point.x for point in wire.points),
                    max(point.y for point in wire.points)
                    - min(point.y for point in wire.points),
                    max(point.z for point in wire.points)
                    - min(point.z for point in wire.points),
                ),
                (5.0, 3.0, 2.0),
            )

    def test_invalid_dimension_sample_is_rejected(self):
        track_id = "track_000001"
        tracking_frames = [frame(0, [tracked_object(track_id, (math.nan, 2.0))])]
        vertical_by_frame = [
            {track_id: writer.VerticalState(0.0, 1.0, (0.0, 0.0, 1.0))}
        ]
        with self.assertRaisesRegex(ValueError, "invalid 3D dimensions"):
            writer._average_track_dimensions(tracking_frames, vertical_by_frame)


if __name__ == "__main__":
    unittest.main()
