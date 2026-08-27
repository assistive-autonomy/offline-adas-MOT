import math
import unittest

from bevfusion_bag_converter.detection_exporter_node import marker_array_to_record
from visualization_msgs.msg import Marker, MarkerArray


def _make_marker_array(
    *,
    yaw: float,
    scale_x: float,
    scale_y: float,
    speed: float,
) -> MarkerArray:
    result = MarkerArray()

    cube = Marker()
    cube.ns = "bevfusion/car/fill"
    cube.id = 6
    cube.type = Marker.CUBE
    cube.action = Marker.ADD
    cube.pose.position.x = 12.5
    cube.pose.position.y = -4.0
    cube.pose.orientation.z = math.sin(yaw / 2.0)
    cube.pose.orientation.w = math.cos(yaw / 2.0)
    cube.scale.x = scale_x
    cube.scale.y = scale_y
    cube.scale.z = 1.7
    result.markers.append(cube)

    wire = Marker()
    wire.ns = "bevfusion/car/box"
    wire.id = 7
    wire.type = Marker.LINE_LIST
    wire.action = Marker.ADD
    result.markers.append(wire)

    label = Marker()
    label.ns = "bevfusion/car/label"
    label.id = 8
    label.type = Marker.TEXT_VIEW_FACING
    label.action = Marker.ADD
    label.text = f"car 0.91 v={speed:.1f}m/s (+0.0,+0.0)"
    result.markers.append(label)
    return result


class TestDetectionExporter(unittest.TestCase):
    def test_preserves_long_local_x_axis(self):
        message = _make_marker_array(
            yaw=0.25,
            scale_x=4.8,
            scale_y=2.0,
            speed=0.0,
        )
        record = marker_array_to_record(message, 17, 0.05)

        self.assertEqual(record["timestamp"], 17)
        self.assertEqual(record["ground_truth"], [])
        self.assertEqual(len(record["detections"]), 1)
        detection = record["detections"][0]
        self.assertEqual(detection["object_id"], "bevfusion_000017_000")
        self.assertEqual(detection["object_class"], "car")
        self.assertTrue(detection["is_static"])
        self.assertAlmostEqual(detection["center_x"], 12.5)
        self.assertAlmostEqual(detection["center_y"], -4.0)
        self.assertAlmostEqual(detection["length"], 4.8)
        self.assertAlmostEqual(detection["width"], 2.0)
        self.assertAlmostEqual(detection["yaw_rad"], 0.25)
        self.assertEqual(detection["speed_mps"], 0.0)
        self.assertIsNone(detection["route_name"])

    def test_rotates_when_local_y_is_the_long_axis(self):
        message = _make_marker_array(
            yaw=2.8,
            scale_x=1.9,
            scale_y=4.5,
            speed=1.2,
        )
        detection = marker_array_to_record(message, 0, 0.05)["detections"][0]

        self.assertFalse(detection["is_static"])
        self.assertAlmostEqual(detection["length"], 4.5)
        self.assertAlmostEqual(detection["width"], 1.9)
        expected = (2.8 + math.pi / 2.0 + math.pi) % (2.0 * math.pi) - math.pi
        self.assertAlmostEqual(detection["yaw_rad"], expected)
        self.assertAlmostEqual(detection["speed_mps"], 1.2)

    def test_rejects_cube_without_machine_readable_speed_label(self):
        message = _make_marker_array(
            yaw=0.0,
            scale_x=4.0,
            scale_y=2.0,
            speed=0.0,
        )
        message.markers.pop()

        with self.assertRaisesRegex(ValueError, "no parseable speed labels"):
            marker_array_to_record(message, 0, 0.05)


if __name__ == "__main__":
    unittest.main()
