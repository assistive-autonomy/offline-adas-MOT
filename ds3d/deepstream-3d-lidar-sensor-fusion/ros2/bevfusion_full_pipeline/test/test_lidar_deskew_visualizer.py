import math
import unittest

import numpy as np
from sensor_msgs.msg import PointCloud2, PointField

from bevfusion_full_pipeline.lidar_deskew_visualizer import (
    PoseTrajectory,
    deskew_pointcloud,
)


def _cloud(offsets_ns, points):
    dtype = np.dtype(
        {
            "names": ("x", "y", "z", "intensity", "time_stamp"),
            "formats": ("<f4", "<f4", "<f4", "u1", "<u4"),
            "offsets": (0, 4, 8, 12, 16),
            "itemsize": 20,
        }
    )
    records = np.zeros(len(points), dtype=dtype)
    records["x"] = np.asarray(points)[:, 0]
    records["y"] = np.asarray(points)[:, 1]
    records["z"] = np.asarray(points)[:, 2]
    records["intensity"] = np.arange(len(points), dtype=np.uint8) + 17
    records["time_stamp"] = offsets_ns

    message = PointCloud2()
    message.header.frame_id = "lidar_top"
    message.header.stamp.sec = 1
    message.height = 1
    message.width = len(points)
    message.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(name="intensity", offset=12, datatype=PointField.UINT8, count=1),
        PointField(
            name="time_stamp", offset=16, datatype=PointField.UINT32, count=1
        ),
    ]
    message.is_bigendian = False
    message.point_step = dtype.itemsize
    message.row_step = len(points) * dtype.itemsize
    message.data = records.tobytes()
    message.is_dense = True
    return message, records


def _xyz(message):
    fields = {field.name: field for field in message.fields}
    count = int(message.width) * int(message.height)
    return np.column_stack(
        [
            np.ndarray(
                (count,),
                dtype="<f4",
                buffer=message.data,
                offset=fields[name].offset,
                strides=(message.point_step,),
            )
            for name in ("x", "y", "z")
        ]
    )


class TestLidarDeskewVisualizer(unittest.TestCase):
    def test_uses_each_points_acquisition_time_and_preserves_other_fields(self):
        message, source = _cloud(
            np.asarray((0, 50_000_000, 100_000_000), dtype=np.uint32),
            ((1.0, 0.0, 0.0),) * 3,
        )
        half_angle = math.pi / 4.0
        trajectory = PoseTrajectory(
            stamps_ns=np.asarray((1_000_000_000, 1_100_000_000), dtype=np.int64),
            translations=np.zeros((2, 3), dtype=np.float64),
            quaternions_xyzw=np.asarray(
                (
                    (0.0, 0.0, 0.0, 1.0),
                    (0.0, 0.0, math.sin(half_angle), math.cos(half_angle)),
                ),
                dtype=np.float64,
            ),
        )

        output, omitted = deskew_pointcloud(message, np.eye(4), trajectory)

        self.assertEqual(omitted, 0)
        self.assertIsNotNone(output)
        self.assertEqual(output.header.frame_id, "map")
        self.assertEqual(output.header.stamp.sec, 1)
        self.assertEqual(output.header.stamp.nanosec, 100_000_000)
        np.testing.assert_allclose(
            _xyz(output),
            (
                (1.0, 0.0, 0.0),
                (math.sqrt(0.5), math.sqrt(0.5), 0.0),
                (0.0, 1.0, 0.0),
            ),
            atol=1e-6,
        )
        output_records = np.frombuffer(output.data, dtype=source.dtype)
        np.testing.assert_array_equal(
            output_records["intensity"], source["intensity"]
        )
        np.testing.assert_array_equal(
            output_records["time_stamp"], source["time_stamp"]
        )

    def test_omits_only_points_outside_the_pose_trajectory(self):
        message, source = _cloud(
            np.asarray((0, 100_000_000), dtype=np.uint32),
            ((0.0, 0.0, 0.0), (2.0, 0.0, 0.0)),
        )
        trajectory = PoseTrajectory(
            stamps_ns=np.asarray((1_050_000_000, 1_100_000_000), dtype=np.int64),
            translations=np.asarray(((0.5, 0.0, 0.0), (1.0, 0.0, 0.0))),
            quaternions_xyzw=np.asarray(
                ((0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0))
            ),
        )

        output, omitted = deskew_pointcloud(message, np.eye(4), trajectory)

        self.assertEqual(omitted, 1)
        self.assertIsNotNone(output)
        self.assertEqual(output.height, 1)
        self.assertEqual(output.width, 1)
        np.testing.assert_allclose(_xyz(output), ((3.0, 0.0, 0.0),), atol=1e-6)
        output_records = np.frombuffer(output.data, dtype=source.dtype)
        self.assertEqual(
            int(output_records["intensity"][0]), int(source["intensity"][1])
        )
        self.assertEqual(
            int(output_records["time_stamp"][0]), int(source["time_stamp"][1])
        )
