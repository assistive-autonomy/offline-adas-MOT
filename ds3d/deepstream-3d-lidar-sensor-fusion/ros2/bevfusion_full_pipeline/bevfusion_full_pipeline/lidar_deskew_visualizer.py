"""Deskew the four recorded LiDAR scans for geometrically correct RViz display.

The source PointCloud2 messages contain a per-point ``time_stamp`` offset, but
RViz can apply only one TF transform to a complete message.  Transforming every
point with the matching FastLIO ``map -> body`` pose removes the motion smear
without modifying any record in the completed bag.
"""

from __future__ import annotations

from copy import copy, deepcopy
from dataclasses import dataclass
from functools import partial
import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import rclpy
from bevfusion_bag_converter.converter_node import TransformGraph, _normalise_frame
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.serialization import deserialize_message
from rosbag2_py import (
    ConverterOptions,
    SequentialReader,
    StorageFilter,
    StorageOptions,
)
from sensor_msgs.msg import PointCloud2, PointField
from tf2_msgs.msg import TFMessage


MAP_FRAME = "map"
BODY_FRAME = "body"
SCAN_OFFSET_LIMIT_NS = 200_000_000
LIDAR_TOPICS = (
    (
        "/sensor/lidar/top/points",
        "/sensor/lidar/top/points_deskewed_rviz",
        "lidar_top",
    ),
    (
        "/sensor/lidar/front/points",
        "/sensor/lidar/front/points_deskewed_rviz",
        "lidar_front",
    ),
    (
        "/sensor/lidar/left/points",
        "/sensor/lidar/left/points_deskewed_rviz",
        "lidar_left",
    ),
    (
        "/sensor/lidar/right/points",
        "/sensor/lidar/right/points_deskewed_rviz",
        "lidar_right",
    ),
)


def _stamp_ns(message: PointCloud2) -> int:
    return (
        int(message.header.stamp.sec) * 1_000_000_000
        + int(message.header.stamp.nanosec)
    )


def _set_stamp_ns(message: PointCloud2, stamp_ns: int) -> None:
    message.header.stamp.sec = int(stamp_ns // 1_000_000_000)
    message.header.stamp.nanosec = int(stamp_ns % 1_000_000_000)


def _resolve_bag(value: str) -> Path:
    bag = Path(value).expanduser().resolve()
    if bag.is_file() and bag.suffix.lower() == ".mcap":
        return bag
    if bag.is_dir() and (
        (bag / "metadata.yaml").is_file() or any(bag.glob("*.mcap"))
    ):
        return bag
    raise ValueError("bag must be an existing rosbag directory or MCAP file")


@dataclass(frozen=True)
class PoseTrajectory:
    """FastLIO poses sampled in nanoseconds, with continuous quaternions."""

    stamps_ns: np.ndarray
    translations: np.ndarray
    quaternions_xyzw: np.ndarray

    def __post_init__(self) -> None:
        stamps = np.asarray(self.stamps_ns)
        translations = np.asarray(self.translations)
        quaternions = np.asarray(self.quaternions_xyzw)
        if stamps.ndim != 1 or len(stamps) < 2:
            raise ValueError("FastLIO trajectory must contain at least two poses")
        if translations.shape != (len(stamps), 3):
            raise ValueError("FastLIO trajectory translations have an invalid shape")
        if quaternions.shape != (len(stamps), 4):
            raise ValueError("FastLIO trajectory quaternions have an invalid shape")
        if np.any(np.diff(stamps) <= 0):
            raise ValueError("FastLIO trajectory timestamps are not strictly increasing")
        if not np.isfinite(translations).all() or not np.isfinite(quaternions).all():
            raise ValueError("FastLIO trajectory contains non-finite values")

    @property
    def first_stamp_ns(self) -> int:
        return int(self.stamps_ns[0])

    @property
    def last_stamp_ns(self) -> int:
        return int(self.stamps_ns[-1])

    def transform_points(
        self,
        points_body: np.ndarray,
        acquisition_ns: np.ndarray,
    ) -> np.ndarray:
        """Transform body-frame points with an interpolated pose per point."""
        points = np.asarray(points_body, dtype=np.float32)
        stamps = np.asarray(acquisition_ns, dtype=np.int64)
        if points.shape != (len(stamps), 3):
            raise ValueError("point and acquisition-time arrays do not align")
        if len(stamps) == 0:
            return np.empty((0, 3), dtype=np.float32)
        if stamps.min() < self.stamps_ns[0] or stamps.max() > self.stamps_ns[-1]:
            raise ValueError("point acquisition time is outside the FastLIO trajectory")

        right = np.searchsorted(self.stamps_ns, stamps, side="right")
        before = np.minimum(right - 1, len(self.stamps_ns) - 1)
        after = np.minimum(right, len(self.stamps_ns) - 1)
        intervals = self.stamps_ns[after] - self.stamps_ns[before]
        fractions = np.zeros(len(stamps), dtype=np.float32)
        interpolated = intervals > 0
        fractions[interpolated] = (
            stamps[interpolated] - self.stamps_ns[before[interpolated]]
        ) / intervals[interpolated].astype(np.float32)

        # A scan normally intersects only one or two adjacent 10 Hz FastLIO
        # pose intervals.  Process those groups independently instead of
        # materializing two 4-vectors and several cross products per point.
        # This keeps four-cloud playback comfortably ahead of real time.
        output = np.empty_like(points)
        interval_keys = before * len(self.stamps_ns) + after
        for key in np.unique(interval_keys):
            selected = np.flatnonzero(interval_keys == key)
            first_index = int(before[selected[0]])
            second_index = int(after[selected[0]])
            fraction = fractions[selected]

            first_q = self.quaternions_xyzw[first_index].astype(np.float32)
            second_q = self.quaternions_xyzw[second_index].astype(np.float32)
            dot = float(first_q @ second_q)
            if dot < 0.0:
                second_q = -second_q
                dot = -dot
            dot = float(np.clip(dot, -1.0, 1.0))
            if dot > 0.9995:
                qx = first_q[0] + fraction * (second_q[0] - first_q[0])
                qy = first_q[1] + fraction * (second_q[1] - first_q[1])
                qz = first_q[2] + fraction * (second_q[2] - first_q[2])
                qw = first_q[3] + fraction * (second_q[3] - first_q[3])
            else:
                angle = math.acos(dot)
                sine = math.sin(angle)
                first_weight = np.sin((1.0 - fraction) * angle) / sine
                second_weight = np.sin(fraction * angle) / sine
                qx = first_weight * first_q[0] + second_weight * second_q[0]
                qy = first_weight * first_q[1] + second_weight * second_q[1]
                qz = first_weight * first_q[2] + second_weight * second_q[2]
                qw = first_weight * first_q[3] + second_weight * second_q[3]
            inverse_norm = 1.0 / np.sqrt(
                qx * qx + qy * qy + qz * qz + qw * qw
            )
            qx *= inverse_norm
            qy *= inverse_norm
            qz *= inverse_norm
            qw *= inverse_norm

            local = points[selected]
            x = local[:, 0]
            y = local[:, 1]
            z = local[:, 2]
            tx = 2.0 * (qy * z - qz * y)
            ty = 2.0 * (qz * x - qx * z)
            tz = 2.0 * (qx * y - qy * x)
            rotated_x = x + qw * tx + qy * tz - qz * ty
            rotated_y = y + qw * ty + qz * tx - qx * tz
            rotated_z = z + qw * tz + qx * ty - qy * tx

            first_t = self.translations[first_index].astype(np.float32)
            delta_t = (
                self.translations[second_index] - self.translations[first_index]
            ).astype(np.float32)
            output[selected, 0] = rotated_x + first_t[0] + fraction * delta_t[0]
            output[selected, 1] = rotated_y + first_t[1] + fraction * delta_t[1]
            output[selected, 2] = rotated_z + first_t[2] + fraction * delta_t[2]
        return output


def _load_geometry(bag: Path) -> Tuple[PoseTrajectory, TransformGraph]:
    """Read the complete pose trajectory and static sensor transforms once."""
    reader = SequentialReader()
    reader.open(
        StorageOptions(uri=str(bag), storage_id="mcap"),
        ConverterOptions(
            input_serialization_format="cdr",
            output_serialization_format="cdr",
        ),
    )
    reader.set_filter(StorageFilter(topics=["/tf", "/tf_static"]))

    graph = TransformGraph()
    poses: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    while reader.has_next():
        topic, serialized, _record_ns = reader.read_next()
        message = deserialize_message(serialized, TFMessage)
        if topic == "/tf_static":
            graph.add_message(message)
            continue
        for stamped in message.transforms:
            if (
                _normalise_frame(stamped.header.frame_id) != MAP_FRAME
                or _normalise_frame(stamped.child_frame_id) != BODY_FRAME
            ):
                continue
            stamp_ns = (
                int(stamped.header.stamp.sec) * 1_000_000_000
                + int(stamped.header.stamp.nanosec)
            )
            translation = stamped.transform.translation
            rotation = stamped.transform.rotation
            position = np.asarray(
                (translation.x, translation.y, translation.z), dtype=np.float64
            )
            quaternion = np.asarray(
                (rotation.x, rotation.y, rotation.z, rotation.w), dtype=np.float64
            )
            norm = float(np.linalg.norm(quaternion))
            if not math.isfinite(norm) or norm <= 1e-12:
                raise ValueError(f"FastLIO pose {stamp_ns} has an invalid quaternion")
            quaternion /= norm
            existing = poses.get(stamp_ns)
            if existing is not None and (
                not np.allclose(existing[0], position, atol=1e-9, rtol=0.0)
                or not np.allclose(
                    np.abs(existing[1] @ quaternion), 1.0, atol=1e-9, rtol=0.0
                )
            ):
                raise ValueError(f"FastLIO pose {stamp_ns} is inconsistent")
            poses.setdefault(stamp_ns, (position, quaternion))

    ordered = sorted(poses.items())
    if len(ordered) < 2:
        raise ValueError(f"No usable map -> body trajectory found in {bag}")
    stamps = np.asarray([stamp for stamp, _pose in ordered], dtype=np.int64)
    translations = np.asarray([pose[0] for _stamp, pose in ordered])
    quaternions = np.asarray([pose[1] for _stamp, pose in ordered])
    for index in range(1, len(quaternions)):
        if float(quaternions[index - 1] @ quaternions[index]) < 0.0:
            quaternions[index] *= -1.0
    return PoseTrajectory(stamps, translations, quaternions), graph


def _point_field(message: PointCloud2, name: str, datatype: int) -> PointField:
    field = next((item for item in message.fields if item.name == name), None)
    if field is None:
        raise ValueError(f"PointCloud2 has no {name!r} field")
    if int(field.datatype) != datatype or int(field.count) != 1:
        raise ValueError(f"PointCloud2 field {name!r} has an unsupported layout")
    if int(field.offset) + 4 > int(message.point_step):
        raise ValueError(f"PointCloud2 field {name!r} exceeds point_step")
    return field


def deskew_pointcloud(
    message: PointCloud2,
    body_from_sensor: np.ndarray,
    trajectory: PoseTrajectory,
) -> Tuple[Optional[PointCloud2], int]:
    """Return a map-frame cloud and the number of uncovered points omitted."""
    if message.is_bigendian:
        raise ValueError("big-endian PointCloud2 data is not supported")
    count = int(message.width) * int(message.height)
    point_step = int(message.point_step)
    if count <= 0 or point_step <= 0:
        return None, 0
    if int(message.row_step) != int(message.width) * point_step:
        raise ValueError("PointCloud2 row padding is not supported")
    if len(message.data) != count * point_step:
        raise ValueError("PointCloud2 data size does not match its dimensions")

    x_field = _point_field(message, "x", PointField.FLOAT32)
    y_field = _point_field(message, "y", PointField.FLOAT32)
    z_field = _point_field(message, "z", PointField.FLOAT32)
    time_field = _point_field(message, "time_stamp", PointField.UINT32)
    source = memoryview(message.data)
    raw_times = np.ndarray(
        (count,),
        dtype="<i4",
        buffer=source,
        offset=int(time_field.offset),
        strides=(point_step,),
    )
    offsets_ns = raw_times.astype(np.int64) - int(raw_times.min())
    valid_offsets = (offsets_ns >= 0) & (offsets_ns < SCAN_OFFSET_LIMIT_NS)
    if not np.any(valid_offsets):
        raise ValueError("PointCloud2 has no valid per-point acquisition times")
    acquisition_ns = _stamp_ns(message) + offsets_ns
    covered = (
        valid_offsets
        & (acquisition_ns >= trajectory.first_stamp_ns)
        & (acquisition_ns <= trajectory.last_stamp_ns)
    )
    omitted = int(count - np.count_nonzero(covered))
    if not np.any(covered):
        return None, omitted

    if np.all(covered):
        selected = source
    else:
        records = np.frombuffer(source, dtype=np.dtype((np.void, point_step)), count=count)
        selected = memoryview(records[covered].tobytes())
        acquisition_ns = acquisition_ns[covered]
        count = len(acquisition_ns)

    points_sensor = np.empty((count, 3), dtype=np.float32)
    for column, field in enumerate((x_field, y_field, z_field)):
        points_sensor[:, column] = np.ndarray(
            (count,),
            dtype="<f4",
            buffer=selected,
            offset=int(field.offset),
            strides=(point_step,),
        )
    transform = np.asarray(body_from_sensor, dtype=np.float64)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("body_from_sensor is not a finite 4x4 transform")
    rotation = transform[:3, :3].astype(np.float32)
    translation = transform[:3, 3].astype(np.float32)
    points_body = points_sensor @ rotation.T + translation
    points_map = trajectory.transform_points(points_body, acquisition_ns)

    output_data = bytearray(selected)
    for column, field in enumerate((x_field, y_field, z_field)):
        values = np.ndarray(
            (count,),
            dtype="<f4",
            buffer=output_data,
            offset=int(field.offset),
            strides=(point_step,),
        )
        values[:] = points_map[:, column]

    output = copy(message)
    output.header = deepcopy(message.header)
    output.header.frame_id = MAP_FRAME
    _set_stamp_ns(output, int(acquisition_ns.max()))
    output.height = 1
    output.width = count
    output.row_step = count * point_step
    output.data = output_data
    return output, omitted


class LidarDeskewVisualizer(Node):
    """Publish map-frame visualization copies of all four raw LiDAR scans."""

    def __init__(self) -> None:
        super().__init__("bevfusion_lidar_deskew_visualizer")
        self.declare_parameter("bag", "")
        bag = _resolve_bag(str(self.get_parameter("bag").value))
        self.get_logger().info(f"Loading FastLIO trajectory from {bag}")
        self._trajectory, graph = _load_geometry(bag)
        self._body_from_sensor = {
            input_topic: graph.lookup(BODY_FRAME, sensor_frame)
            for input_topic, _output_topic, sensor_frame in LIDAR_TOPICS
        }
        self._expected_frames = {
            input_topic: sensor_frame
            for input_topic, _output_topic, sensor_frame in LIDAR_TOPICS
        }
        self._error_keys: set[Tuple[str, str]] = set()
        self._coverage_warnings: set[str] = set()

        output_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        input_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=4,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self._lidar_publishers = {}
        self._lidar_subscriptions = []
        self._lidar_callback_groups = []
        for input_topic, output_topic, _sensor_frame in LIDAR_TOPICS:
            callback_group = MutuallyExclusiveCallbackGroup()
            self._lidar_callback_groups.append(callback_group)
            self._lidar_publishers[input_topic] = self.create_publisher(
                PointCloud2, output_topic, output_qos
            )
            self._lidar_subscriptions.append(
                self.create_subscription(
                    PointCloud2,
                    input_topic,
                    partial(self._relay, input_topic=input_topic),
                    input_qos,
                    callback_group=callback_group,
                )
            )
        self.get_logger().info(
            "Per-point RViz deskew enabled for top, front, left, and right LiDAR"
        )

    def _relay(self, message: PointCloud2, *, input_topic: str) -> None:
        expected_frame = self._expected_frames[input_topic]
        actual_frame = _normalise_frame(message.header.frame_id)
        if actual_frame != expected_frame:
            self._log_error_once(
                input_topic,
                f"expected frame {expected_frame!r}, received {actual_frame!r}",
            )
            return
        try:
            output, omitted = deskew_pointcloud(
                message,
                self._body_from_sensor[input_topic],
                self._trajectory,
            )
        except ValueError as error:
            self._log_error_once(input_topic, str(error))
            return
        if omitted and input_topic not in self._coverage_warnings:
            self._coverage_warnings.add(input_topic)
            self.get_logger().warning(
                f"{input_topic}: omitted {omitted} startup/end points outside "
                "the available FastLIO trajectory"
            )
        if output is not None:
            self._lidar_publishers[input_topic].publish(output)

    def _log_error_once(self, topic: str, message: str) -> None:
        key = (topic, message)
        if key not in self._error_keys:
            self._error_keys.add(key)
            self.get_logger().error(f"{topic}: {message}")


def main(args=None) -> None:
    rclpy.init(args=args)
    node = LidarDeskewVisualizer()
    executor = MultiThreadedExecutor(num_threads=len(LIDAR_TOPICS))
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
