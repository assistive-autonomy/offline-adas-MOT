"""Remove one complete track from the RViz MarkerArray visualization."""

from collections import deque
from collections.abc import Iterable
from copy import copy, deepcopy
import math
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import PointCloud2
from visualization_msgs.msg import Marker, MarkerArray


INPUT_TOPIC = "/bevfusion/tracks"
OUTPUT_TOPIC = "/bevfusion/tracks_filtered"
RIGHT_LIDAR_INPUT_TOPIC = "/sensor/lidar/right/points"
RIGHT_LIDAR_OUTPUT_TOPIC = "/sensor/lidar/right/points_rviz"
TRACKING_NAMESPACE_PREFIX = "bevfusion_tracking/"
MARKERS_PER_TRACK = 3


class DelayedMarkerQueue:
    """Hold marker frames for a short wall-time visualization settling delay."""

    def __init__(self, delay_ms: float) -> None:
        if not math.isfinite(delay_ms) or delay_ms < 0.0:
            raise ValueError("delay_ms must be finite and non-negative")
        self.delay_ns = round(delay_ms * 1_000_000.0)
        self._pending: deque[tuple[int, MarkerArray]] = deque()

    def append(self, message: MarkerArray, now_ns: int) -> None:
        self._pending.append((now_ns + self.delay_ns, message))

    def pop_ready(self, now_ns: int) -> list[MarkerArray]:
        ready = []
        while self._pending and self._pending[0][0] <= now_ns:
            _, message = self._pending.popleft()
            ready.append(message)
        return ready


def retime_right_lidar_for_rviz(
    message: PointCloud2,
    stamp_offset_ms: float,
) -> PointCloud2:
    """Return a zero-copy-data cloud with only its visualization stamp shifted."""
    if not math.isfinite(stamp_offset_ms) or stamp_offset_ms < 0.0:
        raise ValueError("stamp_offset_ms must be finite and non-negative")
    stamp_offset_ns = round(stamp_offset_ms * 1_000_000.0)
    output = copy(message)
    output.header = deepcopy(message.header)
    stamp_ns = (
        int(message.header.stamp.sec) * 1_000_000_000
        + int(message.header.stamp.nanosec)
        - stamp_offset_ns
    )
    if stamp_ns < 0:
        raise ValueError("stamp_offset_ms precedes time zero")
    output.header.stamp.sec = stamp_ns // 1_000_000_000
    output.header.stamp.nanosec = stamp_ns % 1_000_000_000
    return output


def marker_ids_for_track(track_number: int) -> frozenset[int]:
    """Return the fill, box, and label marker IDs for a one-based track number."""
    if track_number <= 0:
        raise ValueError("track_number must be positive")
    first_id = (track_number - 1) * MARKERS_PER_TRACK
    return frozenset(range(first_id, first_id + MARKERS_PER_TRACK))


def filter_track_markers(message: MarkerArray, track_number: int) -> MarkerArray:
    """Copy a MarkerArray while omitting every marker for the selected track."""
    if track_number == 0:
        return MarkerArray(markers=list(message.markers))

    hidden_ids = marker_ids_for_track(track_number)
    markers: Iterable[Marker] = (
        marker
        for marker in message.markers
        if not (
            marker.action != Marker.DELETEALL
            and marker.ns.startswith(TRACKING_NAMESPACE_PREFIX)
            and marker.id in hidden_ids
        )
    )
    return MarkerArray(markers=list(markers))


class TrackVisualizationFilter(Node):
    """Prepare tracking markers and the right LiDAR for smooth RViz playback."""

    def __init__(self) -> None:
        super().__init__("bevfusion_track_visualization_filter")
        self.declare_parameter("ego", 0)
        self.declare_parameter("marker_delay_ms", 50.0)
        self.declare_parameter("right_lidar_stamp_offset_ms", 10.0)
        self._ego = int(self.get_parameter("ego").value)
        marker_delay_ms = float(
            self.get_parameter("marker_delay_ms").value
        )
        self._right_lidar_stamp_offset_ms = float(
            self.get_parameter("right_lidar_stamp_offset_ms").value
        )
        if self._ego < 0:
            raise ValueError("ego must be zero or a positive track number")
        self._queue = DelayedMarkerQueue(marker_delay_ms)
        if not math.isfinite(
            self._right_lidar_stamp_offset_ms
        ) or self._right_lidar_stamp_offset_ms < 0.0:
            raise ValueError(
                "right_lidar_stamp_offset_ms must be finite and non-negative"
            )

        latest_reliable_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self._publisher = self.create_publisher(
            MarkerArray,
            OUTPUT_TOPIC,
            latest_reliable_qos,
        )
        self._subscription = self.create_subscription(
            MarkerArray,
            INPUT_TOPIC,
            self._relay,
            latest_reliable_qos,
        )
        self._right_lidar_publisher = self.create_publisher(
            PointCloud2,
            RIGHT_LIDAR_OUTPUT_TOPIC,
            latest_reliable_qos,
        )
        self._right_lidar_subscription = self.create_subscription(
            PointCloud2,
            RIGHT_LIDAR_INPUT_TOPIC,
            self._relay_right_lidar,
            latest_reliable_qos,
        )
        timer_period = min(
            0.005,
            max(marker_delay_ms / 4000.0, 0.001),
        )
        self._timer = self.create_timer(timer_period, self._publish_ready)

        if self._ego == 0:
            self.get_logger().info(
                "Ego filtering disabled; relaying all tracking markers"
            )
        else:
            hidden = sorted(marker_ids_for_track(self._ego))
            self.get_logger().info(
                f"Hiding track {self._ego} from RViz "
                f"(marker IDs {hidden[0]}-{hidden[-1]})"
            )
        self.get_logger().info(
            f"Delaying RViz tracking markers by {marker_delay_ms:g} ms "
            "to align with point-cloud rendering"
        )
        self.get_logger().info(
            f"Publishing {RIGHT_LIDAR_OUTPUT_TOPIC} with a "
            f"{self._right_lidar_stamp_offset_ms:g} ms visualization-only "
            "timestamp offset"
        )

    def _relay(self, message: MarkerArray) -> None:
        filtered = filter_track_markers(message, self._ego)
        self._queue.append(filtered, time.monotonic_ns())
        self._publish_ready()

    def _publish_ready(self) -> None:
        for message in self._queue.pop_ready(time.monotonic_ns()):
            self._publisher.publish(message)

    def _relay_right_lidar(self, message: PointCloud2) -> None:
        self._right_lidar_publisher.publish(
            retime_right_lidar_for_rviz(
                message,
                self._right_lidar_stamp_offset_ms,
            )
        )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = TrackVisualizationFilter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
