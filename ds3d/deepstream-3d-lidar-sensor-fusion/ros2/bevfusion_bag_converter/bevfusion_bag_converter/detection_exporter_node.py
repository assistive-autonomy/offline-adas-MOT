#!/usr/bin/env python3
"""Export BEVFusion MarkerArray detections from a rosbag to JSON Lines.

The output follows the simulator detection schema.  Each 3D cube marker is
reduced to its oriented rectangle in the map XY plane; vertical position and
height are intentionally omitted.
"""

import argparse
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Dict, Optional, Sequence, Tuple

import rclpy
from rclpy.node import Node
from rclpy.serialization import deserialize_message
from rclpy.utilities import remove_ros_args
from rosbag2_py import ConverterOptions, SequentialReader, StorageFilter, StorageOptions
from visualization_msgs.msg import Marker, MarkerArray


DEFAULT_TOPIC = "/bevfusion/detections"
MARKER_TYPE = "visualization_msgs/msg/MarkerArray"
LABEL_PATTERN = re.compile(
    r"^(?P<class>\S+)\s+(?P<score>[0-9]+(?:\.[0-9]+)?)\s+"
    r"v=(?P<speed>[+-]?[0-9]+(?:\.[0-9]+)?)m/s(?:\s|$)"
)


def _normalise_angle(angle: float) -> float:
    """Return an angle in [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError("detection marker has an invalid orientation quaternion")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return math.atan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z),
    )


def _class_from_namespace(namespace: str) -> str:
    parts = [part for part in namespace.split("/") if part]
    if len(parts) >= 3 and parts[-1] == "fill":
        return parts[-2]
    raise ValueError(f"unexpected BEVFusion cube namespace: {namespace!r}")


def _labels_by_cube_id(message: MarkerArray) -> Dict[int, Tuple[str, float]]:
    labels: Dict[int, Tuple[str, float]] = {}
    for marker in message.markers:
        if marker.type != Marker.TEXT_VIEW_FACING or marker.action != Marker.ADD:
            continue
        match = LABEL_PATTERN.match(marker.text)
        if match is None:
            continue
        labels[marker.id - 2] = (
            match.group("class"),
            float(match.group("speed")),
        )
    return labels


def _rectangle_from_cube(
    cube: Marker,
    frame_index: int,
    detection_index: int,
    label: Tuple[str, float],
    static_speed_threshold: float,
) -> Dict[str, object]:
    values = (
        cube.pose.position.x,
        cube.pose.position.y,
        cube.scale.x,
        cube.scale.y,
    )
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"detection marker {cube.id} has non-finite rectangle geometry")
    if cube.scale.x <= 0.0 or cube.scale.y <= 0.0:
        raise ValueError(f"detection marker {cube.id} has non-positive rectangle dimensions")

    class_name = _class_from_namespace(cube.ns)
    label_class, speed_mps = label
    if label_class != class_name:
        raise ValueError(
            f"detection marker {cube.id} class mismatch: "
            f"{class_name!r} cube, {label_class!r} label"
        )

    orientation = cube.pose.orientation
    yaw = _yaw_from_quaternion(
        orientation.x,
        orientation.y,
        orientation.z,
        orientation.w,
    )
    length = float(cube.scale.x)
    width = float(cube.scale.y)
    if width > length:
        length, width = width, length
        yaw += math.pi / 2.0

    return {
        "object_id": f"bevfusion_{frame_index:06d}_{detection_index:03d}",
        "object_class": class_name,
        "is_static": speed_mps <= static_speed_threshold,
        "center_x": float(cube.pose.position.x),
        "center_y": float(cube.pose.position.y),
        "length": length,
        "width": width,
        "yaw_rad": _normalise_angle(yaw),
        "speed_mps": speed_mps,
        "route_name": None,
    }


def marker_array_to_record(
    message: MarkerArray,
    frame_index: int,
    static_speed_threshold: float,
) -> Dict[str, object]:
    """Convert one BEVFusion MarkerArray into one simulator-style record."""
    labels = _labels_by_cube_id(message)
    cubes = sorted(
        (
            marker
            for marker in message.markers
            if marker.type == Marker.CUBE
            and marker.action == Marker.ADD
            and marker.ns.endswith("/fill")
        ),
        key=lambda marker: marker.id,
    )
    missing_labels = [cube.id for cube in cubes if cube.id not in labels]
    if missing_labels:
        raise ValueError(
            "BEVFusion cube markers have no parseable speed labels: "
            + ", ".join(str(marker_id) for marker_id in missing_labels)
        )
    detections = [
        _rectangle_from_cube(
            cube,
            frame_index,
            detection_index,
            labels[cube.id],
            static_speed_threshold,
        )
        for detection_index, cube in enumerate(cubes)
    ]
    return {
        "timestamp": frame_index,
        "ground_truth": [],
        "detections": detections,
    }


class DetectionJsonExporter(Node):
    """Offline rosbag reader exposed as a ROS 2 command-line node."""

    def __init__(self, options: argparse.Namespace) -> None:
        super().__init__("bevfusion_detection_exporter")
        self.bag_path = Path(options.bag).expanduser().resolve()
        self.output_path = Path(options.output).expanduser().resolve()
        self.topic = options.topic
        self.static_speed_threshold = options.static_speed_threshold
        self.force = options.force
        self._validate_options()

    def _validate_options(self) -> None:
        if not self.bag_path.exists():
            raise ValueError(f"--bag does not exist: {self.bag_path}")
        if not self.bag_path.is_dir() and self.bag_path.suffix.lower() != ".mcap":
            raise ValueError("--bag must name a rosbag directory or an .mcap file")
        if self.output_path.suffix.lower() != ".jsonl":
            raise ValueError("--output must have a .jsonl suffix")
        if not self.topic.startswith("/"):
            raise ValueError("--topic must be an absolute ROS topic")
        if (
            not math.isfinite(self.static_speed_threshold)
            or self.static_speed_threshold < 0.0
        ):
            raise ValueError("--static-speed-threshold must be finite and non-negative")
        if self.output_path.exists() and not self.force:
            raise FileExistsError(
                f"output already exists; pass --force to replace it: {self.output_path}"
            )
        if not self.output_path.parent.is_dir():
            raise ValueError(
                f"output parent directory does not exist: {self.output_path.parent}"
            )

    def _open_reader(self) -> SequentialReader:
        reader = SequentialReader()
        reader.open(
            StorageOptions(uri=str(self.bag_path), storage_id="mcap"),
            ConverterOptions(
                input_serialization_format="cdr",
                output_serialization_format="cdr",
            ),
        )
        topics = {item.name: item.type for item in reader.get_all_topics_and_types()}
        if self.topic not in topics:
            raise ValueError(f"bag has no detection topic {self.topic}")
        if topics[self.topic] != MARKER_TYPE:
            raise ValueError(
                f"{self.topic} has type {topics[self.topic]}, expected {MARKER_TYPE}"
            )
        reader.set_filter(StorageFilter(topics=[self.topic]))
        return reader

    def run(self) -> Tuple[int, int]:
        reader = self._open_reader()
        frame_count = 0
        detection_count = 0
        temporary_name: Optional[str] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.output_path.parent,
                prefix=f".{self.output_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as output:
                temporary_name = output.name
                while reader.has_next():
                    topic, serialized, _record_ns = reader.read_next()
                    if topic != self.topic:
                        continue
                    message = deserialize_message(serialized, MarkerArray)
                    record = marker_array_to_record(
                        message,
                        frame_count,
                        self.static_speed_threshold,
                    )
                    json.dump(record, output, separators=(",", ":"), allow_nan=False)
                    output.write("\n")
                    detection_count += len(record["detections"])
                    frame_count += 1
            if frame_count == 0:
                raise RuntimeError(f"bag contains no messages on {self.topic}")
            os.replace(temporary_name, self.output_path)
            temporary_name = None
        finally:
            if temporary_name is not None:
                Path(temporary_name).unlink(missing_ok=True)

        self.get_logger().info(
            f"Wrote {frame_count} frames and {detection_count} top-view rectangles "
            f"to {self.output_path}"
        )
        return frame_count, detection_count


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Read BEVFusion MarkerArray detections from a final rosbag and write "
            "simulator-style JSONL containing oriented map-frame XY rectangles."
        )
    )
    parser.add_argument(
        "--bag",
        required=True,
        help="Final annotated rosbag directory or exact .mcap file",
    )
    parser.add_argument("--output", required=True, help="Output .jsonl path")
    parser.add_argument(
        "--topic",
        default=DEFAULT_TOPIC,
        help=f"MarkerArray input topic (default: {DEFAULT_TOPIC})",
    )
    parser.add_argument(
        "--static-speed-threshold",
        type=float,
        default=0.05,
        help=(
            "Mark a detection static when its reported speed is at or below this "
            "value in m/s (default: 0.05)"
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing output file",
    )
    return parser


def main(args: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv if args is None else args)
    clean_args = remove_ros_args(args=argv)
    options = _build_parser().parse_args(clean_args[1:])
    rclpy.init(args=[])
    node: Optional[DetectionJsonExporter] = None
    try:
        node = DetectionJsonExporter(options)
        node.run()
        return 0
    except (FileExistsError, RuntimeError, ValueError) as error:
        if node is not None:
            node.get_logger().error(str(error))
        else:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()
