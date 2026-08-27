#!/usr/bin/env python3
"""Lift top-view tracks to detector-backed 3D cuboids and append them to a bag."""

from __future__ import annotations

import argparse
import bisect
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np
from geometry_msgs.msg import Point
from rclpy.serialization import deserialize_message, serialize_message
from rclpy.utilities import remove_ros_args
from rosbag2_py import (
    ConverterOptions,
    ReadOrder,
    ReadOrderSortBy,
    SequentialReader,
    SequentialWriter,
    StorageFilter,
    StorageOptions,
    TopicMetadata,
)
from visualization_msgs.msg import Marker, MarkerArray

from bevfusion_bag_converter.detection_exporter_node import marker_array_to_record


DETECTION_TOPIC = "/bevfusion/detections"
TRACKING_TOPIC = "/bevfusion/tracks"
MARKER_ARRAY_TYPE = "visualization_msgs/msg/MarkerArray"
FILE_READ_ORDER = "file"
LEGACY_READ_ORDER = "received_timestamp"
TRACK_ID_PATTERN = re.compile(r"track_(?P<number>[0-9]{6})")
TRACKING_GEOMETRY_VERSION = 2
TRACKING_GEOMETRY_ALGORITHM = (
    "detector_up_vector_with_per_track_mean_dimensions"
)
CLASS_COLOURS = {
    "car": (255, 158, 0),
    "truck": (255, 99, 71),
    "construction_vehicle": (233, 150, 70),
    "bus": (255, 69, 0),
    "trailer": (255, 140, 0),
    "barrier": (255, 201, 14),
    "motorcycle": (255, 61, 99),
    "bicycle": (220, 20, 60),
    "pedestrian": (0, 0, 230),
    "traffic_cone": (117, 22, 63),
}
BOX_EDGE_INDICES = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)


@dataclass(frozen=True)
class VerticalState:
    center_z: float
    height: float
    up_vector: Tuple[float, float, float]


@dataclass(frozen=True)
class TrackDimensions:
    length: float
    width: float
    height: float


@dataclass(frozen=True)
class DetectionFrame:
    record_ns: int
    header_ns: int
    frame_id: str
    cuboids: Tuple[VerticalState, ...]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stamp_ns(marker: Marker) -> int:
    return (
        int(marker.header.stamp.sec) * 1_000_000_000
        + int(marker.header.stamp.nanosec)
    )


def _quaternion_to_matrix(
    quaternion: Iterable[float],
) -> np.ndarray:
    x, y, z, w = (float(value) for value in quaternion)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError("cuboid has an invalid orientation quaternion")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.asarray(
        (
            (
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - z * w),
                2.0 * (x * z + y * w),
            ),
            (
                2.0 * (x * y + z * w),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - x * w),
            ),
            (
                2.0 * (x * z - y * w),
                2.0 * (y * z + x * w),
                1.0 - 2.0 * (x * x + y * y),
            ),
        ),
        dtype=np.float64,
    )


def _matrix_to_quaternion(
    rotation: np.ndarray,
) -> Tuple[float, float, float, float]:
    matrix = np.asarray(rotation, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("rotation matrix is invalid")
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * scale
        x = (matrix[2, 1] - matrix[1, 2]) / scale
        y = (matrix[0, 2] - matrix[2, 0]) / scale
        z = (matrix[1, 0] - matrix[0, 1]) / scale
    elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
        scale = math.sqrt(
            max(0.0, 1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2])
        ) * 2.0
        x = 0.25 * scale
        y = (matrix[0, 1] + matrix[1, 0]) / scale
        z = (matrix[0, 2] + matrix[2, 0]) / scale
        w = (matrix[2, 1] - matrix[1, 2]) / scale
    elif matrix[1, 1] > matrix[2, 2]:
        scale = math.sqrt(
            max(0.0, 1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2])
        ) * 2.0
        x = (matrix[0, 1] + matrix[1, 0]) / scale
        y = 0.25 * scale
        z = (matrix[1, 2] + matrix[2, 1]) / scale
        w = (matrix[0, 2] - matrix[2, 0]) / scale
    else:
        scale = math.sqrt(
            max(0.0, 1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1])
        ) * 2.0
        x = (matrix[0, 2] + matrix[2, 0]) / scale
        y = (matrix[1, 2] + matrix[2, 1]) / scale
        z = 0.25 * scale
        w = (matrix[1, 0] - matrix[0, 1]) / scale
    quaternion = np.asarray((x, y, z, w), dtype=np.float64)
    norm = float(np.linalg.norm(quaternion))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError("could not convert cuboid rotation to a quaternion")
    quaternion /= norm
    if quaternion[3] < 0.0:
        quaternion *= -1.0
    return tuple(float(value) for value in quaternion)


def _vertical_state(cube: Marker) -> VerticalState:
    values = (
        cube.pose.position.z,
        cube.scale.x,
        cube.scale.y,
        cube.scale.z,
        cube.pose.orientation.x,
        cube.pose.orientation.y,
        cube.pose.orientation.z,
        cube.pose.orientation.w,
    )
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError(f"detection cube {cube.id} contains non-finite 3D geometry")
    if cube.scale.x <= 0.0 or cube.scale.y <= 0.0 or cube.scale.z <= 0.0:
        raise ValueError(f"detection cube {cube.id} has non-positive dimensions")
    orientation = cube.pose.orientation
    rotation = _quaternion_to_matrix(
        (orientation.x, orientation.y, orientation.z, orientation.w)
    )
    # A top-view rectangle has no directed front: yaw and yaw + pi describe
    # exactly the same box.  Storing roll/pitch after removing a directed yaw
    # therefore makes the recovered tilt depend on an arbitrary half-turn.
    # The cuboid's local up vector is invariant to that ambiguity (and to the
    # X/Y swap used by the 2D exporter), so retain the plane normal instead.
    up = np.asarray(rotation[:, 2], dtype=np.float64)
    norm = float(np.linalg.norm(up))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError(f"detection cube {cube.id} has an invalid up vector")
    up /= norm
    if up[2] < 0.0:
        up *= -1.0
    return VerticalState(
        center_z=float(cube.pose.position.z),
        height=float(cube.scale.z),
        up_vector=tuple(float(value) for value in up),
    )


def _slerp_unit_vectors(
    first: Tuple[float, float, float],
    second: Tuple[float, float, float],
    fraction: float,
) -> Tuple[float, float, float]:
    left = np.asarray(first, dtype=np.float64)
    right = np.asarray(second, dtype=np.float64)
    left /= np.linalg.norm(left)
    right /= np.linalg.norm(right)
    dot = float(np.dot(left, right))
    if dot < 0.0:
        right *= -1.0
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:
        result = left + fraction * (right - left)
        result /= np.linalg.norm(result)
    else:
        angle = math.acos(dot)
        sine = math.sin(angle)
        result = (
            math.sin((1.0 - fraction) * angle) / sine * left
            + math.sin(fraction * angle) / sine * right
        )
        result /= np.linalg.norm(result)
    if result[2] < 0.0:
        result *= -1.0
    return tuple(float(value) for value in result)


def _rotation_from_planar_yaw_and_up(
    yaw: float,
    up_vector: Iterable[float],
) -> np.ndarray:
    """Build a box rotation without assigning direction to its 2D axis.

    The requested yaw fixes the XY projection of the local length axis.  The
    detector's up vector fixes the road/object plane.  Replacing ``yaw`` with
    ``yaw + pi`` negates the first two local axes but leaves the same physical
    cuboid and the same up vector, so tilt cannot reverse at a half-turn.
    """
    normal = np.asarray(tuple(up_vector), dtype=np.float64)
    if normal.shape != (3,) or not np.isfinite(normal).all():
        raise ValueError("cuboid up vector is invalid")
    norm = float(np.linalg.norm(normal))
    if norm <= 1e-12:
        raise ValueError("cuboid up vector has zero length")
    normal /= norm
    if normal[2] < 0.0:
        normal *= -1.0
    if normal[2] <= 1e-6:
        raise ValueError("cuboid up vector is too close to horizontal")

    cosine = math.cos(yaw)
    sine = math.sin(yaw)
    length_axis = np.asarray(
        (
            cosine,
            sine,
            -(normal[0] * cosine + normal[1] * sine) / normal[2],
        ),
        dtype=np.float64,
    )
    length_axis /= np.linalg.norm(length_axis)
    width_axis = np.cross(normal, length_axis)
    width_axis /= np.linalg.norm(width_axis)
    rotation = np.column_stack((length_axis, width_axis, normal))
    if not np.isfinite(rotation).all() or np.linalg.det(rotation) <= 0.0:
        raise ValueError("could not reconstruct a right-handed cuboid rotation")
    return rotation


def _interpolate_vertical(
    samples: Mapping[int, VerticalState],
    frame_index: int,
    frames: Sequence[DetectionFrame],
) -> VerticalState:
    indices = sorted(samples)
    if not indices:
        raise ValueError("track has no directly observed 3D cuboid")
    position = bisect.bisect_left(indices, frame_index)
    if position < len(indices) and indices[position] == frame_index:
        return samples[frame_index]
    if position == 0:
        return samples[indices[0]]
    if position == len(indices):
        return samples[indices[-1]]
    left_index = indices[position - 1]
    right_index = indices[position]
    left_time = frames[left_index].header_ns
    right_time = frames[right_index].header_ns
    target_time = frames[frame_index].header_ns
    if right_time > left_time:
        fraction = (target_time - left_time) / (right_time - left_time)
    else:
        fraction = (frame_index - left_index) / (right_index - left_index)
    fraction = min(1.0, max(0.0, float(fraction)))
    left = samples[left_index]
    right = samples[right_index]
    return VerticalState(
        center_z=left.center_z + fraction * (right.center_z - left.center_z),
        height=left.height + fraction * (right.height - left.height),
        up_vector=_slerp_unit_vectors(
            left.up_vector,
            right.up_vector,
            fraction,
        ),
    )


def _local_box_edges(length: float, width: float, height: float) -> list[Point]:
    corners = (
        (-length / 2.0, -width / 2.0, -height / 2.0),
        (+length / 2.0, -width / 2.0, -height / 2.0),
        (+length / 2.0, +width / 2.0, -height / 2.0),
        (-length / 2.0, +width / 2.0, -height / 2.0),
        (-length / 2.0, -width / 2.0, +height / 2.0),
        (+length / 2.0, -width / 2.0, +height / 2.0),
        (+length / 2.0, +width / 2.0, +height / 2.0),
        (-length / 2.0, +width / 2.0, +height / 2.0),
    )
    points = []
    for first, second in BOX_EDGE_INDICES:
        for index in (first, second):
            point = Point()
            point.x, point.y, point.z = corners[index]
            points.append(point)
    return points


def _set_header(marker: Marker, frame: DetectionFrame) -> None:
    marker.header.frame_id = frame.frame_id
    marker.header.stamp.sec = frame.header_ns // 1_000_000_000
    marker.header.stamp.nanosec = frame.header_ns % 1_000_000_000


def _set_pose(
    marker: Marker,
    x: float,
    y: float,
    z: float,
    quaternion: Tuple[float, float, float, float],
) -> None:
    marker.pose.position.x = x
    marker.pose.position.y = y
    marker.pose.position.z = z
    marker.pose.orientation.x = quaternion[0]
    marker.pose.orientation.y = quaternion[1]
    marker.pose.orientation.z = quaternion[2]
    marker.pose.orientation.w = quaternion[3]


def _track_number(track_id: object) -> int:
    if not isinstance(track_id, str):
        raise ValueError("tracking result contains a non-string track ID")
    match = TRACK_ID_PATTERN.fullmatch(track_id)
    if match is None:
        raise ValueError(f"invalid track ID: {track_id!r}")
    number = int(match.group("number"))
    if number <= 0:
        raise ValueError(f"track IDs must start at one: {track_id}")
    return number


def _colour(class_name: str) -> Tuple[float, float, float]:
    red, green, blue = CLASS_COLOURS.get(class_name, (180, 180, 180))
    return red / 255.0, green / 255.0, blue / 255.0


def _average_track_dimensions(
    tracking_frames: Sequence[Mapping[str, object]],
    vertical_by_frame: Sequence[Mapping[str, VerticalState]],
) -> Dict[str, TrackDimensions]:
    """Return the arithmetic mean of every emitted 3D box for each track."""
    if len(tracking_frames) != len(vertical_by_frame):
        raise ValueError("tracking and vertical-state frame counts differ")
    samples: Dict[str, list[Tuple[float, float, float]]] = {}
    for frame_index, (tracking_frame, vertical_by_track) in enumerate(
        zip(tracking_frames, vertical_by_frame)
    ):
        tracked_objects = tracking_frame.get("objects")
        if not isinstance(tracked_objects, list):
            raise ValueError(f"tracking frame {frame_index} has no object array")
        for tracked_object in tracked_objects:
            if not isinstance(tracked_object, Mapping):
                raise ValueError(
                    f"tracking frame {frame_index} contains a non-object"
                )
            track_id = str(tracked_object.get("track_id"))
            _track_number(track_id)
            size = tracked_object.get("size")
            if not isinstance(size, (list, tuple)) or len(size) != 2:
                raise ValueError(f"{track_id} has an invalid size vector")
            length, width = (float(value) for value in size)
            vertical = vertical_by_track.get(track_id)
            if vertical is None:
                raise ValueError(
                    f"tracking frame {frame_index} has no 3D state for {track_id}"
                )
            values = (length, width, float(vertical.height))
            if not all(math.isfinite(value) and value > 0.0 for value in values):
                raise ValueError(f"{track_id} has invalid 3D dimensions")
            samples.setdefault(track_id, []).append(values)

    dimensions = {}
    for track_id, rows in samples.items():
        count = len(rows)
        dimensions[track_id] = TrackDimensions(
            length=math.fsum(row[0] for row in rows) / count,
            width=math.fsum(row[1] for row in rows) / count,
            height=math.fsum(row[2] for row in rows) / count,
        )
    return dimensions


def _make_tracking_message(
    frame: DetectionFrame,
    tracked_objects: Sequence[Mapping[str, object]],
    vertical_by_track: Mapping[str, VerticalState],
    dimensions_by_track: Mapping[str, TrackDimensions],
) -> MarkerArray:
    result = MarkerArray()
    clear = Marker()
    _set_header(clear, frame)
    clear.action = Marker.DELETEALL
    result.markers.append(clear)

    for tracked_object in tracked_objects:
        track_id = str(tracked_object["track_id"])
        track_number = _track_number(track_id)
        class_name = str(tracked_object["class"])
        translation = tracked_object["translation"]
        size = tracked_object["size"]
        x, y = (float(value) for value in translation)
        source_length, source_width = (float(value) for value in size)
        yaw = float(tracked_object["yaw_rad"])
        speed = float(tracked_object["speed_mps"])
        values = (x, y, source_length, source_width, yaw, speed)
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"{track_id} contains non-finite tracking geometry")
        if source_length <= 0.0 or source_width <= 0.0:
            raise ValueError(f"{track_id} has non-positive dimensions")
        vertical = vertical_by_track[track_id]
        dimensions = dimensions_by_track[track_id]
        length = dimensions.length
        width = dimensions.width
        height = dimensions.height
        if not all(
            math.isfinite(value) and value > 0.0
            for value in (length, width, height)
        ):
            raise ValueError(f"{track_id} has invalid averaged dimensions")
        orientation = _matrix_to_quaternion(
            _rotation_from_planar_yaw_and_up(yaw, vertical.up_vector)
        )
        marker_id = (track_number - 1) * 3
        safe_class = re.sub(r"[^A-Za-z0-9_]+", "_", class_name)
        namespace = f"bevfusion_tracking/{safe_class}"
        red, green, blue = _colour(class_name)

        cube = Marker()
        _set_header(cube, frame)
        cube.ns = namespace + "/fill"
        cube.id = marker_id
        cube.type = Marker.CUBE
        cube.action = Marker.ADD
        _set_pose(cube, x, y, vertical.center_z, orientation)
        cube.scale.x = length
        cube.scale.y = width
        cube.scale.z = height
        cube.color.r = red
        cube.color.g = green
        cube.color.b = blue
        cube.color.a = 0.16
        result.markers.append(cube)

        wire = Marker()
        _set_header(wire, frame)
        wire.ns = namespace + "/box"
        wire.id = marker_id + 1
        wire.type = Marker.LINE_LIST
        wire.action = Marker.ADD
        _set_pose(wire, x, y, vertical.center_z, orientation)
        wire.scale.x = 0.10
        wire.color.r = red
        wire.color.g = green
        wire.color.b = blue
        wire.color.a = 1.0
        wire.points = _local_box_edges(length, width, height)
        result.markers.append(wire)

        label = Marker()
        _set_header(label, frame)
        label.ns = namespace + "/label"
        label.id = marker_id + 2
        label.type = Marker.TEXT_VIEW_FACING
        label.action = Marker.ADD
        label.pose.position.x = x
        label.pose.position.y = y
        label.pose.position.z = (
            vertical.center_z + height / 2.0 + 0.40
        )
        label.pose.orientation.w = 1.0
        label.scale.z = 0.45
        label.color.r = red
        label.color.g = green
        label.color.b = blue
        label.color.a = 1.0
        label.text = f"{track_id} {class_name} v={speed:.1f}m/s"
        result.markers.append(label)
    return result


def _open_reader(
    bag: Path,
    source_read_order: str = LEGACY_READ_ORDER,
) -> SequentialReader:
    reader = SequentialReader()
    reader.open(
        StorageOptions(uri=str(bag), storage_id="mcap"),
        ConverterOptions(
            input_serialization_format="cdr",
            output_serialization_format="cdr",
        ),
    )
    if source_read_order == FILE_READ_ORDER:
        order = ReadOrder()
        order.sort_by = ReadOrderSortBy.File
        order.reverse = False
        if not reader.set_read_order(order):
            raise RuntimeError(
                "the MCAP storage plugin does not support physical file-order reading"
            )
    elif source_read_order != LEGACY_READ_ORDER:
        raise ValueError(f"unsupported source read order: {source_read_order!r}")
    return reader


def _load_detection_jsonl(path: Path) -> list[dict[str, object]]:
    records = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            records.append(value)
    if not records:
        raise ValueError(f"detection JSONL is empty: {path}")
    return records


def _load_json(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"JSON document is not an object: {path}")
    return value


def _filtered_detection_cuboids(
    bag_record: Mapping[str, object],
    filtered_record: Mapping[str, object],
    cubes: Sequence[Marker],
    frame_index: int,
) -> Tuple[VerticalState, ...]:
    """Map an exact ordered detection subset back to its original 3D cuboids."""
    bag_header = {
        key: value for key, value in bag_record.items() if key != "detections"
    }
    filtered_header = {
        key: value for key, value in filtered_record.items() if key != "detections"
    }
    bag_detections = bag_record.get("detections")
    filtered_detections = filtered_record.get("detections")
    if (
        bag_header != filtered_header
        or not isinstance(bag_detections, list)
        or not isinstance(filtered_detections, list)
        or len(bag_detections) != len(cubes)
    ):
        raise ValueError(
            f"detection JSONL does not describe bag frame {frame_index}"
        )

    source_by_id: Dict[object, Tuple[int, object]] = {}
    for source_index, source_detection in enumerate(bag_detections):
        if not isinstance(source_detection, dict):
            raise ValueError(f"bag frame {frame_index} has a non-object detection")
        object_id = source_detection.get("object_id")
        if not isinstance(object_id, str) or object_id in source_by_id:
            raise ValueError(
                f"bag frame {frame_index} has invalid detection object IDs"
            )
        source_by_id[object_id] = (source_index, source_detection)

    selected = []
    previous_source_index = -1
    for filtered_detection in filtered_detections:
        if not isinstance(filtered_detection, dict):
            raise ValueError(
                f"filtered frame {frame_index} has a non-object detection"
            )
        object_id = filtered_detection.get("object_id")
        match = source_by_id.get(object_id)
        if match is None:
            raise ValueError(
                f"filtered frame {frame_index} contains unknown detection {object_id!r}"
            )
        source_index, source_detection = match
        if (
            source_index <= previous_source_index
            or source_detection != filtered_detection
        ):
            raise ValueError(
                "detection JSONL is not an exact order-preserving subset of "
                f"bag frame {frame_index}"
            )
        selected.append(_vertical_state(cubes[source_index]))
        previous_source_index = source_index
    return tuple(selected)


def _read_detection_frames(
    bag: Path,
    topic: str,
    expected_records: Sequence[dict[str, object]],
    static_speed_threshold: float,
    source_read_order: str = LEGACY_READ_ORDER,
) -> Tuple[list[DetectionFrame], object, list[object]]:
    reader = _open_reader(bag, source_read_order)
    topics = list(reader.get_all_topics_and_types())
    topic_by_name = {item.name: item for item in topics}
    if topic not in topic_by_name:
        raise ValueError(f"source bag has no detection topic {topic}")
    metadata = topic_by_name[topic]
    if metadata.type != MARKER_ARRAY_TYPE:
        raise ValueError(
            f"{topic} has type {metadata.type}, expected {MARKER_ARRAY_TYPE}"
        )
    reader.set_filter(StorageFilter(topics=[topic]))
    frames = []
    while reader.has_next():
        message_topic, serialized, record_ns = reader.read_next()
        if message_topic != topic:
            raise RuntimeError("rosbag filter returned an unexpected topic")
        message = deserialize_message(serialized, MarkerArray)
        frame_index = len(frames)
        if not message.markers:
            raise ValueError(f"detection frame {frame_index} has no DELETEALL marker")
        header_ns = _stamp_ns(message.markers[0])
        frame_id = message.markers[0].header.frame_id
        if not frame_id:
            raise ValueError(f"detection frame {frame_index} has an empty frame_id")
        if any(
            _stamp_ns(marker) != header_ns or marker.header.frame_id != frame_id
            for marker in message.markers
        ):
            raise ValueError(
                f"detection frame {frame_index} has inconsistent marker headers"
            )
        clear_count = sum(
            marker.action == Marker.DELETEALL for marker in message.markers
        )
        if clear_count != 1:
            raise ValueError(
                f"detection frame {frame_index} has {clear_count} DELETEALL markers"
            )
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
        expected_ids = [3 * index for index in range(len(cubes))]
        if [cube.id for cube in cubes] != expected_ids:
            raise ValueError(
                f"detection frame {frame_index} has non-canonical cube IDs"
            )
        record = marker_array_to_record(
            message,
            frame_index,
            static_speed_threshold,
        )
        if frame_index >= len(expected_records):
            raise ValueError(
                f"detection JSONL does not exactly describe bag frame {frame_index}"
            )
        selected_cuboids = _filtered_detection_cuboids(
            record,
            expected_records[frame_index],
            cubes,
            frame_index,
        )
        frames.append(
            DetectionFrame(
                record_ns=int(record_ns),
                header_ns=header_ns,
                frame_id=frame_id,
                cuboids=selected_cuboids,
            )
        )
    if len(frames) != len(expected_records):
        raise ValueError(
            f"bag has {len(frames)} detection frames but JSONL has "
            f"{len(expected_records)}"
        )
    for first, second in zip(frames, frames[1:]):
        if second.record_ns < first.record_ns or second.header_ns < first.header_ns:
            raise ValueError("detection timestamps are not monotonic")
    return frames, metadata, topics


def _validate_tracking_and_associations(
    tracking: dict[str, object],
    associations: dict[str, object],
    detection_frames: Sequence[DetectionFrame],
    detections_json: Path,
) -> Tuple[
    Sequence[dict[str, object]],
    Dict[str, Dict[int, VerticalState]],
    int,
    int,
]:
    tracking_frames = tracking.get("frames")
    association_frames = associations.get("frames")
    if not isinstance(tracking_frames, list) or not isinstance(
        association_frames, list
    ):
        raise ValueError("tracking and association JSON must contain frame arrays")
    if len(tracking_frames) != len(detection_frames) or len(
        association_frames
    ) != len(detection_frames):
        raise ValueError("tracking, association, and detection frame counts differ")
    tracking_metadata = tracking.get("metadata")
    association_metadata = associations.get("metadata")
    if not isinstance(tracking_metadata, dict) or not isinstance(
        association_metadata, dict
    ):
        raise ValueError("tracking and association metadata are required")
    if (
        tracking_metadata.get("number_of_frames") != len(detection_frames)
        or association_metadata.get("number_of_frames") != len(detection_frames)
        or association_metadata.get("number_of_tracks")
        != tracking_metadata.get("number_of_tracks")
        or association_metadata.get("input_detections_sha256")
        != _sha256(detections_json)
    ):
        raise ValueError("tracking association metadata is stale or inconsistent")

    samples_by_track: Dict[str, Dict[int, VerticalState]] = {}
    direct_claims = set()
    all_track_ids = set()
    direct_count = 0
    interpolated_count = 0
    for frame_index, (tracking_frame, association_frame) in enumerate(
        zip(tracking_frames, association_frames)
    ):
        if (
            not isinstance(tracking_frame, dict)
            or not isinstance(association_frame, dict)
            or tracking_frame.get("frame_index") != frame_index + 1
            or association_frame.get("frame_index") != frame_index + 1
        ):
            raise ValueError(f"invalid frame index at position {frame_index}")
        tracked_objects = tracking_frame.get("objects")
        association_objects = association_frame.get("objects")
        if not isinstance(tracked_objects, list) or not isinstance(
            association_objects, list
        ):
            raise ValueError(f"frame {frame_index} has no object arrays")
        if len(tracked_objects) != len(association_objects):
            raise ValueError(
                f"tracking and association object counts differ at frame {frame_index}"
            )
        frame_track_ids = set()
        for tracked_object, association in zip(
            tracked_objects, association_objects
        ):
            if not isinstance(tracked_object, dict) or not isinstance(
                association, dict
            ):
                raise ValueError(f"frame {frame_index} contains a non-object")
            track_id = tracked_object.get("track_id")
            _track_number(track_id)
            if association.get("track_id") != track_id:
                raise ValueError(
                    f"association ordering differs at frame {frame_index}"
                )
            if track_id in frame_track_ids:
                raise ValueError(f"frame {frame_index} repeats {track_id}")
            frame_track_ids.add(track_id)
            all_track_ids.add(track_id)
            source_frame = association.get("source_frame_index")
            source_detection = association.get("source_detection_index")
            direct = association.get("direct")
            if (
                type(source_frame) is not int
                or not 0 <= source_frame < len(detection_frames)
                or type(source_detection) is not int
                or not 0
                <= source_detection
                < len(detection_frames[source_frame].cuboids)
                or type(direct) is not bool
                or direct != (source_frame == frame_index)
            ):
                raise ValueError(
                    f"invalid detector provenance for {track_id} at frame {frame_index}"
                )
            if direct:
                claim = (source_frame, source_detection)
                if claim in direct_claims:
                    raise ValueError(f"two tracks claim detector cuboid {claim}")
                direct_claims.add(claim)
                samples_by_track.setdefault(track_id, {})[frame_index] = (
                    detection_frames[source_frame].cuboids[source_detection]
                )
                direct_count += 1
            else:
                interpolated_count += 1
    if set(samples_by_track) != all_track_ids:
        raise ValueError("at least one final track has no direct detector cuboid")
    if (
        tracking_metadata.get("number_of_tracks") != len(all_track_ids)
        or association_metadata.get("direct_associations") != direct_count
        or association_metadata.get("interpolated_track_rows")
        != interpolated_count
    ):
        raise ValueError("tracking or association summary counts are inconsistent")
    return tracking_frames, samples_by_track, direct_count, interpolated_count


def _stream_digest_update(
    digest: "hashlib._Hash",
    topic: str,
    record_ns: int,
    serialized: object,
) -> None:
    payload = bytes(serialized)
    topic_bytes = topic.encode("utf-8")
    digest.update(len(topic_bytes).to_bytes(4, "little"))
    digest.update(topic_bytes)
    digest.update(int(record_ns).to_bytes(8, "little", signed=True))
    digest.update(len(payload).to_bytes(8, "little"))
    digest.update(payload)


class TrackingBagWriter:
    def __init__(self, options: argparse.Namespace) -> None:
        self.source_bag = Path(options.bag).expanduser().resolve()
        self.output_bag = Path(options.output_bag).expanduser().resolve()
        self.detections_json = Path(options.detections_json).expanduser().resolve()
        self.tracking_json = Path(options.tracking_json).expanduser().resolve()
        self.associations_json = (
            Path(options.associations_json).expanduser().resolve()
        )
        self.detection_topic = options.detection_topic
        self.tracking_topic = options.tracking_topic
        self.static_speed_threshold = float(options.static_speed_threshold)
        self.replace_existing = bool(
            getattr(options, "replace_existing", False)
        )
        self._validate_paths()
        self.source_annotation_report = (
            self.source_bag / "bevfusion_annotation_report.json"
        )
        self.source_read_order = self._load_source_provenance()

    def _validate_paths(self) -> None:
        if not self.source_bag.exists():
            raise ValueError(f"source bag does not exist: {self.source_bag}")
        if self.output_bag == self.source_bag:
            raise ValueError("output bag must differ from the source bag")
        if self.output_bag.exists() and not self.replace_existing:
            raise FileExistsError(
                f"output bag already exists; move it aside: {self.output_bag}"
            )
        if not self.output_bag.parent.is_dir():
            raise ValueError(
                f"output parent does not exist: {self.output_bag.parent}"
            )
        for path, label in (
            (self.detections_json, "detection JSONL"),
            (self.tracking_json, "tracking JSON"),
            (self.associations_json, "association JSON"),
        ):
            if not path.is_file():
                raise ValueError(f"{label} does not exist: {path}")
        for topic, label in (
            (self.detection_topic, "detection topic"),
            (self.tracking_topic, "tracking topic"),
        ):
            if not topic.startswith("/"):
                raise ValueError(f"{label} must be absolute")
        if self.detection_topic == self.tracking_topic:
            raise ValueError("tracking topic must differ from detection topic")
        if (
            not math.isfinite(self.static_speed_threshold)
            or self.static_speed_threshold < 0.0
        ):
            raise ValueError("static speed threshold must be finite and non-negative")

    def _load_source_provenance(self) -> str:
        if not self.source_annotation_report.is_file():
            raise ValueError(
                "source bag has no BEV annotation report: "
                f"{self.source_annotation_report}"
            )
        report = _load_json(self.source_annotation_report)
        if report.get("status") != "complete":
            raise ValueError(
                "source BEV annotation report is not complete: "
                f"{self.source_annotation_report}"
            )
        try:
            reported_output = Path(str(report.get("output_bag", ""))).expanduser().resolve()
        except (OSError, RuntimeError) as error:
            raise ValueError(
                "source BEV annotation report has an invalid output path: "
                f"{self.source_annotation_report}"
            ) from error
        if reported_output != self.source_bag:
            raise ValueError(
                "source BEV annotation report belongs to a different bag: "
                f"{self.source_annotation_report}"
            )
        source_read_order = report.get("source_read_order", LEGACY_READ_ORDER)
        if source_read_order not in (FILE_READ_ORDER, LEGACY_READ_ORDER):
            raise ValueError(
                "source BEV annotation report has an unsupported read order: "
                f"{self.source_annotation_report}"
            )
        return str(source_read_order)

    def run(self) -> dict[str, object]:
        detection_records = _load_detection_jsonl(self.detections_json)
        tracking = _load_json(self.tracking_json)
        associations = _load_json(self.associations_json)
        frames, detection_metadata, source_topics = _read_detection_frames(
            self.source_bag,
            self.detection_topic,
            detection_records,
            self.static_speed_threshold,
            self.source_read_order,
        )
        if any(topic.name == self.tracking_topic for topic in source_topics):
            raise ValueError(
                f"source bag already contains tracking topic {self.tracking_topic}"
            )
        (
            tracking_frames,
            samples_by_track,
            direct_count,
            interpolated_count,
        ) = _validate_tracking_and_associations(
            tracking,
            associations,
            frames,
            self.detections_json,
        )

        vertical_by_frame = []
        for frame_index, tracking_frame in enumerate(tracking_frames):
            tracked_objects = tracking_frame["objects"]
            vertical_by_frame.append(
                {
                    str(tracked_object["track_id"]): _interpolate_vertical(
                        samples_by_track[str(tracked_object["track_id"])],
                        frame_index,
                        frames,
                    )
                    for tracked_object in tracked_objects
                }
            )
        dimensions_by_track = _average_track_dimensions(
            tracking_frames,
            vertical_by_frame,
        )

        serialized_tracks = []
        track_payload_digest = hashlib.sha256()
        tracking_record_count = 0
        for frame, tracking_frame, vertical_by_track in zip(
            frames,
            tracking_frames,
            vertical_by_frame,
        ):
            tracked_objects = tracking_frame["objects"]
            message = _make_tracking_message(
                frame,
                tracked_objects,
                vertical_by_track,
                dimensions_by_track,
            )
            serialized = bytes(serialize_message(message))
            serialized_tracks.append(serialized)
            track_payload_digest.update(serialized)
            tracking_record_count += len(tracked_objects)

        with tempfile.TemporaryDirectory(
            prefix=f".{self.output_bag.name}.writing-",
            dir=str(self.output_bag.parent),
        ) as temporary_parent:
            staging = Path(temporary_parent) / self.output_bag.name
            copy_stats = self._write_bag(
                staging,
                source_topics,
                detection_metadata,
                frames,
                serialized_tracks,
            )
            verification = self._verify_bag(
                staging,
                frames,
                serialized_tracks,
                copy_stats,
            )
            report = {
                "schema_version": 1,
                "status": "complete",
                "source_bag": str(self.source_bag),
                "output_bag": str(self.output_bag),
                "source_annotation_report": str(self.source_annotation_report),
                "source_annotation_report_sha256": _sha256(
                    self.source_annotation_report
                ),
                "source_read_order": self.source_read_order,
                "detections_json": str(self.detections_json),
                "detections_sha256": _sha256(self.detections_json),
                "tracking_json": str(self.tracking_json),
                "tracking_sha256": _sha256(self.tracking_json),
                "associations_json": str(self.associations_json),
                "associations_sha256": _sha256(self.associations_json),
                "source_detection_topic": self.detection_topic,
                "tracking_topic": self.tracking_topic,
                "tracking_geometry": {
                    "version": TRACKING_GEOMETRY_VERSION,
                    "algorithm": TRACKING_GEOMETRY_ALGORITHM,
                    "implementation_sha256": _sha256(Path(__file__).resolve()),
                },
                "frame_count": len(frames),
                "track_count": tracking["metadata"]["number_of_tracks"],
                "tracking_record_count": tracking_record_count,
                "direct_3d_associations": direct_count,
                "interpolated_3d_rows": interpolated_count,
                "timestamp_policy": {
                    "header_stamp": (
                        "exact Header.stamp of the corresponding detection array"
                    ),
                    "mcap_record_timestamp": (
                        "exact MCAP record timestamp of the corresponding "
                        "detection array"
                    ),
                },
                "geometry_policy": {
                    "xy_center_yaw": "Python tracker output",
                    "per_track_length_width": (
                        "arithmetic mean of all emitted Python tracker rows"
                    ),
                    "per_track_height": (
                        "arithmetic mean of all emitted direct/interpolated "
                        "detector-backed heights"
                    ),
                    "direct_z_up_vector": (
                        "exact corresponding global 3D detector cuboid"
                    ),
                    "gap_z_up_vector": (
                        "linear center-Z interpolation and unit-vector SLERP "
                        "by detection Header.stamp; nearest direct value at "
                        "one-sided ends"
                    ),
                    "orientation": (
                        "tracker planar yaw plus detector up vector; invariant "
                        "to the equivalent yaw + pi rectangle representation"
                    ),
                },
                "copy": copy_stats,
                "verification": verification,
                "tracking_payload_sha256": track_payload_digest.hexdigest(),
            }
            (staging / "tracking_annotation_report.json").write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            self._install_verified_output(staging)
        return report

    def _install_verified_output(self, staging: Path) -> None:
        """Replace a stale bag only after its successor passes verification."""
        if not self.output_bag.exists():
            staging.rename(self.output_bag)
            return
        if not self.replace_existing:
            raise FileExistsError(
                f"output bag already exists; move it aside: {self.output_bag}"
            )

        backup = self.output_bag.with_name(
            f".{self.output_bag.name}.previous-{os.getpid()}"
        )
        if backup.exists():
            raise FileExistsError(f"replacement backup already exists: {backup}")
        self.output_bag.rename(backup)
        try:
            staging.rename(self.output_bag)
        except BaseException:
            backup.rename(self.output_bag)
            raise
        shutil.rmtree(backup)

    def _write_bag(
        self,
        staging: Path,
        source_topics: Sequence[object],
        detection_metadata: object,
        frames: Sequence[DetectionFrame],
        serialized_tracks: Sequence[bytes],
    ) -> dict[str, object]:
        reader = _open_reader(self.source_bag, self.source_read_order)
        writer = SequentialWriter()
        writer.open(
            StorageOptions(uri=str(staging), storage_id="mcap"),
            ConverterOptions(
                input_serialization_format="cdr",
                output_serialization_format="cdr",
            ),
        )
        for topic in source_topics:
            writer.create_topic(topic)
        writer.create_topic(
            TopicMetadata(
                0,
                self.tracking_topic,
                MARKER_ARRAY_TYPE,
                "cdr",
                detection_metadata.offered_qos_profiles,
                "",
            )
        )

        source_digest = hashlib.sha256()
        source_counts: Counter[str] = Counter()
        source_count = 0
        detection_index = 0
        while reader.has_next():
            topic, serialized, record_ns = reader.read_next()
            writer.write(topic, serialized, int(record_ns))
            _stream_digest_update(
                source_digest,
                topic,
                int(record_ns),
                serialized,
            )
            source_counts[topic] += 1
            source_count += 1
            if topic == self.detection_topic:
                if detection_index >= len(frames):
                    raise RuntimeError("source bag gained an unexpected detection frame")
                if int(record_ns) != frames[detection_index].record_ns:
                    raise RuntimeError(
                        f"detection record timestamp changed at frame {detection_index}"
                    )
                writer.write(
                    self.tracking_topic,
                    serialized_tracks[detection_index],
                    int(record_ns),
                )
                detection_index += 1
            if source_count % 5000 == 0:
                print(f"Copied {source_count} source messages", flush=True)
        writer.close()
        if detection_index != len(frames):
            raise RuntimeError(
                f"wrote {detection_index} tracking messages for {len(frames)} frames"
            )
        return {
            "source_read_order": self.source_read_order,
            "source_message_count": source_count,
            "tracking_message_count": detection_index,
            "output_message_count": source_count + detection_index,
            "source_topic_counts": dict(sorted(source_counts.items())),
            "source_stream_sha256": source_digest.hexdigest(),
            "serialized_payloads_and_record_timestamps_preserved": True,
        }

    def _verify_bag(
        self,
        staging: Path,
        frames: Sequence[DetectionFrame],
        serialized_tracks: Sequence[bytes],
        copy_stats: Mapping[str, object],
    ) -> dict[str, object]:
        reader = _open_reader(staging, self.source_read_order)
        source_digest = hashlib.sha256()
        source_counts: Counter[str] = Counter()
        source_count = 0
        tracking_count = 0
        output_count = 0
        while reader.has_next():
            topic, serialized, record_ns = reader.read_next()
            output_count += 1
            if topic != self.tracking_topic:
                _stream_digest_update(
                    source_digest,
                    topic,
                    int(record_ns),
                    serialized,
                )
                source_counts[topic] += 1
                source_count += 1
                continue
            if tracking_count >= len(frames):
                raise RuntimeError("output bag has an extra tracking message")
            if int(record_ns) != frames[tracking_count].record_ns:
                raise RuntimeError(
                    f"tracking MCAP timestamp differs at frame {tracking_count}"
                )
            if bytes(serialized) != serialized_tracks[tracking_count]:
                raise RuntimeError(
                    f"tracking payload differs at frame {tracking_count}"
                )
            message = deserialize_message(serialized, MarkerArray)
            if not message.markers or any(
                _stamp_ns(marker) != frames[tracking_count].header_ns
                or marker.header.frame_id != frames[tracking_count].frame_id
                for marker in message.markers
            ):
                raise RuntimeError(
                    f"tracking Header differs at frame {tracking_count}"
                )
            tracking_count += 1

        expected_source_counts = copy_stats["source_topic_counts"]
        if (
            source_count != copy_stats["source_message_count"]
            or tracking_count != len(frames)
            or output_count != copy_stats["output_message_count"]
            or dict(sorted(source_counts.items())) != expected_source_counts
            or source_digest.hexdigest() != copy_stats["source_stream_sha256"]
        ):
            raise RuntimeError(
                "post-write verification found a dropped or changed source message"
            )
        return {
            "verified": True,
            "source_read_order": self.source_read_order,
            "physical_file_order_preserved": (
                self.source_read_order == FILE_READ_ORDER
            ),
            "source_message_count": source_count,
            "tracking_message_count": tracking_count,
            "output_message_count": output_count,
            "source_stream_sha256": source_digest.hexdigest(),
            "all_source_records_byte_identical_and_in_order": True,
            "tracking_record_timestamps_match_detections": True,
            "tracking_header_stamps_match_detections": True,
        }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Append detector-backed global 3D tracking MarkerArrays to a "
            "completed BEVFusion MCAP without changing any source record."
        )
    )
    parser.add_argument("--bag", required=True, help="Completed *_bev rosbag")
    parser.add_argument("--detections-json", required=True)
    parser.add_argument("--tracking-json", required=True)
    parser.add_argument("--associations-json", required=True)
    parser.add_argument("--output-bag", required=True)
    parser.add_argument("--detection-topic", default=DETECTION_TOPIC)
    parser.add_argument("--tracking-topic", default=TRACKING_TOPIC)
    parser.add_argument("--static-speed-threshold", type=float, default=0.05)
    parser.add_argument(
        "--replace-existing",
        action="store_true",
        help=(
            "replace an existing output only after the new bag passes all "
            "post-write verification"
        ),
    )
    return parser


def main(args: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv if args is None else args)
    clean_args = remove_ros_args(args=argv)
    options = _build_parser().parse_args(clean_args[1:])
    try:
        writer = TrackingBagWriter(options)
        report = writer.run()
        print(
            f"Created {writer.output_bag}: "
            f"{report['copy']['source_message_count']} source + "
            f"{report['copy']['tracking_message_count']} tracking messages; "
            f"{report['track_count']} unique tracks",
            flush=True,
        )
        return 0
    except (
        FileExistsError,
        json.JSONDecodeError,
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
