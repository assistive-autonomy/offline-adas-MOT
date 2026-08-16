#!/usr/bin/env python3
"""Remove self/ego BEV detections before they reach the tracker.

Exported rectangles are in the global map frame, so distance to global
``(0, 0, 0)`` is not an ego test once the platform moves.  This module uses
the matching rigid model-input detections and FastLIO pose to evaluate each
cuboid in BEV coordinates, where the sensor origin is exactly zero.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Mapping, Optional, Sequence

import numpy as np
from rclpy.serialization import deserialize_message
from rosbag2_py import (
    ConverterOptions,
    SequentialReader,
    StorageFilter,
    StorageOptions,
)
from tf2_msgs.msg import TFMessage
from visualization_msgs.msg import Marker, MarkerArray

from .converter_node import (
    TransformGraph,
    _normalise_frame,
    _quaternion_matrix,
    _transform_matrix,
)


FILTER_VERSION = 1
FILTER_ALGORITHM = "bev_origin_inside_oriented_xy_box_nearest_3d_center"
DEFAULT_MODEL_DETECTION_TOPIC = "/bevfusion/model_input_detections"
TF_TOPIC = "/tf"
TF_STATIC_TOPIC = "/tf_static"
MAP_FRAME = "map"
BODY_FRAME = "body"
TOP_LIDAR_FRAME = "lidar_top"
CONTAINMENT_EPSILON_METRES = 1e-9
MARKER_ARRAY_TYPE = "visualization_msgs/msg/MarkerArray"
TF_MESSAGE_TYPE = "tf2_msgs/msg/TFMessage"
BEV_FROM_TOP = np.diag((-1.0, -1.0, 1.0, 1.0)).astype(np.float64)


@dataclass(frozen=True)
class EgoFilterStats:
    frames: int
    input_detections: int
    output_detections: int
    removed_ego_detections: int
    frames_with_removals: int

    def report(self) -> dict[str, object]:
        return {
            **filter_definition(),
            "frames": self.frames,
            "input_detection_rectangles": self.input_detections,
            "output_detection_rectangles": self.output_detections,
            "removed_ego_detections": self.removed_ego_detections,
            "frames_with_removals": self.frames_with_removals,
        }


def filter_definition() -> dict[str, object]:
    return {
        "version": FILTER_VERSION,
        "algorithm": FILTER_ALGORITHM,
        "coordinate_frame": "BEV model input",
        "candidate_rule": "oriented XY footprint contains (0,0)",
        "selection_rule": "minimum squared 3D center distance; source order tie-break",
        "no_candidate_rule": "preserve every detection",
        "containment_epsilon_metres": CONTAINMENT_EPSILON_METRES,
        "model_detection_topic": DEFAULT_MODEL_DETECTION_TOPIC,
    }


def _stamp_ns(message: MarkerArray) -> int:
    if not message.markers:
        raise ValueError("model-input detection frame has no markers")
    stamp = message.markers[0].header.stamp
    result = int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)
    frame_id = message.markers[0].header.frame_id
    if any(
        int(marker.header.stamp.sec) * 1_000_000_000
        + int(marker.header.stamp.nanosec)
        != result
        or marker.header.frame_id != frame_id
        for marker in message.markers
    ):
        raise ValueError("model-input detection frame has inconsistent headers")
    return result


def _cube_markers(message: MarkerArray) -> list[Marker]:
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
    if [cube.id for cube in cubes] != [3 * index for index in range(len(cubes))]:
        raise ValueError("model-input detections have non-canonical cube IDs")
    return cubes


def _select_ego_index(
    cubes: Sequence[Marker],
    map_from_bev: np.ndarray,
) -> Optional[int]:
    """Select the nearest cuboid whose BEV XY footprint contains the origin."""
    transform = np.asarray(map_from_bev, dtype=np.float64)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("map-from-BEV transform is invalid")
    bev_from_map = np.linalg.inv(transform)
    rotation_bev_from_map = bev_from_map[:3, :3]
    candidates: list[tuple[float, int]] = []
    for detection_index, cube in enumerate(cubes):
        values = (
            cube.pose.position.x,
            cube.pose.position.y,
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
            raise ValueError(f"model-input cube {cube.id} has non-finite geometry")
        if cube.scale.x <= 0.0 or cube.scale.y <= 0.0 or cube.scale.z <= 0.0:
            raise ValueError(f"model-input cube {cube.id} has invalid dimensions")

        center_map = np.asarray(
            (
                cube.pose.position.x,
                cube.pose.position.y,
                cube.pose.position.z,
                1.0,
            ),
            dtype=np.float64,
        )
        center_bev = (bev_from_map @ center_map)[:3]
        orientation = cube.pose.orientation
        rotation_map_from_box = _quaternion_matrix(
            orientation.x,
            orientation.y,
            orientation.z,
            orientation.w,
        )
        rotation_bev_from_box = rotation_bev_from_map @ rotation_map_from_box
        yaw = math.atan2(
            float(rotation_bev_from_box[1, 0]),
            float(rotation_bev_from_box[0, 0]),
        )
        cosine = math.cos(yaw)
        sine = math.sin(yaw)
        origin_delta = (-float(center_bev[0]), -float(center_bev[1]))
        along_x = origin_delta[0] * cosine + origin_delta[1] * sine
        along_y = -origin_delta[0] * sine + origin_delta[1] * cosine
        if (
            abs(along_x) <= cube.scale.x / 2.0 + CONTAINMENT_EPSILON_METRES
            and abs(along_y)
            <= cube.scale.y / 2.0 + CONTAINMENT_EPSILON_METRES
        ):
            distance_squared = float(center_bev @ center_bev)
            candidates.append((distance_squared, detection_index))
    if not candidates:
        return None
    return min(candidates)[1]


def _open_reader(bag: Path) -> SequentialReader:
    reader = SequentialReader()
    reader.open(
        StorageOptions(uri=str(bag), storage_id="mcap"),
        ConverterOptions(
            input_serialization_format="cdr",
            output_serialization_format="cdr",
        ),
    )
    topics = {item.name: item.type for item in reader.get_all_topics_and_types()}
    expected = {
        DEFAULT_MODEL_DETECTION_TOPIC: MARKER_ARRAY_TYPE,
        TF_TOPIC: TF_MESSAGE_TYPE,
        TF_STATIC_TOPIC: TF_MESSAGE_TYPE,
    }
    for topic, message_type in expected.items():
        if topics.get(topic) != message_type:
            raise ValueError(
                f"source bag topic {topic} has type {topics.get(topic)!r}, "
                f"expected {message_type}"
            )
    reader.set_filter(StorageFilter(topics=list(expected)))
    return reader


def _ego_selections_from_bag(
    bag: Path,
) -> list[tuple[Optional[int], int]]:
    reader = _open_reader(bag)
    graph = TransformGraph()
    map_from_body_by_stamp: dict[int, np.ndarray] = {}
    model_messages: list[MarkerArray] = []
    while reader.has_next():
        topic, serialized, _record_ns = reader.read_next()
        if topic == DEFAULT_MODEL_DETECTION_TOPIC:
            model_messages.append(deserialize_message(serialized, MarkerArray))
            continue
        message = deserialize_message(serialized, TFMessage)
        if topic == TF_STATIC_TOPIC:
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
            pose = _transform_matrix(stamped.transform)
            existing = map_from_body_by_stamp.get(stamp_ns)
            if existing is not None and not np.allclose(
                existing, pose, atol=1e-9, rtol=1e-9
            ):
                raise ValueError(f"conflicting map-to-body poses at {stamp_ns}")
            map_from_body_by_stamp[stamp_ns] = pose

    if not model_messages:
        raise ValueError(
            f"source bag has no messages on {DEFAULT_MODEL_DETECTION_TOPIC}"
        )
    try:
        body_from_top = graph.lookup(BODY_FRAME, TOP_LIDAR_FRAME)
    except KeyError as error:
        raise ValueError("source bag has no static body-to-top-LiDAR TF") from error

    selections = []
    previous_stamp = -1
    for frame_index, message in enumerate(model_messages):
        stamp_ns = _stamp_ns(message)
        if stamp_ns < previous_stamp:
            raise ValueError("model-input detection stamps are not monotonic")
        previous_stamp = stamp_ns
        map_from_body = map_from_body_by_stamp.get(stamp_ns)
        if map_from_body is None:
            raise ValueError(
                f"model-input frame {frame_index} has no exact FastLIO pose"
            )
        map_from_bev = map_from_body @ body_from_top @ BEV_FROM_TOP
        cubes = _cube_markers(message)
        selections.append(
            (_select_ego_index(cubes, map_from_bev), len(cubes))
        )
    return selections


def _load_records(path: Path) -> list[dict[str, object]]:
    records = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"invalid JSON on line {line_number}: {error}"
                ) from error
            if not isinstance(record, dict) or not isinstance(
                record.get("detections"), list
            ):
                raise ValueError(f"line {line_number} has no detections array")
            records.append(record)
    if not records:
        raise ValueError(f"detection JSONL is empty: {path}")
    return records


def filter_detection_file(
    bag_path: Path,
    input_path: Path,
    output_path: Optional[Path] = None,
    *,
    force: bool = False,
) -> EgoFilterStats:
    """Atomically remove BEV-origin self detections from an exported JSONL."""
    bag = Path(bag_path).expanduser().resolve()
    source = Path(input_path).expanduser().resolve()
    target = (
        Path(output_path).expanduser().resolve()
        if output_path is not None
        else source
    )
    if not bag.exists():
        raise FileNotFoundError(f"source bag does not exist: {bag}")
    if not source.is_file():
        raise FileNotFoundError(f"input detection JSONL does not exist: {source}")
    if not target.parent.is_dir():
        raise ValueError(f"output parent directory does not exist: {target.parent}")
    if target != source and target.exists() and not force:
        raise FileExistsError(f"output exists; pass --force to replace it: {target}")

    records = _load_records(source)
    ego_selections = _ego_selections_from_bag(bag)
    if len(records) != len(ego_selections):
        raise ValueError(
            f"bag has {len(ego_selections)} model-input detection frames but "
            f"JSONL has {len(records)}"
        )

    input_count = 0
    removed_count = 0
    temporary_name: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as output:
            temporary_name = output.name
            for frame_index, (record, selection) in enumerate(
                zip(records, ego_selections)
            ):
                ego_index, model_detection_count = selection
                detections = record["detections"]
                if len(detections) != model_detection_count:
                    raise ValueError(
                        f"bag frame {frame_index} has {model_detection_count} "
                        f"model detections but JSONL has {len(detections)}"
                    )
                input_count += len(detections)
                for detection_index, detection in enumerate(detections):
                    if not isinstance(detection, Mapping):
                        raise ValueError(
                            f"frame {frame_index} has a non-object detection"
                        )
                    expected_id = (
                        f"bevfusion_{frame_index:06d}_{detection_index:03d}"
                    )
                    if detection.get("object_id") != expected_id:
                        raise ValueError(
                            "ego filter requires the raw ordered detection export; "
                            f"frame {frame_index} index {detection_index} is not "
                            f"{expected_id}"
                        )
                if ego_index is not None and not 0 <= ego_index < len(detections):
                    raise ValueError(
                        f"bag ego selector is outside JSON frame {frame_index}"
                    )
                filtered = dict(record)
                filtered["detections"] = [
                    detection
                    for detection_index, detection in enumerate(detections)
                    if detection_index != ego_index
                ]
                removed_count += int(ego_index is not None)
                json.dump(filtered, output, separators=(",", ":"), allow_nan=False)
                output.write("\n")
        os.replace(temporary_name, target)
        temporary_name = None
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)

    return EgoFilterStats(
        frames=len(records),
        input_detections=input_count,
        output_detections=input_count - removed_count,
        removed_ego_detections=removed_count,
        frames_with_removals=removed_count,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Remove BEV-origin self detections from a detection JSONL."
    )
    parser.add_argument("--bag", required=True, help="annotated *_bev rosbag")
    parser.add_argument("--input", required=True, help="raw detection JSONL")
    parser.add_argument("--output", default=None)
    parser.add_argument("--force", action="store_true")
    return parser


def main(args: Optional[Sequence[str]] = None) -> int:
    options = _build_parser().parse_args(args)
    try:
        stats = filter_detection_file(
            Path(options.bag),
            Path(options.input),
            Path(options.output) if options.output else None,
            force=options.force,
        )
    except (FileExistsError, FileNotFoundError, OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(
        f"Filtered {stats.frames} frames: removed "
        f"{stats.removed_ego_detections} BEV-origin ego detections; wrote "
        f"{stats.output_detections} detections to {options.output or options.input}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
