#!/usr/bin/env python3
"""Convert a ROS 2 MCAP segment into the DeepStream BEVFusion sample layout.

The executable is an rclpy node for logging and ROS integration, but it reads the
bag directly through rosbag2_py.  It therefore needs neither ``ros2 bag play``
nor QoS overrides and never publishes the multi-gigabyte sensor messages.
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import re
import shutil
import sys
import tempfile
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.serialization import deserialize_message
from rclpy.utilities import remove_ros_args
from rosbag2_py import (
    ConverterOptions,
    ReadOrder,
    ReadOrderSortBy,
    SequentialReader,
    StorageFilter,
    StorageOptions,
)
from sensor_msgs.msg import CameraInfo, CompressedImage, PointCloud2
from tf2_msgs.msg import TFMessage


TARGET_WORKSPACE = (
    "/opt/nvidia/deepstream/deepstream/sources/apps/sample_apps/"
    "deepstream-3d-lidar-sensor-fusion"
)
BASE_CONFIG_NAME = "ds3d_lidar_plus_multi_cam_bev_fusion_with_label.yaml"
OUTPUT_CONFIG_NAME = "ds3d_lidar_plus_multi_cam_bev_fusion.yaml"
CALIBRATION_FILE_NAME = "bevfusion_calibration.json"

CAMERA_SLOTS = (
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_FRONT_LEFT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
)

LIDAR_TOPICS = (
    "/sensor/lidar/top/points",
    "/sensor/lidar/front/points",
    "/sensor/lidar/left/points",
    "/sensor/lidar/right/points",
)

LIDAR_EXPECTED_FRAMES = {
    "/sensor/lidar/top/points": "lidar_top",
    "/sensor/lidar/front/points": "lidar_front",
    "/sensor/lidar/left/points": "lidar_left",
    "/sensor/lidar/right/points": "lidar_right",
}

MODEL_MIN = np.array((-54.0, -54.0, -5.0), dtype=np.float32)
MODEL_MAX = np.array((54.0, 54.0, 3.0), dtype=np.float32)
MODEL_VOXEL_SIZE = np.array((0.075, 0.075, 0.2), dtype=np.float32)
MODEL_POINT_LIMIT = 242_180
IMAGE_WIDTH = 1600
IMAGE_HEIGHT = 900


def _camera_image_topic(camera_name: str) -> str:
    return f"/sensor/camera/{camera_name}/image_rect_color/compressed"


def _camera_info_topic(camera_name: str) -> str:
    return f"/sensor/camera/{camera_name}/camera_info"


def _normalise_frame(frame_id: str) -> str:
    return frame_id.strip().lstrip("/")


def _stamp_ns(message) -> int:
    stamp = message.header.stamp
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def _quaternion_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    quaternion = np.array((x, y, z, w), dtype=np.float64)
    norm = float(quaternion @ quaternion)
    if norm < np.finfo(np.float64).eps:
        raise ValueError("TF contains a zero-length quaternion")
    quaternion *= math.sqrt(2.0 / norm)
    outer = np.outer(quaternion, quaternion)
    return np.array(
        (
            (1.0 - outer[1, 1] - outer[2, 2], outer[0, 1] - outer[2, 3], outer[0, 2] + outer[1, 3]),
            (outer[0, 1] + outer[2, 3], 1.0 - outer[0, 0] - outer[2, 2], outer[1, 2] - outer[0, 3]),
            (outer[0, 2] - outer[1, 3], outer[1, 2] + outer[0, 3], 1.0 - outer[0, 0] - outer[1, 1]),
        ),
        dtype=np.float64,
    )


def _transform_matrix(transform) -> np.ndarray:
    rotation = transform.rotation
    translation = transform.translation
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = _quaternion_matrix(
        rotation.x, rotation.y, rotation.z, rotation.w
    )
    result[:3, 3] = (translation.x, translation.y, translation.z)
    return result


class TransformGraph:
    """Small static-TF graph whose matrices map source coordinates to target."""

    def __init__(self) -> None:
        self._edges: Dict[Tuple[str, str], np.ndarray] = {}

    def add(self, parent: str, child: str, parent_from_child: np.ndarray) -> None:
        parent = _normalise_frame(parent)
        child = _normalise_frame(child)
        if not parent or not child or parent == child:
            return
        key = (parent, child)
        existing = self._edges.get(key)
        if existing is None:
            self._edges[key] = parent_from_child
        elif not np.allclose(existing, parent_from_child, atol=1e-6, rtol=1e-6):
            # The required sensor extrinsics are static.  Retain their first value
            # if a recording repeats a slightly different transform later.
            return

    def add_message(self, message: TFMessage) -> None:
        for stamped in message.transforms:
            self.add(
                stamped.header.frame_id,
                stamped.child_frame_id,
                _transform_matrix(stamped.transform),
            )

    def lookup(self, target: str, source: str) -> np.ndarray:
        target = _normalise_frame(target)
        source = _normalise_frame(source)
        if target == source:
            return np.eye(4, dtype=np.float64)

        adjacency: Dict[str, List[Tuple[str, np.ndarray]]] = {}
        for (parent, child), parent_from_child in self._edges.items():
            adjacency.setdefault(child, []).append((parent, parent_from_child))
            adjacency.setdefault(parent, []).append(
                (child, np.linalg.inv(parent_from_child))
            )

        queue = deque(((source, np.eye(4, dtype=np.float64)),))
        visited = {source}
        while queue:
            frame, frame_from_source = queue.popleft()
            for neighbour, neighbour_from_frame in adjacency.get(frame, ()):
                if neighbour in visited:
                    continue
                neighbour_from_source = neighbour_from_frame @ frame_from_source
                if neighbour == target:
                    return neighbour_from_source
                visited.add(neighbour)
                queue.append((neighbour, neighbour_from_source))
        raise KeyError(f"No TF path from {source!r} to {target!r}")


@dataclass
class StampedMessage:
    header_ns: int
    record_ns: int
    ordinal: int
    message: object


@dataclass(frozen=True)
class AssociationSourceSelection:
    name: str
    topic: str
    message_type: str
    header_ns: int
    timestamp_offset_ms: int
    delta_from_reference_ns: int
    residual_ns: int
    source_record_index: int
    source_topic_index: int
    source_recv_timestamp_ns: int
    source_send_timestamp_ns: int


@dataclass
class AssociationFrameSelection:
    group_id: int
    group_header_ns: int
    group_frame_id: str
    association_record_recv_ns: int
    sources: Dict[str, AssociationSourceSelection]
    association_physical_record_index: Optional[int] = None


@dataclass(frozen=True)
class ResolvedAssociationMessage:
    stamped: StampedMessage
    source_record_index: int
    source_physical_record_index: int


@dataclass
class Calibration:
    camera_intrinsics: np.ndarray
    camera2lidar: np.ndarray
    lidar2image: np.ndarray
    img_aug_matrix: np.ndarray
    camera_frames: Dict[str, str]
    lidar_transforms: Dict[str, np.ndarray]
    crop: Dict[str, float]


def _open_reader(bag_file: Path, topics: Iterable[str]) -> SequentialReader:
    reader = SequentialReader()
    reader.open(
        StorageOptions(uri=str(bag_file), storage_id="mcap"),
        ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"),
    )
    reader.set_filter(StorageFilter(topics=list(topics)))
    return reader


def _open_file_order_reader(
    bag_file: Path, topics: Optional[Iterable[str]] = None
) -> SequentialReader:
    """Open an MCAP reader whose iteration follows physical storage order."""

    reader = SequentialReader()
    reader.open(
        StorageOptions(uri=str(bag_file), storage_id="mcap"),
        ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"),
    )
    if not reader.set_read_order(ReadOrder(ReadOrderSortBy.File, False)):
        raise RuntimeError(
            "The MCAP storage plugin does not support deterministic physical file-order reading"
        )
    if topics is not None:
        reader.set_filter(StorageFilter(topics=list(topics)))
    return reader


class BevFusionBagConverter(Node):
    def __init__(self, options: argparse.Namespace) -> None:
        super().__init__("bevfusion_bag_converter")
        self.options = options
        self.bag_file = Path(options.bag).expanduser().resolve()
        self.sample_root = Path(options.sample_root).expanduser().resolve()
        self.dataset = options.dataset
        self.base_config = (
            Path(options.base_config).expanduser().resolve()
            if options.base_config
            else self.sample_root / BASE_CONFIG_NAME
        )

        self.camera_names = {
            "CAM_FRONT": options.front_camera,
            "CAM_FRONT_RIGHT": "rspf_l",
            "CAM_FRONT_LEFT": "lspf_r",
            "CAM_BACK": options.rear_camera,
            "CAM_BACK_LEFT": "lspr_l",
            "CAM_BACK_RIGHT": "rspr_r",
        }
        self.camera_topics = {
            slot: _camera_image_topic(name)
            for slot, name in self.camera_names.items()
        }
        self.info_topics = {
            slot: _camera_info_topic(name)
            for slot, name in self.camera_names.items()
        }

        self._validate_options()

    def _validate_options(self) -> None:
        if not self.bag_file.is_file() or self.bag_file.suffix.lower() != ".mcap":
            raise ValueError(
                "--bag must name the exact existing .mcap file, not its directory or metadata.yaml"
            )
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", self.dataset):
            raise ValueError(
                "--dataset must contain only letters, numbers, dot, underscore, or hyphen"
            )
        if not self.sample_root.is_dir():
            raise ValueError(f"BEVFusion sample root does not exist: {self.sample_root}")
        if not self.base_config.is_file():
            raise ValueError(f"Base pipeline config does not exist: {self.base_config}")
        if self.options.sync_tolerance_ms <= 0:
            raise ValueError("--sync-tolerance-ms must be positive")
        if self.options.jpeg_quality < 1 or self.options.jpeg_quality > 100:
            raise ValueError("--jpeg-quality must be between 1 and 100")
        if self.options.max_frames < 0:
            raise ValueError("--max-frames cannot be negative")
        if self.options.min_radius < 0:
            raise ValueError("--min-radius cannot be negative")
        if getattr(self.options, "use_sensor_associations", False):
            association_topic = getattr(self.options, "association_topic", "")
            if not association_topic or not association_topic.startswith("/"):
                raise ValueError(
                    "--association-topic must be a nonempty absolute ROS topic name"
                )

        output = self.sample_root / "data" / self.dataset
        if output.exists():
            raise FileExistsError(
                f"Output dataset already exists and will not be overwritten: {output}"
            )

    def run(self) -> Path:
        self.get_logger().info(f"Reading calibration from {self.bag_file}")
        calibration, camera_info_metadata = self._load_calibration()

        data_root = self.sample_root / "data"
        data_root.mkdir(parents=True, exist_ok=True)
        output = data_root / self.dataset

        with tempfile.TemporaryDirectory(
            prefix=f".{self.dataset}.converting-", dir=data_root
        ) as temporary_name:
            staging = Path(temporary_name)
            for slot in CAMERA_SLOTS:
                (staging / slot).mkdir()
            (staging / "LIDAR_TOP").mkdir()

            if getattr(self.options, "use_sensor_associations", False):
                self.get_logger().info(
                    "Converting AssociationGroup-selected frames in physical MCAP order"
                )
                conversion = self._convert_association_stream(staging, calibration)
            else:
                self.get_logger().info(
                    "Converting synchronized frames (reference: top LiDAR Header.stamp)"
                )
                conversion = self._convert_stream(staging, calibration)
            frame_count = len(conversion["frames"])
            if frame_count == 0:
                raise RuntimeError("No synchronized frames were found")

            fps = self._nominal_fps(conversion["frames"])
            self._write_runtime_files(
                staging,
                calibration,
                camera_info_metadata,
                conversion,
                fps,
            )
            staging.rename(output)

        self.get_logger().info(
            f"Created {output} with {frame_count} synchronized frames at {fps}/1 FPS"
        )
        return output

    def _load_calibration(self) -> Tuple[Calibration, Dict[str, object]]:
        slot_by_info_topic = {topic: slot for slot, topic in self.info_topics.items()}
        camera_infos: Dict[str, CameraInfo] = {}
        graph = TransformGraph()
        topics = set(slot_by_info_topic) | {"/tf_static"}
        if getattr(self.options, "use_sensor_associations", False):
            reader = _open_file_order_reader(self.bag_file, topics)
        else:
            reader = _open_reader(self.bag_file, topics)

        while reader.has_next():
            topic, serialised, _record_ns = reader.read_next()
            if topic == "/tf_static":
                graph.add_message(deserialize_message(serialised, TFMessage))
            elif topic in slot_by_info_topic and slot_by_info_topic[topic] not in camera_infos:
                camera_infos[slot_by_info_topic[topic]] = deserialize_message(
                    serialised, CameraInfo
                )

            if len(camera_infos) == len(CAMERA_SLOTS):
                required_frames = [
                    _normalise_frame(camera_infos[slot].header.frame_id)
                    for slot in CAMERA_SLOTS
                ] + list(LIDAR_EXPECTED_FRAMES.values())
                try:
                    for frame in required_frames:
                        graph.lookup("lidar_top", frame)
                except KeyError:
                    continue
                break

        missing = [slot for slot in CAMERA_SLOTS if slot not in camera_infos]
        if missing:
            raise RuntimeError(f"Missing CameraInfo messages for: {', '.join(missing)}")

        camera_intrinsics: List[np.ndarray] = []
        camera2lidar: List[np.ndarray] = []
        lidar2image: List[np.ndarray] = []
        camera_frames: Dict[str, str] = {}
        info_metadata: Dict[str, object] = {}

        # The source images are 2400x1200.  Crop centrally to the nearest
        # integer 16:9 width, then resize to the sample's 1600x900 input.
        source_widths = {int(info.width) for info in camera_infos.values()}
        source_heights = {int(info.height) for info in camera_infos.values()}
        if source_widths != {2400} or source_heights != {1200}:
            raise RuntimeError(
                f"Expected rectified 2400x1200 cameras, got widths={source_widths}, "
                f"heights={source_heights}"
            )
        crop_width = int(math.ceil(1200.0 * 16.0 / 9.0))
        crop_x = (2400 - crop_width) // 2
        crop_y = 0
        scale_x = IMAGE_WIDTH / crop_width
        scale_y = IMAGE_HEIGHT / 1200.0
        image_affine = np.array(
            (
                (scale_x, 0.0, -crop_x * scale_x),
                (0.0, scale_y, -crop_y * scale_y),
                (0.0, 0.0, 1.0),
            ),
            dtype=np.float64,
        )

        bev_from_top = np.diag((-1.0, -1.0, 1.0, 1.0)).astype(np.float64)

        for slot in CAMERA_SLOTS:
            info = camera_infos[slot]
            frame = _normalise_frame(info.header.frame_id)
            camera_frames[slot] = frame
            projection = np.asarray(info.p, dtype=np.float64).reshape(3, 4)
            rectified_intrinsic = projection[:, :3]
            output_intrinsic = image_affine @ rectified_intrinsic
            intrinsic4 = np.eye(4, dtype=np.float64)
            intrinsic4[:3, :3] = output_intrinsic

            top_from_camera = graph.lookup("lidar_top", frame)
            bev_from_camera = bev_from_top @ top_from_camera
            camera_from_bev = np.linalg.inv(bev_from_camera)

            camera_intrinsics.append(intrinsic4)
            camera2lidar.append(bev_from_camera)
            lidar2image.append(intrinsic4 @ camera_from_bev)

            info_metadata[slot] = {
                "bag_camera": self.camera_names[slot],
                "image_topic": self.camera_topics[slot],
                "camera_info_topic": self.info_topics[slot],
                "optical_frame": frame,
                "source_width": int(info.width),
                "source_height": int(info.height),
                "rectified_projection": projection.tolist(),
                "distortion_model": info.distortion_model,
                "recorded_distortion": list(info.d),
                "output_uses_rectified_image_and_zero_distortion": True,
            }

        lidar_transforms = {}
        for topic, frame in LIDAR_EXPECTED_FRAMES.items():
            lidar_transforms[topic] = bev_from_top @ graph.lookup("lidar_top", frame)

        aug = np.array(
            (
                (0.48, 0.0, 0.0, -32.0),
                (0.0, 0.48, 0.0, -176.0),
                (0.0, 0.0, 1.0, 0.0),
                (0.0, 0.0, 0.0, 1.0),
            ),
            dtype=np.float32,
        )

        calibration = Calibration(
            camera_intrinsics=np.asarray([camera_intrinsics], dtype=np.float32),
            camera2lidar=np.asarray([camera2lidar], dtype=np.float32),
            lidar2image=np.asarray([lidar2image], dtype=np.float32),
            img_aug_matrix=np.asarray([[aug] * 6], dtype=np.float32),
            camera_frames=camera_frames,
            lidar_transforms=lidar_transforms,
            crop={
                "source_width": 2400,
                "source_height": 1200,
                "x": crop_x,
                "y": crop_y,
                "width": crop_width,
                "height": 1200,
                "output_width": IMAGE_WIDTH,
                "output_height": IMAGE_HEIGHT,
                "scale_x": scale_x,
                "scale_y": scale_y,
            },
        )
        self._validate_calibration(calibration)
        return calibration, info_metadata

    @staticmethod
    def _validate_calibration(calibration: Calibration) -> None:
        expected = (1, 6, 4, 4)
        for name in (
            "camera_intrinsics",
            "camera2lidar",
            "lidar2image",
            "img_aug_matrix",
        ):
            value = getattr(calibration, name)
            if value.shape != expected or not np.isfinite(value).all():
                raise RuntimeError(
                    f"Invalid {name}: expected finite {expected}, got {value.shape}"
                )

        for index in range(6):
            rotation = calibration.camera2lidar[0, index, :3, :3]
            if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4):
                raise RuntimeError(f"Camera {index} extrinsic rotation is not orthonormal")
            if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-4):
                raise RuntimeError(f"Camera {index} extrinsic rotation has invalid determinant")
            expected_projection = (
                calibration.camera_intrinsics[0, index]
                @ np.linalg.inv(calibration.camera2lidar[0, index])
            )
            if not np.allclose(
                calibration.lidar2image[0, index], expected_projection, atol=2e-3
            ):
                raise RuntimeError(f"Camera {index} lidar2image is inconsistent")

    @staticmethod
    def _reader_topic_types(reader: SequentialReader) -> Dict[str, str]:
        topic_types: Dict[str, str] = {}
        for metadata in reader.get_all_topics_and_types():
            existing = topic_types.get(metadata.name)
            if existing is not None and existing != metadata.type:
                raise RuntimeError(
                    f"Input bag declares conflicting types for {metadata.name}: "
                    f"{existing!r} and {metadata.type!r}"
                )
            topic_types[metadata.name] = metadata.type
        return topic_types

    @staticmethod
    def _association_entry_selection(
        entry, reference_header_ns: int
    ) -> AssociationSourceSelection:
        topic = str(entry.topic)
        if not topic:
            raise RuntimeError("AssociationGroup contains an entry with an empty topic")
        header_ns = int(entry.stamp.sec) * 1_000_000_000 + int(entry.stamp.nanosec)
        timestamp_offset_ms = int(entry.timestamp_offset_ms)
        delta_from_reference_ns = int(entry.delta_from_reference_ns)
        residual_ns = int(entry.residual_ns)
        expected_delta_ns = header_ns - reference_header_ns
        expected_residual_ns = (
            expected_delta_ns - timestamp_offset_ms * 1_000_000
        )
        if delta_from_reference_ns != expected_delta_ns:
            raise RuntimeError(
                f"Association entry {topic} has delta_from_reference_ns="
                f"{delta_from_reference_ns}, expected {expected_delta_ns}"
            )
        if residual_ns != expected_residual_ns:
            raise RuntimeError(
                f"Association entry {topic} has residual_ns={residual_ns}, "
                f"expected {expected_residual_ns}"
            )
        return AssociationSourceSelection(
            name=str(entry.name),
            topic=topic,
            message_type=str(entry.message_type),
            header_ns=header_ns,
            timestamp_offset_ms=timestamp_offset_ms,
            delta_from_reference_ns=delta_from_reference_ns,
            residual_ns=residual_ns,
            source_record_index=int(entry.source_record_index),
            source_topic_index=int(entry.source_topic_index),
            source_recv_timestamp_ns=int(entry.source_recv_timestamp_ns),
            source_send_timestamp_ns=int(entry.source_send_timestamp_ns),
        )

    def _read_association_groups(
        self,
    ) -> Tuple[List[AssociationFrameSelection], object, int]:
        association_topic = self.options.association_topic
        reference_topic = LIDAR_TOPICS[0]
        reader = _open_file_order_reader(self.bag_file)
        topic_types = self._reader_topic_types(reader)
        expected_association_type = (
            "multi_lidar_cam_association/msg/AssociationGroup"
        )
        actual_association_type = topic_types.get(association_topic)
        if actual_association_type is None:
            raise RuntimeError(
                f"Association topic is absent from the input bag: {association_topic}"
            )
        if actual_association_type != expected_association_type:
            raise RuntimeError(
                f"Association topic {association_topic} has type "
                f"{actual_association_type!r}, expected {expected_association_type!r}"
            )

        required_types = {
            topic: "sensor_msgs/msg/PointCloud2" for topic in LIDAR_TOPICS
        }
        required_types.update(
            {
                topic: "sensor_msgs/msg/CompressedImage"
                for topic in self.camera_topics.values()
            }
        )
        if len(required_types) != len(LIDAR_TOPICS) + len(CAMERA_SLOTS):
            raise RuntimeError("Configured BEVFusion sensor topics are not unique")
        for topic, expected_type in required_types.items():
            actual_type = topic_types.get(topic)
            if actual_type is None:
                raise RuntimeError(
                    f"Required association-selected sensor topic is absent: {topic}"
                )
            if actual_type != expected_type:
                raise RuntimeError(
                    f"Required sensor topic {topic} has type {actual_type!r}, "
                    f"expected {expected_type!r}"
                )

        try:
            from multi_lidar_cam_association.msg import AssociationGroup
        except Exception as error:
            raise RuntimeError(
                "Association mode requires the built multi_lidar_cam_association "
                "message package"
            ) from error

        reader.set_filter(
            StorageFilter(topics=[association_topic, reference_topic])
        )

        groups_by_id: Dict[int, AssociationFrameSelection] = {}
        reference_record_indices = set()
        reference_topic_indices = set()
        top_record_count = 0
        association_record_ordinal = 0
        while reader.has_next():
            topic, serialised, record_ns = reader.read_next()
            if topic == reference_topic:
                top_record_count += 1
                continue
            if topic != association_topic:
                continue
            try:
                group = deserialize_message(serialised, AssociationGroup)
            except Exception as error:
                raise RuntimeError(
                    f"Could not deserialize AssociationGroup record "
                    f"{association_record_ordinal}"
                ) from error
            association_record_ordinal += 1

            group_id = int(group.id)
            if group_id in groups_by_id:
                raise RuntimeError(f"Duplicate AssociationGroup id: {group_id}")
            group_header_ns = _stamp_ns(group)
            reference = self._association_entry_selection(
                group.reference_lidar, group_header_ns
            )
            if reference.topic != reference_topic:
                raise RuntimeError(
                    f"AssociationGroup {group_id} reference topic is "
                    f"{reference.topic!r}, expected {reference_topic!r}"
                )
            if reference.message_type != "PointCloud2":
                raise RuntimeError(
                    f"AssociationGroup {group_id} reference has message type "
                    f"{reference.message_type!r}, expected 'PointCloud2'"
                )
            if (
                reference.timestamp_offset_ms != 0
                or reference.delta_from_reference_ns != 0
                or reference.residual_ns != 0
            ):
                raise RuntimeError(
                    f"AssociationGroup {group_id} top-LiDAR reference has a "
                    "nonzero offset, delta, or residual"
                )
            if int(record_ns) != reference.source_recv_timestamp_ns:
                raise RuntimeError(
                    f"AssociationGroup {group_id} receive timestamp {int(record_ns)} "
                    "differs from its top-LiDAR reference receive timestamp "
                    f"{reference.source_recv_timestamp_ns}"
                )

            all_entries: Dict[str, AssociationSourceSelection] = {
                reference.topic: reference
            }
            categorised_entries = [
                (entry, "PointCloud2") for entry in group.associated_lidars
            ] + [
                (entry, None) for entry in group.cameras
            ]
            for raw_entry, expected_entry_type in categorised_entries:
                selection = self._association_entry_selection(
                    raw_entry, group_header_ns
                )
                if selection.topic in all_entries:
                    raise RuntimeError(
                        f"AssociationGroup {group_id} contains duplicate topic "
                        f"{selection.topic}"
                    )
                if expected_entry_type is not None:
                    if selection.message_type != expected_entry_type:
                        raise RuntimeError(
                            f"AssociationGroup {group_id} LiDAR {selection.topic} "
                            f"has message type {selection.message_type!r}, expected "
                            f"{expected_entry_type!r}"
                        )
                    expected_bag_type = "sensor_msgs/msg/PointCloud2"
                elif selection.message_type == "CompressedImage":
                    expected_bag_type = "sensor_msgs/msg/CompressedImage"
                elif selection.message_type == "Image":
                    expected_bag_type = "sensor_msgs/msg/Image"
                else:
                    raise RuntimeError(
                        f"AssociationGroup {group_id} camera {selection.topic} has "
                        f"unsupported message type {selection.message_type!r}"
                    )
                actual_bag_type = topic_types.get(selection.topic)
                if actual_bag_type is None:
                    raise RuntimeError(
                        f"AssociationGroup {group_id} refers to absent topic "
                        f"{selection.topic}"
                    )
                if actual_bag_type != expected_bag_type:
                    raise RuntimeError(
                        f"AssociationGroup {group_id} entry {selection.topic} says "
                        f"{selection.message_type!r}, but the bag topic type is "
                        f"{actual_bag_type!r}"
                    )
                all_entries[selection.topic] = selection

            missing_topics = [
                topic for topic in required_types if topic not in all_entries
            ]
            if missing_topics:
                raise RuntimeError(
                    f"AssociationGroup {group_id} is missing required sensor topics: "
                    + ", ".join(missing_topics)
                )
            selected_sources = {
                topic: all_entries[topic] for topic in required_types
            }
            for topic in LIDAR_TOPICS:
                if selected_sources[topic].message_type != "PointCloud2":
                    raise RuntimeError(
                        f"AssociationGroup {group_id} required LiDAR {topic} is not "
                        "a PointCloud2 entry"
                    )
            for topic in self.camera_topics.values():
                if selected_sources[topic].message_type != "CompressedImage":
                    raise RuntimeError(
                        f"AssociationGroup {group_id} required camera {topic} is not "
                        "a CompressedImage entry"
                    )

            if reference.source_topic_index in reference_topic_indices:
                raise RuntimeError(
                    f"Top-LiDAR topic ordinal {reference.source_topic_index} is "
                    "referenced by more than one AssociationGroup"
                )
            if reference.source_record_index in reference_record_indices:
                raise RuntimeError(
                    f"Top-LiDAR source record {reference.source_record_index} is "
                    "referenced by more than one AssociationGroup"
                )
            reference_topic_indices.add(reference.source_topic_index)
            reference_record_indices.add(reference.source_record_index)
            groups_by_id[group_id] = AssociationFrameSelection(
                group_id=group_id,
                group_header_ns=group_header_ns,
                group_frame_id=str(group.header.frame_id),
                association_record_recv_ns=int(record_ns),
                sources=selected_sources,
            )

        group_count = len(groups_by_id)
        if group_count == 0:
            raise RuntimeError(f"Association topic contains no records: {association_topic}")
        if group_count != top_record_count:
            raise RuntimeError(
                f"AssociationGroup count {group_count} does not equal top-LiDAR "
                f"record count {top_record_count}"
            )
        expected_ids = set(range(group_count))
        actual_ids = set(groups_by_id)
        if actual_ids != expected_ids:
            missing_ids = sorted(expected_ids - actual_ids)
            unexpected_ids = sorted(actual_ids - expected_ids)
            raise RuntimeError(
                "AssociationGroup IDs are incomplete: "
                f"missing={missing_ids}, unexpected={unexpected_ids}"
            )
        if reference_topic_indices != set(range(top_record_count)):
            missing_ordinals = sorted(
                set(range(top_record_count)) - reference_topic_indices
            )
            unexpected_ordinals = sorted(
                reference_topic_indices - set(range(top_record_count))
            )
            raise RuntimeError(
                "AssociationGroups do not select every top-LiDAR record exactly "
                f"once: missing_ordinals={missing_ordinals}, "
                f"unexpected_ordinals={unexpected_ordinals}"
            )

        frames = [groups_by_id[group_id] for group_id in range(group_count)]
        return frames, AssociationGroup, top_record_count

    def _association_frame_report(
        self,
        output_index: int,
        frame: AssociationFrameSelection,
        resolved: Mapping[str, ResolvedAssociationMessage],
    ) -> Dict[str, object]:
        source_details: Dict[str, Dict[str, object]] = {}
        for topic, selection in frame.sources.items():
            actual = resolved[topic]
            source_details[topic] = {
                "name": selection.name,
                "message_type": selection.message_type,
                "source_topic_index": selection.source_topic_index,
                "source_record_index": selection.source_record_index,
                "source_physical_record_index": (
                    actual.source_physical_record_index
                ),
                "header_ns": actual.stamped.header_ns,
                "source_recv_timestamp_ns": actual.stamped.record_ns,
                "source_send_timestamp_ns": selection.source_send_timestamp_ns,
                "timestamp_offset_ms": selection.timestamp_offset_ms,
                "delta_from_reference_ns": selection.delta_from_reference_ns,
                "residual_ns": selection.residual_ns,
            }

        reference = frame.sources[LIDAR_TOPICS[0]]
        return {
            "output_index": output_index,
            "group_id": frame.group_id,
            "association_group_id": frame.group_id,
            "association_record_receive_ns": frame.association_record_recv_ns,
            "association_record_physical_index": (
                frame.association_physical_record_index
            ),
            "group_header_ns": frame.group_header_ns,
            "group_frame_id": frame.group_frame_id,
            "reference_ordinal": reference.source_topic_index,
            "reference_header_ns": reference.header_ns,
            "reference_record_ns": reference.source_recv_timestamp_ns,
            "reference_record_latency_ms": (
                reference.source_recv_timestamp_ns - reference.header_ns
            )
            / 1_000_000.0,
            "source_offsets_ms": {
                topic: selection.delta_from_reference_ns / 1_000_000.0
                for topic, selection in frame.sources.items()
            },
            "configured_offsets_ms": {
                topic: selection.timestamp_offset_ms
                for topic, selection in frame.sources.items()
            },
            "source_header_ns": {
                topic: selection.header_ns
                for topic, selection in frame.sources.items()
            },
            "source_receive_ns": {
                topic: selection.source_recv_timestamp_ns
                for topic, selection in frame.sources.items()
            },
            "source_record_ns": {
                topic: selection.source_recv_timestamp_ns
                for topic, selection in frame.sources.items()
            },
            "source_send_ns": {
                topic: selection.source_send_timestamp_ns
                for topic, selection in frame.sources.items()
            },
            "source_ordinals": {
                topic: selection.source_topic_index
                for topic, selection in frame.sources.items()
            },
            "source_record_indices": {
                topic: selection.source_record_index
                for topic, selection in frame.sources.items()
            },
            "source_physical_record_indices": {
                topic: resolved[topic].source_physical_record_index
                for topic in frame.sources
            },
            "delta_from_reference_ns": {
                topic: selection.delta_from_reference_ns
                for topic, selection in frame.sources.items()
            },
            "residual_ns": {
                topic: selection.residual_ns
                for topic, selection in frame.sources.items()
            },
            "sources": source_details,
        }

    def _convert_association_stream(
        self, staging: Path, calibration: Calibration
    ) -> Dict[str, object]:
        frames, AssociationGroup, top_record_count = self._read_association_groups()
        association_topic = self.options.association_topic
        required_topics = tuple(LIDAR_TOPICS) + tuple(self.camera_topics.values())
        selector_map: Dict[
            Tuple[str, int],
            List[Tuple[AssociationFrameSelection, AssociationSourceSelection]],
        ] = {}
        for frame in frames:
            for topic in required_topics:
                selection = frame.sources[topic]
                selector_key = (topic, selection.source_topic_index)
                existing_uses = selector_map.setdefault(selector_key, [])
                if existing_uses:
                    existing = existing_uses[0][1]
                    identity_fields = (
                        "name",
                        "message_type",
                        "header_ns",
                        "timestamp_offset_ms",
                        "source_record_index",
                        "source_recv_timestamp_ns",
                        "source_send_timestamp_ns",
                    )
                    inconsistent_fields = [
                        field
                        for field in identity_fields
                        if getattr(existing, field) != getattr(selection, field)
                    ]
                    if inconsistent_fields:
                        raise RuntimeError(
                            f"Reused association selector {selector_key} has "
                            "inconsistent source identity fields: "
                            + ", ".join(inconsistent_fields)
                        )
                existing_uses.append((frame, selection))

        output_group_count = len(frames)
        if self.options.max_frames:
            output_group_count = min(output_group_count, self.options.max_frames)
        output_group_ids = {
            frame.group_id for frame in frames[:output_group_count]
        }
        pending: Dict[int, Dict[str, ResolvedAssociationMessage]] = {}
        converted_frames: List[Dict[str, object]] = []
        lidar_statistics: List[Dict[str, object]] = []
        next_output_position = 0
        topic_ordinals = {topic: 0 for topic in required_topics}
        resolved_selector_keys = set()
        resolved_selector_occurrences = 0
        seen_group_records = set()
        source_record_index = 0
        physical_record_index = 0
        previous_was_original = False
        previous_original: Optional[Tuple[str, int, Optional[int], int]] = None

        def write_ready_frames() -> None:
            nonlocal next_output_position
            while next_output_position < output_group_count:
                frame = frames[next_output_position]
                selected = pending.get(frame.group_id)
                if (
                    selected is None
                    or len(selected) != len(required_topics)
                    or frame.association_physical_record_index is None
                ):
                    break
                frame_index = len(converted_frames)
                lidar_stat = self._write_frame(
                    staging,
                    frame_index,
                    {
                        topic: selected[topic].stamped
                        for topic in required_topics
                    },
                    calibration,
                )
                lidar_statistics.append(lidar_stat)
                converted_frames.append(
                    self._association_frame_report(frame_index, frame, selected)
                )
                del pending[frame.group_id]
                next_output_position += 1
                if frame_index == 0 or (frame_index + 1) % 10 == 0:
                    self.get_logger().info(f"Wrote frame {frame_index + 1}")

        reader = _open_file_order_reader(self.bag_file)
        while reader.has_next():
            topic, serialised, record_ns = reader.read_next()
            record_ns = int(record_ns)
            if topic == association_topic:
                try:
                    group = deserialize_message(serialised, AssociationGroup)
                except Exception as error:
                    raise RuntimeError(
                        f"Could not deserialize AssociationGroup at physical record "
                        f"{physical_record_index}"
                    ) from error
                group_id = int(group.id)
                if group_id >= len(frames):
                    raise RuntimeError(
                        f"AssociationGroup at physical record {physical_record_index} "
                        f"has invalid id {group_id}"
                    )
                if group_id in seen_group_records:
                    raise RuntimeError(f"Duplicate AssociationGroup id: {group_id}")
                frame = frames[group_id]
                if record_ns != frame.association_record_recv_ns:
                    raise RuntimeError(
                        f"AssociationGroup {group_id} receive timestamp changed "
                        "between validation passes"
                    )
                reference = frame.sources[LIDAR_TOPICS[0]]
                if not previous_was_original or previous_original is None:
                    raise RuntimeError(
                        f"AssociationGroup {group_id} does not immediately follow "
                        "an original source record in physical MCAP order"
                    )
                (
                    previous_topic,
                    previous_source_index,
                    previous_topic_ordinal,
                    previous_physical_index,
                ) = previous_original
                if (
                    previous_physical_index + 1 != physical_record_index
                    or previous_topic != LIDAR_TOPICS[0]
                    or previous_source_index != reference.source_record_index
                    or previous_topic_ordinal != reference.source_topic_index
                ):
                    raise RuntimeError(
                        f"AssociationGroup {group_id} is not immediately after its "
                        "declared top-LiDAR source record"
                    )
                frame.association_physical_record_index = physical_record_index
                seen_group_records.add(group_id)
                previous_was_original = False
                physical_record_index += 1
                write_ready_frames()
                continue

            current_source_record_index = source_record_index
            source_record_index += 1
            current_topic_ordinal: Optional[int] = None
            if topic in topic_ordinals:
                current_topic_ordinal = topic_ordinals[topic]
                topic_ordinals[topic] += 1
                selector_key = (topic, current_topic_ordinal)
                selector_uses = selector_map.get(selector_key)
                if selector_uses:
                    message_class = (
                        PointCloud2 if topic in LIDAR_TOPICS else CompressedImage
                    )
                    try:
                        message = deserialize_message(serialised, message_class)
                    except Exception as error:
                        raise RuntimeError(
                            f"Could not deserialize selected source {topic} ordinal "
                            f"{current_topic_ordinal}"
                        ) from error
                    actual_header_ns = _stamp_ns(message)
                    resolved_selector_keys.add(selector_key)
                    for frame, selection in selector_uses:
                        if current_topic_ordinal != selection.source_topic_index:
                            raise RuntimeError(
                                f"AssociationGroup {frame.group_id} selected {topic} "
                                "topic ordinal does not match the source record"
                            )
                        if actual_header_ns != selection.header_ns:
                            raise RuntimeError(
                                f"AssociationGroup {frame.group_id} selected {topic} "
                                f"ordinal {current_topic_ordinal} with Header.stamp "
                                f"{actual_header_ns}, expected {selection.header_ns}"
                            )
                        if record_ns != selection.source_recv_timestamp_ns:
                            raise RuntimeError(
                                f"AssociationGroup {frame.group_id} selected {topic} "
                                f"ordinal {current_topic_ordinal} with receive timestamp "
                                f"{record_ns}, expected "
                                f"{selection.source_recv_timestamp_ns}"
                            )
                        if (
                            current_source_record_index
                            != selection.source_record_index
                        ):
                            raise RuntimeError(
                                f"AssociationGroup {frame.group_id} selected {topic} "
                                f"ordinal {current_topic_ordinal} at source record "
                                f"{current_source_record_index}, expected "
                                f"{selection.source_record_index}"
                            )
                        if topic == LIDAR_TOPICS[0] and (
                            actual_header_ns != frame.group_header_ns
                            or str(message.header.frame_id) != frame.group_frame_id
                        ):
                            raise RuntimeError(
                                f"AssociationGroup {frame.group_id} Header differs "
                                "from its selected top-LiDAR source Header"
                            )
                        resolved_selector_occurrences += 1
                        if frame.group_id in output_group_ids:
                            resolved = ResolvedAssociationMessage(
                                stamped=StampedMessage(
                                    header_ns=actual_header_ns,
                                    record_ns=record_ns,
                                    ordinal=current_topic_ordinal,
                                    message=message,
                                ),
                                source_record_index=current_source_record_index,
                                source_physical_record_index=physical_record_index,
                            )
                            selected = pending.setdefault(frame.group_id, {})
                            if topic in selected:
                                raise RuntimeError(
                                    f"AssociationGroup {frame.group_id} source {topic} "
                                    "was resolved more than once"
                                )
                            selected[topic] = resolved

            previous_original = (
                topic,
                current_source_record_index,
                current_topic_ordinal,
                physical_record_index,
            )
            previous_was_original = True
            physical_record_index += 1
            write_ready_frames()

        expected_group_ids = set(range(len(frames)))
        if seen_group_records != expected_group_ids:
            raise RuntimeError(
                "AssociationGroup records changed or disappeared between validation "
                f"passes: missing={sorted(expected_group_ids - seen_group_records)}"
            )
        expected_selector_occurrences = len(frames) * len(required_topics)
        if resolved_selector_occurrences != expected_selector_occurrences:
            missing_selectors = sorted(
                selector for selector in selector_map
                if selector not in resolved_selector_keys
            )
            raise RuntimeError(
                "Not every AssociationGroup sensor selector resolved exactly: "
                f"resolved={resolved_selector_occurrences}, "
                f"expected={expected_selector_occurrences}, "
                f"missing_selectors={missing_selectors}"
            )
        if topic_ordinals[LIDAR_TOPICS[0]] != top_record_count:
            raise RuntimeError(
                f"Physical-order pass found {topic_ordinals[LIDAR_TOPICS[0]]} "
                f"top-LiDAR records, expected {top_record_count}"
            )
        if len(converted_frames) != output_group_count:
            incomplete_groups = sorted(
                frame.group_id for frame in frames[:output_group_count]
                if frame.group_id in pending
            )
            raise RuntimeError(
                f"Only wrote {len(converted_frames)} of {output_group_count} "
                f"association-selected frames; incomplete_groups={incomplete_groups}"
            )

        return {
            "timestamp_source": (
                "AssociationGroup entries, validated against ROS message Header.stamp"
            ),
            "reference_topic": LIDAR_TOPICS[0],
            "sync_tolerance_ms": None,
            "selection_mode": "association_groups",
            "source_read_order": "file",
            "association_topic": association_topic,
            "association_group_count": len(frames),
            "source_top_lidar_record_count": top_record_count,
            "source_original_record_count": source_record_index,
            "source_physical_record_count": physical_record_index,
            "frames": converted_frames,
            "skipped_references": [],
            "lidar_statistics": lidar_statistics,
            "messages_seen": topic_ordinals,
            "selector_validation": {
                "status": "complete",
                "selected_sources_per_group": len(required_topics),
                "selector_occurrences": expected_selector_occurrences,
                "unique_source_records": len(resolved_selector_keys),
                "reused_selector_occurrences": (
                    expected_selector_occurrences - len(resolved_selector_keys)
                ),
                "validated_fields": [
                    "topic",
                    "source_topic_index",
                    "Header.stamp",
                    "source_recv_timestamp_ns",
                    "source_record_index",
                ],
                "source_send_timestamp_note": (
                    "Values are recorded from AssociationGroup entries; the "
                    "rosbag2_py SequentialReader API exposes receive timestamps only."
                ),
            },
        }

    def _convert_stream(
        self, staging: Path, calibration: Calibration
    ) -> Dict[str, object]:
        topic_to_slot = {topic: slot for slot, topic in self.camera_topics.items()}
        topics = list(self.camera_topics.values()) + list(LIDAR_TOPICS)
        queues: Dict[str, List[StampedMessage]] = {topic: [] for topic in topics}
        ordinals: Dict[str, int] = {topic: 0 for topic in topics}
        reader = _open_reader(self.bag_file, topics)
        frames: List[Dict[str, object]] = []
        skipped_references: List[Dict[str, object]] = []
        lidar_statistics: List[Dict[str, object]] = []
        tolerance_ns = int(round(self.options.sync_tolerance_ms * 1_000_000.0))
        reference_topic = LIDAR_TOPICS[0]
        finished = False

        while reader.has_next() and not finished:
            topic, serialised, record_ns = reader.read_next()
            if topic in topic_to_slot:
                message = deserialize_message(serialised, CompressedImage)
            elif topic in LIDAR_TOPICS:
                message = deserialize_message(serialised, PointCloud2)
            else:
                continue

            stamped = StampedMessage(
                header_ns=_stamp_ns(message),
                record_ns=int(record_ns),
                ordinal=ordinals[topic],
                message=message,
            )
            ordinals[topic] += 1
            self._insert_stamped(queues[topic], stamped)
            finished = self._drain_synchroniser(
                queues,
                staging,
                calibration,
                frames,
                skipped_references,
                lidar_statistics,
                tolerance_ns,
                eof=False,
            )

        if not finished:
            self._drain_synchroniser(
                queues,
                staging,
                calibration,
                frames,
                skipped_references,
                lidar_statistics,
                tolerance_ns,
                eof=True,
            )

        return {
            "timestamp_source": "ROS message Header.stamp",
            "reference_topic": reference_topic,
            "sync_tolerance_ms": self.options.sync_tolerance_ms,
            "frames": frames,
            "skipped_references": skipped_references,
            "lidar_statistics": lidar_statistics,
            "messages_seen": ordinals,
        }

    @staticmethod
    def _insert_stamped(queue: List[StampedMessage], item: StampedMessage) -> None:
        if not queue or item.header_ns >= queue[-1].header_ns:
            queue.append(item)
            return
        position = bisect.bisect_right([value.header_ns for value in queue], item.header_ns)
        queue.insert(position, item)

    def _drain_synchroniser(
        self,
        queues: MutableMapping[str, List[StampedMessage]],
        staging: Path,
        calibration: Calibration,
        frames: List[Dict[str, object]],
        skipped: List[Dict[str, object]],
        lidar_statistics: List[Dict[str, object]],
        tolerance_ns: int,
        eof: bool,
    ) -> bool:
        reference_topic = LIDAR_TOPICS[0]
        other_topics = [topic for topic in queues if topic != reference_topic]

        while queues[reference_topic]:
            reference = queues[reference_topic][0]
            empty_topics = [topic for topic in other_topics if not queues[topic]]
            if empty_topics:
                if not eof:
                    break
                queues[reference_topic].pop(0)
                skipped.append(
                    {
                        "reference_ordinal": reference.ordinal,
                        "reference_header_ns": reference.header_ns,
                        "reason": "input exhausted before all sensor topics were available",
                        "missing_topics": empty_topics,
                    }
                )
                continue
            if not eof and any(
                queues[topic][-1].header_ns < reference.header_ns
                for topic in other_topics
            ):
                break

            choices: Dict[str, Tuple[int, StampedMessage]] = {}
            for topic in other_topics:
                index = min(
                    range(len(queues[topic])),
                    key=lambda candidate: abs(
                        queues[topic][candidate].header_ns - reference.header_ns
                    ),
                )
                choices[topic] = (index, queues[topic][index])

            bad_offsets = {
                topic: (choice.header_ns - reference.header_ns) / 1_000_000.0
                for topic, (_index, choice) in choices.items()
                if abs(choice.header_ns - reference.header_ns) > tolerance_ns
            }
            queues[reference_topic].pop(0)
            if bad_offsets:
                skipped.append(
                    {
                        "reference_ordinal": reference.ordinal,
                        "reference_header_ns": reference.header_ns,
                        "reason": "nearest message exceeded synchronization tolerance",
                        "bad_offsets_ms": bad_offsets,
                    }
                )
                self._prune_stale_queues(
                    queues, reference.header_ns, tolerance_ns, reference_topic
                )
                continue

            selected = {reference_topic: reference}
            for topic, (index, choice) in choices.items():
                selected[topic] = choice
                del queues[topic][: index + 1]

            frame_index = len(frames)
            lidar_stat = self._write_frame(
                staging, frame_index, selected, calibration
            )
            lidar_statistics.append(lidar_stat)
            frames.append(
                {
                    "output_index": frame_index,
                    "reference_ordinal": reference.ordinal,
                    "reference_header_ns": reference.header_ns,
                    "reference_record_ns": reference.record_ns,
                    "reference_record_latency_ms": (
                        reference.record_ns - reference.header_ns
                    )
                    / 1_000_000.0,
                    "source_offsets_ms": {
                        topic: (item.header_ns - reference.header_ns) / 1_000_000.0
                        for topic, item in selected.items()
                    },
                    "source_header_ns": {
                        topic: item.header_ns for topic, item in selected.items()
                    },
                    "source_ordinals": {
                        topic: item.ordinal for topic, item in selected.items()
                    },
                }
            )

            if frame_index == 0 or (frame_index + 1) % 10 == 0:
                self.get_logger().info(f"Wrote frame {frame_index + 1}")

            if self.options.max_frames and len(frames) >= self.options.max_frames:
                return True

        return False

    @staticmethod
    def _prune_stale_queues(
        queues: MutableMapping[str, List[StampedMessage]],
        reference_ns: int,
        tolerance_ns: int,
        reference_topic: str,
    ) -> None:
        cutoff = reference_ns - tolerance_ns
        for topic, queue in queues.items():
            if topic == reference_topic:
                continue
            while len(queue) > 1 and queue[0].header_ns < cutoff:
                queue.pop(0)

    def _write_frame(
        self,
        staging: Path,
        frame_index: int,
        selected: Mapping[str, StampedMessage],
        calibration: Calibration,
    ) -> Dict[str, object]:
        for slot in CAMERA_SLOTS:
            stamped = selected[self.camera_topics[slot]]
            self._write_image(staging, slot, frame_index, stamped.message, calibration)

        point_sets: List[np.ndarray] = []
        source_ids: List[np.ndarray] = []
        counts_before: Dict[str, int] = {}
        counts_in_range: Dict[str, int] = {}
        frame_names: Dict[str, str] = {}

        for source_index, topic in enumerate(LIDAR_TOPICS):
            message = selected[topic].message
            frame_name = _normalise_frame(message.header.frame_id)
            frame_names[topic] = frame_name
            expected_frame = LIDAR_EXPECTED_FRAMES[topic]
            if frame_name != expected_frame:
                raise RuntimeError(
                    f"{topic} changed frame from expected {expected_frame!r} to {frame_name!r}"
                )
            transformed, raw_count = self._pointcloud_to_bev(
                message, calibration.lidar_transforms[topic]
            )
            counts_before[topic] = raw_count
            counts_in_range[topic] = len(transformed)
            point_sets.append(transformed)
            source_ids.append(np.full(len(transformed), source_index, dtype=np.int8))

        all_points = np.concatenate(point_sets, axis=0)
        all_source_ids = np.concatenate(source_ids, axis=0)
        sampled_points, sampled_source_ids, unique_voxels = self._sample_points(
            all_points, all_source_ids, frame_index
        )
        output_path = staging / "LIDAR_TOP" / f"{frame_index:06d}-LIDAR_TOP.bin"
        sampled_points.astype("<f4", copy=False).tofile(output_path)

        counts_sampled = {
            topic: int(np.count_nonzero(sampled_source_ids == source_index))
            for source_index, topic in enumerate(LIDAR_TOPICS)
        }
        if any(count == 0 for count in counts_sampled.values()):
            raise RuntimeError(
                f"Frame {frame_index} sampling removed an entire LiDAR source: {counts_sampled}"
            )

        return {
            "output_index": frame_index,
            "raw_points_by_topic": counts_before,
            "in_range_points_by_topic": counts_in_range,
            "sampled_points_by_topic": counts_sampled,
            "total_in_range_points": int(len(all_points)),
            "occupied_model_voxels": int(unique_voxels),
            "written_points": int(len(sampled_points)),
            "point_record_layout": ["x", "y", "z", "intensity", "channel"],
            "source_frames": frame_names,
        }

    def _write_image(
        self,
        staging: Path,
        slot: str,
        frame_index: int,
        message: CompressedImage,
        calibration: Calibration,
    ) -> None:
        encoded = np.frombuffer(message.data, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(
                f"OpenCV failed to decode {self.camera_topics[slot]} frame {frame_index}"
            )
        expected_shape = (
            int(calibration.crop["source_height"]),
            int(calibration.crop["source_width"]),
        )
        if image.shape[:2] != expected_shape:
            raise RuntimeError(
                f"Unexpected image shape for {slot}: {image.shape[:2]}, expected {expected_shape}"
            )

        x = int(calibration.crop["x"])
        y = int(calibration.crop["y"])
        width = int(calibration.crop["width"])
        height = int(calibration.crop["height"])
        cropped = image[y : y + height, x : x + width]
        resized = cv2.resize(
            cropped, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_AREA
        )
        output_path = staging / slot / f"{frame_index:06d}-{slot}.jpg"
        if not cv2.imwrite(
            str(output_path),
            resized,
            (cv2.IMWRITE_JPEG_QUALITY, self.options.jpeg_quality),
        ):
            raise RuntimeError(f"Failed to write {output_path}")

    def _pointcloud_to_bev(
        self, message: PointCloud2, bev_from_sensor: np.ndarray
    ) -> Tuple[np.ndarray, int]:
        fields = {field.name: field for field in message.fields}
        required = {"x", "y", "z", "intensity", "channel"}
        if not required.issubset(fields):
            raise RuntimeError(
                f"PointCloud2 is missing required fields: {sorted(required - fields.keys())}"
            )
        expected_offsets = {"x": 0, "y": 4, "z": 8, "intensity": 12, "channel": 14}
        actual_offsets = {name: int(fields[name].offset) for name in required}
        if actual_offsets != expected_offsets or int(message.point_step) != 32:
            raise RuntimeError(
                f"Unsupported PointCloud2 layout: offsets={actual_offsets}, point_step={message.point_step}"
            )

        endian = ">" if message.is_bigendian else "<"
        dtype = np.dtype(
            {
                "names": ("x", "y", "z", "intensity", "channel"),
                "formats": (endian + "f4", endian + "f4", endian + "f4", "u1", endian + "u2"),
                "offsets": (0, 4, 8, 12, 14),
                "itemsize": int(message.point_step),
            }
        )
        count = int(message.width) * int(message.height)
        structured = np.frombuffer(message.data, dtype=dtype, count=count)
        xyz = np.empty((count, 3), dtype=np.float32)
        xyz[:, 0] = structured["x"]
        xyz[:, 1] = structured["y"]
        xyz[:, 2] = structured["z"]
        transformed_xyz = (
            xyz @ bev_from_sensor[:3, :3].astype(np.float32).T
            + bev_from_sensor[:3, 3].astype(np.float32)
        )

        points = np.empty((count, 5), dtype=np.float32)
        points[:, :3] = transformed_xyz
        points[:, 3] = structured["intensity"].astype(np.float32)
        points[:, 4] = structured["channel"].astype(np.float32)

        valid = np.isfinite(points).all(axis=1)
        valid &= np.all(points[:, :3] >= MODEL_MIN, axis=1)
        valid &= np.all(points[:, :3] < MODEL_MAX, axis=1)
        if self.options.min_radius > 0:
            valid &= np.hypot(points[:, 0], points[:, 1]) >= self.options.min_radius
        return points[valid], count

    @staticmethod
    def _sample_points(
        points: np.ndarray, source_ids: np.ndarray, frame_index: int
    ) -> Tuple[np.ndarray, np.ndarray, int]:
        if not len(points):
            raise RuntimeError("All LiDAR points were removed by model-range filtering")

        voxel = np.floor((points[:, :3] - MODEL_MIN) / MODEL_VOXEL_SIZE).astype(
            np.int64
        )
        dimensions = np.ceil((MODEL_MAX - MODEL_MIN) / MODEL_VOXEL_SIZE).astype(
            np.int64
        )
        voxel_ids = (
            (voxel[:, 0] * dimensions[1] + voxel[:, 1]) * dimensions[2]
            + voxel[:, 2]
        )
        _unique_ids, unique_indices = np.unique(voxel_ids, return_index=True)
        rng = np.random.default_rng(0xBEF00000 + frame_index)

        if len(unique_indices) >= MODEL_POINT_LIMIT:
            selected = rng.choice(
                unique_indices, size=MODEL_POINT_LIMIT, replace=False
            )
        elif len(points) > MODEL_POINT_LIMIT:
            selected_mask = np.zeros(len(points), dtype=bool)
            selected_mask[unique_indices] = True
            duplicate_indices = np.flatnonzero(~selected_mask)
            needed = MODEL_POINT_LIMIT - len(unique_indices)
            extras = rng.choice(duplicate_indices, size=needed, replace=False)
            selected = np.concatenate((unique_indices, extras))
        else:
            selected = np.arange(len(points), dtype=np.int64)

        rng.shuffle(selected)
        return points[selected], source_ids[selected], len(unique_indices)

    @staticmethod
    def _nominal_fps(frames: Sequence[Mapping[str, object]]) -> int:
        if len(frames) < 2:
            return 10
        stamps = np.asarray(
            [frame["reference_header_ns"] for frame in frames], dtype=np.int64
        )
        median_period = float(np.median(np.diff(stamps)))
        if median_period <= 0:
            raise RuntimeError("Reference timestamps are not increasing")
        measured = 1_000_000_000.0 / median_period
        nominal = int(round(measured))
        if nominal < 1 or nominal > 120 or abs(measured - nominal) > 0.1:
            raise RuntimeError(
                f"Measured frame rate {measured:.6f} cannot be represented as integer FPS"
            )
        return nominal

    def _write_runtime_files(
        self,
        staging: Path,
        calibration: Calibration,
        camera_info_metadata: Mapping[str, object],
        conversion: Mapping[str, object],
        fps: int,
    ) -> None:
        frame_count = len(conversion["frames"])
        calibration_json = {
            "schema_version": 1,
            "dataset": self.dataset,
            "camera_order": list(CAMERA_SLOTS),
            "coordinate_frame": {
                "name": "bev_at_lidar_top",
                "axes": "x right, y forward, z up",
                "from_recorded_lidar_top": "diag(-1, -1, 1, 1)",
            },
            "image_transform": calibration.crop,
            "camera_intrinsics": calibration.camera_intrinsics.tolist(),
            "camera2lidar": calibration.camera2lidar.tolist(),
            "lidar2image": calibration.lidar2image.tolist(),
            "img_aug_matrix": calibration.img_aug_matrix.tolist(),
        }
        (staging / CALIBRATION_FILE_NAME).write_text(
            json.dumps(calibration_json, indent=2) + "\n", encoding="utf-8"
        )

        self._write_lidar_list(staging, frame_count, fps)
        self._write_pipeline_config(staging, calibration, fps)

        association_mode = (
            conversion.get("selection_mode") == "association_groups"
        )
        report = {
            "schema_version": 2 if association_mode else 1,
            "status": "complete",
            "input_bag": str(self.bag_file),
            "warning": (
                "The metadata.yaml beside this isolated segment describes the original "
                "126-file recording; this converter opened the exact MCAP file directly."
            ),
            "dataset": self.dataset,
            "output_frame_count": frame_count,
            "nominal_fps": fps,
            "camera_order": list(CAMERA_SLOTS),
            "camera_mapping": self.camera_names,
            "camera_calibration": camera_info_metadata,
            "image_transform": calibration.crop,
            "lidar_coordinate_frame": {
                "name": "bev_at_lidar_top",
                "axes": "x right, y forward, z up",
                "model_range_min_inclusive": MODEL_MIN.tolist(),
                "model_range_max_exclusive": MODEL_MAX.tolist(),
                "voxel_size": MODEL_VOXEL_SIZE.tolist(),
                "point_limit": MODEL_POINT_LIMIT,
                "sampling": (
                    "one representative per model voxel followed by deterministic "
                    "uniform sampling/fill across all four transformed LiDARs"
                ),
            },
            "synchronization": conversion,
            "runtime": {
                "triton_calibration": CALIBRATION_FILE_NAME,
                "pipeline_config": OUTPUT_CONFIG_NAME,
                "lidar_list": "lidar_data_list.yaml",
                "triton_restart_required_after_calibration_change": True,
            },
        }
        if association_mode:
            report.update(
                {
                    "selection_mode": conversion["selection_mode"],
                    "source_read_order": conversion["source_read_order"],
                    "association_topic": conversion["association_topic"],
                }
            )
        (staging / "conversion_report.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )

    def _write_lidar_list(self, staging: Path, frame_count: int, fps: int) -> None:
        lines = [
            "%YAML 1.2",
            "---",
            f"#fps={fps}/1",
            f"#interval={1000.0 / fps:g}ms",
            "source-list:",
        ]
        for index in range(frame_count):
            pts_ms = int(round(index * 1000.0 / fps))
            path = (
                f"{TARGET_WORKSPACE}/data/{self.dataset}/LIDAR_TOP/"
                f"{index:06d}-LIDAR_TOP.bin"
            )
            lines.append(f"  - {pts_ms}: {path}")
        (staging / "lidar_data_list.yaml").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )

    def _write_pipeline_config(
        self, staging: Path, calibration: Calibration, fps: int
    ) -> None:
        text = self.base_config.read_text(encoding="utf-8")
        text = text.replace("data/nuscene", f"data/{self.dataset}")
        text = re.sub(r"framerate=20/1", f"framerate={fps}/1", text)
        text = re.sub(
            r"(?m)^(\s*data_config_file:)\s*.*$",
            rf"\1 {TARGET_WORKSPACE}/data/{self.dataset}/lidar_data_list.yaml",
            text,
            count=1,
        )
        text = re.sub(
            r"(?m)^(\s*timeout:)\s*\d+\s*$", r"\g<1> 100", text, count=1
        )
        text = re.sub(
            r"(?m)^(\s*config_file:)\s*.*$",
            rf"\1 {TARGET_WORKSPACE}/model_config_files/config_triton_bev_fusion_infer_grpc.pbtxt",
            text,
            count=1,
        )
        text = re.sub(
            r"(?m)^(\s*sync:)\s*False\s*$", r"\g<1> True", text, count=1
        )
        text = text.replace(
            "window_title: DS3D-Lidar-6-Cameras-BEVFusion",
            f"window_title: BEVFusion-{self.dataset}",
        )

        intrinsic_start = text.find("  cam_intrinsic: [")
        extrinsic_start = text.find("  lidar_to_cam_extrisic: [", intrinsic_start)
        block_end = text.find("  #cam input keys", extrinsic_start)
        if min(intrinsic_start, extrinsic_start, block_end) < 0:
            raise RuntimeError("Could not locate calibration blocks in base pipeline config")

        intrinsic_block = self._format_yaml_matrix_block(
            "cam_intrinsic", calibration.camera_intrinsics[0, :, :3, :]
        )
        camera_from_bev = np.linalg.inv(calibration.camera2lidar[0])[:, :3, :]
        extrinsic_block = self._format_yaml_matrix_block(
            "lidar_to_cam_extrisic", camera_from_bev
        )
        text = (
            text[:intrinsic_start]
            + intrinsic_block
            + extrinsic_block
            + text[block_end:]
        )
        (staging / OUTPUT_CONFIG_NAME).write_text(text, encoding="utf-8")

    @staticmethod
    def _format_yaml_matrix_block(name: str, matrices: np.ndarray) -> str:
        lines = [f"  {name}: ["]
        for matrix_index, matrix in enumerate(matrices):
            flat = matrix.reshape(-1)
            values = ", ".join(f"{float(value):.9g}" for value in flat)
            comma = "," if matrix_index + 1 < len(matrices) else ""
            lines.append(f"      [{values}]{comma}")
        lines.append("      ]\n")
        return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert one ROS 2 MCAP file into a six-camera/four-LiDAR dataset "
            "compatible with NVIDIA's DeepStream BEVFusion sample."
        )
    )
    parser.add_argument("--bag", required=True, help="Exact input .mcap file")
    parser.add_argument(
        "--sample-root",
        default=str(Path.cwd()),
        help="deepstream-3d-lidar-sensor-fusion directory (default: current directory)",
    )
    parser.add_argument(
        "--dataset", required=True, help="Output directory name under SAMPLE_ROOT/data"
    )
    parser.add_argument(
        "--base-config",
        default=None,
        help=f"Pipeline template (default: SAMPLE_ROOT/{BASE_CONFIG_NAME})",
    )
    parser.add_argument(
        "--front-camera",
        choices=("fsp_l", "fsp_r"),
        default="fsp_l",
        help="Member of the front stereo pair to use (default: fsp_l)",
    )
    parser.add_argument(
        "--rear-camera",
        choices=("rsp_l", "rsp_r"),
        default="rsp_l",
        help="Member of the rear stereo pair to use (default: rsp_l)",
    )
    parser.add_argument(
        "--sync-tolerance-ms",
        type=float,
        default=50.0,
        help="Maximum absolute nearest-neighbour Header.stamp offset (default: 50)",
    )
    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=95,
        help="Output JPEG quality from 1 to 100 (default: 95)",
    )
    parser.add_argument(
        "--min-radius",
        type=float,
        default=0.0,
        help="Optional XY ego-radius filter in metres (default: disabled)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Stop after N accepted frames for a smoke test; 0 converts all",
    )
    parser.add_argument(
        "--use-sensor-associations",
        action="store_true",
        help=(
            "Select the six cameras and four LiDARs from AssociationGroup "
            "messages instead of legacy zero-offset nearest-neighbour matching"
        ),
    )
    parser.add_argument(
        "--association-topic",
        default="/multi_lidar_cam_association/groups",
        help=(
            "AssociationGroup topic used with --use-sensor-associations "
            "(default: /multi_lidar_cam_association/groups)"
        ),
    )
    return parser


def main(args: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv if args is None else args)
    clean_args = remove_ros_args(args=argv)
    options = _build_parser().parse_args(clean_args[1:])
    rclpy.init(args=[])
    node: Optional[BevFusionBagConverter] = None
    try:
        node = BevFusionBagConverter(options)
        output = node.run()
        print(output)
        return 0
    except (FileExistsError, KeyError, RuntimeError, ValueError) as error:
        if node is not None:
            node.get_logger().error(str(error))
        else:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
