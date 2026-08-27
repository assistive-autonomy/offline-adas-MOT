#!/usr/bin/env python3
"""Run BEVFusion offline and append globally aligned RViz data to an MCAP.

Every source record is copied as its original serialized CDR byte string.  The
primary detection topic projects each box at the acquisition time corresponding
to its top-LiDAR azimuth.  This compensates ego motion before comparing the
boxes with FastLIO's scan-end-deskewed ``/cloud_registered`` output.

The node also writes the exact sampled four-LiDAR tensor consumed and rendered
by DeepStream, plus a second uncorrected marker topic.  That pair is a
point-for-point reference for reproducing the DeepStream overlay in RViz.  Six
additional CompressedImage topics contain the same 3D boxes projected onto the
six calibrated BEVFusion input images.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
import rclpy
import requests
from geometry_msgs.msg import Point
from rclpy.node import Node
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
from sensor_msgs.msg import CompressedImage, PointCloud2, PointField
from tf2_msgs.msg import TFMessage
from visualization_msgs.msg import Marker, MarkerArray

from .converter_node import TransformGraph, _normalise_frame, _stamp_ns, _transform_matrix


CAMERA_SLOTS = (
    "CAM_FRONT",
    "CAM_FRONT_RIGHT",
    "CAM_FRONT_LEFT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
)
CLASS_NAMES = (
    "car",
    "truck",
    "construction_vehicle",
    "bus",
    "trailer",
    "barrier",
    "motorcycle",
    "bicycle",
    "pedestrian",
    "traffic_cone",
)
# RGB values are the labels block in the generated DeepStream YAML.
CLASS_COLOURS = (
    (255, 158, 0),
    (255, 99, 71),
    (233, 150, 70),
    (255, 69, 0),
    (255, 140, 0),
    (255, 201, 14),
    (255, 61, 99),
    (220, 20, 60),
    (0, 0, 230),
    (117, 22, 63),
)
TOPIC_TOP = "/sensor/lidar/top/points"
TOPIC_TF = "/tf"
TOPIC_TF_STATIC = "/tf_static"
POINT_COUNT = 242_180
IMAGE_SHAPE = (900, 1600, 4)
SCAN_OFFSET_LIMIT_NS = 200_000_000
POSE_MATCH_TOLERANCE_NS = 1_000_000
AZIMUTH_BIN_COUNT = 720
SOURCE_READ_ORDER_FILE = "file"
SOURCE_READ_ORDER_RECEIVED = "received_timestamp"
BOX_CORNER_SIGNS = np.asarray(
    (
        (-1.0, -1.0, -1.0),
        (+1.0, -1.0, -1.0),
        (+1.0, +1.0, -1.0),
        (-1.0, +1.0, -1.0),
        (-1.0, -1.0, +1.0),
        (+1.0, -1.0, +1.0),
        (+1.0, +1.0, +1.0),
        (-1.0, +1.0, +1.0),
    ),
    dtype=np.float64,
)
BOX_EDGE_INDICES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


@dataclass(frozen=True)
class TopScan:
    ordinal: int
    header_ns: int
    record_ns: int
    scan_end_ns: int


@dataclass(frozen=True)
class MapPose:
    header_ns: int
    record_ns: int
    map_from_body: np.ndarray


@dataclass(frozen=True)
class FramePose:
    output_index: int
    reference_ordinal: int
    reference_header_ns: int
    reference_record_ns: int
    scan_end_ns: int
    pose_stamp_ns: int
    pose_record_ns: int
    pose_delta_ns: int
    map_from_bev: np.ndarray


@dataclass(frozen=True)
class TopGeometry:
    azimuth_rad: np.ndarray
    offsets_ns: np.ndarray
    scan_duration_ns: int
    azimuth_time_correlation: float


@dataclass(frozen=True)
class CameraSpec:
    index: int
    slot: str
    bag_camera: str
    source_topic: str
    output_topic: str
    optical_frame: str
    lidar2image: np.ndarray


@dataclass(frozen=True)
class CameraFrame:
    output_index: int
    source_ordinal: int
    source_header_ns: int
    source_record_ns: Optional[int]


def _open_reader(
    bag_file: Path,
    topics: Optional[Sequence[str]] = None,
    source_read_order: str = SOURCE_READ_ORDER_RECEIVED,
) -> SequentialReader:
    reader = SequentialReader()
    reader.open(
        StorageOptions(uri=str(bag_file), storage_id="mcap"),
        ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"),
    )
    if source_read_order == SOURCE_READ_ORDER_FILE:
        order = ReadOrder(sort_by=ReadOrderSortBy.File, reverse=False)
        if not reader.set_read_order(order):
            raise RuntimeError(
                "The MCAP storage plugin does not support deterministic file-order reading"
            )
    elif source_read_order != SOURCE_READ_ORDER_RECEIVED:
        raise RuntimeError(f"Unsupported source read order: {source_read_order!r}")
    if topics is not None:
        reader.set_filter(StorageFilter(topics=list(topics)))
    return reader


def _time_message(stamp_ns: int):
    from builtin_interfaces.msg import Time

    result = Time()
    result.sec = int(stamp_ns // 1_000_000_000)
    result.nanosec = int(stamp_ns % 1_000_000_000)
    return result


def _scan_end_ns(message: PointCloud2) -> int:
    field = next((item for item in message.fields if item.name == "time_stamp"), None)
    if field is None:
        raise RuntimeError(f"{TOPIC_TOP} has no time_stamp field")
    if int(field.datatype) != PointField.UINT32 or int(field.count) != 1:
        raise RuntimeError(
            "Unsupported top-LiDAR time_stamp field; expected one UINT32 value per point"
        )
    point_count = int(message.width) * int(message.height)
    endian = ">" if message.is_bigendian else "<"
    raw_offsets = np.ndarray(
        shape=(point_count,),
        dtype=endian + "i4",
        buffer=message.data,
        offset=int(field.offset),
        strides=(int(message.point_step),),
    )
    # FASTLIO's AUTOWARE PointCloud2 handler treats this field as signed and
    # normalizes it by the minimum value in the scan before converting it to a
    # relative acquisition time.  Match that convention exactly here.
    offsets = raw_offsets.astype(np.int64) - int(raw_offsets.min())
    valid = offsets[offsets < SCAN_OFFSET_LIMIT_NS]
    if valid.size == 0:
        raise RuntimeError("Top-LiDAR scan has no valid per-point time_stamp values")
    return _stamp_ns(message) + int(valid.max())


def _top_geometry(message: PointCloud2) -> TopGeometry:
    fields = {field.name: field for field in message.fields}
    required = {"azimuth", "time_stamp"}
    if not required.issubset(fields):
        raise RuntimeError(
            f"{TOPIC_TOP} is missing fields: {sorted(required - fields.keys())}"
        )
    time_field = fields["time_stamp"]
    if int(time_field.datatype) != PointField.UINT32 or int(time_field.count) != 1:
        raise RuntimeError("Unsupported top-LiDAR time_stamp field")

    count = int(message.width) * int(message.height)
    endian = ">" if message.is_bigendian else "<"
    azimuth_field = fields["azimuth"]
    if int(azimuth_field.datatype) != PointField.FLOAT32 or int(azimuth_field.count) != 1:
        raise RuntimeError(f"Unsupported {TOPIC_TOP} azimuth field")
    azimuth = np.ndarray(
        shape=(count,),
        dtype=endian + "f4",
        buffer=message.data,
        offset=int(azimuth_field.offset),
        strides=(int(message.point_step),),
    ).astype(np.float64)
    raw_offsets = np.ndarray(
        shape=(count,),
        dtype=endian + "i4",
        buffer=message.data,
        offset=int(time_field.offset),
        strides=(int(message.point_step),),
    )
    offsets = raw_offsets.astype(np.int64) - int(raw_offsets.min())
    valid_time = (
        np.isfinite(azimuth)
        & (azimuth >= 0.0)
        & (azimuth <= 2.0 * math.pi + 1e-3)
        & (offsets >= 0)
        & (offsets < SCAN_OFFSET_LIMIT_NS)
    )
    if not np.any(valid_time):
        raise RuntimeError("Top-LiDAR scan has no valid relative acquisition times")

    valid_azimuth = np.mod(azimuth[valid_time], 2.0 * math.pi)
    valid_offsets = offsets[valid_time]
    correlation = float(np.corrcoef(valid_azimuth, valid_offsets)[0, 1])
    if not math.isfinite(correlation) or abs(correlation) < 0.95:
        raise RuntimeError(
            f"Top-LiDAR azimuth/time relation is not monotonic (correlation={correlation})"
        )

    # Average the many returns in each azimuth bin to suppress per-channel
    # firing jitter, then interpolate this measured scan-specific time curve.
    bins = np.minimum(
        (valid_azimuth / (2.0 * math.pi) * AZIMUTH_BIN_COUNT).astype(np.int64),
        AZIMUTH_BIN_COUNT - 1,
    )
    counts = np.bincount(bins, minlength=AZIMUTH_BIN_COUNT)
    azimuth_sums = np.bincount(
        bins, weights=valid_azimuth, minlength=AZIMUTH_BIN_COUNT
    )
    offset_sums = np.bincount(
        bins, weights=valid_offsets.astype(np.float64), minlength=AZIMUTH_BIN_COUNT
    )
    populated = counts > 0
    binned_azimuth = azimuth_sums[populated] / counts[populated]
    binned_offsets = offset_sums[populated] / counts[populated]
    if binned_azimuth.size < AZIMUTH_BIN_COUNT // 2:
        raise RuntimeError("Top-LiDAR scan does not cover enough azimuth bins")
    return TopGeometry(
        azimuth_rad=binned_azimuth,
        offsets_ns=binned_offsets,
        scan_duration_ns=int(valid_offsets.max()),
        azimuth_time_correlation=correlation,
    )


def _rotation_z(angle: float) -> np.ndarray:
    cosine = math.cos(angle)
    sine = math.sin(angle)
    return np.array(
        ((cosine, -sine, 0.0), (sine, cosine, 0.0), (0.0, 0.0, 1.0)),
        dtype=np.float64,
    )


def _matrix_to_quaternion(matrix: np.ndarray) -> Tuple[float, float, float, float]:
    """Return a normalized ROS-order (x,y,z,w) quaternion."""
    matrix = np.asarray(matrix, dtype=np.float64)
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * scale
        x = (matrix[2, 1] - matrix[1, 2]) / scale
        y = (matrix[0, 2] - matrix[2, 0]) / scale
        z = (matrix[1, 0] - matrix[0, 1]) / scale
    else:
        diagonal = np.diag(matrix)
        index = int(np.argmax(diagonal))
        if index == 0:
            scale = math.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
            w = (matrix[2, 1] - matrix[1, 2]) / scale
            x = 0.25 * scale
            y = (matrix[0, 1] + matrix[1, 0]) / scale
            z = (matrix[0, 2] + matrix[2, 0]) / scale
        elif index == 1:
            scale = math.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
            w = (matrix[0, 2] - matrix[2, 0]) / scale
            x = (matrix[0, 1] + matrix[1, 0]) / scale
            y = 0.25 * scale
            z = (matrix[1, 2] + matrix[2, 1]) / scale
        else:
            scale = math.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
            w = (matrix[1, 0] - matrix[0, 1]) / scale
            x = (matrix[0, 2] + matrix[2, 0]) / scale
            y = (matrix[1, 2] + matrix[2, 1]) / scale
            z = 0.25 * scale
    quaternion = np.asarray((x, y, z, w), dtype=np.float64)
    norm = float(np.linalg.norm(quaternion))
    if not np.isfinite(norm) or norm < 1e-12:
        raise RuntimeError("Could not convert box rotation matrix to a quaternion")
    quaternion /= norm
    return tuple(float(value) for value in quaternion)


def _quaternion_to_matrix(quaternion: Sequence[float]) -> np.ndarray:
    x, y, z, w = (float(value) for value in quaternion)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if not math.isfinite(norm) or norm < 1e-12:
        raise RuntimeError("Cannot interpolate a zero-length pose quaternion")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array(
        (
            (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)),
            (2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)),
            (2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)),
        ),
        dtype=np.float64,
    )


def _slerp(first: Sequence[float], second: Sequence[float], fraction: float) -> np.ndarray:
    first_q = np.asarray(first, dtype=np.float64)
    second_q = np.asarray(second, dtype=np.float64)
    first_q /= np.linalg.norm(first_q)
    second_q /= np.linalg.norm(second_q)
    dot = float(first_q @ second_q)
    if dot < 0.0:
        second_q = -second_q
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        result = first_q + fraction * (second_q - first_q)
        return result / np.linalg.norm(result)
    angle = math.acos(dot)
    sine = math.sin(angle)
    return (
        math.sin((1.0 - fraction) * angle) / sine * first_q
        + math.sin(fraction * angle) / sine * second_q
    )


def _point(x: float, y: float, z: float) -> Point:
    value = Point()
    value.x = float(x)
    value.y = float(y)
    value.z = float(z)
    return value


def _local_box_edges(dx: float, dy: float, dz: float) -> List[Point]:
    corners = [
        (-dx / 2.0, -dy / 2.0, -dz / 2.0),
        (dx / 2.0, -dy / 2.0, -dz / 2.0),
        (dx / 2.0, dy / 2.0, -dz / 2.0),
        (-dx / 2.0, dy / 2.0, -dz / 2.0),
        (-dx / 2.0, -dy / 2.0, dz / 2.0),
        (dx / 2.0, -dy / 2.0, dz / 2.0),
        (dx / 2.0, dy / 2.0, dz / 2.0),
        (-dx / 2.0, dy / 2.0, dz / 2.0),
    ]
    edges = (
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    )
    return [_point(*corners[index]) for edge in edges for index in edge]


class TritonBevFusionClient:
    def __init__(self, base_url: str, timeout_sec: float) -> None:
        self.base_url = base_url.rstrip("/")
        self.infer_url = f"{self.base_url}/v2/models/bevfusion/infer"
        self.timeout_sec = timeout_sec
        self.session = requests.Session()
        self.session.trust_env = False

    def check_ready(self) -> None:
        for endpoint in ("/v2/health/ready", "/v2/models/bevfusion/ready"):
            response = self.session.get(
                self.base_url + endpoint,
                headers={"Accept-Encoding": "identity"},
                timeout=min(self.timeout_sec, 15.0),
            )
            if response.status_code != 200:
                raise RuntimeError(
                    f"Triton readiness check failed ({response.status_code}) at "
                    f"{self.base_url + endpoint}: {response.text[:500]}"
                )

    def infer(self, images: Sequence[np.ndarray], lidar: np.ndarray) -> np.ndarray:
        arrays: List[bytes] = []
        inputs: List[Dict[str, object]] = []
        for index, image in enumerate(images):
            array = np.ascontiguousarray(image, dtype=np.uint8).reshape((1,) + IMAGE_SHAPE)
            raw = array.tobytes(order="C")
            arrays.append(raw)
            inputs.append(
                {
                    "name": f"input_image_{index}",
                    "shape": [1, *IMAGE_SHAPE],
                    "datatype": "UINT8",
                    "parameters": {"binary_data_size": len(raw)},
                }
            )

        points = np.ascontiguousarray(lidar, dtype="<f4").reshape(POINT_COUNT, 4)
        raw = points.tobytes(order="C")
        arrays.append(raw)
        inputs.append(
            {
                "name": "input_lidar",
                "shape": [POINT_COUNT, 4],
                "datatype": "FP32",
                "parameters": {"binary_data_size": len(raw)},
            }
        )
        request_header = json.dumps(
            {
                "inputs": inputs,
                "outputs": [
                    {
                        "name": "output_3d_bbox",
                        "parameters": {"binary_data": True},
                    }
                ],
            },
            separators=(",", ":"),
        ).encode("utf-8")
        response = self.session.post(
            self.infer_url,
            data=b"".join((request_header, *arrays)),
            headers={
                "Content-Type": "application/octet-stream",
                "Accept-Encoding": "identity",
                "Inference-Header-Content-Length": str(len(request_header)),
            },
            timeout=self.timeout_sec,
        )
        if response.status_code != 200:
            raise RuntimeError(
                f"Triton inference failed ({response.status_code}): {response.text[:1000]}"
            )
        header_value = response.headers.get("Inference-Header-Content-Length")
        if header_value is None:
            raise RuntimeError("Triton binary response has no inference header length")
        header_length = int(header_value)
        metadata = json.loads(response.content[:header_length])
        payload = memoryview(response.content)[header_length:]
        cursor = 0
        result: Optional[np.ndarray] = None
        for output in metadata.get("outputs", []):
            byte_count = int(output.get("parameters", {}).get("binary_data_size", -1))
            if byte_count < 0 or cursor + byte_count > len(payload):
                raise RuntimeError(f"Invalid Triton output byte count: {output}")
            blob = payload[cursor : cursor + byte_count]
            cursor += byte_count
            if output.get("name") != "output_3d_bbox":
                continue
            shape = tuple(int(value) for value in output.get("shape", ()))
            if output.get("datatype") != "FP32" or byte_count != math.prod(shape) * 4:
                raise RuntimeError(f"Invalid BEVFusion output metadata: {output}")
            result = np.frombuffer(blob, dtype="<f4").reshape(shape)
        if cursor != len(payload):
            raise RuntimeError(
                f"Triton response has {len(payload) - cursor} unparsed binary bytes"
            )
        if result is None or result.ndim != 3 or result.shape[0] != 1 or result.shape[2] != 11:
            raise RuntimeError(f"Unexpected BEVFusion output shape: {None if result is None else result.shape}")
        return result[0]


class BevFusionBagAnnotator(Node):
    def __init__(self, options: argparse.Namespace) -> None:
        super().__init__("bevfusion_bag_annotator")
        self.options = options
        self.bag_file = Path(options.bag).expanduser().resolve()
        self.dataset_root = Path(options.dataset_root).expanduser().resolve()
        if options.output_bag:
            self.output_bag = Path(options.output_bag).expanduser().resolve()
        else:
            source_directory = self.bag_file.parent
            self.output_bag = source_directory.parent / f"{source_directory.name}_bev"
        self.report_file = self.dataset_root / "conversion_report.json"
        self._validate_options()

    def _validate_options(self) -> None:
        if not self.bag_file.is_file() or self.bag_file.suffix.lower() != ".mcap":
            raise ValueError("--bag must name the exact existing .mcap file")
        if not self.dataset_root.is_dir() or not self.report_file.is_file():
            raise ValueError("--dataset-root must be a converted BEVFusion dataset")
        if self.output_bag.exists():
            raise FileExistsError(f"Output bag already exists and will not be overwritten: {self.output_bag}")
        if self.output_bag == self.bag_file.parent:
            raise ValueError("The output bag directory cannot be the input bag directory")
        if not self.options.marker_topic.startswith("/"):
            raise ValueError("--marker-topic must be an absolute ROS topic")
        if not self.options.model_marker_topic.startswith("/"):
            raise ValueError("--model-marker-topic must be an absolute ROS topic")
        if not self.options.model_point_topic.startswith("/"):
            raise ValueError("--model-point-topic must be an absolute ROS topic")
        if (
            not self.options.camera_topic_prefix.startswith("/")
            or self.options.camera_topic_prefix == "/"
        ):
            raise ValueError("--camera-topic-prefix must be a non-root absolute ROS topic")
        generated_topics = {
            self.options.marker_topic,
            self.options.model_marker_topic,
            self.options.model_point_topic,
        }
        if len(generated_topics) != 3:
            raise ValueError("Generated marker and point topics must be distinct")
        if not 0.0 <= self.options.score_threshold <= 1.0:
            raise ValueError("--score-threshold must be in [0,1]")
        if self.options.max_frames < 0:
            raise ValueError("--max-frames cannot be negative")
        if self.options.timeout_sec <= 0:
            raise ValueError("--timeout-sec must be positive")
        if not 1 <= self.options.camera_jpeg_quality <= 100:
            raise ValueError("--camera-jpeg-quality must be in [1,100]")

    @staticmethod
    def _source_read_order(report: Mapping[str, object]) -> str:
        synchronization = report.get("synchronization", {})
        if not isinstance(synchronization, Mapping):
            raise RuntimeError("conversion_report.json synchronization must be an object")

        reported_orders = {
            str(value)
            for value in (
                report.get("source_read_order"),
                synchronization.get("source_read_order"),
            )
            if value is not None
        }
        if len(reported_orders) > 1:
            raise RuntimeError(
                "conversion_report.json has conflicting source_read_order values"
            )

        reported_modes = {
            str(value)
            for value in (
                report.get("selection_mode"),
                synchronization.get("selection_mode"),
            )
            if value is not None
        }
        if len(reported_modes) > 1:
            raise RuntimeError(
                "conversion_report.json has conflicting selection_mode values"
            )
        selection_mode = next(iter(reported_modes), None)

        if not reported_orders:
            if selection_mode == "association_groups":
                raise RuntimeError(
                    "Association conversion report does not specify source_read_order=file"
                )
            return SOURCE_READ_ORDER_RECEIVED

        source_read_order = next(iter(reported_orders))
        if source_read_order not in {
            SOURCE_READ_ORDER_FILE,
            SOURCE_READ_ORDER_RECEIVED,
        }:
            raise RuntimeError(
                f"Unsupported conversion source_read_order: {source_read_order!r}"
            )
        if (
            selection_mode == "association_groups"
            and source_read_order != SOURCE_READ_ORDER_FILE
        ):
            raise RuntimeError(
                "Association conversion report must specify source_read_order=file"
            )
        return source_read_order

    def run(self) -> Path:
        report_bytes = self.report_file.read_bytes()
        conversion_report_sha256 = hashlib.sha256(report_bytes).hexdigest()
        report = json.loads(report_bytes.decode("utf-8"))
        source_read_order = self._source_read_order(report)
        frames = report.get("synchronization", {}).get("frames", [])
        if not frames:
            raise RuntimeError("conversion_report.json contains no synchronized frames")
        if source_read_order == SOURCE_READ_ORDER_FILE:
            missing_reference_record_ns = [
                int(frame.get("output_index", -1))
                for frame in frames
                if "reference_record_ns" not in frame
            ]
            if missing_reference_record_ns:
                raise RuntimeError(
                    "File-order conversion frames have no top-LiDAR receive timestamp: "
                    f"{missing_reference_record_ns}"
                )
        reported_input = Path(report.get("input_bag", "")).expanduser().resolve()
        if reported_input != self.bag_file:
            raise RuntimeError(
                f"Dataset was converted from {reported_input}, not the requested bag {self.bag_file}"
            )
        if self.options.max_frames:
            frames = frames[: self.options.max_frames]

        camera_specs = self._camera_specs(report)
        camera_frames = self._camera_frames(
            frames,
            camera_specs,
            require_record_ns=source_read_order == SOURCE_READ_ORDER_FILE,
        )

        self.get_logger().info("Reading top-scan timing and FastLIO TF from the source bag")
        top_scans, map_poses, graph = self._read_alignment_inputs(source_read_order)
        frame_poses, unavailable = self._match_frame_poses(frames, top_scans, map_poses, graph)
        self.get_logger().info(
            f"Matched {len(frame_poses)}/{len(frames)} frames to exact scan-end map poses"
        )

        client = TritonBevFusionClient(self.options.triton_url, self.options.timeout_sec)
        client.check_ready()
        self.get_logger().info("Triton BEVFusion is READY; starting offline inference")
        markers_by_ordinal: Dict[int, bytes] = {}
        model_markers_by_ordinal: Dict[int, bytes] = {}
        boxes_by_output_index: Dict[int, np.ndarray] = {}
        frame_results: List[Dict[str, object]] = []
        pose_by_index = {item.output_index: item for item in frame_poses}
        pose_stamps = [item.header_ns for item in map_poses]
        body_from_top = graph.lookup("body", "lidar_top")
        bev_from_top = np.diag((-1.0, -1.0, 1.0, 1.0)).astype(np.float64)
        geometry_frames = [
            frame for frame in frames if int(frame["output_index"]) in pose_by_index
        ]
        top_geometries = self._frame_top_geometries(
            geometry_frames, source_read_order
        )
        started = time.monotonic()

        for position, frame in enumerate(frames):
            output_index = int(frame["output_index"])
            lidar_record = self._load_lidar_record(output_index)
            boxes = client.infer(
                self._load_images(output_index),
                np.ascontiguousarray(lidar_record[:, :4]),
            )
            pose = pose_by_index.get(output_index)
            accepted = self._valid_boxes(boxes)
            boxes_by_output_index[output_index] = np.asarray(
                accepted, dtype=np.float32
            ).copy()
            result: Dict[str, object] = {
                "output_index": output_index,
                "reference_ordinal": int(frame["reference_ordinal"]),
                "raw_box_rows": int(len(boxes)),
                "accepted_boxes": int(len(accepted)),
                "map_pose_available": pose is not None,
                "class_counts": {
                    CLASS_NAMES[class_id]: int(np.count_nonzero(accepted[:, 9].astype(np.int64) == class_id))
                    for class_id in range(len(CLASS_NAMES))
                    if len(accepted) and np.count_nonzero(accepted[:, 9].astype(np.int64) == class_id)
                },
            }
            if pose is not None:
                geometry = top_geometries[output_index]
                box_transforms, timing = self._time_corrected_box_transforms(
                    accepted,
                    geometry,
                    int(frame["reference_header_ns"]),
                    pose,
                    map_poses,
                    pose_stamps,
                    body_from_top,
                    bev_from_top,
                )
                marker_message = self._make_markers(
                    accepted, pose.pose_stamp_ns, box_transforms
                )
                markers_by_ordinal[pose.reference_ordinal] = bytes(serialize_message(marker_message))
                model_marker_message = self._make_markers(
                    accepted,
                    pose.pose_stamp_ns,
                    [pose.map_from_bev] * len(accepted),
                )
                model_markers_by_ordinal[pose.reference_ordinal] = bytes(
                    serialize_message(model_marker_message)
                )
                result.update(
                    {
                        "marker_stamp_ns": pose.pose_stamp_ns,
                        "pose_delta_ns": pose.pose_delta_ns,
                        "box_timing": timing,
                    }
                )
            frame_results.append(result)
            if position == 0 or (position + 1) % 10 == 0 or position + 1 == len(frames):
                elapsed = time.monotonic() - started
                self.get_logger().info(
                    f"Inferred {position + 1}/{len(frames)} frames "
                    f"({len(accepted)} boxes in frame, {elapsed:.1f}s elapsed)"
                )

        self.get_logger().info("Inference complete; copying all serialized source records")
        with tempfile.TemporaryDirectory(
            prefix=f".{self.output_bag.name}.writing-", dir=str(self.output_bag.parent)
        ) as temporary_parent:
            staging = Path(temporary_parent) / self.output_bag.name
            pose_by_ordinal = {item.reference_ordinal: item for item in frame_poses}
            copy_stats = self._write_output_bag(
                staging,
                markers_by_ordinal,
                model_markers_by_ordinal,
                pose_by_ordinal,
                camera_specs,
                camera_frames,
                boxes_by_output_index,
                source_read_order,
            )
            annotation_report = {
                "schema_version": 5,
                "status": "complete",
                "source_bag": str(self.bag_file),
                "converted_dataset": str(self.dataset_root),
                "conversion_report": str(self.report_file),
                "conversion_report_sha256": conversion_report_sha256,
                "source_read_order": source_read_order,
                "output_bag": str(self.output_bag),
                "model": "bevfusion",
                "triton_url": self.options.triton_url,
                "score_threshold": self.options.score_threshold,
                "output_topics": {
                    "fastlio_aligned_detections": {
                        "name": self.options.marker_topic,
                        "type": "visualization_msgs/msg/MarkerArray",
                    },
                    "model_input_detections": {
                        "name": self.options.model_marker_topic,
                        "type": "visualization_msgs/msg/MarkerArray",
                    },
                    "model_input_points": {
                        "name": self.options.model_point_topic,
                        "type": "sensor_msgs/msg/PointCloud2",
                    },
                    "camera_detections": {
                        spec.slot: {
                            "name": spec.output_topic,
                            "type": "sensor_msgs/msg/CompressedImage",
                            "source_topic": spec.source_topic,
                            "bag_camera": spec.bag_camera,
                            "frame_id": spec.optical_frame,
                        }
                        for spec in camera_specs
                    },
                },
                "output_frame": "map",
                "box_layout": [
                    "x", "y", "z_center_ds3d", "dx", "dy", "dz", "yaw_clockwise",
                    "vx", "vy", "class_id", "score",
                ],
                "vertical_alignment": {
                    "consumer_contract": "DeepStream DS3D Lidar3DBbox.centerZ",
                    "marker_center_z": "output row 2 directly; no additional dz/2",
                    "note": (
                        "NVIDIA's low-level decoder nominally emits bottom-center z, but "
                        "the working DS3D postprocessor and renderer consume the value "
                        "unchanged as centerZ"
                    ),
                },
                "alignment": {
                    "cloud_topic": "/cloud_registered",
                    "timing": (
                        "each box uses the raw top-LiDAR acquisition time interpolated at "
                        "its center azimuth; MarkerArray stamp remains the matching scan end"
                    ),
                    "map_from_bev": (
                        "interpolated map_from_body(box_time) @ body_from_lidar_top "
                        "@ diag(-1,-1,1,1)"
                    ),
                    "box_rotation": "R_map_bev @ Rz(-model_yaw)",
                    "azimuth_time_bins": AZIMUTH_BIN_COUNT,
                    "pose_match_tolerance_ns": POSE_MATCH_TOLERANCE_NS,
                    "frames_without_global_pose": unavailable,
                },
                "deepstream_reference": {
                    "point_topic": self.options.model_point_topic,
                    "detection_topic": self.options.model_marker_topic,
                    "timing": "both use the matching FastLIO scan-end rigid pose",
                    "point_layout": ["x", "y", "z", "intensity", "channel"],
                    "point_count_per_frame": POINT_COUNT,
                },
                "camera_projection": {
                    "topics": {
                        spec.slot: spec.output_topic for spec in camera_specs
                    },
                    "image_source": (
                        "the exact 1600x900 cropped/resized JPEG consumed by BEVFusion"
                    ),
                    "projection_matrix": (
                        "the matching lidar2image matrix from bevfusion_calibration.json"
                    ),
                    "box_geometry": (
                        "DeepStream centerZ contract with Rz(-model_yaw)"
                    ),
                    "timestamp_policy": (
                        "copy each selected source camera Header and MCAP record timestamp"
                    ),
                    "jpeg_quality": self.options.camera_jpeg_quality,
                    "message_count_per_topic": copy_stats["camera_detection_messages_by_topic"],
                    "projected_box_instances_by_topic": copy_stats[
                        "camera_projected_boxes_by_topic"
                    ],
                },
                "inference_frame_count": len(frames),
                "detection_message_count": len(markers_by_ordinal),
                "model_detection_message_count": len(model_markers_by_ordinal),
                "model_point_message_count": copy_stats["model_point_messages"],
                "camera_detection_message_count": copy_stats[
                    "camera_detection_messages"
                ],
                "copy": copy_stats,
                "frames": frame_results,
            }
            (staging / "bevfusion_annotation_report.json").write_text(
                json.dumps(annotation_report, indent=2) + "\n", encoding="utf-8"
            )
            staging.rename(self.output_bag)

        self.get_logger().info(
            f"Created {self.output_bag}: {copy_stats['source_messages']} original + "
            f"{len(markers_by_ordinal)} corrected detections + "
            f"{len(model_markers_by_ordinal)} model-reference detections + "
            f"{copy_stats['model_point_messages']} model-input point clouds + "
            f"{copy_stats['camera_detection_messages']} camera detection images"
        )
        return self.output_bag

    def _read_alignment_inputs(
        self, source_read_order: str
    ) -> Tuple[List[TopScan], List[MapPose], TransformGraph]:
        reader = _open_reader(
            self.bag_file,
            (TOPIC_TOP, TOPIC_TF, TOPIC_TF_STATIC),
            source_read_order,
        )
        top_scans: List[TopScan] = []
        map_poses: List[MapPose] = []
        graph = TransformGraph()
        while reader.has_next():
            topic, serialized, record_ns = reader.read_next()
            if topic == TOPIC_TOP:
                message = deserialize_message(serialized, PointCloud2)
                top_scans.append(
                    TopScan(
                        ordinal=len(top_scans),
                        header_ns=_stamp_ns(message),
                        record_ns=int(record_ns),
                        scan_end_ns=_scan_end_ns(message),
                    )
                )
            elif topic == TOPIC_TF_STATIC:
                graph.add_message(deserialize_message(serialized, TFMessage))
            elif topic == TOPIC_TF:
                message = deserialize_message(serialized, TFMessage)
                for stamped in message.transforms:
                    if (
                        _normalise_frame(stamped.header.frame_id) == "map"
                        and _normalise_frame(stamped.child_frame_id) == "body"
                    ):
                        map_poses.append(
                            MapPose(
                                header_ns=int(stamped.header.stamp.sec) * 1_000_000_000
                                + int(stamped.header.stamp.nanosec),
                                record_ns=int(record_ns),
                                map_from_body=_transform_matrix(stamped.transform),
                            )
                        )
        if not top_scans:
            raise RuntimeError(f"No messages found on {TOPIC_TOP}")
        if not map_poses:
            raise RuntimeError("No map -> body transforms found in /tf")
        map_poses.sort(key=lambda item: item.header_ns)
        graph.lookup("body", "lidar_top")
        return top_scans, map_poses, graph

    def _frame_top_geometries(
        self,
        frames: Sequence[Mapping[str, object]],
        source_read_order: str,
    ) -> Dict[int, TopGeometry]:
        """Load selected top scans in source order without assuming ordinal monotonicity."""
        requested: Dict[int, Tuple[int, int]] = {}
        output_indices = set()
        for frame in frames:
            output_index = int(frame["output_index"])
            ordinal = int(frame["reference_ordinal"])
            header_ns = int(frame["reference_header_ns"])
            if ordinal < 0:
                raise RuntimeError(f"Conversion report has invalid top-LiDAR ordinal {ordinal}")
            if output_index in output_indices:
                raise RuntimeError(
                    f"Conversion report reuses output frame index {output_index}"
                )
            output_indices.add(output_index)
            if ordinal in requested:
                raise RuntimeError(
                    f"Conversion report references top-LiDAR ordinal {ordinal} more than once"
                )
            requested[ordinal] = (output_index, header_ns)

        if not requested:
            return {}

        reader = _open_reader(self.bag_file, (TOPIC_TOP,), source_read_order)
        geometries: Dict[int, TopGeometry] = {}
        ordinal = 0
        while reader.has_next():
            topic, serialized, _record_ns = reader.read_next()
            if topic != TOPIC_TOP:
                continue
            selected = requested.get(ordinal)
            if selected is not None:
                output_index, expected_header_ns = selected
                message = deserialize_message(serialized, PointCloud2)
                if _stamp_ns(message) != expected_header_ns:
                    raise RuntimeError(
                        f"Top-LiDAR Header.stamp mismatch at ordinal {ordinal}"
                    )
                geometries[output_index] = _top_geometry(message)
            ordinal += 1

        if len(geometries) != len(requested):
            missing = sorted(
                ordinal for ordinal, (output_index, _header_ns) in requested.items()
                if output_index not in geometries
            )
            raise RuntimeError(
                f"Could not read requested top-LiDAR ordinals: {missing}"
            )
        return geometries

    def _match_frame_poses(
        self,
        frames: Sequence[Mapping[str, object]],
        top_scans: Sequence[TopScan],
        map_poses: Sequence[MapPose],
        graph: TransformGraph,
    ) -> Tuple[List[FramePose], List[Dict[str, object]]]:
        pose_stamps = [item.header_ns for item in map_poses]
        body_from_top = graph.lookup("body", "lidar_top")
        bev_from_top = np.diag((-1.0, -1.0, 1.0, 1.0)).astype(np.float64)
        matched: List[FramePose] = []
        unavailable: List[Dict[str, object]] = []
        used_pose_stamps = set()
        for frame in frames:
            ordinal = int(frame["reference_ordinal"])
            if ordinal < 0 or ordinal >= len(top_scans):
                raise RuntimeError(f"Conversion report has invalid top-LiDAR ordinal {ordinal}")
            scan = top_scans[ordinal]
            if scan.header_ns != int(frame["reference_header_ns"]):
                raise RuntimeError(f"Top-LiDAR Header.stamp mismatch at ordinal {ordinal}")
            if (
                "reference_record_ns" in frame
                and scan.record_ns != int(frame["reference_record_ns"])
            ):
                raise RuntimeError(
                    f"Top-LiDAR receive timestamp mismatch at ordinal {ordinal}"
                )
            insertion = bisect.bisect_left(pose_stamps, scan.scan_end_ns)
            candidates = [index for index in (insertion - 1, insertion) if 0 <= index < len(map_poses)]
            pose = min((map_poses[index] for index in candidates), key=lambda item: abs(item.header_ns - scan.scan_end_ns))
            delta = int(pose.header_ns - scan.scan_end_ns)
            if abs(delta) > POSE_MATCH_TOLERANCE_NS:
                unavailable.append(
                    {
                        "output_index": int(frame["output_index"]),
                        "reference_ordinal": ordinal,
                        "scan_end_ns": scan.scan_end_ns,
                        "nearest_pose_delta_ns": delta,
                        "reason": "no FastLIO map pose within 1 ms of top-LiDAR scan end",
                    }
                )
                continue
            if pose.header_ns in used_pose_stamps:
                raise RuntimeError(f"FastLIO pose {pose.header_ns} matched more than one BEV frame")
            used_pose_stamps.add(pose.header_ns)
            matched.append(
                FramePose(
                    output_index=int(frame["output_index"]),
                    reference_ordinal=ordinal,
                    reference_header_ns=scan.header_ns,
                    reference_record_ns=scan.record_ns,
                    scan_end_ns=scan.scan_end_ns,
                    pose_stamp_ns=pose.header_ns,
                    pose_record_ns=pose.record_ns,
                    pose_delta_ns=delta,
                    map_from_bev=pose.map_from_body @ body_from_top @ bev_from_top,
                )
            )
        return matched, unavailable

    @staticmethod
    def _interpolate_map_from_body(
        stamp_ns: int,
        map_poses: Sequence[MapPose],
        pose_stamps: Sequence[int],
    ) -> Optional[np.ndarray]:
        insertion = bisect.bisect_left(pose_stamps, stamp_ns)
        if insertion < len(map_poses) and pose_stamps[insertion] == stamp_ns:
            return map_poses[insertion].map_from_body
        if insertion == 0 or insertion >= len(map_poses):
            return None
        before = map_poses[insertion - 1]
        after = map_poses[insertion]
        interval = after.header_ns - before.header_ns
        if interval <= 0:
            raise RuntimeError("FastLIO map poses do not have strictly increasing stamps")
        fraction = (stamp_ns - before.header_ns) / float(interval)
        result = np.eye(4, dtype=np.float64)
        result[:3, 3] = (
            before.map_from_body[:3, 3]
            + fraction
            * (after.map_from_body[:3, 3] - before.map_from_body[:3, 3])
        )
        before_q = _matrix_to_quaternion(before.map_from_body[:3, :3])
        after_q = _matrix_to_quaternion(after.map_from_body[:3, :3])
        result[:3, :3] = _quaternion_to_matrix(_slerp(before_q, after_q, fraction))
        return result

    @staticmethod
    def _box_acquisition_offset(
        row: np.ndarray, geometry: TopGeometry
    ) -> Tuple[int, float]:
        x_bev = float(row[0])
        y_bev = float(row[1])
        # Converter coordinates are Rz(pi) from lidar_top.  The recorded
        # azimuth convention is zero at +Y and increases clockwise.
        x_top = -x_bev
        y_top = -y_bev
        azimuth = float(
            np.mod(math.pi / 2.0 - math.atan2(y_top, x_top), 2.0 * math.pi)
        )
        offset = int(
            round(
                float(
                    np.interp(
                        azimuth,
                        geometry.azimuth_rad,
                        geometry.offsets_ns,
                    )
                )
            )
        )
        return offset, azimuth

    def _time_corrected_box_transforms(
        self,
        boxes: np.ndarray,
        geometry: TopGeometry,
        scan_header_ns: int,
        scan_end_pose: FramePose,
        map_poses: Sequence[MapPose],
        pose_stamps: Sequence[int],
        body_from_top: np.ndarray,
        bev_from_top: np.ndarray,
    ) -> Tuple[List[np.ndarray], Dict[str, object]]:
        transforms: List[np.ndarray] = []
        lags_ns: List[int] = []
        azimuths: List[float] = []
        no_pose_fallbacks = 0
        for row in boxes:
            offset_ns, azimuth = self._box_acquisition_offset(row, geometry)
            effective_stamp_ns = scan_header_ns + offset_ns
            map_from_body = self._interpolate_map_from_body(
                effective_stamp_ns, map_poses, pose_stamps
            )
            if map_from_body is None:
                map_from_bev = scan_end_pose.map_from_bev
                no_pose_fallbacks += 1
            else:
                map_from_bev = map_from_body @ body_from_top @ bev_from_top
            transforms.append(map_from_bev)
            lags_ns.append(scan_end_pose.scan_end_ns - effective_stamp_ns)
            azimuths.append(azimuth)

        if lags_ns:
            lag_values = np.asarray(lags_ns, dtype=np.float64) / 1_000_000.0
            lag_summary: Dict[str, object] = {
                "minimum": float(lag_values.min()),
                "median": float(np.median(lag_values)),
                "maximum": float(lag_values.max()),
            }
            azimuth_values = np.asarray(azimuths, dtype=np.float64)
            azimuth_summary: Dict[str, object] = {
                "minimum": float(azimuth_values.min()),
                "maximum": float(azimuth_values.max()),
            }
        else:
            lag_summary = {}
            azimuth_summary = {}
        return transforms, {
            "method": "measured raw top-LiDAR time interpolated at box-center azimuth",
            "scan_duration_ms": geometry.scan_duration_ns / 1_000_000.0,
            "azimuth_time_correlation": geometry.azimuth_time_correlation,
            "effective_lag_ms": lag_summary,
            "box_azimuth_rad": azimuth_summary,
            "boxes_using_scan_end_pose_fallback": no_pose_fallbacks,
        }

    def _camera_specs(self, report: Mapping[str, object]) -> List[CameraSpec]:
        calibration_path = self.dataset_root / "bevfusion_calibration.json"
        calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
        camera_order = calibration.get("camera_order")
        if camera_order != list(CAMERA_SLOTS):
            raise RuntimeError(
                "bevfusion_calibration.json camera_order does not match the BEVFusion input order"
            )
        projections = np.asarray(calibration.get("lidar2image"), dtype=np.float64)
        if projections.shape != (1, len(CAMERA_SLOTS), 4, 4):
            raise RuntimeError(
                f"Unexpected lidar2image shape in {calibration_path}: {projections.shape}"
            )
        if not np.isfinite(projections).all():
            raise RuntimeError(f"Non-finite lidar2image values in {calibration_path}")

        mapping = report.get("camera_mapping", {})
        camera_calibration = report.get("camera_calibration", {})
        prefix = self.options.camera_topic_prefix.rstrip("/")
        specs: List[CameraSpec] = []
        for index, slot in enumerate(CAMERA_SLOTS):
            if slot not in mapping or slot not in camera_calibration:
                raise RuntimeError(f"conversion_report.json has no camera metadata for {slot}")
            metadata = camera_calibration[slot]
            bag_camera = str(mapping[slot])
            if str(metadata.get("bag_camera", "")) != bag_camera:
                raise RuntimeError(f"Camera mapping is inconsistent for {slot}")
            specs.append(
                CameraSpec(
                    index=index,
                    slot=slot,
                    bag_camera=bag_camera,
                    source_topic=str(metadata["image_topic"]),
                    output_topic=f"{prefix}/{bag_camera}/detections/compressed",
                    optical_frame=str(metadata["optical_frame"]),
                    lidar2image=projections[0, index].copy(),
                )
            )

        generated_topics = {
            self.options.marker_topic,
            self.options.model_marker_topic,
            self.options.model_point_topic,
        }
        camera_topics = {item.output_topic for item in specs}
        if len(camera_topics) != len(specs):
            raise RuntimeError("Camera detection topic names are not unique")
        if generated_topics & camera_topics:
            raise RuntimeError("A camera detection topic collides with another output topic")
        return specs

    @staticmethod
    def _camera_frames(
        frames: Sequence[Mapping[str, object]],
        camera_specs: Sequence[CameraSpec],
        require_record_ns: bool = False,
    ) -> Dict[Tuple[str, int], List[CameraFrame]]:
        result: Dict[Tuple[str, int], List[CameraFrame]] = {}
        for frame in frames:
            source_ordinals = frame.get("source_ordinals", {})
            source_headers = frame.get("source_header_ns", {})
            if not isinstance(source_ordinals, Mapping) or not isinstance(
                source_headers, Mapping
            ):
                raise RuntimeError(
                    "Synchronized frame source ordinal/header metadata must be objects"
                )

            record_maps = []
            for field in (
                "source_record_ns",
                "source_receive_ns",
                "source_recv_timestamp_ns",
                "source_receive_timestamp_ns",
            ):
                value = frame.get(field)
                if value is not None:
                    if not isinstance(value, Mapping):
                        raise RuntimeError(
                            f"Synchronized frame {field} metadata must be an object"
                        )
                    record_maps.append((field, value))

            for spec in camera_specs:
                if spec.source_topic not in source_ordinals or spec.source_topic not in source_headers:
                    raise RuntimeError(
                        f"Synchronized frame has no source image metadata for {spec.slot}"
                    )
                source_ordinal = int(source_ordinals[spec.source_topic])
                source_header_ns = int(source_headers[spec.source_topic])
                record_values = {
                    int(record_map[spec.source_topic])
                    for _field, record_map in record_maps
                    if spec.source_topic in record_map
                }
                if len(record_values) > 1:
                    raise RuntimeError(
                        f"Synchronized frame has conflicting receive timestamps for {spec.slot}"
                    )
                source_record_ns = next(iter(record_values), None)
                if require_record_ns and source_record_ns is None:
                    raise RuntimeError(
                        f"File-order frame has no source receive timestamp for {spec.slot}"
                    )
                key = (spec.source_topic, source_ordinal)
                existing = result.get(key, [])
                if existing and any(
                    item.source_header_ns != source_header_ns
                    or item.source_record_ns != source_record_ns
                    for item in existing
                ):
                    raise RuntimeError(
                        f"Reused camera source {spec.source_topic} ordinal {source_ordinal} "
                        "has inconsistent source timestamps"
                    )
                result.setdefault(key, []).append(
                    CameraFrame(
                        output_index=int(frame["output_index"]),
                        source_ordinal=source_ordinal,
                        source_header_ns=source_header_ns,
                        source_record_ns=source_record_ns,
                    )
                )
        expected = len(frames) * len(camera_specs)
        prepared = sum(len(items) for items in result.values())
        if prepared != expected:
            raise RuntimeError(
                f"Prepared {prepared} camera frames but expected {expected}"
            )
        return result

    @staticmethod
    def _box_projection(box: np.ndarray, projection: np.ndarray) -> Tuple[np.ndarray, float]:
        x, y, z_center, dx, dy, dz, yaw = (float(value) for value in box[:7])
        local = BOX_CORNER_SIGNS * np.asarray((dx, dy, dz), dtype=np.float64) * 0.5
        cosine = math.cos(yaw)
        sine = math.sin(yaw)
        corners = np.empty((8, 4), dtype=np.float64)
        # This is Rz(-yaw), matching CUDA-BEVFusion and the verified ROS boxes.
        corners[:, 0] = x + cosine * local[:, 0] + sine * local[:, 1]
        corners[:, 1] = y - sine * local[:, 0] + cosine * local[:, 1]
        corners[:, 2] = z_center + local[:, 2]
        corners[:, 3] = 1.0
        projected = corners @ projection.T
        center = projection @ np.asarray((x, y, z_center, 1.0), dtype=np.float64)
        return projected[:, :3], float(center[2])

    @staticmethod
    def _clip_projected_edge(
        first: np.ndarray,
        second: np.ndarray,
        width: int,
        height: int,
    ) -> Optional[Tuple[Tuple[int, int], Tuple[int, int]]]:
        """Clip a homogeneous projected edge to the positive camera frustum."""
        start = 0.0
        end = 1.0
        epsilon = 1e-4

        def constraints(point: np.ndarray) -> Tuple[float, float, float, float, float]:
            x, y, depth = (float(value) for value in point)
            return (
                depth - epsilon,
                x,
                float(width - 1) * depth - x,
                y,
                float(height - 1) * depth - y,
            )

        first_constraints = constraints(first)
        second_constraints = constraints(second)
        for first_value, second_value in zip(first_constraints, second_constraints):
            if first_value < 0.0 and second_value < 0.0:
                return None
            difference = second_value - first_value
            if first_value < 0.0:
                if difference <= 0.0:
                    return None
                start = max(start, -first_value / difference)
            elif second_value < 0.0:
                if difference >= 0.0:
                    return None
                end = min(end, -first_value / difference)
            if start > end:
                return None

        delta = second - first
        clipped_first = first + start * delta
        clipped_second = first + end * delta
        first_pixel = clipped_first[:2] / clipped_first[2]
        second_pixel = clipped_second[:2] / clipped_second[2]
        if not np.isfinite(first_pixel).all() or not np.isfinite(second_pixel).all():
            return None

        def pixel(value: np.ndarray) -> Tuple[int, int]:
            return (
                int(np.clip(round(float(value[0])), 0, width - 1)),
                int(np.clip(round(float(value[1])), 0, height - 1)),
            )

        return pixel(first_pixel), pixel(second_pixel)

    def _draw_camera_detections(
        self,
        image: np.ndarray,
        boxes: np.ndarray,
        projection: np.ndarray,
    ) -> int:
        height, width = image.shape[:2]
        projected_boxes: List[
            Tuple[float, np.ndarray, List[Tuple[Tuple[int, int], Tuple[int, int]]]]
        ] = []
        for box in boxes:
            homogeneous_corners, center_depth = self._box_projection(box, projection)
            if not np.isfinite(homogeneous_corners).all() or not math.isfinite(center_depth):
                continue
            segments: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
            for first_index, second_index in BOX_EDGE_INDICES:
                segment = self._clip_projected_edge(
                    homogeneous_corners[first_index],
                    homogeneous_corners[second_index],
                    width,
                    height,
                )
                if segment is not None:
                    segments.append(segment)
            if segments:
                projected_boxes.append((center_depth, box, segments))

        # Match the NVIDIA image visualizer's far-to-near painter order.
        projected_boxes.sort(key=lambda item: item[0], reverse=True)
        for _depth, box, segments in projected_boxes:
            class_id = int(round(float(box[9])))
            score = float(box[10])
            red, green, blue = CLASS_COLOURS[class_id]
            colour = (int(blue), int(green), int(red))
            for first, second in segments:
                cv2.line(image, first, second, colour, 4, cv2.LINE_AA)

            points = [point for segment in segments for point in segment]
            label_x = min(point[0] for point in points)
            label_y = min(point[1] for point in points)
            text = f"{CLASS_NAMES[class_id]} {score:.2f}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.58
            thickness = 2
            (text_width, text_height), baseline = cv2.getTextSize(
                text, font, font_scale, thickness
            )
            label_y = max(text_height + baseline + 3, label_y)
            label_x = min(label_x, max(0, width - text_width - 5))
            top = max(0, label_y - text_height - baseline - 4)
            right = min(width - 1, label_x + text_width + 5)
            bottom = min(height - 1, label_y + 2)
            cv2.rectangle(image, (label_x, top), (right, bottom), (255, 255, 255), -1)
            cv2.putText(
                image,
                text,
                (label_x + 2, label_y - baseline),
                font,
                font_scale,
                colour,
                thickness,
                cv2.LINE_AA,
            )
        return len(projected_boxes)

    def _load_model_image_bgr(self, output_index: int, slot: str) -> np.ndarray:
        path = self.dataset_root / slot / f"{output_index:06d}-{slot}.jpg"
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"Could not decode dataset image: {path}")
        if image.shape != (IMAGE_SHAPE[0], IMAGE_SHAPE[1], 3):
            raise RuntimeError(f"Unexpected image shape {image.shape} in {path}")
        return image

    def _load_images(self, output_index: int) -> List[np.ndarray]:
        images: List[np.ndarray] = []
        for slot in CAMERA_SLOTS:
            image = self._load_model_image_bgr(output_index, slot)
            images.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGBA))
        return images

    def _load_lidar_record(self, output_index: int) -> np.ndarray:
        path = self.dataset_root / "LIDAR_TOP" / f"{output_index:06d}-LIDAR_TOP.bin"
        values = np.fromfile(path, dtype="<f4")
        if values.size != POINT_COUNT * 5:
            raise RuntimeError(
                f"Expected {POINT_COUNT} float32x5 points in {path}, got {values.size // 5}"
            )
        return np.ascontiguousarray(values.reshape(POINT_COUNT, 5))

    def _valid_boxes(self, boxes: np.ndarray) -> np.ndarray:
        if boxes.size == 0:
            return boxes.reshape(0, 11)
        finite = np.isfinite(boxes).all(axis=1)
        dimensions = np.all(boxes[:, 3:6] > 0.0, axis=1)
        scores = (boxes[:, 10] >= self.options.score_threshold) & (boxes[:, 10] <= 1.0)
        rounded_classes = np.rint(boxes[:, 9])
        classes = (
            (np.abs(boxes[:, 9] - rounded_classes) <= 1e-3)
            & (rounded_classes >= 0)
            & (rounded_classes < len(CLASS_NAMES))
        )
        return boxes[finite & dimensions & scores & classes]

    def _make_markers(
        self,
        boxes: np.ndarray,
        stamp_ns: int,
        map_from_bev_by_box: Sequence[np.ndarray],
    ) -> MarkerArray:
        if len(map_from_bev_by_box) != len(boxes):
            raise RuntimeError("Each BEV box must have exactly one map transform")
        result = MarkerArray()
        clear = Marker()
        clear.header.frame_id = "map"
        clear.header.stamp = _time_message(stamp_ns)
        clear.action = Marker.DELETEALL
        result.markers.append(clear)

        for index, row in enumerate(boxes):
            map_from_bev = map_from_bev_by_box[index]
            x, y, z_center, dx, dy, dz, yaw, vx, vy, class_value, score = (
                float(value) for value in row
            )
            class_id = int(round(class_value))
            class_name = CLASS_NAMES[class_id]
            red, green, blue = (value / 255.0 for value in CLASS_COLOURS[class_id])
            # Match the working DeepStream DS3D visualization contract.  Its
            # postprocessor copies output row 2 unchanged into centerZ and its
            # renderer draws centerZ +/- dz/2.  Adding dz/2 here a second time
            # raises every RViz box by exactly half its object height.
            center_bev = np.asarray((x, y, z_center, 1.0), dtype=np.float64)
            center_map = map_from_bev @ center_bev
            rotation_map = map_from_bev[:3, :3] @ _rotation_z(-yaw)
            qx, qy, qz, qw = _matrix_to_quaternion(rotation_map)
            velocity_map = map_from_bev[:3, :3] @ np.asarray((vx, vy, 0.0))
            speed = float(np.hypot(vx, vy))
            marker_id = index * 3
            namespace = f"bevfusion/{class_name}"

            cube = Marker()
            cube.header.frame_id = "map"
            cube.header.stamp = _time_message(stamp_ns)
            cube.ns = namespace + "/fill"
            cube.id = marker_id
            cube.type = Marker.CUBE
            cube.action = Marker.ADD
            cube.pose.position = _point(*center_map[:3])
            cube.pose.orientation.x = qx
            cube.pose.orientation.y = qy
            cube.pose.orientation.z = qz
            cube.pose.orientation.w = qw
            cube.scale.x = dx
            cube.scale.y = dy
            cube.scale.z = dz
            cube.color.r = red
            cube.color.g = green
            cube.color.b = blue
            cube.color.a = 0.12
            result.markers.append(cube)

            wire = Marker()
            wire.header.frame_id = "map"
            wire.header.stamp = _time_message(stamp_ns)
            wire.ns = namespace + "/box"
            wire.id = marker_id + 1
            wire.type = Marker.LINE_LIST
            wire.action = Marker.ADD
            wire.pose = cube.pose
            wire.scale.x = 0.09
            wire.color.r = red
            wire.color.g = green
            wire.color.b = blue
            wire.color.a = 1.0
            wire.points = _local_box_edges(dx, dy, dz)
            result.markers.append(wire)

            label = Marker()
            label.header.frame_id = "map"
            label.header.stamp = _time_message(stamp_ns)
            label.ns = namespace + "/label"
            label.id = marker_id + 2
            label.type = Marker.TEXT_VIEW_FACING
            label.action = Marker.ADD
            label.pose.position = _point(center_map[0], center_map[1], center_map[2] + dz / 2.0 + 0.35)
            label.pose.orientation.w = 1.0
            label.scale.z = 0.42
            label.color.r = red
            label.color.g = green
            label.color.b = blue
            label.color.a = 1.0
            label.text = (
                f"{class_name} {score:.2f} v={speed:.1f}m/s "
                f"({velocity_map[0]:+.1f},{velocity_map[1]:+.1f})"
            )
            result.markers.append(label)
        return result

    def _make_model_point_cloud(
        self, lidar_record: np.ndarray, pose: FramePose
    ) -> PointCloud2:
        if lidar_record.shape != (POINT_COUNT, 5):
            raise RuntimeError(f"Unexpected model point tensor shape: {lidar_record.shape}")
        packed = np.empty((POINT_COUNT, 5), dtype="<f4")
        packed[:, :3] = (
            lidar_record[:, :3].astype(np.float64)
            @ pose.map_from_bev[:3, :3].T
            + pose.map_from_bev[:3, 3]
        ).astype(np.float32)
        packed[:, 3:] = lidar_record[:, 3:]

        message = PointCloud2()
        message.header.frame_id = "map"
        message.header.stamp = _time_message(pose.pose_stamp_ns)
        message.height = 1
        message.width = POINT_COUNT
        message.fields = [
            PointField(name=name, offset=index * 4, datatype=PointField.FLOAT32, count=1)
            for index, name in enumerate(("x", "y", "z", "intensity", "channel"))
        ]
        message.is_bigendian = False
        message.point_step = 20
        message.row_step = message.point_step * message.width
        message.data = packed.tobytes(order="C")
        message.is_dense = bool(np.isfinite(packed[:, :3]).all())
        return message

    def _write_output_bag(
        self,
        staging: Path,
        markers_by_ordinal: Mapping[int, bytes],
        model_markers_by_ordinal: Mapping[int, bytes],
        pose_by_ordinal: Mapping[int, FramePose],
        camera_specs: Sequence[CameraSpec],
        camera_frames: Mapping[Tuple[str, int], Sequence[CameraFrame]],
        boxes_by_output_index: Mapping[int, np.ndarray],
        source_read_order: str,
    ) -> Dict[str, object]:
        reader = _open_reader(
            self.bag_file, source_read_order=source_read_order
        )
        topics = list(reader.get_all_topics_and_types())
        generated_topics = {
            self.options.marker_topic,
            self.options.model_marker_topic,
            self.options.model_point_topic,
            *(item.output_topic for item in camera_specs),
        }
        collisions = sorted(topic.name for topic in topics if topic.name in generated_topics)
        if collisions:
            raise RuntimeError(
                f"Input already contains requested output topics: {', '.join(collisions)}"
            )
        marker_qos = []
        point_qos = []
        topics_by_name = {topic.name: topic for topic in topics}
        for topic in topics:
            if topic.name == "/sensor/radar/dynamic_object_tracking/markers":
                marker_qos = topic.offered_qos_profiles
            elif topic.name == "/cloud_registered":
                point_qos = topic.offered_qos_profiles
        for spec in camera_specs:
            source_metadata = topics_by_name.get(spec.source_topic)
            if source_metadata is None:
                raise RuntimeError(f"Source bag has no camera topic {spec.source_topic}")
            if source_metadata.type != "sensor_msgs/msg/CompressedImage":
                raise RuntimeError(
                    f"Expected CompressedImage on {spec.source_topic}, got {source_metadata.type}"
                )

        writer = SequentialWriter()
        writer.open(
            StorageOptions(uri=str(staging), storage_id="mcap"),
            ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"),
        )
        for topic in topics:
            writer.create_topic(topic)
        writer.create_topic(
            TopicMetadata(
                0,
                self.options.marker_topic,
                "visualization_msgs/msg/MarkerArray",
                "cdr",
                marker_qos,
                "",
            )
        )
        writer.create_topic(
            TopicMetadata(
                0,
                self.options.model_marker_topic,
                "visualization_msgs/msg/MarkerArray",
                "cdr",
                marker_qos,
                "",
            )
        )
        writer.create_topic(
            TopicMetadata(
                0,
                self.options.model_point_topic,
                "sensor_msgs/msg/PointCloud2",
                "cdr",
                point_qos,
                "",
            )
        )
        for spec in camera_specs:
            writer.create_topic(
                TopicMetadata(
                    0,
                    spec.output_topic,
                    "sensor_msgs/msg/CompressedImage",
                    "cdr",
                    topics_by_name[spec.source_topic].offered_qos_profiles,
                    "",
                )
            )

        source_count = 0
        marker_count = 0
        model_marker_count = 0
        model_point_count = 0
        camera_detection_count = 0
        camera_detection_counts = {spec.output_topic: 0 for spec in camera_specs}
        camera_projected_box_counts = {spec.output_topic: 0 for spec in camera_specs}
        camera_specs_by_source = {spec.source_topic: spec for spec in camera_specs}
        source_camera_ordinals = {spec.source_topic: 0 for spec in camera_specs}
        top_ordinal = 0
        digest = hashlib.sha256()
        while reader.has_next():
            topic, serialized, record_ns = reader.read_next()
            writer.write(topic, serialized, int(record_ns))
            digest.update(len(topic).to_bytes(4, "little"))
            digest.update(topic.encode("utf-8"))
            digest.update(int(record_ns).to_bytes(8, "little", signed=True))
            digest.update(len(serialized).to_bytes(8, "little"))
            digest.update(serialized)
            source_count += 1
            camera_spec = camera_specs_by_source.get(topic)
            if camera_spec is not None:
                source_ordinal = source_camera_ordinals[topic]
                source_camera_ordinals[topic] = source_ordinal + 1
                camera_consumers = camera_frames.get((topic, source_ordinal), ())
                if camera_consumers:
                    source_image = deserialize_message(serialized, CompressedImage)
                    source_header_ns = _stamp_ns(source_image)
                    if _normalise_frame(source_image.header.frame_id) != _normalise_frame(
                        camera_spec.optical_frame
                    ):
                        raise RuntimeError(
                            f"Camera frame mismatch on {topic} ordinal {source_ordinal}: "
                            f"{source_image.header.frame_id} != {camera_spec.optical_frame}"
                        )
                    for camera_frame in camera_consumers:
                        if source_header_ns != camera_frame.source_header_ns:
                            raise RuntimeError(
                                f"Camera Header.stamp mismatch on {topic} ordinal "
                                f"{source_ordinal} for converted frame "
                                f"{camera_frame.output_index}"
                            )
                        if (
                            camera_frame.source_record_ns is not None
                            and int(record_ns) != camera_frame.source_record_ns
                        ):
                            raise RuntimeError(
                                f"Camera receive timestamp mismatch on {topic} ordinal "
                                f"{source_ordinal} for converted frame "
                                f"{camera_frame.output_index}"
                            )
                        boxes = boxes_by_output_index.get(camera_frame.output_index)
                        if boxes is None:
                            raise RuntimeError(
                                f"No inference output for converted frame "
                                f"{camera_frame.output_index}"
                            )
                        image = self._load_model_image_bgr(
                            camera_frame.output_index, camera_spec.slot
                        )
                        projected_count = self._draw_camera_detections(
                            image, boxes, camera_spec.lidar2image
                        )
                        encoded_ok, encoded = cv2.imencode(
                            ".jpg",
                            image,
                            [
                                cv2.IMWRITE_JPEG_QUALITY,
                                self.options.camera_jpeg_quality,
                            ],
                        )
                        if not encoded_ok:
                            raise RuntimeError(
                                f"Could not encode camera detections for "
                                f"{camera_spec.slot} frame {camera_frame.output_index}"
                            )
                        output_image = CompressedImage()
                        output_image.header.stamp.sec = int(source_image.header.stamp.sec)
                        output_image.header.stamp.nanosec = int(
                            source_image.header.stamp.nanosec
                        )
                        output_image.header.frame_id = source_image.header.frame_id
                        output_image.format = "bgr8; jpeg compressed bgr8"
                        output_image.data = encoded.tobytes()
                        writer.write(
                            camera_spec.output_topic,
                            serialize_message(output_image),
                            int(record_ns),
                        )
                        camera_detection_count += 1
                        camera_detection_counts[camera_spec.output_topic] += 1
                        camera_projected_box_counts[
                            camera_spec.output_topic
                        ] += projected_count
            if topic == TOPIC_TOP:
                marker = markers_by_ordinal.get(top_ordinal)
                if marker is not None:
                    writer.write(self.options.marker_topic, marker, int(record_ns))
                    marker_count += 1
                model_marker = model_markers_by_ordinal.get(top_ordinal)
                if model_marker is not None:
                    writer.write(self.options.model_marker_topic, model_marker, int(record_ns))
                    model_marker_count += 1
                pose = pose_by_ordinal.get(top_ordinal)
                if pose is not None:
                    lidar_record = self._load_lidar_record(pose.output_index)
                    point_message = self._make_model_point_cloud(lidar_record, pose)
                    writer.write(
                        self.options.model_point_topic,
                        serialize_message(point_message),
                        int(record_ns),
                    )
                    model_point_count += 1
                top_ordinal += 1
            if source_count % 5000 == 0:
                self.get_logger().info(f"Copied {source_count} source messages")
        writer.close()
        if marker_count != len(markers_by_ordinal):
            raise RuntimeError(
                f"Wrote {marker_count} marker messages but expected {len(markers_by_ordinal)}"
            )
        if model_marker_count != len(model_markers_by_ordinal):
            raise RuntimeError(
                f"Wrote {model_marker_count} model marker messages but expected "
                f"{len(model_markers_by_ordinal)}"
            )
        if model_point_count != len(pose_by_ordinal):
            raise RuntimeError(
                f"Wrote {model_point_count} model point messages but expected "
                f"{len(pose_by_ordinal)}"
            )
        expected_camera_detections = sum(
            len(consumers) for consumers in camera_frames.values()
        )
        if camera_detection_count != expected_camera_detections:
            raise RuntimeError(
                f"Wrote {camera_detection_count} camera detection images but expected "
                f"{expected_camera_detections}"
            )
        return {
            "source_read_order": source_read_order,
            "source_messages": source_count,
            "detection_messages": marker_count,
            "model_detection_messages": model_marker_count,
            "model_point_messages": model_point_count,
            "camera_detection_messages": camera_detection_count,
            "camera_detection_messages_by_topic": camera_detection_counts,
            "camera_projected_boxes_by_topic": camera_projected_box_counts,
            "source_stream_sha256": digest.hexdigest(),
            "serialized_payloads_and_record_timestamps_preserved": True,
        }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run Triton BEVFusion on a converted dataset, copy every input MCAP "
            "message, and append motion-corrected 3D detections, six annotated "
            "camera streams, and the exact model-input view."
        )
    )
    parser.add_argument("--bag", required=True, help="Exact source .mcap file")
    parser.add_argument(
        "--dataset-root",
        required=True,
        help="Converted BEVFusion dataset containing conversion_report.json",
    )
    parser.add_argument(
        "--output-bag",
        default=None,
        help="Output rosbag directory (default: source bag directory name plus _bev)",
    )
    parser.add_argument(
        "--triton-url",
        default="http://127.0.0.1:8000",
        help="Triton HTTP base URL (default: http://127.0.0.1:8000)",
    )
    parser.add_argument(
        "--marker-topic",
        default="/bevfusion/detections",
        help="FastLIO-aligned MarkerArray topic (default: /bevfusion/detections)",
    )
    parser.add_argument(
        "--model-marker-topic",
        default="/bevfusion/model_input_detections",
        help=(
            "DeepStream-reference MarkerArray topic "
            "(default: /bevfusion/model_input_detections)"
        ),
    )
    parser.add_argument(
        "--model-point-topic",
        default="/bevfusion/model_input_points",
        help=(
            "Exact four-LiDAR model-input PointCloud2 topic "
            "(default: /bevfusion/model_input_points)"
        ),
    )
    parser.add_argument(
        "--camera-topic-prefix",
        default="/bevfusion/cameras",
        help=(
            "Prefix for six <camera>/detections/compressed topics "
            "(default: /bevfusion/cameras)"
        ),
    )
    parser.add_argument(
        "--camera-jpeg-quality",
        type=int,
        default=95,
        help="JPEG quality for annotated camera streams (default: 95)",
    )
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=0.2,
        help="Detection score threshold, matching DeepStream by default (default: 0.2)",
    )
    parser.add_argument(
        "--timeout-sec",
        type=float,
        default=180.0,
        help="Per-frame Triton HTTP timeout (default: 180)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Infer only the first N converted frames for a smoke test; copy all source messages",
    )
    return parser


def main(args: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv if args is None else args)
    clean_args = remove_ros_args(args=argv)
    options = _build_parser().parse_args(clean_args[1:])
    rclpy.init(args=[])
    node: Optional[BevFusionBagAnnotator] = None
    try:
        node = BevFusionBagAnnotator(options)
        output = node.run()
        print(output)
        return 0
    except (FileExistsError, KeyError, RuntimeError, ValueError, requests.RequestException) as error:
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
