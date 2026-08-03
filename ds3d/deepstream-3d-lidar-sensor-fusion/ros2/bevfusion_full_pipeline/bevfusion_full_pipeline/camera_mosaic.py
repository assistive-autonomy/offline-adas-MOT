#!/usr/bin/env python3
"""Publish a lightweight six-camera BEV detection mosaic for RViz."""

from __future__ import annotations

from functools import partial
from typing import Dict, Mapping, Optional, Sequence

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from sensor_msgs.msg import CompressedImage, Image


CAMERAS = (
    ("Front", "fsp_l"),
    ("Front right", "rspf_l"),
    ("Front left", "lspf_r"),
    ("Back", "rsp_l"),
    ("Back left", "lspr_l"),
    ("Back right", "rspr_r"),
)
OUTPUT_TOPIC = "/bevfusion/cameras/detections/mosaic"
TILE_WIDTH = 480
TILE_HEIGHT = 270


def _decode_tile(message: CompressedImage, label: str) -> np.ndarray:
    encoded = np.frombuffer(message.data, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"could not decode camera JPEG: {label}")
    tile = cv2.resize(
        image,
        (TILE_WIDTH, TILE_HEIGHT),
        interpolation=cv2.INTER_AREA,
    )
    cv2.rectangle(tile, (0, 0), (TILE_WIDTH, 32), (0, 0, 0), -1)
    cv2.putText(
        tile,
        label,
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return tile


def make_mosaic(
    messages: Mapping[str, CompressedImage],
) -> np.ndarray:
    """Return a 3-by-2 labelled BGR mosaic in deterministic camera order."""
    tiles = [
        _decode_tile(messages[camera], label)
        for label, camera in CAMERAS
    ]
    return np.vstack(
        (
            np.hstack(tiles[:3]),
            np.hstack(tiles[3:]),
        )
    )


class CameraMosaicNode(Node):
    """Keep the newest JPEG per camera and publish one RViz-friendly image."""

    def __init__(self) -> None:
        super().__init__("bevfusion_camera_detection_mosaic")
        self.declare_parameter("publish_rate_hz", 4.0)
        publish_rate = float(self.get_parameter("publish_rate_hz").value)
        if not np.isfinite(publish_rate) or publish_rate <= 0.0:
            raise ValueError("publish_rate_hz must be finite and positive")

        qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.VOLATILE,
        )
        self._latest: Dict[str, CompressedImage] = {}
        self._last_signature: Optional[tuple[tuple[int, int], ...]] = None
        self._subscriptions = [
            self.create_subscription(
                CompressedImage,
                f"/bevfusion/cameras/{camera}/detections/compressed",
                partial(self._on_image, camera),
                qos,
            )
            for _, camera in CAMERAS
        ]
        self._publisher = self.create_publisher(Image, OUTPUT_TOPIC, qos)
        self._timer = self.create_timer(
            1.0 / publish_rate,
            self._publish,
        )
        self.get_logger().info(
            f"Publishing six-camera detection mosaic on {OUTPUT_TOPIC}"
        )

    def _on_image(self, camera: str, message: CompressedImage) -> None:
        self._latest[camera] = message

    def _publish(self) -> None:
        if len(self._latest) != len(CAMERAS):
            return
        signature = tuple(
            (
                int(self._latest[camera].header.stamp.sec),
                int(self._latest[camera].header.stamp.nanosec),
            )
            for _, camera in CAMERAS
        )
        if signature == self._last_signature:
            return

        try:
            mosaic = make_mosaic(self._latest)
        except ValueError as error:
            self.get_logger().error(str(error))
            return
        newest = max(
            (self._latest[camera] for _, camera in CAMERAS),
            key=lambda message: (
                int(message.header.stamp.sec),
                int(message.header.stamp.nanosec),
            ),
        )
        output = Image()
        output.header.stamp = newest.header.stamp
        output.header.frame_id = "bevfusion_camera_detections_mosaic"
        output.height = int(mosaic.shape[0])
        output.width = int(mosaic.shape[1])
        output.encoding = "bgr8"
        output.is_bigendian = False
        output.step = int(mosaic.strides[0])
        output.data = mosaic.tobytes()
        self._publisher.publish(output)
        self._last_signature = signature


def main(args: Optional[Sequence[str]] = None) -> None:
    rclpy.init(args=args)
    node = CameraMosaicNode()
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
