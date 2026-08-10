#!/usr/bin/env python3
"""Remove pedestrian detections that overlap top-view vehicle detections."""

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


FILTER_VERSION = 1
FILTER_ALGORITHM = "oriented_rectangle_positive_area_sat"
PEDESTRIAN_CLASS = "pedestrian"
VEHICLE_CLASSES = frozenset(
    {
        "car",
        "truck",
        "construction_vehicle",
        "bus",
        "trailer",
        "motorcycle",
        "bicycle",
    }
)
OVERLAP_EPSILON_METRES = 1e-12


@dataclass(frozen=True)
class OrientedRectangle:
    """A top-view rectangle represented by two unit axes and half extents."""

    center_x: float
    center_y: float
    axis_x: tuple[float, float]
    axis_y: tuple[float, float]
    half_length: float
    half_width: float


@dataclass(frozen=True)
class FilterStats:
    frames: int
    input_detections: int
    output_detections: int
    removed_pedestrians: int
    frames_with_removals: int

    def report(self) -> dict[str, object]:
        return {
            **filter_definition(),
            "frames": self.frames,
            "input_detection_rectangles": self.input_detections,
            "output_detection_rectangles": self.output_detections,
            "removed_pedestrians": self.removed_pedestrians,
            "frames_with_removals": self.frames_with_removals,
        }


def filter_definition() -> dict[str, object]:
    """Return the stable policy recorded in pipeline completion reports."""
    return {
        "version": FILTER_VERSION,
        "algorithm": FILTER_ALGORITHM,
        "pedestrian_class": PEDESTRIAN_CLASS,
        "vehicle_classes": sorted(VEHICLE_CLASSES),
        "edge_contact_is_overlap": False,
    }


def _finite_number(
    detection: Mapping[str, object], key: str, context: str
) -> float:
    value = detection.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{context} has a non-numeric {key}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{context} has a non-finite {key}")
    return result


def _rectangle(
    detection: Mapping[str, object], context: str
) -> OrientedRectangle:
    center_x = _finite_number(detection, "center_x", context)
    center_y = _finite_number(detection, "center_y", context)
    length = _finite_number(detection, "length", context)
    width = _finite_number(detection, "width", context)
    yaw = _finite_number(detection, "yaw_rad", context)
    if length <= 0.0 or width <= 0.0:
        raise ValueError(f"{context} has non-positive rectangle dimensions")
    cosine = math.cos(yaw)
    sine = math.sin(yaw)
    return OrientedRectangle(
        center_x=center_x,
        center_y=center_y,
        axis_x=(cosine, sine),
        axis_y=(-sine, cosine),
        half_length=length / 2.0,
        half_width=width / 2.0,
    )


def _dot(first: tuple[float, float], second: tuple[float, float]) -> float:
    return first[0] * second[0] + first[1] * second[1]


def oriented_rectangles_overlap(
    first: OrientedRectangle,
    second: OrientedRectangle,
    epsilon: float = OVERLAP_EPSILON_METRES,
) -> bool:
    """Return whether two oriented rectangles have positive intersection area."""
    delta = (
        second.center_x - first.center_x,
        second.center_y - first.center_y,
    )
    for axis in (
        first.axis_x,
        first.axis_y,
        second.axis_x,
        second.axis_y,
    ):
        first_radius = (
            first.half_length * abs(_dot(first.axis_x, axis))
            + first.half_width * abs(_dot(first.axis_y, axis))
        )
        second_radius = (
            second.half_length * abs(_dot(second.axis_x, axis))
            + second.half_width * abs(_dot(second.axis_y, axis))
        )
        center_distance = abs(_dot(delta, axis))
        if first_radius + second_radius - center_distance <= epsilon:
            return False
    return True


def filter_record(
    record: Mapping[str, object], line_number: int = 1
) -> tuple[dict[str, object], int]:
    """Filter one JSONL frame while preserving all retained values and order."""
    detections = record.get("detections")
    if not isinstance(detections, list):
        raise ValueError(f"line {line_number} has no detections array")

    rectangles: list[Optional[OrientedRectangle]] = [None] * len(detections)
    pedestrian_indices = []
    vehicle_indices = []
    for detection_index, detection in enumerate(detections):
        context = f"line {line_number} detection {detection_index}"
        if not isinstance(detection, dict):
            raise ValueError(f"{context} is not an object")
        object_class = detection.get("object_class")
        if not isinstance(object_class, str):
            raise ValueError(f"{context} has no string object_class")
        normalized_class = object_class.strip().lower()
        if normalized_class == PEDESTRIAN_CLASS:
            pedestrian_indices.append(detection_index)
        elif normalized_class in VEHICLE_CLASSES:
            vehicle_indices.append(detection_index)
        else:
            continue
        rectangles[detection_index] = _rectangle(detection, context)

    removed = set()
    for pedestrian_index in pedestrian_indices:
        pedestrian = rectangles[pedestrian_index]
        if pedestrian is None:
            raise RuntimeError("pedestrian rectangle was not parsed")
        for vehicle_index in vehicle_indices:
            vehicle = rectangles[vehicle_index]
            if vehicle is None:
                raise RuntimeError("vehicle rectangle was not parsed")
            if oriented_rectangles_overlap(pedestrian, vehicle):
                removed.add(pedestrian_index)
                break

    filtered = dict(record)
    filtered["detections"] = [
        detection
        for detection_index, detection in enumerate(detections)
        if detection_index not in removed
    ]
    return filtered, len(removed)


def filter_detection_file(
    input_path: Path,
    output_path: Optional[Path] = None,
    *,
    force: bool = False,
) -> FilterStats:
    """Atomically filter a detection JSONL, replacing it in place by default."""
    source = Path(input_path).expanduser().resolve()
    target = (
        Path(output_path).expanduser().resolve()
        if output_path is not None
        else source
    )
    if not source.is_file():
        raise FileNotFoundError(f"input detection JSONL does not exist: {source}")
    if not target.parent.is_dir():
        raise ValueError(f"output parent directory does not exist: {target.parent}")
    if target != source and target.exists() and not force:
        raise FileExistsError(f"output exists; pass --force to replace it: {target}")

    frame_count = 0
    input_count = 0
    output_count = 0
    removed_count = 0
    frames_with_removals = 0
    temporary_name: Optional[str] = None
    try:
        with source.open("r", encoding="utf-8") as input_stream:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".tmp",
                delete=False,
            ) as output_stream:
                temporary_name = output_stream.name
                for line_number, line in enumerate(input_stream, 1):
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as error:
                        raise ValueError(
                            f"invalid JSON on line {line_number}: {error}"
                        ) from error
                    if not isinstance(record, dict):
                        raise ValueError(f"line {line_number} is not a JSON object")
                    filtered, removed = filter_record(record, line_number)
                    detections = record["detections"]
                    filtered_detections = filtered["detections"]
                    input_count += len(detections)
                    output_count += len(filtered_detections)
                    removed_count += removed
                    frames_with_removals += int(removed > 0)
                    frame_count += 1
                    json.dump(
                        filtered,
                        output_stream,
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                    output_stream.write("\n")
        if frame_count == 0:
            raise ValueError(f"detection JSONL is empty: {source}")
        os.replace(temporary_name, target)
        temporary_name = None
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)

    return FilterStats(
        frames=frame_count,
        input_detections=input_count,
        output_detections=output_count,
        removed_pedestrians=removed_count,
        frames_with_removals=frames_with_removals,
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Remove pedestrians whose oriented top-view boxes overlap vehicle "
            "detections in the same JSONL frame."
        )
    )
    parser.add_argument("input", help="input BEVFusion detection JSONL")
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="output JSONL (default: atomically replace the input)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="replace an existing distinct output file",
    )
    return parser


def main(args: Optional[Sequence[str]] = None) -> int:
    options = _build_parser().parse_args(args)
    try:
        stats = filter_detection_file(
            Path(options.input),
            Path(options.output) if options.output else None,
            force=options.force,
        )
    except (FileExistsError, FileNotFoundError, OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    destination = options.output or options.input
    print(
        f"Filtered {stats.frames} frames: removed "
        f"{stats.removed_pedestrians} overlapping pedestrians from "
        f"{stats.input_detections} detections; wrote "
        f"{stats.output_detections} detections to {destination}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
