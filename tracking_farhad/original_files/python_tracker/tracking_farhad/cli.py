"""Command-line entry point for the Python tracker."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

from .matlab_json import dumps
from .tracker import Tracks, track_frames


DEFAULT_INPUT_NAME = (
    "2026_02_25-12_32_53_dean_village-st_andrew_sq_82_"
    "fastlio_bev_detections.jsonl"
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            stripped = line.strip()
            if not stripped:
                continue
            value = json.loads(stripped)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: frame must be an object")
            frames.append(value)
    return frames


def build_results(
    frames: list[dict[str, Any]], tracks: Tracks
) -> dict[str, Any]:
    """Build the document emitted by MATLAB ``export_tracking_results``."""
    sample_period_s = 0.1
    output_frames: list[dict[str, Any]] = []
    for frame_index, source_frame in enumerate(frames):
        objects = []
        for track_index, track in enumerate(tracks):
            box = track[frame_index]
            if box is None:
                continue
            velocity = float(box["v"])
            yaw = float(box["yaw_rad"])
            objects.append(
                {
                    "track_id": f"track_{track_index + 1:06d}",
                    "class": box["object_class"],
                    "is_static": bool(box["is_static"]),
                    "translation": [
                        box["center_x"],
                        box["center_y"],
                    ],
                    "size": [
                        box["length"],
                        box["width"],
                    ],
                    "yaw_rad": box["yaw_rad"],
                    "velocity": [
                        velocity * math.cos(yaw),
                        velocity * math.sin(yaw),
                    ],
                    "speed_mps": box["speed_mps"],
                    "angular_velocity_radps": box["omega"],
                }
            )
        output_frames.append(
            {
                "frame_index": frame_index + 1,
                "timestamp": source_frame.get(
                    "timestamp", frame_index * sample_period_s
                ),
                "objects": objects,
            }
        )

    return {
        "metadata": {
            "schema_version": "1.0",
            "format": "BEV multi-object tracking",
            "coordinate_system": "BEV Cartesian",
            "sample_period_s": sample_period_s,
            "number_of_frames": len(frames),
            "number_of_tracks": len(tracks),
        },
        "frames": output_frames,
    }


def write_json(path: Path, frames: list[dict[str, Any]], tracks: Tracks) -> None:
    path.write_text(dumps(build_results(frames, tracks)), encoding="utf-8")


def build_associations(
    frames: list[dict[str, Any]], tracks: Tracks, input_path: Path
) -> dict[str, Any]:
    """Export private detector provenance without changing tracking results."""
    output_frames: list[dict[str, Any]] = []
    direct_claims: set[tuple[int, int]] = set()
    direct_count = 0
    interpolated_count = 0
    for frame_index in range(len(frames)):
        objects = []
        for track_index, track in enumerate(tracks):
            box = track[frame_index]
            if box is None:
                continue
            source_frame = int(box["_source_frame_index"])
            source_detection = int(box["_source_detection_index"])
            if not 0 <= source_frame < len(frames):
                raise ValueError("tracker produced an invalid source frame")
            if not 0 <= source_detection < len(
                frames[source_frame]["detections"]
            ):
                raise ValueError("tracker produced an invalid source detection")
            direct = source_frame == frame_index
            if direct:
                claim = (source_frame, source_detection)
                if claim in direct_claims:
                    raise ValueError(
                        "two final tracks claim the same direct detection"
                    )
                direct_claims.add(claim)
                direct_count += 1
            else:
                interpolated_count += 1
            objects.append(
                {
                    "track_id": f"track_{track_index + 1:06d}",
                    "source_frame_index": source_frame,
                    "source_detection_index": source_detection,
                    "direct": direct,
                }
            )
        output_frames.append(
            {
                "frame_index": frame_index + 1,
                "objects": objects,
            }
        )

    return {
        "metadata": {
            "schema_version": "1.0",
            "number_of_frames": len(frames),
            "number_of_tracks": len(tracks),
            "input_detections": str(input_path),
            "input_detections_sha256": hashlib.sha256(
                input_path.read_bytes()
            ).hexdigest(),
            "direct_associations": direct_count,
            "interpolated_track_rows": interpolated_count,
        },
        "frames": output_frames,
    }


def build_parser() -> argparse.ArgumentParser:
    project_root = Path(__file__).resolve().parents[1]
    default_input = project_root.parent / "input detections" / DEFAULT_INPUT_NAME
    parser = argparse.ArgumentParser(
        description="Python port of the tracking_farhad MATLAB tracker"
    )
    parser.add_argument(
        "input",
        nargs="?",
        default=str(default_input),
        help="input BEVFusion detection JSONL",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=str(project_root / "tracking_results_python.json"),
        help="output tracking JSON",
    )
    parser.add_argument(
        "--association-output",
        default=None,
        help="optional private track-to-detection provenance JSON",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    options = build_parser().parse_args(argv)
    input_path = Path(options.input).expanduser().resolve()
    output_path = Path(options.output).expanduser().resolve()
    association_path = (
        Path(options.association_output).expanduser().resolve()
        if options.association_output
        else None
    )
    if not input_path.is_file():
        raise FileNotFoundError(f"input JSONL does not exist: {input_path}")
    frames = read_jsonl(input_path)
    if not frames:
        raise ValueError(f"input JSONL has no frames: {input_path}")
    tracks = track_frames(frames)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(output_path, frames, tracks)
    if association_path is not None:
        association_path.parent.mkdir(parents=True, exist_ok=True)
        association_path.write_text(
            dumps(build_associations(frames, tracks, input_path)),
            encoding="utf-8",
        )
    detections = sum(box is not None for track in tracks for box in track)
    print(
        f"Wrote {len(frames)} frames, {len(tracks)} tracks, and "
        f"{detections} tracked detections to {output_path}"
    )
    if association_path is not None:
        print(f"Wrote detector provenance to {association_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
