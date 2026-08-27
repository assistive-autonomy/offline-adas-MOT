#!/usr/bin/env python3
"""Run conversion, BEVFusion annotation, detection export, tracking, and RViz."""

import argparse
from dataclasses import dataclass
import filecmp
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from typing import Dict, Optional, Sequence, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from bevfusion_bag_converter import filter_ego_detection as detection_ego_filter

from . import filter_detection_overlaps as detection_overlap_filter


TARGET_WORKSPACE = (
    "/opt/nvidia/deepstream/deepstream/sources/apps/sample_apps/"
    "deepstream-3d-lidar-sensor-fusion"
)
DEFAULT_IMAGE = os.environ.get(
    "BEVFUSION_IMAGE", "deepstream-triton-bevfusion:9.1"
)
DEFAULT_TRITON_URL = "http://127.0.0.1:8000"
DEFAULT_ASSOCIATION_TOPIC = "/multi_lidar_cam_association/groups"
ASSOCIATION_SELECTION_MODE = "association_groups"
LEGACY_SELECTION_MODE = "zero_offset_nearest_neighbor"
FILE_READ_ORDER = "file"
LEGACY_READ_ORDER = "received_timestamp"
EXPECTED_RECORD_KEYS = ("timestamp", "ground_truth", "detections")
EXPECTED_DETECTION_KEYS = (
    "object_id",
    "object_class",
    "is_static",
    "center_x",
    "center_y",
    "length",
    "width",
    "yaw_rad",
    "speed_mps",
    "route_name",
)
EXPECTED_TRACKING_KEYS = ("metadata", "frames")
EXPECTED_TRACKING_METADATA_KEYS = (
    "schema_version",
    "format",
    "coordinate_system",
    "sample_period_s",
    "number_of_frames",
    "number_of_tracks",
)
EXPECTED_TRACKING_FRAME_KEYS = ("frame_index", "timestamp", "objects")
EXPECTED_TRACK_KEYS = (
    "track_id",
    "class",
    "is_static",
    "translation",
    "size",
    "yaw_rad",
    "velocity",
    "speed_mps",
    "angular_velocity_radps",
)
TRACK_ID_PATTERN = re.compile(r"track_[0-9]{6}")
EXPECTED_ASSOCIATION_KEYS = ("metadata", "frames")
EXPECTED_ASSOCIATION_METADATA_KEYS = (
    "schema_version",
    "number_of_frames",
    "number_of_tracks",
    "input_detections",
    "input_detections_sha256",
    "direct_associations",
    "interpolated_track_rows",
)
EXPECTED_ASSOCIATION_FRAME_KEYS = ("frame_index", "objects")
EXPECTED_ASSOCIATION_OBJECT_KEYS = (
    "track_id",
    "source_frame_index",
    "source_detection_index",
    "direct",
)


@dataclass(frozen=True)
class PipelinePaths:
    input_bag: Path
    bag_name: str
    sample_root: Path
    dataset_root: Path
    output_bag: Path
    detections_json: Path
    detections_report: Path
    tracking_json: Path
    tracking_associations: Path
    tracking_report: Path
    tracked_output_bag: Path
    tracker_script: Path
    triton_log: Path


def _resolved(path: object) -> Path:
    return Path(str(path)).expanduser().resolve()


def resolve_input_bag(value: str) -> Tuple[Path, str]:
    """Resolve a rosbag directory or exact MCAP into one input file and name."""
    requested = _resolved(value)
    if requested.is_dir():
        preferred = requested / f"{requested.name}_0.mcap"
        candidates = sorted(requested.glob("*.mcap"))
        if preferred.is_file():
            input_bag = preferred
        elif len(candidates) == 1:
            input_bag = candidates[0]
        elif not candidates:
            raise ValueError(f"rosbag directory contains no MCAP file: {requested}")
        else:
            raise ValueError(
                f"rosbag directory contains multiple MCAP files and no "
                f"{preferred.name}: {requested}"
            )
        bag_name = requested.name
    elif requested.is_file() and requested.suffix.lower() == ".mcap":
        input_bag = requested
        bag_name = re.sub(r"_0$", "", requested.stem)
    else:
        raise ValueError("--bag must name an existing rosbag directory or .mcap file")
    return input_bag, bag_name


def discover_sample_root(explicit: Optional[str]) -> Path:
    """Locate the DeepStream sample without coupling to an installed prefix."""
    candidates = []
    if explicit:
        candidates.append(_resolved(explicit))
    environment_root = os.environ.get("BEVFUSION_SAMPLE_ROOT")
    if environment_root:
        candidates.append(_resolved(environment_root))
    candidates.append(Path(__file__).resolve().parents[3])
    for candidate in candidates:
        if (
            (candidate / "bevfusion" / "model_root").is_dir()
            and (candidate / "ros2" / "bevfusion_bag_converter").is_dir()
        ):
            return candidate.resolve()
    raise ValueError(
        "could not locate deepstream-3d-lidar-sensor-fusion; pass --sample-root"
    )


def discover_tracker_script(explicit: Optional[str], sample_root: Path) -> Path:
    """Locate the standalone Python tracker used by the final pipeline stage."""
    candidates = []
    if explicit:
        requested = _resolved(explicit)
        candidates.append(
            requested / "run_tracker.py" if requested.is_dir() else requested
        )
    environment_root = os.environ.get("BEVFUSION_TRACKER_ROOT")
    if environment_root:
        requested = _resolved(environment_root)
        candidates.append(
            requested / "run_tracker.py" if requested.is_dir() else requested
        )
    if len(sample_root.parents) >= 2:
        candidates.append(
            sample_root.parents[1]
            / "tracking_farhad"
            / "python_tracker"
            / "run_tracker.py"
        )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    if candidates:
        return candidates[0].resolve()
    return (
        sample_root
        / "tracking_farhad"
        / "python_tracker"
        / "run_tracker.py"
    ).resolve()


def make_pipeline_paths(options: argparse.Namespace) -> PipelinePaths:
    input_bag, bag_name = resolve_input_bag(options.bag)
    sample_root = discover_sample_root(options.sample_root)
    dataset_name = options.dataset or bag_name
    dataset_root = sample_root / "data" / dataset_name
    if options.output_bag:
        output_bag = _resolved(options.output_bag)
    else:
        output_root = (
            input_bag.parent.parent
            if input_bag.parent.name == bag_name
            else input_bag.parent
        )
        output_bag = output_root / f"{bag_name}_bev"
    if options.detections_json:
        detections_json = _resolved(options.detections_json)
    else:
        detections_json = output_bag.parent / f"{output_bag.name}_detections.jsonl"
    detections_report = detections_json.with_name(
        f"{detections_json.name}.pipeline_report.json"
    )
    tracking_json_option = getattr(options, "tracking_json", None)
    if tracking_json_option:
        tracking_json = _resolved(tracking_json_option)
    else:
        tracking_json = (
            output_bag.parent
            / f"{output_bag.name}_tracking_results_python.json"
        )
    tracking_report = tracking_json.with_name(
        f"{tracking_json.name}.pipeline_report.json"
    )
    associations_option = getattr(options, "tracking_associations", None)
    if associations_option:
        tracking_associations = _resolved(associations_option)
    else:
        tracking_associations = (
            output_bag.parent
            / f"{output_bag.name}_tracking_associations.json"
        )
    tracked_output_option = getattr(options, "tracked_output_bag", None)
    if tracked_output_option:
        tracked_output_bag = _resolved(tracked_output_option)
    else:
        tracked_output_bag = output_bag.with_name(f"{output_bag.name}_tracked")
    tracker_script = discover_tracker_script(
        getattr(options, "tracker_script", None), sample_root
    )
    if options.triton_log:
        triton_log = _resolved(options.triton_log)
    else:
        triton_log = output_bag.parent / f"{bag_name}_triton_pipeline.log"
    return PipelinePaths(
        input_bag=input_bag,
        bag_name=bag_name,
        sample_root=sample_root,
        dataset_root=dataset_root.resolve(),
        output_bag=output_bag.resolve(),
        detections_json=detections_json.resolve(),
        detections_report=detections_report.resolve(),
        tracking_json=tracking_json.resolve(),
        tracking_associations=tracking_associations.resolve(),
        tracking_report=tracking_report.resolve(),
        tracked_output_bag=tracked_output_bag.resolve(),
        tracker_script=tracker_script,
        triton_log=triton_log.resolve(),
    )


def _load_json(path: Path) -> Dict[str, object]:
    try:
        with path.open("r", encoding="utf-8") as stream:
            value = json.load(stream)
    except (json.JSONDecodeError, OSError) as error:
        raise ValueError(f"could not read completion report {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"completion report is not a JSON object: {path}")
    return value


def _association_options(
    options: argparse.Namespace,
) -> Tuple[bool, str]:
    return (
        bool(getattr(options, "use_sensor_associations", False)),
        str(getattr(options, "association_topic", DEFAULT_ASSOCIATION_TOPIC)),
    )


def _conversion_mode(
    report: Dict[str, object],
    report_path: Path,
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    synchronization = report.get("synchronization")
    if synchronization is None:
        synchronization = {}
    if not isinstance(synchronization, dict):
        raise ValueError(
            f"conversion report has no synchronization object: {report_path}"
        )
    values = []
    for key in ("selection_mode", "source_read_order", "association_topic"):
        candidates = [
            value
            for value in (report.get(key), synchronization.get(key))
            if value is not None
        ]
        if any(not isinstance(value, str) for value in candidates):
            raise ValueError(
                f"conversion report {key} is not a string: {report_path}"
            )
        if len(set(candidates)) > 1:
            raise ValueError(
                f"conversion report has conflicting {key} values: {report_path}"
            )
        values.append(candidates[0] if candidates else None)
    selection_mode, source_read_order, association_topic = values
    for name, value in (
        ("selection_mode", selection_mode),
        ("source_read_order", source_read_order),
        ("association_topic", association_topic),
    ):
        if value is not None and not isinstance(value, str):
            raise ValueError(
                f"conversion report {name} is not a string: {report_path}"
            )
    return selection_mode, source_read_order, association_topic


def _validate_conversion_mode(
    report: Dict[str, object],
    report_path: Path,
    use_sensor_associations: bool,
    association_topic: str,
) -> str:
    selection_mode, source_read_order, reported_topic = _conversion_mode(
        report, report_path
    )
    if use_sensor_associations:
        if selection_mode != ASSOCIATION_SELECTION_MODE:
            raise ValueError(
                "dataset was created without the requested sensor associations: "
                f"{report_path}"
            )
        if source_read_order != FILE_READ_ORDER:
            raise ValueError(
                f"association dataset does not use physical file order: {report_path}"
            )
        if reported_topic != association_topic:
            raise ValueError(
                "association dataset names a different association topic: "
                f"{report_path}"
            )
        return FILE_READ_ORDER

    if selection_mode == ASSOCIATION_SELECTION_MODE:
        raise ValueError(
            "dataset was created with sensor associations but this run disabled "
            f"them: {report_path}"
        )
    if selection_mode not in (None, LEGACY_SELECTION_MODE):
        raise ValueError(
            f"dataset has an unsupported selection mode: {report_path}"
        )
    if source_read_order not in (None, LEGACY_READ_ORDER):
        raise ValueError(
            f"legacy dataset has an incompatible source read order: {report_path}"
        )
    if reported_topic is not None:
        raise ValueError(
            f"legacy dataset unexpectedly names an association topic: {report_path}"
        )
    return LEGACY_READ_ORDER


def completed_dataset(
    paths: PipelinePaths,
    use_sensor_associations: bool = False,
    association_topic: str = DEFAULT_ASSOCIATION_TOPIC,
) -> bool:
    """Return true only for a complete dataset made from the requested bag."""
    if not paths.dataset_root.exists():
        return False
    report_path = paths.dataset_root / "conversion_report.json"
    calibration_path = paths.dataset_root / "bevfusion_calibration.json"
    if not report_path.is_file() or not calibration_path.is_file():
        raise ValueError(
            f"incomplete dataset already exists; move it aside: {paths.dataset_root}"
        )
    report = _load_json(report_path)
    if report.get("status") != "complete":
        raise ValueError(f"dataset report is not complete: {report_path}")
    if _resolved(report.get("input_bag", "")) != paths.input_bag:
        raise ValueError(f"dataset was created from a different bag: {report_path}")
    _validate_conversion_mode(
        report,
        report_path,
        use_sensor_associations,
        association_topic,
    )
    return True


def completed_output_bag(
    paths: PipelinePaths,
    use_sensor_associations: bool = False,
    association_topic: str = DEFAULT_ASSOCIATION_TOPIC,
) -> bool:
    """Return true only for a complete annotation of the requested input."""
    if not paths.output_bag.exists():
        return False
    report_path = paths.output_bag / "bevfusion_annotation_report.json"
    metadata_path = paths.output_bag / "metadata.yaml"
    if not report_path.is_file() or not metadata_path.is_file():
        raise ValueError(
            f"incomplete output bag already exists; move it aside: {paths.output_bag}"
        )
    report = _load_json(report_path)
    conversion_report_path = paths.dataset_root / "conversion_report.json"
    if not conversion_report_path.is_file():
        raise ValueError(
            f"converted dataset has no completion report: {conversion_report_path}"
        )
    conversion_report = _load_json(conversion_report_path)
    source_read_order = _validate_conversion_mode(
        conversion_report,
        conversion_report_path,
        use_sensor_associations,
        association_topic,
    )
    expected = {
        "source_bag": paths.input_bag,
        "converted_dataset": paths.dataset_root,
        "output_bag": paths.output_bag,
    }
    if report.get("status") != "complete":
        raise ValueError(f"annotation report is not complete: {report_path}")
    for key, expected_path in expected.items():
        if _resolved(report.get(key, "")) != expected_path:
            raise ValueError(
                f"annotation report {key} does not match this run: {report_path}"
            )
    provenance_keys = (
        "conversion_report",
        "conversion_report_sha256",
        "source_read_order",
    )
    present = tuple(key in report for key in provenance_keys)
    if any(present) and not all(present):
        raise ValueError(
            f"annotation report has incomplete conversion provenance: {report_path}"
        )
    if all(present):
        if (
            _resolved(report["conversion_report"]) != conversion_report_path
            or report["conversion_report_sha256"]
            != _sha256(conversion_report_path)
            or report["source_read_order"] != source_read_order
        ):
            raise ValueError(
                f"annotation report is stale for this conversion: {report_path}"
            )
    elif use_sensor_associations:
        raise ValueError(
            "association-aware annotation report has no conversion provenance: "
            f"{report_path}"
        )
    if not any(paths.output_bag.glob("*.mcap")):
        raise ValueError(f"completed output bag has no MCAP file: {paths.output_bag}")
    return True


def _run(command: Sequence[str], cwd: Optional[Path] = None) -> None:
    printable = " ".join(command)
    print(f"+ {printable}", flush=True)
    subprocess.run(
        list(command),
        cwd=None if cwd is None else str(cwd),
        check=True,
    )


def _triton_ready(base_url: str) -> bool:
    for endpoint in ("/v2/health/ready", "/v2/models/bevfusion/ready"):
        try:
            with urlopen(base_url.rstrip("/") + endpoint, timeout=2.0) as response:
                if response.status != 200:
                    return False
        except (HTTPError, TimeoutError, URLError):
            return False
    return True


class ManagedTriton:
    """Own a temporary, non-interactive Triton Docker container."""

    def __init__(
        self,
        paths: PipelinePaths,
        image: str,
        base_url: str,
        startup_timeout_sec: float,
    ) -> None:
        self.paths = paths
        self.image = image
        self.base_url = base_url
        self.startup_timeout_sec = startup_timeout_sec
        self.container_name = f"bevfusion_pipeline_{os.getpid()}"
        self.process: Optional[subprocess.Popen[bytes]] = None
        self.log_stream = None

    def start(self) -> None:
        if self.base_url.rstrip("/") != DEFAULT_TRITON_URL:
            raise ValueError(
                "automatic Triton startup supports only http://127.0.0.1:8000"
            )
        engine = (
            self.paths.sample_root
            / "bevfusion/model_root/model/resnet50int8/build/camera.backbone.plan"
        )
        calibration = self.paths.dataset_root / "bevfusion_calibration.json"
        if not engine.is_file():
            raise ValueError(f"BEVFusion engine is missing: {engine}")
        if not calibration.is_file():
            raise ValueError(f"BEVFusion calibration is missing: {calibration}")
        print(f"Checking Docker image: {self.image}", flush=True)
        subprocess.run(
            ("docker", "image", "inspect", self.image),
            check=True,
            stdout=subprocess.DEVNULL,
        )

        python_root = self.paths.sample_root / "python"
        model_root = self.paths.sample_root / "bevfusion/model_root"
        target_model_root = f"{TARGET_WORKSPACE}/bevfusion/model_root"
        command = [
            "docker",
            "run",
            "--name",
            self.container_name,
            "--gpus",
            "all",
            "--rm",
            "--net=host",
            "--ipc=host",
            "--privileged",
            "-v",
            "/var/run/docker.sock:/var/run/docker.sock",
            "-v",
            f"{python_root}:{TARGET_WORKSPACE}/python",
            "-v",
            f"{model_root}:{target_model_root}",
            "-v",
            f"{calibration}:/tmp/bevfusion_calibration.json:ro",
            "-w",
            f"{TARGET_WORKSPACE}/python",
            "-e",
            (
                f"PYTHONPATH={TARGET_WORKSPACE}/python:"
                f"{TARGET_WORKSPACE}/bevfusion/Lidar_AI_Solution/"
                "CUDA-BEVFusion/build:"
            ),
            "-e",
            f"BEVFUSION_MODEL={target_model_root}/model/resnet50int8",
            "-e",
            "BEVFUSION_PRECISION=int8",
            "-e",
            "BEVFUSION_CALIBRATION=/tmp/bevfusion_calibration.json",
            self.image,
            "tritonserver",
            f"--model-repository={TARGET_WORKSPACE}/python/"
            "triton_lmm/triton_model_repo",
        ]
        self.paths.triton_log.parent.mkdir(parents=True, exist_ok=True)
        self.log_stream = self.paths.triton_log.open("wb")
        print(
            f"Starting managed Triton container; log: {self.paths.triton_log}",
            flush=True,
        )
        try:
            self.process = subprocess.Popen(
                command,
                cwd=str(self.paths.sample_root),
                stdin=subprocess.DEVNULL,
                stdout=self.log_stream,
                stderr=subprocess.STDOUT,
            )
            deadline = time.monotonic() + self.startup_timeout_sec
            while time.monotonic() < deadline:
                if self.process.poll() is not None:
                    raise RuntimeError(
                        f"Triton exited with code {self.process.returncode}; "
                        f"inspect {self.paths.triton_log}"
                    )
                if _triton_ready(self.base_url):
                    print("Triton BEVFusion is ready", flush=True)
                    return
                time.sleep(2.0)
            raise RuntimeError(
                f"Triton did not become ready within "
                f"{self.startup_timeout_sec:g}s; inspect {self.paths.triton_log}"
            )
        except BaseException:
            self.stop()
            raise

    def stop(self) -> None:
        if self.process is None:
            if self.log_stream is not None:
                self.log_stream.close()
                self.log_stream = None
            return
        print("Stopping managed Triton container", flush=True)
        subprocess.run(
            ("docker", "stop", "--time", "15", self.container_name),
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            self.process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            self.process.wait(timeout=10)
        if self.log_stream is not None:
            self.log_stream.close()
            self.log_stream = None
        self.process = None

    def __enter__(self) -> "ManagedTriton":
        self.start()
        return self

    def __exit__(self, *_args: object) -> None:
        self.stop()


def validate_jsonl(path: Path) -> Tuple[int, int]:
    """Validate the exact detection schema and return frame/box counts."""
    frames = 0
    detections = 0
    try:
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                record = json.loads(line)
                if tuple(record) != EXPECTED_RECORD_KEYS:
                    raise ValueError(f"{path}:{line_number} has unexpected record keys")
                if record["timestamp"] != line_number - 1:
                    raise ValueError(f"{path}:{line_number} has a non-sequential timestamp")
                if record["ground_truth"] != []:
                    raise ValueError(f"{path}:{line_number} ground_truth is not empty")
                for detection in record["detections"]:
                    if tuple(detection) != EXPECTED_DETECTION_KEYS:
                        raise ValueError(
                            f"{path}:{line_number} has unexpected detection keys"
                        )
                    numbers = (
                        detection["center_x"],
                        detection["center_y"],
                        detection["length"],
                        detection["width"],
                        detection["yaw_rad"],
                        detection["speed_mps"],
                    )
                    if not all(math.isfinite(float(value)) for value in numbers):
                        raise ValueError(
                            f"{path}:{line_number} contains non-finite geometry"
                        )
                    if not detection["length"] >= detection["width"] > 0.0:
                        raise ValueError(
                            f"{path}:{line_number} has invalid rectangle dimensions"
                        )
                    detections += 1
                frames += 1
    except (json.JSONDecodeError, OSError, TypeError) as error:
        raise ValueError(f"could not validate {path}: {error}") from error
    if frames == 0:
        raise ValueError(f"detection JSONL is empty: {path}")
    return frames, detections


def validate_tracking_json(path: Path) -> Tuple[int, int, int]:
    """Validate MATLAB-compatible tracking JSON and return summary counts."""
    track_frames: Dict[str, list[int]] = {}
    track_properties: Dict[str, Tuple[str, bool]] = {}
    try:
        with path.open("r", encoding="utf-8") as stream:
            results = json.load(stream)
        if tuple(results) != EXPECTED_TRACKING_KEYS:
            raise ValueError(f"{path} has unexpected top-level tracking keys")
        metadata = results["metadata"]
        if tuple(metadata) != EXPECTED_TRACKING_METADATA_KEYS:
            raise ValueError(f"{path} has unexpected tracking metadata keys")
        expected_metadata = {
            "schema_version": "1.0",
            "format": "BEV multi-object tracking",
            "coordinate_system": "BEV Cartesian",
            "sample_period_s": 0.1,
        }
        for key, expected in expected_metadata.items():
            if metadata[key] != expected:
                raise ValueError(f"{path} has invalid tracking metadata: {key}")
        output_frames = results["frames"]
        if not isinstance(output_frames, list) or not output_frames:
            raise ValueError(f"tracking JSON has no frames: {path}")
        if metadata["number_of_frames"] != len(output_frames):
            raise ValueError(f"{path} has inconsistent frame metadata")

        records = 0
        for position, frame in enumerate(output_frames, 1):
            if tuple(frame) != EXPECTED_TRACKING_FRAME_KEYS:
                raise ValueError(f"{path}:frame {position} has unexpected keys")
            if frame["frame_index"] != position:
                raise ValueError(f"{path}:frame {position} has an invalid index")
            timestamp = frame["timestamp"]
            if timestamp != position - 1:
                raise ValueError(
                    f"{path}:frame {position} has a non-sequential timestamp"
                )
            objects = frame["objects"]
            if not isinstance(objects, list):
                raise ValueError(f"{path}:frame {position} objects is not an array")
            frame_ids = []
            for tracked_object in objects:
                if tuple(tracked_object) != EXPECTED_TRACK_KEYS:
                    raise ValueError(
                        f"{path}:frame {position} has unexpected object keys"
                    )
                track_id = tracked_object["track_id"]
                if (
                    not isinstance(track_id, str)
                    or TRACK_ID_PATTERN.fullmatch(track_id) is None
                ):
                    raise ValueError(
                        f"{path}:frame {position} has an invalid track ID"
                    )
                if track_id in frame_ids:
                    raise ValueError(
                        f"{path}:frame {position} repeats track ID {track_id}"
                    )
                frame_ids.append(track_id)
                static_value = tracked_object["is_static"]
                if not isinstance(static_value, bool):
                    raise ValueError(
                        f"{path}:frame {position} has a non-Boolean static state"
                    )
                translation = tracked_object["translation"]
                size = tracked_object["size"]
                velocity = tracked_object["velocity"]
                if not all(
                    isinstance(vector, list) and len(vector) == 2
                    for vector in (translation, size, velocity)
                ):
                    raise ValueError(
                        f"{path}:frame {position} has an invalid two-vector"
                    )
                numbers = (
                    *translation,
                    *size,
                    tracked_object["yaw_rad"],
                    *velocity,
                    tracked_object["speed_mps"],
                    tracked_object["angular_velocity_radps"],
                )
                if not all(math.isfinite(float(value)) for value in numbers):
                    raise ValueError(
                        f"{path}:frame {position} contains non-finite tracking data"
                    )
                if size[0] <= 0.0 or size[1] <= 0.0:
                    raise ValueError(
                        f"{path}:frame {position} has invalid track dimensions"
                    )
                if not math.isclose(
                    float(tracked_object["speed_mps"]),
                    math.hypot(float(velocity[0]), float(velocity[1])),
                    rel_tol=0.0,
                    abs_tol=1e-9,
                ):
                    raise ValueError(
                        f"{path}:frame {position} has inconsistent track speed"
                    )
                properties = (
                    str(tracked_object["class"]),
                    static_value,
                )
                if (
                    track_id in track_properties
                    and track_properties[track_id] != properties
                ):
                    raise ValueError(
                        f"{path}:frame {position} changes properties for {track_id}"
                    )
                track_properties[track_id] = properties
                track_frames.setdefault(track_id, []).append(position)
                records += 1
            if frame_ids != sorted(frame_ids):
                raise ValueError(
                    f"{path}:frame {position} track IDs are not ordered"
                )
    except (json.JSONDecodeError, OSError, TypeError) as error:
        raise ValueError(f"could not validate {path}: {error}") from error
    if metadata["number_of_tracks"] != len(track_frames):
        raise ValueError(f"{path} has inconsistent track metadata")
    for track_id, indices in track_frames.items():
        expected = list(range(indices[0], indices[-1] + 1))
        if indices != expected and not track_properties[track_id][1]:
            raise ValueError(
                f"{path} has a non-contiguous dynamic track: {track_id}"
            )
    return len(output_frames), len(track_frames), records


def validate_tracking_associations(
    path: Path,
    tracking_path: Path,
    detections_path: Path,
) -> Tuple[int, int, int]:
    """Validate the private tracker-to-detector provenance sidecar."""
    detection_sizes = []
    with detections_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                detection_sizes.append(len(json.loads(line)["detections"]))
    try:
        associations = _load_json(path)
        tracking = _load_json(tracking_path)
        if tuple(associations) != EXPECTED_ASSOCIATION_KEYS:
            raise ValueError(f"{path} has unexpected top-level association keys")
        metadata = associations["metadata"]
        if tuple(metadata) != EXPECTED_ASSOCIATION_METADATA_KEYS:
            raise ValueError(f"{path} has unexpected association metadata keys")
        frames = associations["frames"]
        tracking_frames = tracking["frames"]
        if (
            metadata["schema_version"] != "1.0"
            or metadata["number_of_frames"] != len(frames)
            or len(frames) != len(tracking_frames)
            or len(frames) != len(detection_sizes)
            or metadata["number_of_tracks"]
            != tracking["metadata"]["number_of_tracks"]
        ):
            raise ValueError(f"{path} has inconsistent association metadata")
        if _resolved(metadata["input_detections"]) != detections_path:
            raise ValueError(f"{path} names a different detection JSONL")
        if metadata["input_detections_sha256"] != _sha256(detections_path):
            raise ValueError(f"{path} has a stale detection JSONL hash")

        direct_claims = set()
        tracks_with_direct = set()
        direct_count = 0
        interpolated_count = 0
        for frame_index, (frame, tracking_frame) in enumerate(
            zip(frames, tracking_frames)
        ):
            if tuple(frame) != EXPECTED_ASSOCIATION_FRAME_KEYS:
                raise ValueError(
                    f"{path}:frame {frame_index + 1} has unexpected keys"
                )
            if frame["frame_index"] != frame_index + 1:
                raise ValueError(
                    f"{path}:frame {frame_index + 1} has an invalid index"
                )
            objects = frame["objects"]
            tracking_objects = tracking_frame["objects"]
            if len(objects) != len(tracking_objects):
                raise ValueError(
                    f"{path}:frame {frame_index + 1} does not align with tracking"
                )
            for association, tracked_object in zip(objects, tracking_objects):
                if tuple(association) != EXPECTED_ASSOCIATION_OBJECT_KEYS:
                    raise ValueError(
                        f"{path}:frame {frame_index + 1} has unexpected object keys"
                    )
                if association["track_id"] != tracked_object["track_id"]:
                    raise ValueError(
                        f"{path}:frame {frame_index + 1} changes track ordering"
                    )
                source_frame = association["source_frame_index"]
                source_detection = association["source_detection_index"]
                direct = association["direct"]
                if type(source_frame) is not int or not 0 <= source_frame < len(frames):
                    raise ValueError(
                        f"{path}:frame {frame_index + 1} has an invalid source frame"
                    )
                if (
                    type(source_detection) is not int
                    or not 0 <= source_detection < detection_sizes[source_frame]
                ):
                    raise ValueError(
                        f"{path}:frame {frame_index + 1} has an invalid source detection"
                    )
                if type(direct) is not bool or direct != (
                    source_frame == frame_index
                ):
                    raise ValueError(
                        f"{path}:frame {frame_index + 1} has an invalid direct flag"
                    )
                if direct:
                    claim = (source_frame, source_detection)
                    if claim in direct_claims:
                        raise ValueError(
                            f"{path}: two tracks claim detector box {claim}"
                        )
                    direct_claims.add(claim)
                    tracks_with_direct.add(association["track_id"])
                    direct_count += 1
                else:
                    interpolated_count += 1
        all_tracks = {
            tracked_object["track_id"]
            for frame in tracking_frames
            for tracked_object in frame["objects"]
        }
        if tracks_with_direct != all_tracks:
            raise ValueError(f"{path} contains a track with no direct 3D source")
        if (
            metadata["direct_associations"] != direct_count
            or metadata["interpolated_track_rows"] != interpolated_count
        ):
            raise ValueError(f"{path} has incorrect association counts")
        return len(frames), direct_count, interpolated_count
    except (json.JSONDecodeError, KeyError, OSError, TypeError) as error:
        raise ValueError(f"could not validate {path}: {error}") from error


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tracker_sha256(script: Path) -> str:
    """Hash the tracker entry point and every imported project Python file."""
    digest = hashlib.sha256()
    files = sorted(script.parent.rglob("*.py"))
    if not files:
        files = [script]
    for path in files:
        digest.update(str(path.relative_to(script.parent)).encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


def _detection_filter_provenance() -> Dict[str, object]:
    implementation = Path(detection_overlap_filter.__file__).resolve()
    return {
        **detection_overlap_filter.filter_definition(),
        "implementation_sha256": _sha256(implementation),
    }


def _ego_filter_provenance() -> Dict[str, object]:
    implementation = Path(detection_ego_filter.__file__).resolve()
    return {
        **detection_ego_filter.filter_definition(),
        "implementation_sha256": _sha256(implementation),
    }


def _tracking_writer_provenance() -> Dict[str, object]:
    from bevfusion_full_pipeline import tracking_bag_writer

    implementation = Path(tracking_bag_writer.__file__).resolve()
    return {
        "version": tracking_bag_writer.TRACKING_GEOMETRY_VERSION,
        "algorithm": tracking_bag_writer.TRACKING_GEOMETRY_ALGORITHM,
        "implementation_sha256": _sha256(implementation),
    }


def completed_detections(paths: PipelinePaths) -> bool:
    """Return true only for detections exported from the current annotated bag."""
    if (
        not paths.detections_json.is_file()
        or not paths.detections_report.is_file()
    ):
        return False
    annotation_report = paths.output_bag / "bevfusion_annotation_report.json"
    if not annotation_report.is_file():
        return False
    try:
        report = _load_json(paths.detections_report)
        expected = {
            "output_bag": str(paths.output_bag),
            "annotation_report": str(annotation_report),
            "annotation_report_sha256": _sha256(annotation_report),
            "detections_json": str(paths.detections_json),
            "detections_sha256": _sha256(paths.detections_json),
        }
        if report.get("status") != "complete":
            return False
        if any(report.get(key) != value for key, value in expected.items()):
            return False
        ego_filter_report = report.get("ego_detection_filter")
        overlap_filter_report = report.get("pedestrian_vehicle_overlap_filter")
        if not isinstance(ego_filter_report, dict) or not isinstance(
            overlap_filter_report, dict
        ):
            return False
        expected_ego_filter = _ego_filter_provenance()
        expected_overlap_filter = _detection_filter_provenance()
        if any(
            ego_filter_report.get(key) != value
            for key, value in expected_ego_filter.items()
        ) or any(
            overlap_filter_report.get(key) != value
            for key, value in expected_overlap_filter.items()
        ):
            return False
        counts = validate_jsonl(paths.detections_json)
        report_counts_match = counts == (
            report.get("frames"),
            report.get("detection_rectangles"),
        )
        filter_counts_match = (
            ego_filter_report.get("frames") == counts[0]
            and overlap_filter_report.get("frames") == counts[0]
            and type(ego_filter_report.get("input_detection_rectangles")) is int
            and type(ego_filter_report.get("removed_ego_detections")) is int
            and type(ego_filter_report.get("output_detection_rectangles")) is int
            and ego_filter_report.get("input_detection_rectangles")
            - ego_filter_report.get("removed_ego_detections")
            == ego_filter_report.get("output_detection_rectangles")
            and type(overlap_filter_report.get("input_detection_rectangles"))
            is int
            and ego_filter_report.get("output_detection_rectangles")
            == overlap_filter_report.get("input_detection_rectangles")
            and type(overlap_filter_report.get("removed_pedestrians")) is int
            and type(overlap_filter_report.get("output_detection_rectangles"))
            is int
            and overlap_filter_report.get("input_detection_rectangles")
            - overlap_filter_report.get("removed_pedestrians")
            == counts[1]
            and overlap_filter_report.get("output_detection_rectangles")
            == counts[1]
            and type(ego_filter_report.get("frames_with_removals")) is int
            and 0
            <= ego_filter_report.get("frames_with_removals")
            <= counts[0]
            and type(overlap_filter_report.get("frames_with_removals")) is int
            and 0
            <= overlap_filter_report.get("frames_with_removals")
            <= counts[0]
        )
        return report_counts_match and filter_counts_match
    except (FileNotFoundError, ValueError):
        return False


def completed_tracking(paths: PipelinePaths) -> bool:
    """Return true only for tracking generated from the current detection file."""
    if (
        not paths.tracking_json.is_file()
        or not paths.tracking_associations.is_file()
        or not paths.tracking_report.is_file()
    ):
        return False
    try:
        report = _load_json(paths.tracking_report)
        expected = {
            "input_detections": str(paths.detections_json),
            "input_sha256": _sha256(paths.detections_json),
            "tracking_json": str(paths.tracking_json),
            "tracking_sha256": _sha256(paths.tracking_json),
            "tracking_associations": str(paths.tracking_associations),
            "tracking_associations_sha256": _sha256(
                paths.tracking_associations
            ),
            "tracker_script": str(paths.tracker_script),
            "tracker_sha256": _tracker_sha256(paths.tracker_script),
        }
        if report.get("status") != "complete":
            return False
        if any(report.get(key) != value for key, value in expected.items()):
            return False
        counts = validate_tracking_json(paths.tracking_json)
        association_counts = validate_tracking_associations(
            paths.tracking_associations,
            paths.tracking_json,
            paths.detections_json,
        )
        return counts == (
            report.get("frames"),
            report.get("tracks"),
            report.get("tracking_records"),
        ) and association_counts == (
            report.get("frames"),
            report.get("direct_associations"),
            report.get("interpolated_track_rows"),
        )
    except (FileNotFoundError, ValueError):
        return False


def completed_tracked_output_bag(
    paths: PipelinePaths,
    use_sensor_associations: bool = False,
    association_topic: str = DEFAULT_ASSOCIATION_TOPIC,
) -> bool:
    """Return true only for a verified 3D-track append of the current artifacts."""
    if not paths.tracked_output_bag.exists():
        return False
    report_path = (
        paths.tracked_output_bag / "tracking_annotation_report.json"
    )
    metadata_path = paths.tracked_output_bag / "metadata.yaml"
    if not report_path.is_file() or not metadata_path.is_file():
        raise ValueError(
            "incomplete tracked output bag already exists; move it aside: "
            f"{paths.tracked_output_bag}"
        )
    if not completed_output_bag(
        paths,
        use_sensor_associations,
        association_topic,
    ):
        raise ValueError(
            f"tracked bag source annotation is unavailable: {paths.output_bag}"
        )
    annotation_report_path = paths.output_bag / "bevfusion_annotation_report.json"
    annotation_report = _load_json(annotation_report_path)
    annotation_provenance_keys = (
        "conversion_report",
        "conversion_report_sha256",
        "source_read_order",
    )
    annotation_has_provenance = all(
        key in annotation_report for key in annotation_provenance_keys
    )
    source_read_order = annotation_report.get(
        "source_read_order", LEGACY_READ_ORDER
    )
    report = _load_json(report_path)
    expected = {
        "source_bag": str(paths.output_bag),
        "output_bag": str(paths.tracked_output_bag),
        "detections_json": str(paths.detections_json),
        "detections_sha256": _sha256(paths.detections_json),
        "tracking_json": str(paths.tracking_json),
        "tracking_sha256": _sha256(paths.tracking_json),
        "associations_json": str(paths.tracking_associations),
        "associations_sha256": _sha256(paths.tracking_associations),
    }
    if report.get("status") != "complete":
        raise ValueError(f"tracked bag report is not complete: {report_path}")
    provenance_keys = (
        "source_annotation_report",
        "source_annotation_report_sha256",
        "source_read_order",
    )
    present = tuple(key in report for key in provenance_keys)
    if any(present) and not all(present):
        raise ValueError(
            f"tracked bag report has incomplete source provenance: {report_path}"
        )
    if all(present):
        if (
            _resolved(report["source_annotation_report"])
            != annotation_report_path
            or report["source_annotation_report_sha256"]
            != _sha256(annotation_report_path)
            or report["source_read_order"] != source_read_order
        ):
            return False
    elif use_sensor_associations:
        raise ValueError(
            "association-aware tracked bag has no annotation provenance: "
            f"{report_path}"
        )
    elif annotation_has_provenance:
        return False
    verification = report.get("verification", {})
    copy = report.get("copy", {})
    source_count = copy.get("source_message_count") if isinstance(copy, dict) else None
    tracking_count = (
        copy.get("tracking_message_count") if isinstance(copy, dict) else None
    )
    output_count = copy.get("output_message_count") if isinstance(copy, dict) else None
    if (
        not isinstance(verification, dict)
        or not verification.get("verified")
        or not verification.get(
            "all_source_records_byte_identical_and_in_order"
        )
        or (
            all(present)
            and verification.get("source_read_order") != source_read_order
        )
        or not all(
            type(value) is int
            for value in (source_count, tracking_count, output_count)
        )
        or output_count != source_count + tracking_count
    ):
        raise ValueError(f"tracked bag verification is invalid: {report_path}")
    if not any(paths.tracked_output_bag.glob("*.mcap")):
        raise ValueError(
            f"completed tracked output has no MCAP: {paths.tracked_output_bag}"
        )
    tracking_geometry = report.get("tracking_geometry")
    if not isinstance(tracking_geometry, dict) or any(
        tracking_geometry.get(key) != value
        for key, value in _tracking_writer_provenance().items()
    ):
        return False
    tracking_frames, track_count, tracking_records = validate_tracking_json(
        paths.tracking_json
    )
    _, direct_count, interpolated_count = validate_tracking_associations(
        paths.tracking_associations,
        paths.tracking_json,
        paths.detections_json,
    )
    counts_match = (
        report.get("frame_count") == tracking_frames
        and report.get("track_count") == track_count
        and report.get("tracking_record_count") == tracking_records
        and report.get("direct_3d_associations") == direct_count
        and report.get("interpolated_3d_rows") == interpolated_count
        and tracking_count == tracking_frames
        and direct_count + interpolated_count == tracking_records
    )
    return (
        all(report.get(key) == value for key, value in expected.items())
        and counts_match
    )


def _convert(paths: PipelinePaths, options: argparse.Namespace) -> None:
    use_sensor_associations, association_topic = _association_options(options)
    command = [
        "ros2",
        "run",
        "bevfusion_bag_converter",
        "convert_bag",
        "--bag",
        str(paths.input_bag),
        "--sample-root",
        str(paths.sample_root),
        "--dataset",
        paths.dataset_root.name,
        "--front-camera",
        options.front_camera,
        "--rear-camera",
        options.rear_camera,
        "--sync-tolerance-ms",
        str(options.sync_tolerance_ms),
    ]
    if use_sensor_associations:
        command.extend(
            (
                "--use-sensor-associations",
                "--association-topic",
                association_topic,
            )
        )
    _run(command, cwd=paths.sample_root)
    if not completed_dataset(
        paths,
        use_sensor_associations,
        association_topic,
    ):
        raise RuntimeError("converter returned successfully without a complete dataset")


def _annotate(paths: PipelinePaths, options: argparse.Namespace) -> None:
    _run(
        (
            "ros2",
            "run",
            "bevfusion_bag_converter",
            "annotate_bag",
            "--bag",
            str(paths.input_bag),
            "--dataset-root",
            str(paths.dataset_root),
            "--output-bag",
            str(paths.output_bag),
            "--triton-url",
            options.triton_url,
        )
    )
    use_sensor_associations, association_topic = _association_options(options)
    if not completed_output_bag(
        paths,
        use_sensor_associations,
        association_topic,
    ):
        raise RuntimeError("annotator returned successfully without a complete output bag")


def _export(paths: PipelinePaths, force: bool) -> Tuple[int, int]:
    if not force and completed_detections(paths):
        print(f"[3/6] Reusing detection JSONL: {paths.detections_json}", flush=True)
        return validate_jsonl(paths.detections_json)

    replace_existing = paths.detections_json.exists()
    if replace_existing and not force:
        print(
            "[3/6] Existing detection JSONL is not proven to belong to the "
            "current annotated bag; exporting it again",
            flush=True,
        )
    else:
        print("[3/6] Exporting top-view detection rectangles", flush=True)
    command = [
        "ros2",
        "run",
        "bevfusion_bag_converter",
        "export_detections",
        "--bag",
        str(paths.output_bag),
        "--output",
        str(paths.detections_json),
    ]
    if force or replace_existing:
        command.append("--force")
    _run(command)
    ego_filter_stats = detection_ego_filter.filter_detection_file(
        paths.output_bag,
        paths.detections_json,
    )
    print(
        "[3/6] Removed "
        f"{ego_filter_stats.removed_ego_detections} BEV-origin ego detections "
        f"in {ego_filter_stats.frames_with_removals} frames",
        flush=True,
    )
    overlap_filter_stats = detection_overlap_filter.filter_detection_file(
        paths.detections_json
    )
    print(
        "[3/6] Removed "
        f"{overlap_filter_stats.removed_pedestrians} pedestrian detections "
        f"overlapping vehicles in "
        f"{overlap_filter_stats.frames_with_removals} frames",
        flush=True,
    )
    counts = validate_jsonl(paths.detections_json)
    if (
        counts
        != (
            ego_filter_stats.frames,
            overlap_filter_stats.output_detections,
        )
        or ego_filter_stats.output_detections
        != overlap_filter_stats.input_detections
    ):
        raise RuntimeError("detection filter counts failed JSONL validation")

    annotation_report = paths.output_bag / "bevfusion_annotation_report.json"
    if not annotation_report.is_file():
        raise RuntimeError(
            f"annotated bag has no completion report: {annotation_report}"
        )
    report = {
        "status": "complete",
        "output_bag": str(paths.output_bag),
        "annotation_report": str(annotation_report),
        "annotation_report_sha256": _sha256(annotation_report),
        "detections_json": str(paths.detections_json),
        "detections_sha256": _sha256(paths.detections_json),
        "frames": counts[0],
        "detection_rectangles": counts[1],
        "ego_detection_filter": {
            **ego_filter_stats.report(),
            "implementation_sha256": _ego_filter_provenance()[
                "implementation_sha256"
            ],
        },
        "pedestrian_vehicle_overlap_filter": {
            **overlap_filter_stats.report(),
            "implementation_sha256": _detection_filter_provenance()[
                "implementation_sha256"
            ],
        },
    }
    report_staging = paths.detections_report.with_name(
        f".{paths.detections_report.name}.tmp-{os.getpid()}"
    )
    try:
        report_staging.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        report_staging.replace(paths.detections_report)
    finally:
        if report_staging.exists():
            report_staging.unlink()
    return counts


def _track(
    paths: PipelinePaths,
    detection_frames: int,
    force: bool,
) -> Tuple[int, int, int]:
    if not force and completed_tracking(paths):
        print(f"[4/6] Reusing tracking JSON: {paths.tracking_json}", flush=True)
        return validate_tracking_json(paths.tracking_json)
    if not paths.tracker_script.is_file():
        raise ValueError(
            f"Python tracker entry point does not exist: {paths.tracker_script}; "
            "pass --tracker-script"
        )

    paths.tracking_json.parent.mkdir(parents=True, exist_ok=True)
    paths.tracking_associations.parent.mkdir(parents=True, exist_ok=True)
    staging = paths.tracking_json.with_name(
        f".{paths.tracking_json.name}.tmp-{os.getpid()}"
    )
    association_staging = paths.tracking_associations.with_name(
        f".{paths.tracking_associations.name}.tmp-{os.getpid()}"
    )
    report_staging = paths.tracking_report.with_name(
        f".{paths.tracking_report.name}.tmp-{os.getpid()}"
    )
    if staging.exists():
        staging.unlink()
    if association_staging.exists():
        association_staging.unlink()
    if report_staging.exists():
        report_staging.unlink()
    print("[4/6] Tracking exported BEVFusion rectangles", flush=True)
    try:
        _run(
            (
                sys.executable,
                str(paths.tracker_script),
                str(paths.detections_json),
                "--output",
                str(staging),
                "--association-output",
                str(association_staging),
            ),
            cwd=paths.tracker_script.parent,
        )
        counts = validate_tracking_json(staging)
        if counts[0] != detection_frames:
            raise RuntimeError(
                f"tracker returned {counts[0]} frames for "
                f"{detection_frames} detection frames"
            )
        association_counts = validate_tracking_associations(
            association_staging,
            staging,
            paths.detections_json,
        )
        if association_counts[0] != detection_frames:
            raise RuntimeError(
                f"tracker provenance returned {association_counts[0]} frames for "
                f"{detection_frames} detection frames"
            )
        staging.replace(paths.tracking_json)
        association_staging.replace(paths.tracking_associations)
        report = {
            "status": "complete",
            "input_detections": str(paths.detections_json),
            "input_sha256": _sha256(paths.detections_json),
            "tracking_json": str(paths.tracking_json),
            "tracking_sha256": _sha256(paths.tracking_json),
            "tracking_associations": str(paths.tracking_associations),
            "tracking_associations_sha256": _sha256(
                paths.tracking_associations
            ),
            "tracker_script": str(paths.tracker_script),
            "tracker_sha256": _tracker_sha256(paths.tracker_script),
            "frames": counts[0],
            "tracks": counts[1],
            "tracking_records": counts[2],
            "direct_associations": association_counts[1],
            "interpolated_track_rows": association_counts[2],
        }
        report_staging.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        report_staging.replace(paths.tracking_report)
        return counts
    finally:
        if staging.exists():
            staging.unlink()
        if association_staging.exists():
            association_staging.unlink()
        if report_staging.exists():
            report_staging.unlink()


def _append_3d_tracks(
    paths: PipelinePaths,
    use_sensor_associations: bool = False,
    association_topic: str = DEFAULT_ASSOCIATION_TOPIC,
) -> None:
    if completed_tracked_output_bag(
        paths,
        use_sensor_associations,
        association_topic,
    ):
        print(
            f"[5/6] Reusing verified tracked bag: {paths.tracked_output_bag}",
            flush=True,
        )
        return
    replace_existing = paths.tracked_output_bag.exists()
    if replace_existing:
        print(
            "[5/6] Rebuilding stale verified tracked bag with current tracks",
            flush=True,
        )
    else:
        print("[5/6] Lifting 2D tracks to 3D and appending them", flush=True)
    command = [
        "ros2",
        "run",
        "bevfusion_full_pipeline",
        "write_tracking_bag",
        "--bag",
        str(paths.output_bag),
        "--detections-json",
        str(paths.detections_json),
        "--tracking-json",
        str(paths.tracking_json),
        "--associations-json",
        str(paths.tracking_associations),
        "--output-bag",
        str(paths.tracked_output_bag),
    ]
    if replace_existing:
        command.append("--replace-existing")
    _run(command)
    if not completed_tracked_output_bag(
        paths,
        use_sensor_associations,
        association_topic,
    ):
        raise RuntimeError(
            "3D tracking writer returned without a verified output bag"
        )


def _view(paths: PipelinePaths, rate: float) -> None:
    if not os.environ.get("DISPLAY"):
        raise ValueError("--view requires DISPLAY to be set")
    prefix = subprocess.check_output(
        ("ros2", "pkg", "prefix", "bevfusion_full_pipeline"),
        text=True,
    ).strip()
    qos = Path(prefix) / (
        "share/bevfusion_full_pipeline/config/tracking_rviz_playback_qos.yaml"
    )
    rviz = Path(prefix) / (
        "share/bevfusion_full_pipeline/rviz/bevfusion_tracking.rviz"
    )
    playback = subprocess.Popen(
        (
            "ros2",
            "bag",
            "play",
            str(paths.tracked_output_bag),
            "--clock",
            "--rate",
            str(rate),
            "--qos-profile-overrides-path",
            str(qos),
        ),
        start_new_session=True,
    )
    try:
        time.sleep(2.0)
        _run(
            (
                "rviz2",
                "-d",
                str(rviz),
                "--ros-args",
                "-p",
                "use_sim_time:=true",
            )
        )
    finally:
        if playback.poll() is None:
            os.killpg(playback.pid, signal.SIGINT)
            playback.wait(timeout=15)


def run_pipeline(options: argparse.Namespace) -> PipelinePaths:
    paths = make_pipeline_paths(options)
    use_sensor_associations, association_topic = _association_options(options)
    print(f"Input bag:      {paths.input_bag}")
    print(f"Dataset:        {paths.dataset_root}")
    print(f"BEV bag:        {paths.output_bag}")
    print(f"Final bag:      {paths.tracked_output_bag}")
    print(f"Detection JSON: {paths.detections_json}", flush=True)
    print(f"Tracking JSON:  {paths.tracking_json}", flush=True)
    print(f"Associations:   {paths.tracking_associations}", flush=True)
    print(
        "Sensor groups:  "
        + (
            f"enabled ({association_topic})"
            if use_sensor_associations
            else "disabled (legacy zero-offset matching)"
        ),
        flush=True,
    )

    if completed_dataset(
        paths,
        use_sensor_associations,
        association_topic,
    ):
        print(f"[1/6] Reusing completed dataset: {paths.dataset_root}", flush=True)
    else:
        print("[1/6] Converting input bag", flush=True)
        _convert(paths, options)

    if completed_output_bag(
        paths,
        use_sensor_associations,
        association_topic,
    ):
        print(f"[2/6] Reusing completed BEV bag: {paths.output_bag}", flush=True)
    else:
        print("[2/6] Running BEVFusion annotation", flush=True)
        if _triton_ready(options.triton_url):
            print("Using the ready Triton BEVFusion server", flush=True)
            _annotate(paths, options)
        else:
            with ManagedTriton(
                paths,
                options.docker_image,
                options.triton_url,
                options.startup_timeout_sec,
            ):
                _annotate(paths, options)

    frame_count, detection_count = _export(paths, options.force_json)
    if options.compare_json:
        reference = _resolved(options.compare_json)
        if not reference.is_file():
            raise ValueError(f"--compare-json does not exist: {reference}")
        if not filecmp.cmp(paths.detections_json, reference, shallow=False):
            raise RuntimeError(
                f"JSONL files differ: {paths.detections_json} != {reference}"
            )
        print(f"Byte-identical to reference JSONL: {reference}", flush=True)

    tracking_frames, track_count, tracking_records = _track(
        paths,
        frame_count,
        options.force_tracking,
    )
    if tracking_frames != frame_count:
        raise RuntimeError("tracking frame count changed after validation")
    _append_3d_tracks(
        paths,
        use_sensor_associations,
        association_topic,
    )
    print(
        f"[6/6] Complete: {frame_count} frames, "
        f"{detection_count} detection rectangles, {track_count} tracks, "
        f"{tracking_records} tracking records; final bag: "
        f"{paths.tracked_output_bag}",
        flush=True,
    )
    if options.view:
        _view(paths, options.playback_rate)
    return paths


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert one FastLIO rosbag, run BEVFusion, track the top-view "
            "detections, lift the tracks to 3D, and create a lossless final bag."
        )
    )
    parser.add_argument("--bag", required=True, help="Input rosbag directory or .mcap")
    parser.add_argument("--sample-root", default=None)
    parser.add_argument("--dataset", default=None, help="Dataset name override")
    parser.add_argument("--output-bag", default=None)
    parser.add_argument("--detections-json", default=None)
    parser.add_argument("--tracking-json", default=None)
    parser.add_argument("--tracking-associations", default=None)
    parser.add_argument("--tracked-output-bag", default=None)
    parser.add_argument("--tracker-script", default=None)
    parser.add_argument("--front-camera", default="fsp_l")
    parser.add_argument("--rear-camera", default="rsp_l")
    parser.add_argument("--sync-tolerance-ms", type=float, default=50.0)
    parser.add_argument(
        "--use-sensor-associations",
        action="store_true",
        help=(
            "Select converter inputs from AssociationGroup records instead of "
            "legacy zero-offset matching"
        ),
    )
    parser.add_argument(
        "--association-topic",
        default=DEFAULT_ASSOCIATION_TOPIC,
        help=(
            "AssociationGroup topic used with --use-sensor-associations "
            f"(default: {DEFAULT_ASSOCIATION_TOPIC})"
        ),
    )
    parser.add_argument("--triton-url", default=DEFAULT_TRITON_URL)
    parser.add_argument("--docker-image", default=DEFAULT_IMAGE)
    parser.add_argument("--triton-log", default=None)
    parser.add_argument("--startup-timeout-sec", type=float, default=600.0)
    parser.add_argument(
        "--force-json",
        action="store_true",
        help="Replace and revalidate an existing detection JSONL",
    )
    parser.add_argument(
        "--compare-json",
        default=None,
        help="Fail unless the generated JSONL is byte-identical to this file",
    )
    parser.add_argument(
        "--force-tracking",
        action="store_true",
        help="Replace and revalidate the tracking JSON",
    )
    parser.add_argument(
        "--view",
        action="store_true",
        help="After completion, play the final bag and open the supplied RViz view",
    )
    parser.add_argument("--playback-rate", type=float, default=1.0)
    return parser


def main(args: Optional[Sequence[str]] = None) -> int:
    options = _build_parser().parse_args(args)
    try:
        if (
            not math.isfinite(options.sync_tolerance_ms)
            or options.sync_tolerance_ms < 0.0
        ):
            raise ValueError("--sync-tolerance-ms must be finite and non-negative")
        if options.use_sensor_associations and (
            not options.association_topic.startswith("/")
            or options.association_topic == "/"
        ):
            raise ValueError(
                "--association-topic must be a non-root absolute ROS topic"
            )
        if (
            not math.isfinite(options.startup_timeout_sec)
            or options.startup_timeout_sec <= 0.0
        ):
            raise ValueError("--startup-timeout-sec must be finite and positive")
        if (
            not math.isfinite(options.playback_rate)
            or options.playback_rate <= 0.0
        ):
            raise ValueError("--playback-rate must be finite and positive")
        run_pipeline(options)
        return 0
    except (
        FileNotFoundError,
        RuntimeError,
        subprocess.CalledProcessError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
