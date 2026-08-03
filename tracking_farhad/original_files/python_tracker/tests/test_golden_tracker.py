from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from tracking_farhad.cli import build_associations, read_jsonl, write_json
from tracking_farhad.tracker import track_frames


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRACKING_ROOT = PROJECT_ROOT.parent
INPUT = (
    TRACKING_ROOT
    / "input detections"
    / "2026_02_25-12_32_53_dean_village-st_andrew_sq_82_fastlio_bev_detections.jsonl"
)
MATLAB_RESULT = TRACKING_ROOT / "matlab_tracker" / "tracking_results.json"
INPUT_SHA256 = (
    "44229e369cc61570d25330d47ce87f979cb64c2b5fe4dbceaf4063c074af7782"
)


def _load(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _assert_equivalent(expected: object, actual: object) -> float:
    if isinstance(expected, dict):
        assert isinstance(actual, dict)
        assert list(actual) == list(expected)
        errors = [
            _assert_equivalent(expected[key], actual[key]) for key in expected
        ]
        return max(errors, default=0.0)
    if isinstance(expected, list):
        assert isinstance(actual, list)
        assert len(actual) == len(expected)
        errors = [
            _assert_equivalent(expected_item, actual_item)
            for expected_item, actual_item in zip(expected, actual)
        ]
        return max(errors, default=0.0)
    if (
        isinstance(expected, (int, float))
        and not isinstance(expected, bool)
        and isinstance(actual, (int, float))
        and not isinstance(actual, bool)
    ):
        error = abs(float(actual) - float(expected))
        assert math.isclose(
            float(actual),
            float(expected),
            rel_tol=0.0,
            abs_tol=1e-9,
        )
        return error
    assert actual == expected
    return 0.0


def test_python_tracker_matches_matlab_decisions(
    tmp_path: Path,
) -> None:
    assert hashlib.sha256(INPUT.read_bytes()).hexdigest() == INPUT_SHA256
    frames = read_jsonl(INPUT)
    tracks = track_frames(frames)
    output = tmp_path / "tracking_results_python.json"
    write_json(output, frames, tracks)

    expected = _load(MATLAB_RESULT)
    actual = _load(output)
    assert actual["metadata"]["number_of_frames"] == 246
    assert actual["metadata"]["number_of_tracks"] == len(tracks) == 294
    assert len(actual["frames"]) == 246
    assert sum(len(frame["objects"]) for frame in actual["frames"]) == 11_873
    maximum_float_error = _assert_equivalent(expected, actual)
    assert maximum_float_error < 1e-9

    associations = build_associations(frames, tracks, INPUT)
    assert associations["metadata"]["number_of_frames"] == 246
    assert associations["metadata"]["number_of_tracks"] == 294
    assert (
        associations["metadata"]["direct_associations"]
        + associations["metadata"]["interpolated_track_rows"]
        == 11_873
    )
    for tracking_frame, association_frame in zip(
        actual["frames"], associations["frames"]
    ):
        assert [item["track_id"] for item in tracking_frame["objects"]] == [
            item["track_id"] for item in association_frame["objects"]
        ]
