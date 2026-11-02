"""Track BEVFusion rectangles using the original MATLAB tracker semantics."""

from __future__ import annotations

from collections import Counter
from copy import copy
import ctypes
import math
from typing import Any, Iterable

import numpy as np
from scipy.optimize import linear_sum_assignment


Box = dict[str, Any]
Track = list[Box | None]
Tracks = list[Track]

DT = 0.1
EPS = np.finfo(float).eps
MAD_SCALE = float.fromhex("0x1.7b8bd1a975673p+0")

# MATLAB R2026b forms the degree-2 SG projection using LAPACK QR. These are
# the exact IEEE-754 Q matrices and convolution kernels for every effective
# window used by this tracker. Keeping the coefficients avoids BLAS-provider
# QR differences between MATLAB (MKL) and NumPy.
_SGOLAY_Q_BITS = {
    3: (
        0xBFE279A74590331C, 0xBFE279A74590331C, 0xBFE279A74590331C,
        0x3FE6A09E667F3BCD, 0x3C898F1ABFEC6011, 0xBFE6A09E667F3BCD,
        0x3FDA20BD700C2C3F, 0xBFEA20BD700C2C3E, 0x3FDA20BD700C2C3E,
    ),
    5: (
        0xBFDC9F25C5BFEDD8, 0xBFDC9F25C5BFEDD8, 0xBFDC9F25C5BFEDD8,
        0xBFDC9F25C5BFEDD8, 0xBFDC9F25C5BFEDD8, 0xBFE43D1362484910,
        0xBFD43D136248490E, 0xBC80A656F8BE1BF0, 0x3FD43D136248490E,
        0x3FE43D1362484910, 0x3FE11ACEE5602429, 0xBFD11ACEE560242D,
        0xBFE11ACEE5602429, 0xBFD11ACEE560242C, 0x3FE11ACEE560242B,
    ),
    7: (
        0xBFD83091E6A7F7E8, 0xBFD83091E6A7F7E7, 0xBFD83091E6A7F7E7,
        0xBFD83091E6A7F7E7, 0xBFD83091E6A7F7E7, 0xBFD83091E6A7F7E7,
        0xBFD83091E6A7F7E7, 0xBFE2246D6CFDF9ED, 0xBFD83091E6A7F7E6,
        0xBFC83091E6A7F7E7, 0x3C6F13BDB9AFB718, 0x3FC83091E6A7F7E9,
        0x3FD83091E6A7F7E6, 0x3FE2246D6CFDF9EC, 0x3FE1751A365D41A2,
        0xBC955527864FCC7E, 0xBFD4F2EC413CB528, 0xBFDBEE9056FB9C38,
        0xBFD4F2EC413CB52A, 0x3C6556C3CD819C10, 0x3FE1751A365D41A3,
    ),
    9: (
        0xBFD5555555555554, 0xBFD5555555555555, 0xBFD5555555555555,
        0xBFD5555555555555, 0xBFD5555555555555, 0xBFD5555555555555,
        0xBFD5555555555555, 0xBFD5555555555555, 0xBFD5555555555555,
        0xBFE08654A2D4F6D9, 0xBFD8C97EF43F7248, 0xBFD08654A2D4F6DA,
        0xBFC08654A2D4F6D9, 0x3C80000000000000, 0x3FC08654A2D4F6DB,
        0x3FD08654A2D4F6DA, 0x3FD8C97EF43F7248, 0x3FE08654A2D4F6DA,
        0x3FE104A3098A7FE4, 0x3FC104A3098A7FE4, 0xBFC37303789E4904,
        0xBFD4AA33B0282D94, 0xBFD84FC456C5DB44, 0xBFD4AA33B0282D94,
        0xBFC37303789E4904, 0x3FC104A3098A7FE4, 0x3FE104A3098A7FE4,
    ),
}
_SGOLAY_H_BITS = {
    3: (0x0000000000000000, 0x3FF0000000000000, 0xBC90000000000000),
    5: (
        0xBFB5F15F15F15F14, 0x3FD5F15F15F15F16, 0x3FDF15F15F15F15C,
        0x3FD5F15F15F15F16, 0xBFB5F15F15F15F20,
    ),
    7: (
        0xBFB861861861860E, 0x3FC2492492492494, 0x3FD2492492492492,
        0x3FD5555555555555, 0x3FD2492492492492, 0x3FC2492492492493,
        0xBFB8618618618614,
    ),
    9: (
        0xBFB745D1745D1749, 0x3FAF07C1F07C1F05, 0x3FC59C427E567109,
        0x3FCDEC0D4C77B034, 0x3FD058A8734162A1, 0x3FCDEC0D4C77B034,
        0x3FC59C427E56710A, 0x3FAF07C1F07C1F09, 0xBFB745D1745D1745,
    ),
}

_LIBM = ctypes.CDLL("libm.so.6")
_FMA = _LIBM.fma
_FMA.argtypes = (ctypes.c_double, ctypes.c_double, ctypes.c_double)
_FMA.restype = ctypes.c_double


def _bits_as_floats(bits: tuple[int, ...]) -> np.ndarray:
    return np.asarray(bits, dtype=np.uint64).view(np.float64)


def _fma_dot_reverse(first: np.ndarray, second: np.ndarray) -> float:
    """Match the reverse FMA accumulation used by MATLAB's short convolution."""
    total = 0.0
    for index in range(len(first) - 1, -1, -1):
        total = _FMA(float(first[index]), float(second[index]), total)
    return total


def _dot_reverse(first: np.ndarray, second: np.ndarray) -> float:
    """Match MATLAB conv's scalar reverse accumulation."""
    total = 0.0
    for index in range(len(first) - 1, -1, -1):
        total += float(first[index]) * float(second[index])
    return total


def class_group(name: str) -> int:
    """Return the MATLAB tracker's pedestrian/vehicle/cycle class group."""
    value = name.lower()
    if "ped" in value:
        return 1
    if any(
        token in value
        for token in ("bicycle", "bycycle", "bike", "motorcycle", "motorbike")
    ):
        return 3
    return 2


def box_corners(box: Box) -> np.ndarray:
    """Equivalent of boxcorners.m, including its canonical corner rotation."""
    length = float(box["length"])
    width = float(box["width"])
    yaw = float(box["yaw_rad"])
    rotation = np.asarray(
        ((math.cos(yaw), -math.sin(yaw)), (math.sin(yaw), math.cos(yaw)))
    )
    points = np.asarray(
        (
            (-length / 2.0, width / 2.0),
            (length / 2.0, width / 2.0),
            (length / 2.0, -width / 2.0),
            (-length / 2.0, -width / 2.0),
        )
    )
    points = points @ rotation.T + np.asarray(
        (float(box["center_x"]), float(box["center_y"]))
    )
    first = int(np.argmin(points[:, 0] - points[:, 1]))
    return np.roll(points, -first, axis=0)


def track_cost(first: Box, second: Box, group: int) -> float:
    if group == 1:
        return math.hypot(
            float(first["center_x"]) - float(second["center_x"]),
            float(first["center_y"]) - float(second["center_y"]),
        )
    return float(np.linalg.norm(box_corners(first) - box_corners(second)))


def _match_pairs(cost: np.ndarray, unassigned_cost: float) -> list[tuple[int, int]]:
    """Equivalent optimization objective to MATLAB matchpairs(C,cost)."""
    rows, columns = cost.shape
    if rows == 0 or columns == 0 or not np.isfinite(cost).any():
        return []

    # The augmented assignment represents every unmatched row and column
    # explicitly. The lower-right block lets unused dummy assignments pair at
    # zero cost.
    size = rows + columns
    augmented = np.full((size, size), np.inf, dtype=float)
    augmented[:rows, :columns] = cost
    augmented[np.arange(rows), columns + np.arange(rows)] = unassigned_cost
    augmented[rows + np.arange(columns), np.arange(columns)] = unassigned_cost
    augmented[rows:, columns:] = 0.0
    row_indices, column_indices = linear_sum_assignment(augmented)
    pairs = [
        (int(row), int(column))
        for row, column in zip(row_indices, column_indices)
        if row < rows and column < columns and np.isfinite(cost[row, column])
    ]
    pairs.sort()
    return pairs


def update_tracks(
    tracks: Tracks,
    detections: Iterable[Box],
    frame_index: int,
    missed_thresholds: tuple[int, int, int],
    assignment_thresholds: tuple[float, float, float],
) -> None:
    clean_detections: list[Box] = []
    for detection_index, detection in enumerate(detections):
        box = {
            key: value
            for key, value in detection.items()
            if key not in {"object_id", "route_name"}
        }
        # Private provenance survives every MATLAB-equivalent dict copy and is
        # intentionally omitted from the public tracking JSON.  It lets the
        # 3D bag writer recover the exact detector cuboid used by an observed
        # track row, while identifying rows synthesized across detection gaps.
        box["_source_frame_index"] = frame_index
        box["_source_detection_index"] = detection_index
        clean_detections.append(box)
    if not clean_detections:
        return

    groups = [class_group(str(box["object_class"])) for box in clean_detections]
    duplicate_threshold = 0.5

    for group in (1, 2, 3):
        detection_indices = [
            index for index, value in enumerate(groups) if value == group
        ]
        if not detection_indices:
            continue

        track_indices: list[int] = []
        latest_indices: list[int] = []
        for track_index, track in enumerate(tracks):
            latest = next(
                (
                    index
                    for index in range(frame_index - 1, -1, -1)
                    if track[index] is not None
                ),
                None,
            )
            if (
                latest is not None
                and class_group(str(track[latest]["object_class"])) == group
                and frame_index - latest - 1 <= missed_thresholds[group - 1]
            ):
                track_indices.append(track_index)
                latest_indices.append(latest)

        costs = np.full(
            (len(track_indices), len(detection_indices)), np.inf, dtype=float
        )
        for row, (track_index, latest) in enumerate(
            zip(track_indices, latest_indices)
        ):
            for column, detection_index in enumerate(detection_indices):
                costs[row, column] = track_cost(
                    tracks[track_index][latest],
                    clean_detections[detection_index],
                    group,
                )
        costs[costs > assignment_thresholds[group - 1]] = np.inf

        if costs.size and np.isfinite(costs).any():
            unassigned_cost = (
                sum(costs.shape) + 1
            ) * (float(np.max(costs[np.isfinite(costs)])) + 1.0)
            pairs = _match_pairs(costs, unassigned_cost)
        else:
            pairs = []

        for row, column in pairs:
            tracks[track_indices[row]][frame_index] = copy(
                clean_detections[detection_indices[column]]
            )

        matched_columns = {column for _, column in pairs}
        for column, detection_index in enumerate(detection_indices):
            if column in matched_columns:
                continue
            box = clean_detections[detection_index]
            duplicate = any(
                track_cost(
                    clean_detections[detection_indices[matched_column]],
                    box,
                    group,
                )
                < duplicate_threshold
                for _, matched_column in pairs
            )
            if not duplicate:
                track = [None] * len(tracks[0])
                track[frame_index] = copy(box)
                tracks.append(track)


def _matlab_window_bounds(index: int, count: int, window: int) -> tuple[int, int]:
    before = window // 2
    after = (window - 1) // 2
    return max(0, index - before), min(count, index + after + 1)


def _median_outliers(values: np.ndarray) -> np.ndarray:
    median = np.median(values)
    deviation = np.median(np.abs(values - median))
    scaled_deviation = MAD_SCALE * deviation
    return np.abs(values - median) > 3.0 * scaled_deviation


def _matlab_mean(values: np.ndarray) -> float:
    """Match MATLAB's AVX2 four-lane reduction for a double column vector."""
    lanes = [0.0, 0.0, 0.0, 0.0]
    for index, value in enumerate(np.asarray(values, dtype=float)):
        lane = index & 3
        lanes[lane] += float(value)
    return (((lanes[0] + lanes[1]) + lanes[2]) + lanes[3]) / len(values)


def _moving_median_outliers(values: np.ndarray, window: int) -> np.ndarray:
    result = np.zeros(values.shape, dtype=bool)
    for row in range(values.shape[0]):
        start, stop = _matlab_window_bounds(row, values.shape[0], window)
        local = values[start:stop]
        median = np.median(local, axis=0)
        deviation = np.median(np.abs(local - median), axis=0)
        scaled_deviation = MAD_SCALE * deviation
        result[row] = np.abs(values[row] - median) > 3.0 * scaled_deviation
    return result


def _fill_outliers_pchip(values: np.ndarray, window: int) -> np.ndarray:
    result = np.asarray(values, dtype=float).copy()
    outliers = _moving_median_outliers(result, window)
    samples = np.arange(result.shape[0], dtype=float)
    for column in range(result.shape[1]):
        bad = outliers[:, column]
        if not np.any(bad):
            continue
        good = ~bad
        if np.count_nonzero(good) >= 2:
            result[bad, column] = _matlab_pchip_column(
                samples[good], result[good, column], samples[bad]
            )
        elif np.any(good):
            result[bad, column] = result[good, column][0]
    return result


def _fill_outliers_linear(values: np.ndarray, window: int) -> np.ndarray:
    """Match ``filloutliers(..., 'linear', 'movmedian', window)``."""
    result = np.asarray(values, dtype=float).copy()
    outliers = _moving_median_outliers(result, window)
    samples = np.arange(result.shape[0], dtype=float)
    for column in range(result.shape[1]):
        bad = outliers[:, column]
        if not np.any(bad):
            continue
        good = ~bad
        if np.count_nonzero(good) >= 2:
            result[bad, column] = np.interp(
                samples[bad], samples[good], result[good, column]
            )
        elif np.any(good):
            result[bad, column] = result[good, column][0]
    return result


def _linear_interpolate(
    sample_indices: np.ndarray, values: np.ndarray, targets: np.ndarray
) -> np.ndarray:
    """Linearly interpolate columns at queries inside the source range."""
    source = np.asarray(values, dtype=float)
    vector = source.ndim == 1
    matrix = source.reshape((-1, 1)) if vector else source
    result = np.empty((len(targets), matrix.shape[1]), dtype=float)
    for column in range(matrix.shape[1]):
        result[:, column] = np.interp(
            targets, sample_indices, matrix[:, column]
        )
    return result[:, 0] if vector else result


def _moving_median(values: np.ndarray, window: int) -> np.ndarray:
    """Equivalent of ``smoothdata(..., 'movmedian', window)``."""
    source = np.asarray(values, dtype=float)
    result = np.empty_like(source)
    for row in range(len(source)):
        start, stop = _matlab_window_bounds(row, len(source), window)
        result[row] = np.median(source[start:stop], axis=0)
    return result


def _matlab_round_positive(value: float) -> int:
    """MATLAB rounds a positive half-integer away from zero."""
    return int(math.floor(value + 0.5))


def _percentile_75(values: np.ndarray) -> float:
    """MATLAB ``prctile(values, 75)`` (its historical type-5 method)."""
    ordered = np.sort(np.asarray(values, dtype=float))
    if len(ordered) == 1:
        return float(ordered[0])
    rank = 0.75 * len(ordered) + 0.5
    if rank <= 1.0:
        return float(ordered[0])
    if rank >= len(ordered):
        return float(ordered[-1])
    lower = int(math.floor(rank)) - 1
    fraction = rank - math.floor(rank)
    return float(
        ordered[lower]
        + fraction * (ordered[lower + 1] - ordered[lower])
    )


def _moving_sum_shrink(values: np.ndarray, radius: int) -> np.ndarray:
    """Match ``movsum(x, [radius radius], 'Endpoints', 'shrink')``."""
    source = np.asarray(values, dtype=float)
    cumulative = np.concatenate(([0.0], np.cumsum(source)))
    result = np.empty(len(source), dtype=float)
    for index in range(len(source)):
        first = max(0, index - radius)
        last = min(len(source), index + radius + 1)
        result[index] = cumulative[last] - cumulative[first]
    return result


def _matlab_sign(value: float) -> float:
    if value > 0.0:
        return 1.0
    if value < 0.0:
        return -1.0
    return 0.0


def _matlab_pchip_column(
    sample_indices: np.ndarray, values: np.ndarray, targets: np.ndarray
) -> np.ndarray:
    """Evaluate MATLAB pchip.m/pwch.m operation-for-operation."""
    x = np.asarray(sample_indices, dtype=float)
    y = np.asarray(values, dtype=float)
    query = np.asarray(targets, dtype=float)
    count = len(x)
    intervals = np.diff(x)
    divided = np.diff(y) / intervals
    slopes = np.zeros(count, dtype=float)
    if count == 2:
        slopes[:] = divided[0]
    else:
        for index in range(1, count - 1):
            if (
                _matlab_sign(float(divided[index - 1]))
                * _matlab_sign(float(divided[index]))
                > 0.0
            ):
                weight_1 = 2.0 * intervals[index] + intervals[index - 1]
                weight_2 = intervals[index] + 2.0 * intervals[index - 1]
                slopes[index] = (weight_1 + weight_2) / (
                    weight_1 / divided[index - 1]
                    + weight_2 / divided[index]
                )
        slopes[0] = (
            (2.0 * intervals[0] + intervals[1]) * divided[0]
            - intervals[0] * divided[1]
        ) / (intervals[0] + intervals[1])
        if _matlab_sign(float(slopes[0])) != _matlab_sign(float(divided[0])):
            slopes[0] = 0.0
        elif (
            _matlab_sign(float(divided[0]))
            != _matlab_sign(float(divided[1]))
            and abs(slopes[0]) > abs(3.0 * divided[0])
        ):
            slopes[0] = 3.0 * divided[0]

        slopes[-1] = (
            (2.0 * intervals[-1] + intervals[-2]) * divided[-1]
            - intervals[-1] * divided[-2]
        ) / (intervals[-1] + intervals[-2])
        if _matlab_sign(float(slopes[-1])) != _matlab_sign(float(divided[-1])):
            slopes[-1] = 0.0
        elif (
            _matlab_sign(float(divided[-1]))
            != _matlab_sign(float(divided[-2]))
            and abs(slopes[-1]) > abs(3.0 * divided[-1])
        ):
            slopes[-1] = 3.0 * divided[-1]

    result = np.empty(len(query), dtype=float)
    interval_indices = np.searchsorted(x[1:], query, side="right")
    interval_indices = np.minimum(interval_indices, count - 2)
    for output_index, interval_index_value in enumerate(interval_indices):
        interval_index = int(interval_index_value)
        width = intervals[interval_index]
        dzz = (
            divided[interval_index] - slopes[interval_index]
        ) / width
        dzd = (
            slopes[interval_index + 1] - divided[interval_index]
        ) / width
        cubic = (dzd - dzz) / width
        quadratic = 2.0 * dzz - dzd
        offset = query[output_index] - x[interval_index]
        value = cubic
        value = offset * value + quadratic
        value = offset * value + slopes[interval_index]
        value = offset * value + y[interval_index]
        result[output_index] = value
    return result


def _pchip_interpolate(
    sample_indices: np.ndarray, values: np.ndarray, targets: np.ndarray
) -> np.ndarray:
    if len(sample_indices) == 1:
        return np.repeat(values[:1], len(targets), axis=0)
    source = np.asarray(values, dtype=float)
    if source.ndim == 1:
        return _matlab_pchip_column(sample_indices, source, targets)
    result = np.empty((len(targets), source.shape[1]), dtype=float)
    for column in range(source.shape[1]):
        result[:, column] = _matlab_pchip_column(
            sample_indices, source[:, column], targets
        )
    return result


def _sgolay(values: np.ndarray, window: int) -> np.ndarray:
    if window < 3:
        return values
    # MATLAB smoothdata(..., "sgolay", window) dispatches to its uniform
    # local-regression implementation. Reproduce that implementation: form
    # the degree-2 orthogonal projection, convolve the interior, then project
    # the shortened endpoint windows.
    source = np.asarray(values, dtype=float)
    vector = source.ndim == 1
    matrix = source.reshape((-1, 1)) if vector else source.copy()
    window = min(int(window), matrix.shape[0])
    orthogonal = _bits_as_floats(_SGOLAY_Q_BITS[window]).reshape(
        (window, 3), order="F"
    )
    kernel = _bits_as_floats(_SGOLAY_H_BITS[window])
    result = np.empty_like(matrix)
    for column in range(matrix.shape[1]):
        for row in range(matrix.shape[0]):
            first = max(0, row - window // 2)
            last = min(matrix.shape[0], row + window // 2 + 1)
            kernel_first = window // 2 - (row - first)
            kernel_last = kernel_first + (last - first)
            dot = _dot_reverse if vector else _fma_dot_reverse
            result[row, column] = dot(
                matrix[first:last, column], kernel[kernel_first:kernel_last][::-1]
            )
    endpoint_count = window // 2
    front = matrix[:window, :]
    back = matrix[-1 : -window - 1 : -1, :]
    endpoint_projection = orthogonal[:endpoint_count, :]
    result[:endpoint_count, :] = endpoint_projection @ (orthogonal.T @ front)
    result[-1 : -endpoint_count - 1 : -1, :] = endpoint_projection @ (
        orthogonal.T @ back
    )
    return result[:, 0] if vector else result


def _nearest_sources(sample_indices: np.ndarray, targets: np.ndarray) -> np.ndarray:
    distances = np.abs(targets[:, None] - sample_indices[None, :])
    # MATLAB's nearest interpolation selects the later point at an exact tie.
    reversed_argmin = np.argmin(distances[:, ::-1], axis=1)
    return len(sample_indices) - 1 - reversed_argmin


def _wrap_angle(values: np.ndarray | float) -> np.ndarray | float:
    return (values + math.pi) % (2.0 * math.pi) - math.pi


def _gradient(values: np.ndarray) -> np.ndarray:
    source = np.asarray(values, dtype=float)
    if len(source) < 2:
        return np.zeros_like(source)
    sample_points = DT * np.arange(1, len(source) + 1, dtype=float)
    result = np.empty_like(source)
    result[0] = (source[1] - source[0]) / (
        sample_points[1] - sample_points[0]
    )
    result[-1] = (source[-1] - source[-2]) / (
        sample_points[-1] - sample_points[-2]
    )
    if len(source) > 2:
        result[1:-1] = (source[2:] - source[:-2]) / (
            sample_points[2:] - sample_points[:-2]
        )
    return result


def _effective_smoothing_window(requested: int, count: int) -> int:
    return min(
        2 * ((requested - 1) // 2) + 1,
        2 * ((count - 1) // 2) + 1,
    )


def _position_noise_level(
    clean_position: np.ndarray,
    observed_indices: np.ndarray,
    timeline: np.ndarray,
    fitted_position: np.ndarray,
) -> float:
    if len(observed_indices) <= 1:
        return 0.0
    fitted_at_observations = _linear_interpolate(
        timeline.astype(float),
        fitted_position,
        observed_indices.astype(float),
    )
    residual = clean_position - fitted_at_observations
    residual_median = np.median(residual, axis=0)
    residual_mad = 1.4826 * np.median(
        np.abs(residual - residual_median), axis=0
    )
    noise = math.hypot(float(residual_mad[0]), float(residual_mad[1]))
    return noise if math.isfinite(noise) else 0.0


def _classify_dynamic_track(
    x: np.ndarray,
    y: np.ndarray,
    observed_indices: np.ndarray,
    group: int,
    smoothing_window: int,
    pedestrian_movement_threshold: float,
) -> tuple[bool, float]:
    """Port the noise-aware static/dynamic decision in track_correction.m."""
    clean_position = np.column_stack((x, y)).astype(float)
    observation_count = len(observed_indices)
    observation_window = min(smoothing_window, observation_count)
    observation_window = 2 * ((observation_window - 1) // 2) + 1
    if observation_window >= 3:
        clean_position = _fill_outliers_linear(
            clean_position, observation_window
        )

    timeline = np.arange(
        observed_indices[0], observed_indices[-1] + 1, dtype=int
    )
    if observation_count == 1:
        motion_position = np.repeat(
            clean_position, len(timeline), axis=0
        )
    else:
        motion_position = _linear_interpolate(
            observed_indices.astype(float),
            clean_position,
            timeline.astype(float),
        )
    motion_window = _effective_smoothing_window(
        smoothing_window, len(timeline)
    )
    if motion_window >= 3:
        motion_position = _sgolay(motion_position, motion_window)

    noise_level = _position_noise_level(
        clean_position,
        observed_indices,
        timeline,
        motion_position,
    )
    motion_count = len(motion_position)
    if motion_count < 2:
        return False, noise_level

    desired_lag = max(1, _matlab_round_positive(1.0 / DT))
    lag_frames = min(desired_lag, motion_count - 1)
    lag_time = lag_frames * DT
    displacement_vectors = (
        motion_position[lag_frames:] - motion_position[:-lag_frames]
    )
    lag_displacement = np.hypot(
        displacement_vectors[:, 0], displacement_vectors[:, 1]
    )
    lag_speed = lag_displacement / lag_time

    minimum_lag_displacement = (
        max(pedestrian_movement_threshold, 0.20),
        0.50,
        0.35,
    )
    lag_threshold = max(
        minimum_lag_displacement[group - 1], 3.5 * noise_level
    )
    moving_long = lag_displacement > lag_threshold
    moving_fraction = float(np.mean(moving_long))
    robust_lag_speed = _percentile_75(lag_speed)
    if np.any(moving_long):
        moving_vectors = displacement_vectors[moving_long]
        moving_distances = lag_displacement[moving_long]
        vector_sum = np.sum(moving_vectors, axis=0)
        direction_consistency = math.hypot(
            float(vector_sum[0]), float(vector_sum[1])
        ) / max(float(np.sum(moving_distances)), EPS)
    else:
        direction_consistency = 0.0

    edge_count = max(
        1,
        min(
            _matlab_round_positive(0.15 * motion_count),
            desired_lag,
        ),
    )
    start_position = np.median(motion_position[:edge_count], axis=0)
    end_position = np.median(motion_position[-edge_count:], axis=0)
    net_displacement = math.hypot(
        float(end_position[0] - start_position[0]),
        float(end_position[1] - start_position[1]),
    )
    track_duration = max(
        float(timeline[-1] - timeline[0]) * DT,
        DT,
    )
    net_speed = net_displacement / track_duration

    minimum_net_displacement = (
        max(2.0 * pedestrian_movement_threshold, 0.45),
        1.00,
        0.65,
    )
    net_threshold = max(
        minimum_net_displacement[group - 1], 4.0 * noise_level
    )
    minimum_net_speed = (0.08, 0.15, 0.10)
    minimum_moving_fraction = (0.25, 0.15, 0.20)
    minimum_robust_speed = (0.20, 0.50, 0.35)
    minimum_direction_consistency = (0.30, 0.40, 0.35)

    clear_net_motion = (
        net_displacement > net_threshold
        and net_speed > minimum_net_speed[group - 1]
    )
    sustained_motion = (
        moving_fraction >= minimum_moving_fraction[group - 1]
        and robust_lag_speed >= minimum_robust_speed[group - 1]
        and (
            direction_consistency
            >= minimum_direction_consistency[group - 1]
            or moving_fraction >= 0.60
        )
    )
    return clear_net_motion or sustained_motion, noise_level


def _noise_aware_yaw(
    values: np.ndarray,
    group: int,
    smoothing_window: int,
    noise_level: float,
    yaw_freeze_speed: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Return MATLAB's speed-gated path yaw and its reliability mask."""
    count = len(values)
    reliable = np.zeros(count, dtype=bool)
    if count < 2:
        return values[:, 4].copy(), reliable

    path = values[:, :2]
    if smoothing_window >= 3:
        path = _sgolay(path, smoothing_window)

    direction_seconds = (0.60, 1.20, 0.80)
    span = max(
        2,
        _matlab_round_positive(direction_seconds[group - 1] / DT),
    )
    span = min(span, count - 1)
    rows = np.arange(count, dtype=int)
    left = rows - span // 2
    right = left + span
    before = left < 0
    left[before] = 0
    right[before] = span
    after = right >= count
    right[after] = count - 1
    left[after] = count - 1 - span

    direction = path[right] - path[left]
    displacement = np.hypot(direction[:, 0], direction[:, 1])
    direction_time = span * DT
    speed = displacement / direction_time
    freeze_speed = yaw_freeze_speed[group - 1]
    strong_displacement = max(
        freeze_speed * direction_time, 4.0 * noise_level
    )
    weak_displacement = max(
        0.70 * freeze_speed * direction_time, 3.0 * noise_level
    )
    strong = (speed > freeze_speed) & (
        displacement > strong_displacement
    )
    weak = (speed > 0.70 * freeze_speed) & (
        displacement > weak_displacement
    )

    support_seconds = (0.30, 0.50, 0.40)
    minimum_support = max(
        2,
        _matlab_round_positive(support_seconds[group - 1] / DT),
    )
    support = _moving_sum_shrink(strong, minimum_support - 1)
    confirmed = strong & (support >= minimum_support)

    active = False
    for index in range(count):
        if active:
            if weak[index]:
                reliable[index] = True
            else:
                active = False
        elif confirmed[index]:
            active = True
            reliable[index] = True

    if not np.any(reliable):
        return values[:, 4].copy(), reliable

    path_yaw = np.unwrap(np.arctan2(direction[:, 1], direction[:, 0]))
    median_window = min(5, 2 * ((count - 1) // 2) + 1)
    if median_window >= 3:
        path_yaw = _moving_median(path_yaw, median_window)

    yaw = np.empty(count, dtype=float)
    first_reliable = int(np.flatnonzero(reliable)[0])
    yaw[: first_reliable + 1] = path_yaw[first_reliable]
    for index in range(first_reliable + 1, count):
        if reliable[index]:
            difference = (
                path_yaw[index] - yaw[index - 1] + math.pi
            ) % (2.0 * math.pi) - math.pi
            yaw[index] = yaw[index - 1] + difference
        else:
            yaw[index] = yaw[index - 1]
    return yaw, reliable


def _track_indices(track: Track) -> np.ndarray:
    return np.asarray(
        [index for index, box in enumerate(track) if box is not None], dtype=int
    )


def track_correction(
    tracks: Tracks,
    smoothing_window: int,
    minimum_track_length: int,
    pedestrian_movement_threshold: float,
    yaw_freeze_speed: tuple[float, float, float],
) -> Tracks:
    tracks = [
        track
        for track in tracks
        if sum(box is not None for box in track) >= minimum_track_length
    ]

    for track in tracks:
        indices = _track_indices(track)
        boxes = [track[index] for index in indices]
        x = np.asarray([box["center_x"] for box in boxes], dtype=float)
        y = np.asarray([box["center_y"] for box in boxes], dtype=float)
        group_counts = Counter(
            class_group(str(box["object_class"])) for box in boxes
        )
        max_count = max(group_counts.values())
        group = min(
            value for value, count in group_counts.items() if count == max_count
        )
        dynamic, noise_level = _classify_dynamic_track(
            x,
            y,
            indices,
            group,
            smoothing_window,
            pedestrian_movement_threshold,
        )
        targets = np.arange(indices[0], indices[-1] + 1, dtype=int)
        sources = _nearest_sources(indices, targets)

        if not dynamic:
            values = np.column_stack(
                (
                    x,
                    y,
                    [box["length"] for box in boxes],
                    [box["width"] for box in boxes],
                )
            ).astype(float)
            robust_values = []
            for column in range(values.shape[1]):
                keep = ~_median_outliers(values[:, column])
                robust_values.append(_matlab_mean(values[keep, column]))
            angles = np.asarray([box["yaw_rad"] for box in boxes], dtype=float)
            sin_values = np.sin(2.0 * angles)
            cos_values = np.cos(2.0 * angles)
            sin_keep = ~_median_outliers(sin_values)
            cos_keep = ~_median_outliers(cos_values)
            yaw = 0.5 * math.atan2(
                _matlab_mean(sin_values[sin_keep]),
                _matlab_mean(cos_values[cos_keep]),
            )
            for target_offset, target in enumerate(targets):
                box = copy(boxes[int(sources[target_offset])])
                box["center_x"], box["center_y"] = robust_values[:2]
                box["length"], box["width"] = robust_values[2:]
                box["yaw_rad"] = yaw
                box["is_static"] = 1
                box["speed_mps"] = 0.0
                box["v"] = 0.0
                box["omega"] = 0.0
                track[int(target)] = box
            continue

        unwrapped_yaw = np.unwrap(
            2.0 * np.asarray([box["yaw_rad"] for box in boxes], dtype=float)
        ) / 2.0
        values = np.column_stack(
            (
                x,
                y,
                [box["length"] for box in boxes],
                [box["width"] for box in boxes],
                unwrapped_yaw,
            )
        ).astype(float)
        if len(indices) > 2:
            values = _fill_outliers_pchip(
                values, min(smoothing_window, len(indices))
            )
        values = _pchip_interpolate(indices, values, targets)
        window = _effective_smoothing_window(
            smoothing_window, len(targets)
        )
        if window >= 3:
            values = _sgolay(values, window)

        yaw, reliable_yaw = _noise_aware_yaw(
            values,
            group,
            window,
            noise_level,
            yaw_freeze_speed,
        )
        velocity_x = _gradient(values[:, 0])
        velocity_y = _gradient(values[:, 1])
        velocity = velocity_x * np.cos(yaw) + velocity_y * np.sin(yaw)
        omega = _gradient(yaw)
        if window >= 3:
            velocity = _sgolay(velocity, window)
            omega = _sgolay(omega, window)
        if np.any(reliable_yaw):
            omega[~reliable_yaw] = 0.0
        values[:, 2:4] = np.maximum(values[:, 2:4], EPS)

        for target_offset, target in enumerate(targets):
            box = copy(boxes[int(sources[target_offset])])
            box["center_x"] = float(values[target_offset, 0])
            box["center_y"] = float(values[target_offset, 1])
            box["length"] = float(values[target_offset, 2])
            box["width"] = float(values[target_offset, 3])
            box["yaw_rad"] = float(_wrap_angle(yaw[target_offset]))
            box["is_static"] = 0
            box["v"] = float(velocity[target_offset])
            box["omega"] = float(omega[target_offset])
            box["speed_mps"] = abs(float(velocity[target_offset]))
            track[int(target)] = box
    return tracks


def _signed_polygon_area(points: np.ndarray) -> float:
    return 0.5 * float(
        np.sum(
            points[:, 0] * np.roll(points[:, 1], -1)
            - points[:, 1] * np.roll(points[:, 0], -1)
        )
    )


def _line_intersection(
    first: np.ndarray,
    second: np.ndarray,
    clip_first: np.ndarray,
    clip_second: np.ndarray,
) -> np.ndarray:
    direction = second - first
    clip_direction = clip_second - clip_first
    denominator = (
        direction[0] * clip_direction[1]
        - direction[1] * clip_direction[0]
    )
    if abs(denominator) <= np.finfo(float).tiny:
        return second.copy()
    offset = clip_first - first
    amount = (
        offset[0] * clip_direction[1] - offset[1] * clip_direction[0]
    ) / denominator
    return first + amount * direction


def _intersection_area(first: np.ndarray, second: np.ndarray) -> float:
    subject = [point.copy() for point in first]
    orientation = 1.0 if _signed_polygon_area(second) >= 0.0 else -1.0
    for clip_index in range(len(second)):
        if not subject:
            return 0.0
        clip_first = second[clip_index]
        clip_second = second[(clip_index + 1) % len(second)]
        incoming = subject
        subject = []
        previous = incoming[-1]

        def inside(point: np.ndarray) -> bool:
            edge = clip_second - clip_first
            relative = point - clip_first
            cross = edge[0] * relative[1] - edge[1] * relative[0]
            return orientation * cross >= -1e-12

        previous_inside = inside(previous)
        for current in incoming:
            current_inside = inside(current)
            if current_inside:
                if not previous_inside:
                    subject.append(
                        _line_intersection(
                            previous, current, clip_first, clip_second
                        )
                    )
                subject.append(current)
            elif previous_inside:
                subject.append(
                    _line_intersection(previous, current, clip_first, clip_second)
                )
            previous = current
            previous_inside = current_inside
    if len(subject) < 3:
        return 0.0
    return abs(_signed_polygon_area(np.asarray(subject)))


def _static_track_indices(tracks: Tracks) -> list[int]:
    result = []
    for track_index, track in enumerate(tracks):
        indices = _track_indices(track)
        if len(indices) and track[int(indices[0])]["is_static"]:
            result.append(track_index)
    return result


def _axial_orientation_difference(first: float, second: float) -> float:
    return 0.5 * abs(
        math.atan2(
            math.sin(2.0 * (first - second)),
            math.cos(2.0 * (first - second)),
        )
    )


def _merge_static_tracks(first: Track, second: Track) -> Track:
    first_indices = _track_indices(first)
    second_indices = _track_indices(second)
    boxes = [first[int(index)] for index in first_indices] + [
        second[int(index)] for index in second_indices
    ]
    if len(first_indices) >= len(second_indices):
        merged = copy(first[int(first_indices[0])])
    else:
        merged = copy(second[int(second_indices[0])])

    for field in ("center_x", "center_y", "length", "width"):
        merged[field] = _matlab_mean(
            np.asarray([box[field] for box in boxes], dtype=float)
        )
    angles = np.asarray([box["yaw_rad"] for box in boxes], dtype=float)
    merged["yaw_rad"] = 0.5 * math.atan2(
        _matlab_mean(np.sin(2.0 * angles)),
        _matlab_mean(np.cos(2.0 * angles)),
    )

    class_order: list[str] = []
    class_counts: Counter[str] = Counter()
    class_spelling: dict[str, str] = {}
    for box in boxes:
        class_name = str(box["object_class"])
        lowered = class_name.lower()
        if lowered not in class_counts:
            class_order.append(lowered)
            class_spelling[lowered] = class_name
        class_counts[lowered] += 1
    maximum = max(class_counts.values())
    selected = next(
        value for value in class_order if class_counts[value] == maximum
    )
    merged["object_class"] = class_spelling[selected]
    merged["is_static"] = 1
    merged["speed_mps"] = 0.0
    merged["v"] = 0.0
    merged["omega"] = 0.0

    result: Track = [None] * len(first)
    for frame in np.union1d(first_indices, second_indices):
        frame_index = int(frame)
        candidates = [
            box
            for box in (first[frame_index], second[frame_index])
            if box is not None
        ]
        # Unknown private fields do not exist in MATLAB. Retain the best
        # same-frame detector provenance while applying MATLAB's identical
        # merged public state to every occupied cell.
        source = next(
            (
                box
                for box in candidates
                if int(box.get("_source_frame_index", -1)) == frame_index
            ),
            candidates[0],
        )
        output = copy(source)
        for field in (
            "center_x",
            "center_y",
            "length",
            "width",
            "yaw_rad",
            "object_class",
            "is_static",
            "speed_mps",
            "v",
            "omega",
        ):
            output[field] = merged[field]
        result[frame_index] = output
    return result


def clear_static_overlap(
    tracks: Tracks,
    threshold: float = 0.5,
    position_threshold: float = 0.5,
    orientation_threshold: float = math.pi / 6.0,
) -> Tracks:
    """Merge compatible static tracks, then resolve all overlap conflicts."""
    while True:
        static_indices = _static_track_indices(tracks)
        best = math.inf
        pair: tuple[int, int] | None = None
        for position, first_index in enumerate(static_indices[:-1]):
            first_track = tracks[first_index]
            first_frames = _track_indices(first_track)
            first = first_track[int(first_frames[0])]
            first_polygon = box_corners(first)
            first_area = abs(_signed_polygon_area(first_polygon))
            for second_index in static_indices[position + 1 :]:
                second_track = tracks[second_index]
                second_frames = _track_indices(second_track)
                second = second_track[int(second_frames[0])]
                second_polygon = box_corners(second)
                second_area = abs(_signed_polygon_area(second_polygon))
                overlap = _intersection_area(
                    first_polygon, second_polygon
                ) / min(first_area, second_area)
                position_delta = math.hypot(
                    float(first["center_x"]) - float(second["center_x"]),
                    float(first["center_y"]) - float(second["center_y"]),
                )
                orientation_delta = _axial_orientation_difference(
                    float(first["yaw_rad"]), float(second["yaw_rad"])
                )
                if (
                    overlap >= threshold
                    and class_group(str(first["object_class"]))
                    == class_group(str(second["object_class"]))
                    and position_delta <= position_threshold
                    and orientation_delta <= orientation_threshold
                ):
                    cost = (
                        position_delta / max(position_threshold, EPS)
                        + orientation_delta / max(orientation_threshold, EPS)
                    )
                    if cost < best:
                        best = cost
                        pair = (first_index, second_index)
        if pair is None:
            break
        first_index, second_index = pair
        tracks[first_index] = _merge_static_tracks(
            tracks[first_index], tracks[second_index]
        )
        del tracks[second_index]

    static_indices = _static_track_indices(tracks)
    count = len(static_indices)
    polygons = []
    areas = np.zeros(count, dtype=float)
    lengths = np.zeros(count, dtype=int)
    groups = np.zeros(count, dtype=int)
    for position, track_index in enumerate(static_indices):
        track = tracks[track_index]
        indices = _track_indices(track)
        box = track[int(indices[0])]
        polygon = box_corners(box)
        polygons.append(polygon)
        areas[position] = abs(_signed_polygon_area(polygon))
        lengths[position] = len(indices)
        groups[position] = class_group(str(box["object_class"]))

    edges = np.zeros((count, count), dtype=bool)
    overlaps = np.zeros((count, count), dtype=float)
    for first in range(count - 1):
        for second in range(first + 1, count):
            overlap = _intersection_area(
                polygons[first], polygons[second]
            ) / min(areas[first], areas[second])
            if overlap >= threshold:
                edges[first, second] = edges[second, first] = True
                overlaps[first, second] = overlaps[second, first] = overlap

    drop = np.zeros(count, dtype=bool)
    while np.any(edges):
        degree = np.sum(edges, axis=1)
        candidates = np.flatnonzero(degree == np.max(degree))
        if len(candidates) > 1:
            votes = np.zeros(count, dtype=int)
            for first, second in zip(*np.nonzero(np.triu(edges, 1))):
                if groups[first] == groups[second]:
                    loser = first if areas[first] <= areas[second] else second
                else:
                    loser = first if lengths[first] <= lengths[second] else second
                votes[loser] += 1
            candidates = candidates[
                votes[candidates] == np.max(votes[candidates])
            ]
        if len(candidates) > 1:
            burden = np.sum(overlaps, axis=1)
            candidates = candidates[
                burden[candidates] == np.max(burden[candidates])
            ]
        if len(candidates) > 1:
            candidates = candidates[
                lengths[candidates] == np.min(lengths[candidates])
            ]
        if len(candidates) > 1:
            candidates = candidates[
                areas[candidates] == np.min(areas[candidates])
            ]
        remove = int(candidates[0])
        drop[remove] = True
        edges[remove, :] = False
        edges[:, remove] = False
        overlaps[remove, :] = 0.0
        overlaps[:, remove] = 0.0

    dropped_track_indices = {
        static_indices[position] for position in np.flatnonzero(drop)
    }
    tracks = [
        track
        for track_index, track in enumerate(tracks)
        if track_index not in dropped_track_indices
    ]

    remove = [False] * len(tracks)
    for first_index, first_track in enumerate(tracks):
        first_frames = _track_indices(first_track)
        if (
            len(first_frames) == 0
            or remove[first_index]
            or not first_track[int(first_frames[0])]["is_static"]
        ):
            continue
        first_box = first_track[int(first_frames[0])]
        pedestrian = class_group(str(first_box["object_class"])) == 1
        first_polygon = box_corners(first_box)
        first_area = abs(_signed_polygon_area(first_polygon))
        first_dynamic_intersection: int | None = None
        for second_index, second_track in enumerate(tracks):
            if first_index == second_index:
                continue
            second_frames = _track_indices(second_track)
            if (
                len(second_frames) == 0
                or second_track[int(second_frames[0])]["is_static"]
            ):
                continue
            overlap = 0.0
            for frame in second_frames:
                intersection = _intersection_area(
                    first_polygon,
                    box_corners(second_track[int(frame)]),
                )
                overlap += intersection / first_area
                if pedestrian and intersection > 0.0:
                    frame_index = int(frame)
                    if (
                        first_dynamic_intersection is None
                        or frame_index < first_dynamic_intersection
                    ):
                        first_dynamic_intersection = frame_index
            if overlap >= threshold:
                remove[first_index] = True
                if not pedestrian:
                    break
        if (
            pedestrian
            and remove[first_index]
            and first_dynamic_intersection is not None
        ):
            # Later spatial conflicts must not erase earlier independently
            # observed pedestrians. Retain only the uncontested prefix backed
            # by at least two original same-frame detector observations. Never
            # keep interpolated copies or invent/link a new track identity.
            prefix_frames = [
                int(frame)
                for frame in first_frames
                if int(frame) < first_dynamic_intersection
                and first_track[int(frame)].get("_source_frame_index")
                == int(frame)
            ]
            if len(prefix_frames) >= 2:
                prefix: Track = [None] * len(first_track)
                for frame in prefix_frames:
                    prefix[frame] = copy(first_track[frame])
                tracks[first_index] = prefix
                remove[first_index] = False
    return [track for index, track in enumerate(tracks) if not remove[index]]


def _angle_difference(first: float, second: float) -> float:
    return abs(math.atan2(math.sin(first - second), math.cos(first - second)))


def resolve_final_fragmentation(
    tracks: Tracks,
    maximum_gap_seconds: float,
    position_threshold: float,
    speed_threshold: float,
    yaw_threshold: float,
    smoothing_window: int,
    yaw_freeze_speed: tuple[float, float, float],
) -> Tracks:
    maximum_gap = _matlab_round_positive(maximum_gap_seconds / DT)
    while True:
        best = math.inf
        pair: tuple[int, int] | None = None
        for first_index, first_track in enumerate(tracks):
            first_frames = _track_indices(first_track)
            if (
                len(first_frames) == 0
                or first_track[int(first_frames[0])]["is_static"]
            ):
                continue
            for second_index, second_track in enumerate(tracks):
                if first_index == second_index:
                    continue
                second_frames = _track_indices(second_track)
                if (
                    len(second_frames) == 0
                    or second_track[int(second_frames[0])]["is_static"]
                    or first_frames[0] >= second_frames[0]
                    or second_frames[-1] <= first_frames[-1]
                ):
                    continue
                gap = int(second_frames[0] - first_frames[-1])
                common = np.intersect1d(first_frames, second_frames)
                temporal_distance = (
                    gap if gap > 0 else max(len(common) - 1, 0)
                )
                if temporal_distance > maximum_gap:
                    continue
                if gap > 0:
                    first = first_track[int(first_frames[-1])]
                    second = second_track[int(second_frames[0])]
                    first_position = np.asarray(
                        (first["center_x"], first["center_y"]), dtype=float
                    )
                    second_position = np.asarray(
                        (second["center_x"], second["center_y"]), dtype=float
                    )
                    first_velocity = float(first["v"]) * np.asarray(
                        (math.cos(first["yaw_rad"]), math.sin(first["yaw_rad"]))
                    )
                    second_velocity = float(second["v"]) * np.asarray(
                        (math.cos(second["yaw_rad"]), math.sin(second["yaw_rad"]))
                    )
                    distance = (
                        np.linalg.norm(
                            first_position + gap * DT * first_velocity
                            - second_position
                        )
                        + np.linalg.norm(
                            second_position - gap * DT * second_velocity
                            - first_position
                        )
                    ) / 2.0
                    speed_delta = abs(
                        float(first["speed_mps"]) - float(second["speed_mps"])
                    )
                    yaw_delta = _angle_difference(
                        float(first["yaw_rad"]), float(second["yaw_rad"])
                    )
                    consistent = True
                elif len(common):
                    distances = np.empty(len(common), dtype=float)
                    speed_deltas = np.empty(len(common), dtype=float)
                    yaw_deltas = np.empty(len(common), dtype=float)
                    for position, frame in enumerate(common):
                        first = first_track[int(frame)]
                        second = second_track[int(frame)]
                        distances[position] = math.hypot(
                            float(first["center_x"]) - float(second["center_x"]),
                            float(first["center_y"]) - float(second["center_y"]),
                        )
                        speed_deltas[position] = abs(
                            float(first["speed_mps"])
                            - float(second["speed_mps"])
                        )
                        yaw_deltas[position] = _angle_difference(
                            float(first["yaw_rad"]), float(second["yaw_rad"])
                        )
                    consistent = (
                        float(
                            np.mean(
                                (distances <= position_threshold)
                                & (speed_deltas <= speed_threshold)
                                & (yaw_deltas <= yaw_threshold)
                            )
                        )
                        >= 0.7
                    )
                    distance = float(np.median(distances))
                    speed_delta = float(np.median(speed_deltas))
                    yaw_delta = float(np.median(yaw_deltas))
                else:
                    continue
                cost = (
                    distance / position_threshold
                    + speed_delta / speed_threshold
                    + yaw_delta / yaw_threshold
                    + max(gap, 0) / max(maximum_gap, 1)
                )
                if (
                    consistent
                    and distance <= position_threshold
                    and speed_delta <= speed_threshold
                    and yaw_delta <= yaw_threshold
                    and cost < 1.0
                    and cost < best
                ):
                    best = cost
                    pair = (first_index, second_index)
        if pair is None:
            break

        first_index, second_index = pair
        first_track = tracks[first_index]
        second_track = tracks[second_index]
        first_frames = _track_indices(first_track)
        second_frames = _track_indices(second_track)
        if len(first_frames) >= len(second_frames):
            object_class = first_track[int(first_frames[0])]["object_class"]
        else:
            object_class = second_track[int(second_frames[0])]["object_class"]
        for frame in second_frames:
            if (
                first_track[int(frame)] is None
                or len(second_frames) > len(first_frames)
            ):
                first_track[int(frame)] = second_track[int(frame)]
        for frame in _track_indices(first_track):
            box = copy(first_track[int(frame)])
            box["object_class"] = object_class
            first_track[int(frame)] = box
        del tracks[second_index]

    # MATLAB repeats the noise-aware dynamic refit after all merges.
    for track in tracks:
        indices = _track_indices(track)
        if len(indices) == 0 or track[int(indices[0])]["is_static"]:
            continue
        boxes = [track[index] for index in indices]
        group_counts = Counter(
            class_group(str(box["object_class"])) for box in boxes
        )
        maximum_count = max(group_counts.values())
        group = min(
            value
            for value, count in group_counts.items()
            if count == maximum_count
        )
        targets = np.arange(indices[0], indices[-1] + 1, dtype=int)
        sources = _nearest_sources(indices, targets)
        observed_values = np.column_stack(
            (
                [box["center_x"] for box in boxes],
                [box["center_y"] for box in boxes],
                [box["length"] for box in boxes],
                [box["width"] for box in boxes],
                np.unwrap(
                    2.0
                    * np.asarray(
                        [box["yaw_rad"] for box in boxes], dtype=float
                    )
                )
                / 2.0,
            )
        ).astype(float)
        if len(indices) > 2:
            observed_values = _fill_outliers_pchip(
                observed_values, min(smoothing_window, len(indices))
            )
        clean_position = observed_values[:, :2].copy()
        if len(indices) == 1:
            values = np.repeat(
                observed_values, len(targets), axis=0
            )
        else:
            values = _pchip_interpolate(
                indices, observed_values, targets
            )
        window = _effective_smoothing_window(
            smoothing_window, len(targets)
        )
        if window >= 3:
            values = _sgolay(values, window)
        noise_level = _position_noise_level(
            clean_position,
            indices,
            targets,
            values[:, :2],
        )
        yaw, reliable_yaw = _noise_aware_yaw(
            values,
            group,
            window,
            noise_level,
            yaw_freeze_speed,
        )
        velocity_x = _gradient(values[:, 0])
        velocity_y = _gradient(values[:, 1])
        velocity = velocity_x * np.cos(yaw) + velocity_y * np.sin(yaw)
        omega = _gradient(yaw)
        if window >= 3:
            velocity = _sgolay(velocity, window)
            omega = _sgolay(omega, window)
        if np.any(reliable_yaw):
            omega[~reliable_yaw] = 0.0
        values[:, 2:4] = np.maximum(values[:, 2:4], EPS)
        for target_offset, target in enumerate(targets):
            box = copy(boxes[int(sources[target_offset])])
            box["center_x"] = float(values[target_offset, 0])
            box["center_y"] = float(values[target_offset, 1])
            box["length"] = float(values[target_offset, 2])
            box["width"] = float(values[target_offset, 3])
            box["yaw_rad"] = float(_wrap_angle(yaw[target_offset]))
            box["v"] = float(velocity[target_offset])
            box["speed_mps"] = abs(float(velocity[target_offset]))
            box["omega"] = float(omega[target_offset])
            box["is_static"] = 0
            track[int(target)] = box
    return tracks


def final_class_adjustment(tracks: Tracks) -> None:
    for track in tracks:
        indices = _track_indices(track)
        if len(indices) == 0:
            continue
        classes = [str(track[index]["object_class"]) for index in indices]
        order: list[str] = []
        counts: Counter[str] = Counter()
        spelling: dict[str, str] = {}
        for value in classes:
            lowered = value.lower()
            if lowered not in counts:
                order.append(lowered)
                spelling[lowered] = value
            counts[lowered] += 1
        maximum = max(counts.values())
        selected = next(value for value in order if counts[value] == maximum)
        for index in indices:
            box = copy(track[int(index)])
            box["object_class"] = spelling[selected]
            track[int(index)] = box


def track_frames(frames: list[dict[str, Any]]) -> Tracks:
    """Run the complete algorithm from tracking.m."""
    if not frames:
        return []
    frame_count = len(frames)
    initial = []
    for detection_index, detection in enumerate(frames[0]["detections"]):
        box = {
            key: value
            for key, value in detection.items()
            if key not in {"object_id", "route_name"}
        }
        box["_source_frame_index"] = 0
        box["_source_detection_index"] = detection_index
        initial.append(box)
    tracks: Tracks = []
    for box in initial:
        track: Track = [None] * frame_count
        track[0] = box
        tracks.append(track)

    for frame_index in range(1, frame_count):
        update_tracks(
            tracks,
            frames[frame_index]["detections"],
            frame_index,
            (4, 8, 6),
            (1.0, 4.0, 4.0),
        )
    yaw_freeze_speed = (0.15, 1.50, 0.50)
    tracks = track_correction(
        tracks, 10, 2, 0.2, yaw_freeze_speed
    )
    tracks = clear_static_overlap(tracks, 0.25, 0.5, math.pi / 6.0)
    tracks = resolve_final_fragmentation(
        tracks,
        2.0,
        1.0,
        2.0,
        math.pi / 4.0,
        10,
        yaw_freeze_speed,
    )
    final_class_adjustment(tracks)
    return tracks
