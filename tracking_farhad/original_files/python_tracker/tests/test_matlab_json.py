from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from tracking_farhad.matlab_json import dumps, format_float


GOLDEN_RESULTS = (
    Path(__file__).resolve().parents[2]
    / "matlab_tracker"
    / "tracking_results.json"
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (-4.8894765824761413, "-4.8894765824761413"),
        (-5.615610947852983, "-5.615610947852983"),
        (4.845212149620056, "4.845212149620056"),
        (-9.420074148334668e-17, "-9.420074148334668E-17"),
        (-7.8840659365752913e-05, "-7.8840659365752913E-5"),
        (1.25, "1.25"),
        (1e20, "1E+20"),
        (0.0, "0"),
    ],
)
def test_format_float(value: float, expected: str) -> None:
    assert format_float(value) == expected


def test_recursive_compact_serialization_and_numpy_values() -> None:
    value = {
        "timestamp": np.int64(3),
        "ground_truth": [],
        "detections": [
            {
                "object_class": "car",
                "is_static": np.int32(1),
                "center_x": np.float64(-4.8894765824761413),
                "enabled": np.bool_(True),
                "route_name": [],
            }
        ],
    }
    assert dumps(value) == (
        '{"timestamp":3,"ground_truth":[],"detections":['
        '{"object_class":"car","is_static":1,'
        '"center_x":-4.8894765824761413,"enabled":true,'
        '"route_name":[]}]}'
    )


def test_rejects_non_finite_values_and_cycles() -> None:
    for value in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="NaN or infinity"):
            dumps(value)

    cycle: list[object] = []
    cycle.append(cycle)
    with pytest.raises(ValueError, match="circular reference"):
        dumps(cycle)


def test_every_golden_numeric_token_round_trips_exactly() -> None:
    numeric_tokens: list[tuple[str, int | float]] = []

    def parse_float(token: str) -> float:
        value = float(token)
        numeric_tokens.append((token, value))
        return value

    def parse_int(token: str) -> int | float:
        # MATLAB emits signed zero for some Cartesian velocity components.
        value = -0.0 if token == "-0" else int(token)
        numeric_tokens.append((token, value))
        return value

    source = GOLDEN_RESULTS.read_text(encoding="utf-8")
    decoded = json.loads(
        source, parse_float=parse_float, parse_int=parse_int
    )
    assert dumps(decoded) == source
    assert len(numeric_tokens) == 107_352
    mismatches = [
        (token, format_float(value) if isinstance(value, float) else str(value))
        for token, value in numeric_tokens
        if token
        != (format_float(value) if isinstance(value, float) else str(value))
    ]
    assert mismatches == []
