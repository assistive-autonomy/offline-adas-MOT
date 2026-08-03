"""Compact JSON serialization matching MATLAB ``jsonencode`` numeric output.

MATLAB does not use Python's shortest-representation algorithm for doubles.
For the finite values produced by this tracker, it first uses 15 significant
digits when that representation round-trips to the same IEEE-754 double and
otherwise emits 17 significant digits.  MATLAB also writes an uppercase
exponent without zero padding.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover - NumPy is a declared project dependency.
    np = None  # type: ignore[assignment]


def format_float(value: float) -> str:
    """Return the numeric token MATLAB ``jsonencode`` uses for a finite double."""
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("MATLAB-compatible JSON cannot encode NaN or infinity")

    token = format(number, ".15g")
    if float(token) != number:
        token = format(number, ".17g")

    if "e" in token or "E" in token:
        mantissa, exponent = token.lower().split("e", 1)
        token = f"{mantissa}E{int(exponent):+d}"
    return token


def dumps(value: Any) -> str:
    """Serialize *value* as compact JSON using MATLAB-compatible float tokens.

    Mapping insertion order is retained. Lists, tuples, and NumPy arrays and
    scalars are supported because those are the value types emitted by the
    tracker.
    """
    return _encode(value, set())


def _encode(value: Any, active_containers: set[int]) -> str:
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"

    if np is not None and isinstance(value, np.generic):
        return _encode(value.item(), active_containers)
    if np is not None and isinstance(value, np.ndarray):
        return _encode_container(value, value.tolist(), active_containers)

    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return format_float(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, Mapping):
        return _encode_mapping(value, active_containers)
    if isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    ):
        return _encode_container(value, value, active_containers)

    raise TypeError(
        f"object of type {type(value).__name__} is not JSON serializable"
    )


def _encode_mapping(value: Mapping[Any, Any], active_containers: set[int]) -> str:
    identity = id(value)
    if identity in active_containers:
        raise ValueError("circular reference detected")
    active_containers.add(identity)
    try:
        members: list[str] = []
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError("JSON object keys must be strings")
            members.append(
                f"{json.dumps(key, ensure_ascii=False)}:"
                f"{_encode(item, active_containers)}"
            )
        return "{" + ",".join(members) + "}"
    finally:
        active_containers.remove(identity)


def _encode_container(
    original: Any, values: Sequence[Any], active_containers: set[int]
) -> str:
    identity = id(original)
    if identity in active_containers:
        raise ValueError("circular reference detected")
    active_containers.add(identity)
    try:
        return "[" + ",".join(
            _encode(item, active_containers) for item in values
        ) + "]"
    finally:
        active_containers.remove(identity)
