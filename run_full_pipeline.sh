#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ENTRY_POINT="${PROJECT_ROOT}/ds3d/deepstream-3d-lidar-sensor-fusion/ros2/bevfusion_full_pipeline/run_full_pipeline.sh"

exec "${ENTRY_POINT}" "$@"
