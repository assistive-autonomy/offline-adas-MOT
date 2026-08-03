#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
SAMPLE_ROOT="${PROJECT_ROOT}/ds3d/deepstream-3d-lidar-sensor-fusion"
WORKSPACE=${BEVFUSION_PIPELINE_WS:-"${PROJECT_ROOT}/bevfusion_pipeline_ws"}

set +u
source /opt/ros/jazzy/setup.bash
set -u
mkdir -p "${WORKSPACE}/src"

for package in bevfusion_bag_converter bevfusion_full_pipeline bevfusion_pipeline_runner; do
  source_path="${SAMPLE_ROOT}/ros2/${package}"
  target_path="${WORKSPACE}/src/${package}"
  if [[ ! -e "${target_path}" && ! -L "${target_path}" ]]; then
    ln -s "${source_path}" "${target_path}"
  elif [[ "$(realpath "${target_path}")" != "$(realpath "${source_path}")" ]]; then
    echo "Workspace source points outside this checkout: ${target_path}" >&2
    exit 1
  fi
done

colcon --log-base "${WORKSPACE}/log" build \
  --base-paths "${WORKSPACE}/src" \
  --build-base "${WORKSPACE}/build" \
  --install-base "${WORKSPACE}/install" \
  --merge-install \
  --symlink-install \
  --packages-select \
  bevfusion_bag_converter \
  bevfusion_full_pipeline \
  bevfusion_pipeline_runner

echo "ROS workspace built. In each new terminal run:"
echo "source /opt/ros/jazzy/setup.bash"
echo "source ${WORKSPACE}/install/setup.bash"
