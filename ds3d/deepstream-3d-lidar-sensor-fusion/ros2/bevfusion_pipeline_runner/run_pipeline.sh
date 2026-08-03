#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 INPUT_BAG [pipeline options]" >&2
  exit 2
fi

INPUT_BAG=$1
shift
PROJECT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SAMPLE_ROOT=$(cd -- "${PROJECT_DIR}/../.." && pwd)
DEEPSTREAM_ROOT=$(cd -- "${SAMPLE_ROOT}/../.." && pwd)
PIPELINE_WS=${BEVFUSION_PIPELINE_WS:-"${DEEPSTREAM_ROOT}/bevfusion_pipeline_ws"}
TRACKER_SCRIPT=${BEVFUSION_TRACKER_SCRIPT:-"${DEEPSTREAM_ROOT}/tracking_farhad/python_tracker/run_tracker.py"}

if [[ ! -f "${TRACKER_SCRIPT}" ]]; then
  echo "Python tracker entry point not found: ${TRACKER_SCRIPT}" >&2
  exit 1
fi

set +u
source /opt/ros/jazzy/setup.bash
set -u
mkdir -p "${PIPELINE_WS}/src"
WORKSPACE_LINKS_REPAIRED=false

for PACKAGE in bevfusion_bag_converter bevfusion_full_pipeline bevfusion_pipeline_runner; do
  SOURCE="${SAMPLE_ROOT}/ros2/${PACKAGE}"
  TARGET="${PIPELINE_WS}/src/${PACKAGE}"
  if [[ -L "${TARGET}" ]]; then
    # Repair links left behind when the repository is moved or renamed.
    if [[ "$(readlink -f "${TARGET}" 2>/dev/null || true)" != "${SOURCE}" ]]; then
      ln -sfn "${SOURCE}" "${TARGET}"
      WORKSPACE_LINKS_REPAIRED=true
    fi
  elif [[ ! -e "${TARGET}" ]]; then
    ln -s "${SOURCE}" "${TARGET}"
  elif [[ "$(realpath "${TARGET}")" != "$(realpath "${SOURCE}")" ]]; then
    echo "Existing workspace entry points elsewhere: ${TARGET}" >&2
    exit 1
  fi
done

WORKSPACE_MARKER="${PIPELINE_WS}/.project_root"
WORKSPACE_NEEDS_CLEAN=${WORKSPACE_LINKS_REPAIRED}
if [[ -f "${WORKSPACE_MARKER}" ]]; then
  RECORDED_ROOT=""
  IFS= read -r RECORDED_ROOT < "${WORKSPACE_MARKER}" || true
  [[ "${RECORDED_ROOT}" == "${DEEPSTREAM_ROOT}" ]] || WORKSPACE_NEEDS_CLEAN=true
elif [[ -d "${PIPELINE_WS}/build" || -d "${PIPELINE_WS}/install" ]]; then
  # Existing workspaces created before the marker may contain absolute paths.
  WORKSPACE_NEEDS_CLEAN=true
fi

if [[ ${WORKSPACE_NEEDS_CLEAN} == true ]]; then
  echo "Repository path changed; rebuilding generated ROS workspace files."
  for GENERATED_PATH in \
    "${PIPELINE_WS}/build" \
    "${PIPELINE_WS}/install" \
    "${PIPELINE_WS}/log"; do
    if [[ -e "${GENERATED_PATH}" || -L "${GENERATED_PATH}" ]]; then
      find "${GENERATED_PATH}" -depth -delete
    fi
  done
fi

colcon --log-base "${PIPELINE_WS}/log" build \
  --base-paths "${PIPELINE_WS}/src" \
  --build-base "${PIPELINE_WS}/build" \
  --install-base "${PIPELINE_WS}/install" \
  --merge-install \
  --symlink-install \
  --packages-select \
  bevfusion_bag_converter \
  bevfusion_full_pipeline \
  bevfusion_pipeline_runner

printf '%s\n' "${DEEPSTREAM_ROOT}" > "${WORKSPACE_MARKER}"

set +u
source "${PIPELINE_WS}/install/setup.bash"
set -u
exec ros2 run bevfusion_pipeline_runner run_pipeline \
  --sample-root "${SAMPLE_ROOT}" \
  --tracker-script "${TRACKER_SCRIPT}" \
  --bag "${INPUT_BAG}" \
  "$@"
