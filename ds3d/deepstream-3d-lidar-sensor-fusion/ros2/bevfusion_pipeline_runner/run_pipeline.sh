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

USE_SENSOR_ASSOCIATIONS=false
for ARGUMENT in "$@"; do
  if [[ "${ARGUMENT}" == "--use-sensor-associations" ]]; then
    USE_SENSOR_ASSOCIATIONS=true
  fi
done

ASSOCIATION_SOURCE=""
if [[ ${USE_SENSOR_ASSOCIATIONS} == true ]]; then
  REQUESTED_ASSOCIATION_SOURCE=${MULTI_LIDAR_CAM_ASSOCIATION_SOURCE:-"${DEEPSTREAM_ROOT}/../multi_lidar_cam_association"}
  if [[ ! -d "${REQUESTED_ASSOCIATION_SOURCE}" ]]; then
    echo "multi_lidar_cam_association source does not exist: ${REQUESTED_ASSOCIATION_SOURCE}" >&2
    exit 1
  fi
  ASSOCIATION_SOURCE=$(realpath -e -- "${REQUESTED_ASSOCIATION_SOURCE}")
  for REQUIRED_FILE in \
    package.xml \
    CMakeLists.txt \
    msg/AssociationEntry.msg \
    msg/AssociationGroup.msg; do
    if [[ ! -f "${ASSOCIATION_SOURCE}/${REQUIRED_FILE}" || ! -r "${ASSOCIATION_SOURCE}/${REQUIRED_FILE}" ]]; then
      echo "Required multi_lidar_cam_association file is unavailable: ${ASSOCIATION_SOURCE}/${REQUIRED_FILE}" >&2
      exit 1
    fi
  done
fi

if [[ ! -f "${TRACKER_SCRIPT}" ]]; then
  echo "Python tracker entry point not found: ${TRACKER_SCRIPT}" >&2
  exit 1
fi

set +u
source /opt/ros/jazzy/setup.bash
set -u
mkdir -p "${PIPELINE_WS}/src"
WORKSPACE_LINKS_REPAIRED=false

PACKAGES=(
  bevfusion_bag_converter
  bevfusion_full_pipeline
  bevfusion_pipeline_runner
)
if [[ ${USE_SENSOR_ASSOCIATIONS} == true ]]; then
  PACKAGES=(multi_lidar_cam_association "${PACKAGES[@]}")
fi

for PACKAGE in "${PACKAGES[@]}"; do
  if [[ "${PACKAGE}" == "multi_lidar_cam_association" ]]; then
    SOURCE=${ASSOCIATION_SOURCE}
  else
    SOURCE="${SAMPLE_ROOT}/ros2/${PACKAGE}"
  fi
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
  --packages-select "${PACKAGES[@]}"

printf '%s\n' "${DEEPSTREAM_ROOT}" > "${WORKSPACE_MARKER}"

set +u
source "${PIPELINE_WS}/install/setup.bash"
set -u

if [[ ${USE_SENSOR_ASSOCIATIONS} == true ]]; then
  if [[ ! -d "${INPUT_BAG}" ]]; then
    echo "Association mode requires the plain FastLIO input to be a rosbag directory: ${INPUT_BAG}" >&2
    exit 2
  fi

  ASSOCIATED_BAG=${BEVFUSION_ASSOCIATED_BAG:-"${INPUT_BAG%/}_associated"}
  if [[ "${ASSOCIATED_BAG}" != /* ]]; then
    echo "Associated bag path must be absolute: ${ASSOCIATED_BAG}" >&2
    exit 2
  fi
  ASSOCIATED_BAG=$(realpath -m -- "${ASSOCIATED_BAG}")
  if [[ "${ASSOCIATED_BAG}" == "${INPUT_BAG}" || "${ASSOCIATED_BAG}" == "${INPUT_BAG}/"* ]]; then
    echo "Associated bag must be separate from the plain FastLIO input: ${ASSOCIATED_BAG}" >&2
    exit 2
  fi

  ASSOCIATED_PARENT=$(dirname -- "${ASSOCIATED_BAG}")
  ASSOCIATED_NAME=$(basename -- "${ASSOCIATED_BAG}")
  if [[ ! -d "${ASSOCIATED_PARENT}" || ! -w "${ASSOCIATED_PARENT}" ]]; then
    echo "Associated bag parent is unavailable or read-only: ${ASSOCIATED_PARENT}" >&2
    exit 1
  fi

  validate_associated_bag() {
    ros2 run multi_lidar_cam_association associate_bag \
      --validate-only \
      --input "${INPUT_BAG}" \
      --output "${ASSOCIATED_BAG}"
  }

  generate_associated_bag() {
    local staging_bag

    ASSOCIATION_STAGING_ROOT=$(mktemp -d \
      --tmpdir="${ASSOCIATED_PARENT}" \
      ".${ASSOCIATED_NAME}.generating.XXXXXXXX")
    staging_bag="${ASSOCIATION_STAGING_ROOT}/${ASSOCIATED_NAME}"

    echo "Generating sensor associations from: ${INPUT_BAG}"
    echo "Association staging bag: ${staging_bag}"
    ros2 run multi_lidar_cam_association associate_bag \
      --input "${INPUT_BAG}" \
      --output "${staging_bag}"

    if [[ -e "${ASSOCIATED_BAG}" || -L "${ASSOCIATED_BAG}" ]]; then
      echo "Associated bag appeared while generation was running: ${ASSOCIATED_BAG}" >&2
      exit 1
    fi
    mv -- "${staging_bag}" "${ASSOCIATED_BAG}"
    rmdir -- "${ASSOCIATION_STAGING_ROOT}"
    ASSOCIATION_STAGING_ROOT=""

    # Revalidate at the final path so the persisted summary names the path that
    # downstream stages consume.
    echo "Validating generated associated bag: ${ASSOCIATED_BAG}"
    validate_associated_bag
  }

  ASSOCIATION_STAGING_ROOT=""
  ASSOCIATION_VALIDATION_LOG=""
  cleanup_association_staging() {
    if [[ -n "${ASSOCIATION_STAGING_ROOT}" && -d "${ASSOCIATION_STAGING_ROOT}" ]]; then
      find "${ASSOCIATION_STAGING_ROOT}" -depth -delete
    fi
    if [[ -n "${ASSOCIATION_VALIDATION_LOG}" && -f "${ASSOCIATION_VALIDATION_LOG}" ]]; then
      find "${ASSOCIATION_VALIDATION_LOG}" -delete
    fi
  }
  trap cleanup_association_staging EXIT

  GENERATE_ASSOCIATED_BAG=false
  if [[ -e "${ASSOCIATED_BAG}" || -L "${ASSOCIATED_BAG}" ]]; then
    echo "Validating existing associated bag: ${ASSOCIATED_BAG}"
    ASSOCIATION_VALIDATION_LOG=$(mktemp \
      --tmpdir="${ASSOCIATED_PARENT}" \
      ".${ASSOCIATED_NAME}.validation.XXXXXXXX.log")
    if validate_associated_bag > "${ASSOCIATION_VALIDATION_LOG}" 2>&1; then
      sed -n '1,$p' "${ASSOCIATION_VALIDATION_LOG}"
      find "${ASSOCIATION_VALIDATION_LOG}" -delete
      ASSOCIATION_VALIDATION_LOG=""
      echo "Reusing validated associated bag: ${ASSOCIATED_BAG}"
    else
      QUARANTINE_BAG="${ASSOCIATED_BAG}.invalid-$(date -u +%Y%m%dT%H%M%SZ)-$$"
      while [[ -e "${QUARANTINE_BAG}" || -L "${QUARANTINE_BAG}" ]]; do
        QUARANTINE_BAG="${QUARANTINE_BAG}-retry"
      done
      echo "Existing associated bag is stale or incomplete; regenerating it."
      echo "Preserving the previous artifact at: ${QUARANTINE_BAG}"
      mv -- "${ASSOCIATED_BAG}" "${QUARANTINE_BAG}"
      if [[ -d "${QUARANTINE_BAG}" && ! -L "${QUARANTINE_BAG}" ]]; then
        VALIDATION_REPORT="${QUARANTINE_BAG}/association_validation_failure.log"
      else
        VALIDATION_REPORT="${QUARANTINE_BAG}.validation.log"
      fi
      mv -- "${ASSOCIATION_VALIDATION_LOG}" "${VALIDATION_REPORT}"
      ASSOCIATION_VALIDATION_LOG=""
      echo "Validation details: ${VALIDATION_REPORT}"
      GENERATE_ASSOCIATED_BAG=true
    fi
  else
    GENERATE_ASSOCIATED_BAG=true
  fi

  if [[ ${GENERATE_ASSOCIATED_BAG} == true ]]; then
    generate_associated_bag
  fi

  INPUT_BAG=${ASSOCIATED_BAG}
  echo "Offline-ADAS input bag: ${INPUT_BAG}"
fi

exec ros2 run bevfusion_pipeline_runner run_pipeline \
  --sample-root "${SAMPLE_ROOT}" \
  --tracker-script "${TRACKER_SCRIPT}" \
  --bag "${INPUT_BAG}" \
  "$@"
