#!/usr/bin/env bash
set -Eeuo pipefail

readonly OUTPUT_ROOT="/mnt/data/bevfusion_data/output"
readonly ROS_IMAGE="offline-adas-ros-jazzy:local"
readonly BEVFUSION_IMAGE="deepstream-triton-bevfusion:9.1-a100"
readonly DOCKER_SOCKET="/var/run/docker.sock"

usage() {
  echo "Usage: $0 /absolute/path/to/INPUT_BAG" >&2
}

if [[ $# -ne 1 ]]; then
  usage
  exit 2
fi

if [[ "$1" != /* ]]; then
  echo "Input bag path must be absolute: $1" >&2
  exit 2
fi
if [[ ! -e "$1" ]]; then
  echo "Input bag does not exist: $1" >&2
  exit 2
fi

INPUT_BAG=$(realpath -e -- "$1")
if [[ -d "${INPUT_BAG}" ]]; then
  BAG_NAME=$(basename -- "${INPUT_BAG}")

  PREFERRED_MCAP="${INPUT_BAG}/${BAG_NAME}_0.mcap"
  shopt -s nullglob
  MCAP_FILES=("${INPUT_BAG}"/*.mcap)
  shopt -u nullglob
  if [[ -f "${PREFERRED_MCAP}" ]]; then
    SELECTED_MCAP=${PREFERRED_MCAP}
  elif [[ ${#MCAP_FILES[@]} -eq 1 ]]; then
    SELECTED_MCAP=${MCAP_FILES[0]}
  elif [[ ${#MCAP_FILES[@]} -eq 0 ]]; then
    echo "Rosbag directory contains no .mcap file: ${INPUT_BAG}" >&2
    exit 2
  else
    echo "Rosbag directory contains multiple .mcap files and no ${BAG_NAME}_0.mcap: ${INPUT_BAG}" >&2
    exit 2
  fi
  if [[ ! -r "${SELECTED_MCAP}" ]]; then
    echo "MCAP file is not readable: ${SELECTED_MCAP}" >&2
    exit 2
  fi
elif [[ -f "${INPUT_BAG}" && "${INPUT_BAG,,}" == *.mcap ]]; then
  BAG_NAME=$(basename -- "${INPUT_BAG}")
  BAG_NAME=${BAG_NAME%.*}
  BAG_NAME=${BAG_NAME%_0}
  if [[ ! -r "${INPUT_BAG}" ]]; then
    echo "MCAP file is not readable: ${INPUT_BAG}" >&2
    exit 2
  fi
else
  echo "Input must be a rosbag directory or an .mcap file: ${INPUT_BAG}" >&2
  exit 2
fi

if [[ -z "${BAG_NAME}" || "${BAG_NAME}" == "." || "${BAG_NAME}" == "/" ]]; then
  echo "Could not derive a safe output name from: ${INPUT_BAG}" >&2
  exit 2
fi

PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
PIPELINE_ENTRY_POINT="${PROJECT_ROOT}/ds3d/deepstream-3d-lidar-sensor-fusion/ros2/bevfusion_full_pipeline/run_full_pipeline.sh"
OUTPUT_BAG="${OUTPUT_ROOT}/${BAG_NAME}_bev"

for PATH_VALUE in "${INPUT_BAG}" "${PROJECT_ROOT}" "${OUTPUT_ROOT}"; do
  if [[ "${PATH_VALUE}" == *','* || "${PATH_VALUE}" == *$'\n'* ]]; then
    echo "Docker bind-mount paths cannot contain commas or newlines: ${PATH_VALUE}" >&2
    exit 2
  fi
done
if [[ -d "${INPUT_BAG}" && ( \
  "${OUTPUT_ROOT}" == "${INPUT_BAG}" || \
  "${OUTPUT_ROOT}" == "${INPUT_BAG}/"* \
) ]]; then
  echo "Input directory cannot contain the fixed output root: ${INPUT_BAG}" >&2
  exit 2
fi
if [[ ! -x "${PIPELINE_ENTRY_POINT}" ]]; then
  echo "Pipeline entry point is unavailable: ${PIPELINE_ENTRY_POINT}" >&2
  exit 1
fi

if ! command -v docker >/dev/null 2>&1; then
  echo "Docker is not installed or is not on PATH." >&2
  exit 1
fi
if ! command -v flock >/dev/null 2>&1; then
  echo "flock is required to prevent concurrent pipeline runs." >&2
  exit 1
fi
if [[ ! -S "${DOCKER_SOCKET}" ]]; then
  echo "Docker socket not found: ${DOCKER_SOCKET}" >&2
  exit 1
fi
if [[ ! -r "${DOCKER_SOCKET}" || ! -w "${DOCKER_SOCKET}" ]]; then
  echo "Current user cannot access the Docker socket: ${DOCKER_SOCKET}" >&2
  exit 1
fi

mkdir -p -- "${OUTPUT_ROOT}"
if [[ ! -w "${OUTPUT_ROOT}" ]]; then
  echo "Output root is not writable: ${OUTPUT_ROOT}" >&2
  exit 1
fi

for IMAGE in "${ROS_IMAGE}" "${BEVFUSION_IMAGE}"; do
  if ! docker image inspect "${IMAGE}" >/dev/null 2>&1; then
    echo "Required Docker image is unavailable: ${IMAGE}" >&2
    exit 1
  fi
done

DOCKER_SOCKET_GID=$(stat -c '%g' "${DOCKER_SOCKET}")
GROUP_OPTIONS=()
declare -A ADDED_GROUPS=()
read -r -a HOST_GROUPS <<< "$(id -G)"
HOST_GROUPS+=("${DOCKER_SOCKET_GID}")
for GROUP_ID in "${HOST_GROUPS[@]}"; do
  if [[ -z "${ADDED_GROUPS[${GROUP_ID}]+present}" ]]; then
    GROUP_OPTIONS+=(--group-add "${GROUP_ID}")
    ADDED_GROUPS[${GROUP_ID}]=1
  fi
done

LOCK_FILE="${OUTPUT_ROOT}/.offline-adas-full-pipeline.lock"
exec {LOCK_FD}>"${LOCK_FILE}"
if ! flock --nonblock "${LOCK_FD}"; then
  echo "Another offline ADAS pipeline is already running." >&2
  exit 1
fi

RUNNING_PIPELINES=$(docker ps \
  --filter name=bevfusion_pipeline_ \
  --format '{{.Names}}')
if [[ -n "${RUNNING_PIPELINES}" ]]; then
  echo "A managed Triton container is already running:" >&2
  echo "${RUNNING_PIPELINES}" >&2
  echo "Inspect it before starting another pipeline; it may be left from an interrupted run." >&2
  exit 1
fi

TTY_OPTIONS=()
if [[ -t 0 && -t 1 ]]; then
  TTY_OPTIONS=(-it)
fi

echo "Input bag:  ${INPUT_BAG}"
echo "Output bag: ${OUTPUT_BAG}"
echo "ROS image:  ${ROS_IMAGE}"
echo "GPU image:  ${BEVFUSION_IMAGE}"

docker run --rm "${TTY_OPTIONS[@]}" --init \
  --network host \
  --user "$(id -u):$(id -g)" \
  "${GROUP_OPTIONS[@]}" \
  --env HOME=/tmp \
  --env PYTHONUNBUFFERED=1 \
  --mount "type=bind,source=${DOCKER_SOCKET},target=${DOCKER_SOCKET}" \
  --mount "type=bind,source=${PROJECT_ROOT},target=${PROJECT_ROOT}" \
  --mount "type=bind,source=${INPUT_BAG},target=${INPUT_BAG},readonly" \
  --mount "type=bind,source=${OUTPUT_ROOT},target=${OUTPUT_ROOT}" \
  --workdir "${PROJECT_ROOT}" \
  "${ROS_IMAGE}" \
  "${PIPELINE_ENTRY_POINT}" "${INPUT_BAG}" \
    --docker-image "${BEVFUSION_IMAGE}" \
    --output-bag "${OUTPUT_BAG}"
