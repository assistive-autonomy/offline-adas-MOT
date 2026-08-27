#!/usr/bin/env bash
set -Eeuo pipefail

readonly DEFAULT_ROS_IMAGE="offline-adas-ros-jazzy:local"
readonly DEFAULT_PC_BEVFUSION_IMAGE="deepstream-triton-bevfusion:9.1"
readonly DEFAULT_EIDF_BEVFUSION_IMAGE="deepstream-triton-bevfusion:9.1-a100"
readonly DOCKER_SOCKET="/var/run/docker.sock"
readonly ORCHESTRATION_CONTAINER_NAME="offline_adas_full_pipeline"

PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
readonly PROJECT_ROOT
readonly SHARED_CONFIG_FILE="${PROJECT_ROOT}/config/full_pipeline_docker.yaml"
readonly LOCAL_CONFIG_FILE="${PROJECT_ROOT}/config/full_pipeline_docker.local.yaml"
if [[ -n "${PIPELINE_CONFIG_FILE:-}" ]]; then
  CONFIG_FILE=${PIPELINE_CONFIG_FILE}
elif [[ -f "${LOCAL_CONFIG_FILE}" ]]; then
  CONFIG_FILE=${LOCAL_CONFIG_FILE}
else
  CONFIG_FILE=${SHARED_CONFIG_FILE}
fi
readonly CONFIG_FILE

usage() {
  echo "Usage: $0" >&2
  echo "Configure input_bag, output_bag, and optional association in: ${CONFIG_FILE}" >&2
}

if [[ $# -ne 0 ]]; then
  usage
  exit 2
fi

if [[ ! -f "${CONFIG_FILE}" ]]; then
  echo "Pipeline config does not exist or is not a regular file: ${CONFIG_FILE}" >&2
  exit 2
fi
if [[ ! -r "${CONFIG_FILE}" ]]; then
  echo "Pipeline config is not readable: ${CONFIG_FILE}" >&2
  exit 2
fi
if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 is required to read the pipeline YAML config." >&2
  exit 1
fi

CONFIG_OUTPUT=$(python3 - "${CONFIG_FILE}" <<'PY'
import sys

try:
    import yaml
except ImportError:
    print(
        "PyYAML is required to read the pipeline config; install python3-yaml.",
        file=sys.stderr,
    )
    raise SystemExit(1)


def fail(message: str) -> None:
    print(f"Invalid pipeline config: {message}", file=sys.stderr)
    raise SystemExit(2)


config_path = sys.argv[1]
try:
    with open(config_path, encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
except (OSError, yaml.YAMLError) as exc:
    fail(str(exc))

if not isinstance(config, dict):
    fail("the YAML document must be a mapping")

required_keys = ("input_bag", "output_bag")
allowed_keys = (*required_keys, "association")
unknown_keys = [key for key in config if key not in allowed_keys]
if unknown_keys:
    fail(f"unknown key(s): {', '.join(map(str, unknown_keys))}")

values = []
for key in required_keys:
    value = config.get(key)
    if not isinstance(value, str) or not value.strip():
        fail(f"{key} must be a non-empty string")
    if any(character in value for character in ("\0", "\n", "\r")):
        fail(f"{key} cannot contain NUL or newline characters")
    values.append(value)

association = config.get("association", False)
if not isinstance(association, bool):
    fail("association must be a boolean")
values.append("true" if association else "false")

print(*values, sep="\n")
PY
) || exit $?

mapfile -t CONFIG_VALUES <<< "${CONFIG_OUTPUT}"
if [[ ${#CONFIG_VALUES[@]} -ne 3 ]]; then
  echo "Invalid pipeline config: expected input_bag, output_bag, and association." >&2
  exit 2
fi
CONFIG_INPUT_BAG=${CONFIG_VALUES[0]}
CONFIG_OUTPUT_BAG=${CONFIG_VALUES[1]}
CONFIG_ASSOCIATION=${CONFIG_VALUES[2]}

host_jazzy_available() {
  [[ -f /opt/ros/jazzy/setup.bash ]] && bash -c '
    set +u
    source /opt/ros/jazzy/setup.bash >/dev/null 2>&1
    command -v colcon >/dev/null 2>&1 && command -v ros2 >/dev/null 2>&1
  '
}

REQUESTED_EXECUTION_MODE=${PIPELINE_EXECUTION_MODE:-auto}
case "${REQUESTED_EXECUTION_MODE}" in
  auto)
    if host_jazzy_available; then
      EXECUTION_MODE=native
    else
      EXECUTION_MODE=docker
    fi
    ;;
  native|docker)
    EXECUTION_MODE=${REQUESTED_EXECUTION_MODE}
    ;;
  *)
    echo "PIPELINE_EXECUTION_MODE must be auto, native, or docker." >&2
    exit 2
    ;;
esac
readonly EXECUTION_MODE

if [[ -n "${BEVFUSION_IMAGE:-}" ]]; then
  SELECTED_BEVFUSION_IMAGE=${BEVFUSION_IMAGE}
elif [[ "${EXECUTION_MODE}" == native ]]; then
  SELECTED_BEVFUSION_IMAGE=${DEFAULT_PC_BEVFUSION_IMAGE}
else
  SELECTED_BEVFUSION_IMAGE=${DEFAULT_EIDF_BEVFUSION_IMAGE}
fi
readonly SELECTED_BEVFUSION_IMAGE
readonly ROS_IMAGE="${OFFLINE_ADAS_ROS_IMAGE:-${DEFAULT_ROS_IMAGE}}"

if [[ "${CONFIG_INPUT_BAG}" != /* ]]; then
  echo "Configured input_bag must be an absolute path: ${CONFIG_INPUT_BAG}" >&2
  exit 2
fi
if [[ "${CONFIG_OUTPUT_BAG}" != /* ]]; then
  echo "Configured output_bag must be an absolute path: ${CONFIG_OUTPUT_BAG}" >&2
  exit 2
fi
if [[ ! -e "${CONFIG_INPUT_BAG}" ]]; then
  echo "Configured input_bag does not exist: ${CONFIG_INPUT_BAG}" >&2
  exit 2
fi

INPUT_BAG=$(realpath -e -- "${CONFIG_INPUT_BAG}")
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
  if [[ ! -r "${INPUT_BAG}" ]]; then
    echo "MCAP file is not readable: ${INPUT_BAG}" >&2
    exit 2
  fi
else
  echo "Input must be a rosbag directory or an .mcap file: ${INPUT_BAG}" >&2
  exit 2
fi

OUTPUT_BAG=$(realpath -m -- "${CONFIG_OUTPUT_BAG}")
OUTPUT_ROOT=$(dirname -- "${OUTPUT_BAG}")
if [[ "${OUTPUT_BAG}" == "/" || "${OUTPUT_ROOT}" == "/" ]]; then
  echo "Configured output_bag must not be the filesystem root or directly under it: ${OUTPUT_BAG}" >&2
  exit 2
fi
PIPELINE_ENTRY_POINT="${PROJECT_ROOT}/ds3d/deepstream-3d-lidar-sensor-fusion/ros2/bevfusion_full_pipeline/run_full_pipeline.sh"

ASSOCIATION_SOURCE=""
ASSOCIATED_BAG=""
ASSOCIATION_DOCKER_OPTIONS=()
ASSOCIATION_DATA_MOUNT_OPTIONS=()
ASSOCIATION_PIPELINE_OPTIONS=()
if [[ "${CONFIG_ASSOCIATION}" == true ]]; then
  if [[ ! -d "${INPUT_BAG}" ]]; then
    echo "association: true requires input_bag to be a rosbag directory, not a single .mcap file: ${INPUT_BAG}" >&2
    exit 2
  fi

  ASSOCIATED_BAG="${INPUT_BAG%/}_associated"
  # Association mode keeps every generated bag beside the configured plain
  # FastLIO bag. The Python runner appends _tracked to this BEV path.
  OUTPUT_BAG="${ASSOCIATED_BAG}_bev"
  OUTPUT_ROOT=$(dirname -- "${OUTPUT_BAG}")
  ASSOCIATION_OUTPUT_PARENT=$(dirname -- "${ASSOCIATED_BAG}")
  if [[ "${ASSOCIATION_OUTPUT_PARENT}" == "/" ]]; then
    echo "Cannot create the associated bag beside a root-level input bag: ${INPUT_BAG}" >&2
    exit 2
  fi
  if [[ ! -d "${ASSOCIATION_OUTPUT_PARENT}" || ! -w "${ASSOCIATION_OUTPUT_PARENT}" ]]; then
    echo "The associated bag parent must be an existing writable directory: ${ASSOCIATION_OUTPUT_PARENT}" >&2
    exit 2
  fi
  if [[ "${OUTPUT_BAG}" == "${ASSOCIATED_BAG}" ||
        "${OUTPUT_BAG}" == "${ASSOCIATED_BAG}/"* ||
        "${ASSOCIATED_BAG}" == "${OUTPUT_BAG}/"* ]]; then
    echo "Configured output_bag conflicts with the generated associated bag: ${ASSOCIATED_BAG}" >&2
    exit 2
  fi

  ASSOCIATION_SOURCE_CANDIDATE=${MULTI_LIDAR_CAM_ASSOCIATION_SOURCE:-"${PROJECT_ROOT}/../multi_lidar_cam_association"}
  if [[ ! -d "${ASSOCIATION_SOURCE_CANDIDATE}" ]]; then
    echo "Association package source directory does not exist: ${ASSOCIATION_SOURCE_CANDIDATE}" >&2
    echo "Set MULTI_LIDAR_CAM_ASSOCIATION_SOURCE to its absolute path." >&2
    exit 2
  fi
  ASSOCIATION_SOURCE=$(realpath -e -- "${ASSOCIATION_SOURCE_CANDIDATE}")
  for REQUIRED_FILE in \
    package.xml \
    CMakeLists.txt \
    msg/AssociationEntry.msg \
    msg/AssociationGroup.msg; do
    if [[ ! -f "${ASSOCIATION_SOURCE}/${REQUIRED_FILE}" || ! -r "${ASSOCIATION_SOURCE}/${REQUIRED_FILE}" ]]; then
      echo "Association package file is missing or unreadable: ${ASSOCIATION_SOURCE}/${REQUIRED_FILE}" >&2
      exit 2
    fi
  done
  ASSOCIATION_DOCKER_OPTIONS=(
    --env "MULTI_LIDAR_CAM_ASSOCIATION_SOURCE=${ASSOCIATION_SOURCE}"
    --env "BEVFUSION_ASSOCIATED_BAG=${ASSOCIATED_BAG}"
    --mount "type=bind,source=${ASSOCIATION_SOURCE},target=${ASSOCIATION_SOURCE},readonly"
  )
  # The association output is created beside the plain input. Mount its parent
  # writable, then overlay the input itself read-only below.
  if [[ "${ASSOCIATION_OUTPUT_PARENT}" != "${PROJECT_ROOT}" &&
        "${ASSOCIATION_OUTPUT_PARENT}" != "${PROJECT_ROOT}/"* &&
        "${ASSOCIATION_OUTPUT_PARENT}" != "${OUTPUT_ROOT}" &&
        "${ASSOCIATION_OUTPUT_PARENT}" != "${OUTPUT_ROOT}/"* ]]; then
    ASSOCIATION_DATA_MOUNT_OPTIONS=(
      --mount "type=bind,source=${ASSOCIATION_OUTPUT_PARENT},target=${ASSOCIATION_OUTPUT_PARENT}"
    )
  fi
  ASSOCIATION_PIPELINE_OPTIONS=(
    --use-sensor-associations
    --association-topic /multi_lidar_cam_association/groups
  )
fi

PATH_VALUES=("${INPUT_BAG}" "${PROJECT_ROOT}" "${OUTPUT_ROOT}")
if [[ -n "${ASSOCIATION_SOURCE}" ]]; then
  PATH_VALUES+=("${ASSOCIATION_SOURCE}" "${ASSOCIATED_BAG}" "${ASSOCIATION_OUTPUT_PARENT}")
fi
for PATH_VALUE in "${PATH_VALUES[@]}"; do
  if [[ "${PATH_VALUE}" == *','* || "${PATH_VALUE}" == *$'\n'* ]]; then
    echo "Docker bind-mount paths cannot contain commas or newlines: ${PATH_VALUE}" >&2
    exit 2
  fi
done
if [[ "${OUTPUT_BAG}" == "${INPUT_BAG}" ]]; then
  echo "Configured output_bag must differ from input_bag: ${OUTPUT_BAG}" >&2
  exit 2
fi
if [[ -d "${INPUT_BAG}" && "${OUTPUT_BAG}" == "${INPUT_BAG}/"* ]]; then
  echo "Configured output_bag cannot be inside the read-only input bag: ${OUTPUT_BAG}" >&2
  exit 2
fi
if [[ -e "${OUTPUT_BAG}" && ! -d "${OUTPUT_BAG}" ]]; then
  echo "Configured output_bag exists and is not a directory: ${OUTPUT_BAG}" >&2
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
if [[ ! -S "${DOCKER_SOCKET}" ]]; then
  echo "Docker socket not found: ${DOCKER_SOCKET}" >&2
  exit 1
fi
if [[ ! -r "${DOCKER_SOCKET}" || ! -w "${DOCKER_SOCKET}" ]]; then
  echo "Current user cannot access the Docker socket: ${DOCKER_SOCKET}" >&2
  exit 1
fi

if ! mkdir -p -- "${OUTPUT_ROOT}"; then
  echo "Could not create the output directory: ${OUTPUT_ROOT}" >&2
  exit 1
fi
if [[ ! -w "${OUTPUT_ROOT}" ]]; then
  echo "Output directory is not writable: ${OUTPUT_ROOT}" >&2
  exit 1
fi

if ! docker image inspect "${SELECTED_BEVFUSION_IMAGE}" >/dev/null 2>&1; then
  echo "Required BEVFusion Docker image is unavailable: ${SELECTED_BEVFUSION_IMAGE}" >&2
  exit 1
fi
if [[ "${EXECUTION_MODE}" == native ]]; then
  if ! host_jazzy_available; then
    echo "Native mode requires ROS 2 Jazzy, ros2, and colcon." >&2
    exit 1
  fi
else
  if ! docker image inspect "${ROS_IMAGE}" >/dev/null 2>&1; then
    echo "Required ROS orchestration image is unavailable: ${ROS_IMAGE}" >&2
    exit 1
  fi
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

case "${PIPELINE_VALIDATE_ONLY:-0}" in
  0|1) ;;
  *)
    echo "PIPELINE_VALIDATE_ONLY must be 0 or 1." >&2
    exit 2
    ;;
esac

echo "Config:     ${CONFIG_FILE}"
echo "Mode:       ${EXECUTION_MODE}"
echo "Input bag:  ${INPUT_BAG}"
echo "Output bag: ${OUTPUT_BAG}"
echo "Association: ${CONFIG_ASSOCIATION}"
if [[ -n "${ASSOCIATION_SOURCE}" ]]; then
  echo "Association package: ${ASSOCIATION_SOURCE}"
  echo "Associated bag: ${ASSOCIATED_BAG}"
fi
echo "GPU image:  ${SELECTED_BEVFUSION_IMAGE}"
if [[ "${EXECUTION_MODE}" == native ]]; then
  echo "ROS runtime: host Jazzy"
else
  echo "ROS image:  ${ROS_IMAGE}"
fi

if [[ ${PIPELINE_VALIDATE_ONLY:-0} == 1 ]]; then
  echo "Configuration validation passed."
  exit 0
fi

if [[ "${EXECUTION_MODE}" == native ]]; then
  if [[ -n "${ASSOCIATION_SOURCE}" ]]; then
    export MULTI_LIDAR_CAM_ASSOCIATION_SOURCE="${ASSOCIATION_SOURCE}"
    export BEVFUSION_ASSOCIATED_BAG="${ASSOCIATED_BAG}"
  fi
  exec "${PIPELINE_ENTRY_POINT}" "${INPUT_BAG}" \
    --docker-image "${SELECTED_BEVFUSION_IMAGE}" \
    --output-bag "${OUTPUT_BAG}" \
    "${ASSOCIATION_PIPELINE_OPTIONS[@]}"
fi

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

TTY_OPTIONS=()
if [[ -t 0 && -t 1 ]]; then
  TTY_OPTIONS=(-it)
fi

OUTPUT_MOUNT_OPTIONS=()
if [[ "${OUTPUT_ROOT}" != "${PROJECT_ROOT}" && "${OUTPUT_ROOT}" != "${PROJECT_ROOT}/"* ]]; then
  OUTPUT_MOUNT_OPTIONS=(--mount "type=bind,source=${OUTPUT_ROOT},target=${OUTPUT_ROOT}")
fi

docker run --rm --name "${ORCHESTRATION_CONTAINER_NAME}" \
  "${TTY_OPTIONS[@]}" --init \
  --network host \
  --user "$(id -u):$(id -g)" \
  "${GROUP_OPTIONS[@]}" \
  --env HOME=/tmp \
  --env PYTHONUNBUFFERED=1 \
  "${ASSOCIATION_DOCKER_OPTIONS[@]}" \
  --mount "type=bind,source=${DOCKER_SOCKET},target=${DOCKER_SOCKET}" \
  --mount "type=bind,source=${PROJECT_ROOT},target=${PROJECT_ROOT}" \
  "${ASSOCIATION_DATA_MOUNT_OPTIONS[@]}" \
  "${OUTPUT_MOUNT_OPTIONS[@]}" \
  --mount "type=bind,source=${INPUT_BAG},target=${INPUT_BAG},readonly" \
  --workdir "${PROJECT_ROOT}" \
  "${ROS_IMAGE}" \
  "${PIPELINE_ENTRY_POINT}" "${INPUT_BAG}" \
    --docker-image "${SELECTED_BEVFUSION_IMAGE}" \
    --output-bag "${OUTPUT_BAG}" \
    "${ASSOCIATION_PIPELINE_OPTIONS[@]}"
