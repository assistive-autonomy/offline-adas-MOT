#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
SAMPLE_ROOT="${PROJECT_ROOT}/ds3d/deepstream-3d-lidar-sensor-fusion"
# shellcheck source=../config/versions.env
source "${PROJECT_ROOT}/config/versions.env"

if [[ -f /opt/ros/jazzy/setup.bash ]]; then
  set +u
  source /opt/ros/jazzy/setup.bash
  set -u
fi

GPU_INDEX=${BEVFUSION_GPU_INDEX:-0}
TARGET_IMAGE=${BEVFUSION_IMAGE:-${BEVFUSION_DEFAULT_IMAGE}}
EXPECTED_BASE_IMAGE=${BEVFUSION_BASE_IMAGE:-${DEEPSTREAM_BASE_IMAGE_PINNED}}
MODEL_ROOT="${SAMPLE_ROOT}/bevfusion/model_root/model/resnet50int8"
failures=0
CUDA_ARCH=""

check_command() {
  if command -v "$1" >/dev/null 2>&1; then
    echo "OK command: $1"
  else
    echo "MISSING command: $1" >&2
    failures=$((failures + 1))
  fi
}

for command in docker nvidia-smi python3 colcon ros2; do
  check_command "${command}"
done

if nvidia-smi -i "${GPU_INDEX}" >/dev/null 2>&1; then
  gpu=$(nvidia-smi -i "${GPU_INDEX}" --query-gpu=name,compute_cap,driver_version --format=csv,noheader)
  CUDA_ARCH=$(nvidia-smi -i "${GPU_INDEX}" --query-gpu=compute_cap --format=csv,noheader,nounits | tr -d '.[:space:]')
  echo "OK GPU ${GPU_INDEX}: ${gpu}"
else
  echo "GPU ${GPU_INDEX} is unavailable" >&2
  failures=$((failures + 1))
fi

if ! docker info >/dev/null 2>&1; then
  echo "Docker daemon is unavailable to this user" >&2
  failures=$((failures + 1))
elif docker image inspect "${TARGET_IMAGE}" >/dev/null 2>&1; then
  echo "OK Docker image: ${TARGET_IMAGE}"
  image_arch=$(docker image inspect "${TARGET_IMAGE}" --format \
    '{{index .Config.Labels "org.assistive-autonomy.bevfusion.cuda-arch"}}' 2>/dev/null || true)
  if [[ -n "${image_arch}" && -n "${CUDA_ARCH}" && "${image_arch}" != "${CUDA_ARCH}" ]]; then
    echo "Docker image targets sm_${image_arch}, but GPU ${GPU_INDEX} is sm_${CUDA_ARCH}" >&2
    failures=$((failures + 1))
  elif [[ -n "${image_arch}" ]]; then
    image_commit=$(docker image inspect "${TARGET_IMAGE}" --format \
      '{{index .Config.Labels "org.assistive-autonomy.bevfusion.lidar-ai-solution-commit"}}' 2>/dev/null || true)
    image_spconv=$(docker image inspect "${TARGET_IMAGE}" --format \
      '{{index .Config.Labels "org.assistive-autonomy.bevfusion.spconv-cuda-version"}}' 2>/dev/null || true)
    image_base=$(docker image inspect "${TARGET_IMAGE}" --format \
      '{{index .Config.Labels "org.assistive-autonomy.bevfusion.base-image"}}' 2>/dev/null || true)
    if [[ "${image_commit}" != "${LIDAR_AI_SOLUTION_COMMIT}" || \
          "${image_spconv}" != "${SPCONV_CUDA_VERSION}" || \
          "${image_base}" != "${EXPECTED_BASE_IMAGE}" ]]; then
      echo "Docker image source/base labels do not match config/versions.env" >&2
      failures=$((failures + 1))
    else
      echo "OK image architecture/source: sm_${image_arch}"
    fi
  else
    echo "WARNING Docker image has no architecture label; legacy images require manual verification"
  fi
else
  echo "MISSING Docker image: ${TARGET_IMAGE}" >&2
  failures=$((failures + 1))
fi

required_models=(
  "${MODEL_ROOT}/build/camera.backbone.plan"
  "${MODEL_ROOT}/build/camera.vtransform.plan"
  "${MODEL_ROOT}/build/fuser.plan"
  "${MODEL_ROOT}/build/head.bbox.plan"
  "${MODEL_ROOT}/lidar.backbone.xyz.onnx"
)
for model in "${required_models[@]}"; do
  if [[ -s "${model}" ]]; then
    echo "OK model: ${model#${PROJECT_ROOT}/}"
  else
    echo "MISSING model: ${model#${PROJECT_ROOT}/}" >&2
    failures=$((failures + 1))
  fi
done

provenance="${MODEL_ROOT}/build/artifact_provenance.env"
if [[ -f "${provenance}" ]]; then
  plan_arch=$(sed -n 's/^cuda_arch=//p' "${provenance}" | head -n 1)
  plan_image=$(sed -n 's/^docker_image=//p' "${provenance}" | head -n 1)
  plan_commit=$(sed -n 's/^lidar_ai_solution_commit=//p' "${provenance}" | head -n 1)
  plan_spconv=$(sed -n 's/^spconv_cuda_version=//p' "${provenance}" | head -n 1)
  plan_base=$(sed -n 's/^base_image=//p' "${provenance}" | head -n 1)
  if [[ "${plan_arch}" == "${CUDA_ARCH}" && \
        "${plan_image}" == "${TARGET_IMAGE}" && \
        "${plan_commit}" == "${LIDAR_AI_SOLUTION_COMMIT}" && \
        "${plan_spconv}" == "${SPCONV_CUDA_VERSION}" && \
        "${plan_base}" == "${EXPECTED_BASE_IMAGE}" ]]; then
    echo "OK plan architecture/source: sm_${plan_arch}"
  elif [[ ${BEVFUSION_TRUST_LEGACY_PLANS:-0} == 1 ]]; then
    echo "WARNING Accepting plan provenance mismatch by explicit request"
  else
    echo "TensorRT plan provenance does not match this GPU/image/source" >&2
    failures=$((failures + 1))
  fi
else
  if [[ ${BEVFUSION_TRUST_LEGACY_PLANS:-0} == 1 ]]; then
    echo "WARNING Accepting missing plan provenance by explicit request"
  else
    echo "TensorRT plans have no provenance record" >&2
    failures=$((failures + 1))
  fi
fi

if python3 -c 'import cv2, numpy, requests, scipy' >/dev/null 2>&1; then
  echo "OK Python dependencies: cv2, numpy, requests, scipy"
else
  echo "MISSING one or more Python dependencies: cv2, numpy, requests, scipy" >&2
  failures=$((failures + 1))
fi

if [[ -f "${PROJECT_ROOT}/bevfusion_pipeline_ws/install/setup.bash" ]]; then
  echo "OK ROS workspace: bevfusion_pipeline_ws/install"
else
  echo "INFO ROS workspace has not been built yet; run scripts/build_ros_workspace.sh"
fi

if (( failures )); then
  echo "Setup check failed with ${failures} missing requirement(s)." >&2
  exit 1
fi
echo "Setup check passed."
