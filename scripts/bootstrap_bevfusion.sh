#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
SAMPLE_ROOT="${PROJECT_ROOT}/ds3d/deepstream-3d-lidar-sensor-fusion"
# shellcheck source=../config/versions.env
source "${PROJECT_ROOT}/config/versions.env"

GPU_INDEX=${BEVFUSION_GPU_INDEX:-0}
CUDA_ARCH=${BEVFUSION_CUDA_ARCH:-$(
  nvidia-smi -i "${GPU_INDEX}" \
    --query-gpu=compute_cap --format=csv,noheader,nounits | \
    tr -d '.[:space:]'
)}
BASE_IMAGE=${BEVFUSION_BASE_IMAGE:-${DEEPSTREAM_BASE_IMAGE_PINNED}}
TARGET_IMAGE=${BEVFUSION_IMAGE:-${BEVFUSION_DEFAULT_IMAGE}}
MODEL_ROOT="${SAMPLE_ROOT}/bevfusion/model_root"

if [[ ! "${CUDA_ARCH}" =~ ^[0-9]+$ ]]; then
  echo "Could not determine a numeric CUDA architecture: ${CUDA_ARCH}" >&2
  exit 1
fi

echo "Target GPU: $(nvidia-smi -i "${GPU_INDEX}" --query-gpu=name --format=csv,noheader)"
echo "CUDA architecture: compute_${CUDA_ARCH}, sm_${CUDA_ARCH}"
echo "BEVFusion image: ${TARGET_IMAGE}"

if docker image inspect "${TARGET_IMAGE}" >/dev/null 2>&1; then
  image_arch=$(docker image inspect "${TARGET_IMAGE}" --format \
    '{{index .Config.Labels "org.assistive-autonomy.bevfusion.cuda-arch"}}' 2>/dev/null || true)
  image_commit=$(docker image inspect "${TARGET_IMAGE}" --format \
    '{{index .Config.Labels "org.assistive-autonomy.bevfusion.lidar-ai-solution-commit"}}' 2>/dev/null || true)
  image_spconv=$(docker image inspect "${TARGET_IMAGE}" --format \
    '{{index .Config.Labels "org.assistive-autonomy.bevfusion.spconv-cuda-version"}}' 2>/dev/null || true)
  image_base=$(docker image inspect "${TARGET_IMAGE}" --format \
    '{{index .Config.Labels "org.assistive-autonomy.bevfusion.base-image"}}' 2>/dev/null || true)
  image_metadata_complete=true
  [[ -n "${image_arch}" && -n "${image_commit}" && \
     -n "${image_spconv}" && -n "${image_base}" ]] || image_metadata_complete=false
  image_metadata_matches=true
  [[ "${image_arch}" == "${CUDA_ARCH}" && \
     "${image_commit}" == "${LIDAR_AI_SOLUTION_COMMIT}" && \
     "${image_spconv}" == "${SPCONV_CUDA_VERSION}" && \
     "${image_base}" == "${BASE_IMAGE}" ]] || image_metadata_matches=false
  if [[ ${BEVFUSION_REBUILD_IMAGE:-0} != 1 && \
        ( ${image_metadata_complete} != true || ${image_metadata_matches} != true ) && \
        ${BEVFUSION_TRUST_UNLABELLED_IMAGE:-0} != 1 ]]; then
    echo "${TARGET_IMAGE} does not have matching architecture/source/base labels." >&2
    echo "Use another tag, set BEVFUSION_REBUILD_IMAGE=1, or explicitly trust" >&2
    echo "a separately audited legacy image with BEVFUSION_TRUST_UNLABELLED_IMAGE=1." >&2
    exit 1
  fi
fi

if [[ ${BEVFUSION_REBUILD_IMAGE:-0} == 1 ]] || \
   ! docker image inspect "${TARGET_IMAGE}" >/dev/null 2>&1; then
  BEVFUSION_GPU_INDEX="${GPU_INDEX}" \
  BEVFUSION_CUDA_ARCH="${CUDA_ARCH}" \
    "${SAMPLE_ROOT}/bevfusion/docker_build_bevfusion_image.sh" \
      "${BASE_IMAGE}" \
      "${TARGET_IMAGE}" \
      "${LIDAR_AI_SOLUTION_COMMIT}" \
      "${SPCONV_CUDA_VERSION}"
else
  echo "Reusing compatible Docker image: ${TARGET_IMAGE}"
fi

required_models=(
  "${MODEL_ROOT}/model/resnet50int8/build/camera.backbone.plan"
  "${MODEL_ROOT}/model/resnet50int8/build/camera.vtransform.plan"
  "${MODEL_ROOT}/model/resnet50int8/build/fuser.plan"
  "${MODEL_ROOT}/model/resnet50int8/build/head.bbox.plan"
  "${MODEL_ROOT}/model/resnet50int8/lidar.backbone.xyz.onnx"
)
models_complete=true
for model in "${required_models[@]}"; do
  [[ -s "${model}" ]] || models_complete=false
done

plans_compatible=false
provenance="${MODEL_ROOT}/model/resnet50int8/build/artifact_provenance.env"
if [[ ${models_complete} == true && -f "${provenance}" ]]; then
  plan_arch=$(sed -n 's/^cuda_arch=//p' "${provenance}" | head -n 1)
  plan_image=$(sed -n 's/^docker_image=//p' "${provenance}" | head -n 1)
  plan_commit=$(sed -n 's/^lidar_ai_solution_commit=//p' "${provenance}" | head -n 1)
  plan_spconv=$(sed -n 's/^spconv_cuda_version=//p' "${provenance}" | head -n 1)
  plan_base=$(sed -n 's/^base_image=//p' "${provenance}" | head -n 1)
  if [[ "${plan_arch}" == "${CUDA_ARCH}" && \
        "${plan_image}" == "${TARGET_IMAGE}" && \
        "${plan_commit}" == "${LIDAR_AI_SOLUTION_COMMIT}" && \
        "${plan_spconv}" == "${SPCONV_CUDA_VERSION}" && \
        "${plan_base}" == "${BASE_IMAGE}" ]]; then
    plans_compatible=true
  fi
fi
if [[ ${models_complete} == true && ${plans_compatible} != true && \
      ${BEVFUSION_TRUST_LEGACY_PLANS:-0} == 1 ]]; then
  echo "WARNING Reusing separately audited legacy plans by explicit request."
  plans_compatible=true
fi
if [[ ${models_complete} == true && ${plans_compatible} != true && \
      ${BEVFUSION_REBUILD_PLANS:-0} != 1 ]]; then
  echo "The existing plans do not have matching architecture/source provenance." >&2
  echo "Set BEVFUSION_REBUILD_PLANS=1, or explicitly trust audited legacy plans" >&2
  echo "with BEVFUSION_TRUST_LEGACY_PLANS=1." >&2
  exit 1
fi

if [[ ${BEVFUSION_REBUILD_PLANS:-0} == 1 || ${models_complete} != true ]]; then
  BEVFUSION_GPU_INDEX="${GPU_INDEX}" \
  BEVFUSION_IMAGE="${TARGET_IMAGE}" \
  BEVFUSION_MODEL_URL="${BEVFUSION_MODEL_URL}" \
  BEVFUSION_MODEL_SHA256="${BEVFUSION_MODEL_SHA256}" \
  DEEPSTREAM_BASE_IMAGE_PINNED="${BASE_IMAGE}" \
  BEVFUSION_REBUILD_PLANS=1 \
    "${SAMPLE_ROOT}/bevfusion/docker_run_generate_trt_engine_models.sh" \
      "${MODEL_ROOT}" "${TARGET_IMAGE}"
else
  echo "Reusing the five verified local model artifacts."
fi

BEVFUSION_IMAGE="${TARGET_IMAGE}" \
BEVFUSION_BASE_IMAGE="${BASE_IMAGE}" \
  "${PROJECT_ROOT}/scripts/doctor.sh"
