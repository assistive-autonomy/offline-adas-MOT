#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

set -euo pipefail

# debug
# set -x

DEFAULT_TARGET_IMAGE=${BEVFUSION_IMAGE:-deepstream-triton-bevfusion:9.1}
GPU_INDEX=${BEVFUSION_GPU_INDEX:-0}

function usage() {
    echo "usage: bevfusion/docker_run_generate_trt_engine_models.sh {HOST_MODEL_ROOT} {DOCKER_IMAGE}"
    echo "It requires mounting local folder {HOST_MODEL_ROOT} into docker container"
    echo "to download and build TensorRT engine files before running triton server"
    echo ""
    echo "HOST_MODEL_ROOT, required, a local folder to store generated models"
    echo "DOCKER_IMAGE: default is ${DEFAULT_TARGET_IMAGE}, it's built by"
    echo "bevfusion/docker_build_bevfusion_image.sh"
}

TARGET_WORKSPACE=/opt/nvidia/deepstream/deepstream/sources/apps/sample_apps/deepstream-3d-lidar-sensor-fusion
TARGET_MODEL_ROOT=${TARGET_WORKSPACE}/bevfusion/model_root
TARGET_IMAGE=${DEFAULT_TARGET_IMAGE}

# set host model_root
HOST_MODEL_ROOT=bevfusion/model_root
if [[ $# -ge 1 ]]; then
    HOST_MODEL_ROOT=$1
else
    usage
    exit 1
fi

if [[ $# -ge 2 ]]; then
    TARGET_IMAGE=$2
fi

mkdir -p "${HOST_MODEL_ROOT}" || (echo "failed to create mount folder: ${HOST_MODEL_ROOT}"; exit 1)
ABS_HOST_MODEL_ROOT=$(realpath "${HOST_MODEL_ROOT}")
HOST_BUILD_SCRIPT=$(realpath "$(dirname -- "${BASH_SOURCE[0]}")/build_bevfusion_model.sh")

# This script prunes known model-build inputs after a successful replacement.
# Refuse a mistyped or arbitrary directory before any cleanup is possible.
if [[ "$(basename -- "${ABS_HOST_MODEL_ROOT}")" != model_root || \
      "$(basename -- "$(dirname -- "${ABS_HOST_MODEL_ROOT}")")" != bevfusion || \
      ! -f "${ABS_HOST_MODEL_ROOT}/README.md" ]]; then
    echo "Refusing unsafe HOST_MODEL_ROOT: ${ABS_HOST_MODEL_ROOT}" >&2
    echo "Expected an existing bevfusion/model_root containing README.md." >&2
    exit 1
fi
if [[ ! -w "${ABS_HOST_MODEL_ROOT}" ]]; then
    echo "HOST_MODEL_ROOT is not writable by $(id -un): ${ABS_HOST_MODEL_ROOT}" >&2
    echo "Fix ownership from a previous root-run build before regenerating." >&2
    exit 1
fi
unwritable_directory=$(find "${ABS_HOST_MODEL_ROOT}" -type d ! -writable -print -quit)
if [[ -n "${unwritable_directory}" ]]; then
    echo "A previous root-run build left a non-writable directory:" >&2
    echo "${unwritable_directory}" >&2
    echo "Fix ownership before regenerating the plans." >&2
    exit 1
fi

FINAL_MODEL_DIR=${ABS_HOST_MODEL_ROOT}/model/resnet50int8
FINAL_BUILD_DIR=${FINAL_MODEL_DIR}/build
shopt -s nullglob
existing_plans=("${FINAL_BUILD_DIR}"/*.plan)
if (( ${#existing_plans[@]} )); then
    if [[ ${BEVFUSION_REBUILD_PLANS:-0} != 1 ]]; then
        echo "TensorRT plans already exist in ${FINAL_BUILD_DIR}." >&2
        echo "Plans are GPU-specific. Set BEVFUSION_REBUILD_PLANS=1 to move" >&2
        echo "the verified replacement into place on GPU ${GPU_INDEX}." >&2
        exit 1
    fi
fi

# Generate into temporary staging. The checkout is changed only after all five
# runtime files have been verified, and no model archive/build diagnostics are
# retained. Set BEVFUSION_BUILD_TMPDIR to place the temporary 2.1 GB tree on a
# larger filesystem.
BUILD_TMP_PARENT=${BEVFUSION_BUILD_TMPDIR:-$(dirname -- "${ABS_HOST_MODEL_ROOT}")}
mkdir -p "${BUILD_TMP_PARENT}"
BUILD_TMP_PARENT=$(realpath "${BUILD_TMP_PARENT}")
STAGING_MODEL_ROOT=$(mktemp -d "${BUILD_TMP_PARENT%/}/.bevfusion-model-build.XXXXXX")
CANDIDATE_MODEL_DIR=""
PREVIOUS_MODEL_DIR=""
cleanup_build_state() {
    if [[ -n "${PREVIOUS_MODEL_DIR:-}" && -d "${PREVIOUS_MODEL_DIR}" ]]; then
        if [[ -d "${FINAL_MODEL_DIR}" ]]; then
            find "${PREVIOUS_MODEL_DIR}" -depth -delete
        else
            mv "${PREVIOUS_MODEL_DIR}" "${FINAL_MODEL_DIR}"
        fi
    fi
    if [[ -n "${CANDIDATE_MODEL_DIR:-}" && -d "${CANDIDATE_MODEL_DIR}" ]]; then
        find "${CANDIDATE_MODEL_DIR}" -depth -delete
    fi
    if [[ -n "${STAGING_MODEL_ROOT:-}" && -d "${STAGING_MODEL_ROOT}" ]]; then
        find "${STAGING_MODEL_ROOT}" -depth -delete
    fi
}
trap cleanup_build_state EXIT

# Run as the host user so bind-mounted results and failed-build cleanup never
# require root privileges on the host.
if ! docker run \
    --gpus "device=${GPU_INDEX}" --rm --net=host \
    --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "${STAGING_MODEL_ROOT}:${TARGET_MODEL_ROOT}" \
    -v "${HOST_BUILD_SCRIPT}:${TARGET_WORKSPACE}/bevfusion/build_bevfusion_model.sh:ro" \
    -e "BEVFUSION_MODEL_URL=${BEVFUSION_MODEL_URL:-https://nvidia.box.com/shared/static/t1t67uytge97tn4q7xteehtauutaqxz7}" \
    -e "BEVFUSION_MODEL_SHA256=${BEVFUSION_MODEL_SHA256:-98c2caa5536ab7193c419d2359dadf471de1cde1ea24274273ea1133e083746f}" \
    --sig-proxy \
    "${TARGET_IMAGE}" \
    bevfusion/build_bevfusion_model.sh "${TARGET_MODEL_ROOT}"; then
    echo "Failed to build BEVFusion models for ${HOST_MODEL_ROOT}." >&2
    echo "TensorRT diagnostic tails from temporary staging:" >&2
    found_log=false
    while IFS= read -r log_file; do
        found_log=true
        echo "===== ${log_file} =====" >&2
        tail -n 80 "${log_file}" >&2 || true
    done < <(find "${STAGING_MODEL_ROOT}" -type f -name '*.log' -print)
    if [[ ${found_log} != true ]]; then
        echo "No TensorRT log was produced before failure." >&2
    fi
    exit 1
fi

STAGING_MODEL_DIR=${STAGING_MODEL_ROOT}/model/resnet50int8
STAGING_BUILD_DIR=${STAGING_MODEL_DIR}/build
staged_files=(
    "${STAGING_BUILD_DIR}/camera.backbone.plan"
    "${STAGING_BUILD_DIR}/camera.vtransform.plan"
    "${STAGING_BUILD_DIR}/fuser.plan"
    "${STAGING_BUILD_DIR}/head.bbox.plan"
    "${STAGING_MODEL_DIR}/lidar.backbone.xyz.onnx"
)
for required_file in "${staged_files[@]}"; do
    if [[ ! -s "${required_file}" ]]; then
        echo "Required BEVFusion model artifact is missing: ${required_file}" >&2
        exit 1
    fi
done

FINAL_MODEL_PARENT=$(dirname -- "${FINAL_MODEL_DIR}")
mkdir -p "${FINAL_MODEL_PARENT}"
if [[ ! -w "${FINAL_MODEL_PARENT}" ]]; then
    echo "Model directory is not writable: ${FINAL_MODEL_PARENT}" >&2
    echo "Fix ownership from a previous root-run build before regenerating." >&2
    exit 1
fi
CANDIDATE_MODEL_DIR=${FINAL_MODEL_PARENT}/.resnet50int8.new-$$
mkdir -p "${CANDIDATE_MODEL_DIR}/build"
install -m 0644 "${STAGING_MODEL_DIR}/lidar.backbone.xyz.onnx" \
    "${CANDIDATE_MODEL_DIR}/lidar.backbone.xyz.onnx"
for plan in camera.backbone.plan camera.vtransform.plan fuser.plan head.bbox.plan; do
    install -m 0644 "${STAGING_BUILD_DIR}/${plan}" \
        "${CANDIDATE_MODEL_DIR}/build/${plan}"
done

CUDASM=$(nvidia-smi -i "${GPU_INDEX}" --query-gpu=compute_cap --format=csv,noheader,nounits | tr -d '.[:space:]')
{
    echo "cuda_arch=${CUDASM}"
    echo "gpu_index=${GPU_INDEX}"
    echo "docker_image=${TARGET_IMAGE}"
    echo "lidar_ai_solution_commit=${LIDAR_AI_SOLUTION_COMMIT:-unknown}"
    echo "spconv_cuda_version=${SPCONV_CUDA_VERSION:-unknown}"
    echo "base_image=${DEEPSTREAM_BASE_IMAGE_PINNED:-unknown}"
    echo "generated_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > "${CANDIDATE_MODEL_DIR}/build/artifact_provenance.env"

# Swap the complete model directory on one filesystem. On interruption, the
# EXIT trap either restores the previous directory or removes it after the new
# verified directory is already in place.
PREVIOUS_MODEL_DIR=${FINAL_MODEL_PARENT}/.resnet50int8.previous-$$
if [[ -e "${FINAL_MODEL_DIR}" || -L "${FINAL_MODEL_DIR}" ]]; then
    mv "${FINAL_MODEL_DIR}" "${PREVIOUS_MODEL_DIR}"
fi
mv "${CANDIDATE_MODEL_DIR}" "${FINAL_MODEL_DIR}"
CANDIDATE_MODEL_DIR=""
if [[ -d "${PREVIOUS_MODEL_DIR}" ]]; then
    find "${PREVIOUS_MODEL_DIR}" -depth -delete
fi
PREVIOUS_MODEL_DIR=""

# Remove only known inputs from the older in-checkout NVIDIA bundle layout.
for stale_path in \
    "${ABS_HOST_MODEL_ROOT}/model.zip" \
    "${ABS_HOST_MODEL_ROOT}/model/resnet50" \
    "${ABS_HOST_MODEL_ROOT}/model/swint"; do
    if [[ -e "${stale_path}" || -L "${stale_path}" ]]; then
        find "${stale_path}" -depth -delete
    fi
done
find "${ABS_HOST_MODEL_ROOT}" -maxdepth 1 -type f \
    -name 'model.zip.download-*' -delete

echo "Generated and verified BEVFusion artifacts for sm_${CUDASM}:"
printf '  %s\n' \
    "${FINAL_MODEL_DIR}/lidar.backbone.xyz.onnx" \
    "${FINAL_BUILD_DIR}/camera.backbone.plan" \
    "${FINAL_BUILD_DIR}/camera.vtransform.plan" \
    "${FINAL_BUILD_DIR}/fuser.plan" \
    "${FINAL_BUILD_DIR}/head.bbox.plan"
