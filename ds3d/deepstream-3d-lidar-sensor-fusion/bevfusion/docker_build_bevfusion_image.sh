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

# DeepStream 9.1 is the tested CUDA 13/TensorRT 10.16 base.
BASE_IMAGE="nvcr.io/nvidia/deepstream:9.1-triton-multiarch"
TARGET_IMAGE="deepstream-triton-bevfusion:9.1"
WORKSPACE=/opt/nvidia/deepstream/deepstream/sources/apps/sample_apps/deepstream-3d-lidar-sensor-fusion
COMMIT_ID=840392ade92dc75ae513ef829173d5e27ce33b70
SPCONV_CUDA_VERSION=13.0
GPU_INDEX=${BEVFUSION_GPU_INDEX:-0}

if [[ $# -ge 1 ]]; then
    BASE_IMAGE=$1
fi

if [[ $# -ge 2 ]]; then
    TARGET_IMAGE=$2
fi

if [[ $# -ge 3 ]]; then
    COMMIT_ID=$3
fi

if [[ $# -ge 4 ]]; then
    SPCONV_CUDA_VERSION=$4
fi

echo "with BASE_IMAGE: ${BASE_IMAGE}"
echo "build bevfusion TARGET_IMAGE: ${TARGET_IMAGE}"
echo "with COMMIT_ID: ${COMMIT_ID}"
echo "with SPCONV_CUDA_VERSION: ${SPCONV_CUDA_VERSION}"
echo "with GPU_INDEX: ${GPU_INDEX}"

command -v docker >/dev/null || { echo "docker is required" >&2; exit 1; }
command -v nvidia-smi >/dev/null || { echo "nvidia-smi is required" >&2; exit 1; }

# docker pull base image if it does not exist
if docker image inspect "$BASE_IMAGE" &> /dev/null; then
    echo "BASE_IMAGE: $BASE_IMAGE exist"
else
    echo "BASE_IMAGE: $BASE_IMAGE is not found, trying to pull"
    docker pull "$BASE_IMAGE"
fi

# Compile for the selected target GPU. Examples: A100=80, RTX 5060 Ti=120.
CUDASM=${BEVFUSION_CUDA_ARCH:-$(
    nvidia-smi -i "${GPU_INDEX}" \
        --query-gpu=compute_cap --format=csv,noheader,nounits | \
        tr -d '.[:space:]'
)}
if [[ ! "${CUDASM}" =~ ^[0-9]+$ ]]; then
    echo "Could not determine a numeric CUDA architecture: ${CUDASM}" >&2
    exit 1
fi
echo "with CUDASM: ${CUDASM} (compute_${CUDASM}, sm_${CUDASM})"

# build bevfusion docker image inside deepstream triton container
(cd "$(dirname -- "${BASH_SOURCE[0]}")" && \
    docker build \
    --network="host" \
    --build-arg "BASE_IMAGE=${BASE_IMAGE}" \
    --build-arg "WORKSPACE=${WORKSPACE}" \
    --build-arg "CUDASM=${CUDASM}" \
    --build-arg "COMMIT_ID=${COMMIT_ID}" \
    --build-arg "SPCONV_CUDA_VERSION=${SPCONV_CUDA_VERSION}" \
    -f bevfusion.Dockerfile \
    -t "${TARGET_IMAGE}" ./ || \
    (echo "build TARGET_IMAGE: $TARGET_IMAGE failed"; exit 1))
echo "built TARGET_IMAGE: ${TARGET_IMAGE} successfully!"
