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

function usage {
    echo "usage: bevfusion/build_bevfusion_model.sh MODEL_ROOT"
    echo "  MODEL_ROOT: default value, bevfusion/model_root"
}

export WORKSPACE=/opt/nvidia/deepstream/deepstream/sources/apps/sample_apps/deepstream-3d-lidar-sensor-fusion
MODEL_ROOT=${WORKSPACE}/bevfusion/model_root
if [[ $# -ge 1 ]]; then
    MODEL_ROOT=$1
fi

BEVFUSION_MODEL=${MODEL_ROOT}/model/resnet50int8
BEVFUSION_PRECISION=int8
MODEL_URL=${BEVFUSION_MODEL_URL:-https://nvidia.box.com/shared/static/t1t67uytge97tn4q7xteehtauutaqxz7}
MODEL_SHA256=${BEVFUSION_MODEL_SHA256:-98c2caa5536ab7193c419d2359dadf471de1cde1ea24274273ea1133e083746f}
MODEL_ARCHIVE=${MODEL_ROOT}/model.zip

TensorRT_Bin=/usr/src/tensorrt/bin/trtexec
if [[ ! -f "${TensorRT_Bin}" ]]; then
    echo "Can not find ${TensorRT_Bin}, there may be a mistake in the directory you configured."
    exit 1
fi

python3 -c 'import onnx' || {
    echo "The BEVFusion image is missing its preinstalled onnx package." >&2
    exit 1
}

# Download the exact NVIDIA model bundle once and verify it before use.
mkdir -p "${MODEL_ROOT}"
if [[ -f "${MODEL_ARCHIVE}" ]]; then
    echo "Using existing ${MODEL_ARCHIVE}"
else
    temporary_archive="${MODEL_ARCHIVE}.download-$$"
    trap 'rm -f "${temporary_archive:-}"' EXIT
    wget --progress=dot:giga "${MODEL_URL}" -O "${temporary_archive}"
    echo "${MODEL_SHA256}  ${temporary_archive}" | sha256sum --check --status || {
        echo "Downloaded BEVFusion model archive failed SHA-256 verification" >&2
        exit 1
    }
    mv "${temporary_archive}" "${MODEL_ARCHIVE}"
    trap - EXIT
fi

echo "${MODEL_SHA256}  ${MODEL_ARCHIVE}" | sha256sum --check --status || {
    echo "BEVFusion model archive has the wrong SHA-256: ${MODEL_ARCHIVE}" >&2
    exit 1
}

cd "${MODEL_ROOT}"
if ! unzip -o "${MODEL_ARCHIVE}"; then
    echo "Can not find bevfusion/model_root/model.zip, meet error while downloading models."
    exit 1
fi

model_dir=${BEVFUSION_MODEL}
precision=${BEVFUSION_PRECISION}

function compile_trt_model(){

    # $1: name
    # $2: precision_flags
    # $3: number_of_input
    # $4: number_of_output
    name=$1
    precision_flags=$2
    number_of_input=$3
    number_of_output=$4
    result_save_directory=$model_dir/build
    onnx=$model_dir/$name.onnx

    if [[ -f "${result_save_directory}/$name.plan" ]]; then
        echo Model ${result_save_directory}/$name.plan is already there, skipping the build.
        return 0
    fi

    # Remove the onnx dependency
    # get_onnx_number_io $onnx
    # echo $number_of_input  $number_of_output

    input_flags="--inputIOFormats="
    output_flags="--outputIOFormats="
    for i in $(seq 1 $number_of_input); do
        input_flags+=fp16:chw,
    done

    for i in $(seq 1 $number_of_output); do
        output_flags+=fp16:chw,
    done

    input_flags=${input_flags%?}
    output_flags=${output_flags%?}

    cmd="--onnx=$model_dir/$name.onnx ${precision_flags} ${input_flags} ${output_flags} \
        --saveEngine=${result_save_directory}/$name.plan \
        --memPoolSize=workspace:2048 --verbose --dumpLayerInfo \
        --dumpProfile --separateProfileRun \
        --profilingVerbosity=detailed --exportLayerInfo=${result_save_directory}/$name.json"

    mkdir -p $result_save_directory
    echo Building the model: ${result_save_directory}/$name.plan, this will take several minutes. Wait a moment~.
    if ! ${TensorRT_Bin} $cmd > "${result_save_directory}/$name.log" 2>&1; then
        echo Failed to build model ${result_save_directory}/$name.plan.
        echo You can check the error message by ${result_save_directory}/$name.log
        exit 1
    fi
    return 0
}

trtexec_dynamic_flags="--fp16 --int8"
if [[ "$precision" == "int8" ]]; then
    trtexec_dynamic_flags="--fp16 --int8"
fi

trtexec_fp16_flags="--fp16"

cd ${MODEL_ROOT}
compile_trt_model "camera.backbone" "$trtexec_dynamic_flags" 2 2 || exit 1
compile_trt_model "fuser" "$trtexec_dynamic_flags" 2 1 || exit 1

# fp16 only
compile_trt_model "camera.vtransform" "$trtexec_fp16_flags" 1 1 || exit 1
compile_trt_model "head.bbox" "$trtexec_fp16_flags" 1 6 || exit 1
