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

ARG BASE_IMAGE=nvcr.io/nvidia/deepstream:9.1-triton-multiarch

FROM ${BASE_IMAGE} as base_debug

ARG BASE_IMAGE
ARG WORKSPACE=/opt/nvidia/deepstream/deepstream/sources/apps/sample_apps/deepstream-3d-lidar-sensor-fusion
ARG COMMIT_ID=840392ade92dc75ae513ef829173d5e27ce33b70
ARG CUDASM
ARG SPCONV_CUDA_VERSION=13.0

LABEL org.assistive-autonomy.bevfusion.cuda-arch="${CUDASM}" \
      org.assistive-autonomy.bevfusion.lidar-ai-solution-commit="${COMMIT_ID}" \
      org.assistive-autonomy.bevfusion.spconv-cuda-version="${SPCONV_CUDA_VERSION}" \
      org.assistive-autonomy.bevfusion.base-image="${BASE_IMAGE}"

WORKDIR ${WORKSPACE}

# install dependencies
RUN apt update && DEBIAN_FRONTEND=noninteractive apt update && \
    apt install -y --no-install-recommends ca-certificates cmake git-lfs unzip wget

RUN pip3 install gdown onnx nvidia-pytriton --break-system-packages

# Keep model acquisition/checksum behavior versioned with this repository.
COPY build_bevfusion_model.sh ${WORKSPACE}/bevfusion/build_bevfusion_model.sh
RUN chmod a+x ${WORKSPACE}/bevfusion/build_bevfusion_model.sh

# setup bevfusion environment
RUN mkdir -p ${WORKSPACE}/bevfusion
ENV BEVFUSION_MODEL=bevfusion/model_root/model/resnet50int8
ENV BEVFUSION_PRECISION=int8
ENV PYTHONPATH=${PYTHONPATH}:${WORKSPACE}/python:${WORKSPACE}/bevfusion/Lidar_AI_Solution/CUDA-BEVFusion/build:

# clone source code
RUN cd ${WORKSPACE}/bevfusion && \
    git init Lidar_AI_Solution && \
    cd Lidar_AI_Solution && \
    git remote add origin https://github.com/NVIDIA-AI-IOT/Lidar_AI_Solution.git && \
    git fetch --depth 1 origin ${COMMIT_ID} && \
    git checkout FETCH_HEAD && \
    git lfs pull && \
    git submodule update --init --recursive || exit 1

# check bevfusion specific patch
ENV WORKSPACE=${WORKSPACE}

# this is not required after github fix
RUN cd ${WORKSPACE}/bevfusion && \
    cd ${WORKSPACE}/bevfusion/Lidar_AI_Solution/CUDA-BEVFusion && \
    sed -i '/^set(CMAKE_CXX_FLAGS_RELEASE/d' CMakeLists.txt && \
    sed -i '/^set(CUDA_NVCC_FLAGS_RELEASE/d' CMakeLists.txt && \
    cd src/onnx/ && \
    chmod a+x make_pb.sh && \
    ./make_pb.sh

ARG CMAKE_CXX_FLAGS_RELEASE="-std=c++17 -Wextra -Wall -Wno-missing-field-initializers -Wno-deprecated-declarations -O3 -DENABLE_TEXT_BACKEND_STB"
ARG CUDA_NVCC_FLAGS_RELEASE="-Werror=all-warnings -Xcompiler -std=c++17,-Wextra,-Wall,-Wno-deprecated-declarations,-Wno-unused-parameter -diag-suppress=997 -O3 -DENABLE_TEXT_BACKEND_STB"

# set protobuf build along with deepstream-triton release
ARG CMAKE_PROTOBUF_ARGS="-DProtobuf_INCLUDE_DIR=/opt/tritonclient/include \
    -DProtobuf_LIBRARY=/opt/tritonclient/lib/libprotobuf.a \
    -DProtobuf_PROTOC_EXECUTABLE=/opt/proto/bin/protoc \
    -DProtobuf_PROTOC_LIBRARY=/opt/tritonclient/lib/libprotoc.a"

RUN ln -s /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/lib64/libcuda.so.1

# build github cuda-bevfusion python-bindings from source
RUN test -n "${CUDASM}" && \
    export USE_Python=ON && \
    export CUDASM=${CUDASM} && \
    export CUDA_Lib=/usr/local/cuda/lib64 && \
    export CUDA_Inc=/usr/local/cuda/include && \
    export CUDA_Bin=/usr/local/cuda/bin && \
    export SPCONV_CUDA_VERSION=${SPCONV_CUDA_VERSION} && \
    export Python_Inc=`python3 -c "import sysconfig;print(sysconfig.get_path('include'))"`  && \
    export Python_Lib=`python3 -c "import sysconfig;print(sysconfig.get_config_var('LIBDIR'))"`  && \
    export Python_Soname=`python3 -c "import sysconfig;import re;print(re.sub('.a', '.so', sysconfig.get_config_var('LIBRARY')))"`  && \
    export PATH=$CUDA_Bin:$PATH && \
    mkdir -p ${WORKSPACE}/bevfusion/Lidar_AI_Solution/CUDA-BEVFusion/build && \
    cd ${WORKSPACE}/bevfusion/Lidar_AI_Solution/CUDA-BEVFusion/build && \
    cmake -DCUDA_NVCC_FLAGS="-gencode arch=compute_${CUDASM},code=compute_${CUDASM} -gencode arch=compute_${CUDASM},code=sm_${CUDASM}" \
    -DCMAKE_CXX_FLAGS_RELEASE="${CMAKE_CXX_FLAGS_RELEASE}" \
    -DCUDA_NVCC_FLAGS_RELEASE="${CUDA_NVCC_FLAGS_RELEASE}" \
    ${CMAKE_PROTOBUF_ARGS} \
    .. && make  VERBOSE=1 -j || exit 1

RUN rm /usr/local/cuda/lib64/libcuda.so.1

# install deepstream dependencies
RUN cd /opt/nvidia/deepstream/deepstream && ./install.sh && \
    (if [[ -f ./user_additional_install.sh ]]; then bash ./user_additional_install.sh; fi)

WORKDIR ${WORKSPACE}

# It is useful to setup nuscene dataset for ds3d sensor fusion
#RUN pip3 install nuscenes-devkit
RUN pip install torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu130 --break-system-packages
