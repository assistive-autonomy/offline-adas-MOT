#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
SAMPLE_ROOT="${PROJECT_ROOT}/ds3d/deepstream-3d-lidar-sensor-fusion"
WORKSPACE=${BEVFUSION_PIPELINE_WS:-"${PROJECT_ROOT}/bevfusion_pipeline_ws"}

set +u
source /opt/ros/jazzy/setup.bash
set -u
mkdir -p "${WORKSPACE}/src"
workspace_links_repaired=false

for package in bevfusion_bag_converter bevfusion_full_pipeline bevfusion_pipeline_runner; do
  source_path="${SAMPLE_ROOT}/ros2/${package}"
  target_path="${WORKSPACE}/src/${package}"
  if [[ -L "${target_path}" ]]; then
    # Repair links left behind when the repository is moved or renamed.
    if [[ "$(readlink -f "${target_path}" 2>/dev/null || true)" != "${source_path}" ]]; then
      ln -sfn "${source_path}" "${target_path}"
      workspace_links_repaired=true
    fi
  elif [[ ! -e "${target_path}" ]]; then
    ln -s "${source_path}" "${target_path}"
  elif [[ "$(realpath "${target_path}")" != "$(realpath "${source_path}")" ]]; then
    echo "Workspace source points outside this checkout: ${target_path}" >&2
    exit 1
  fi
done

workspace_marker="${WORKSPACE}/.project_root"
workspace_needs_clean=${workspace_links_repaired}
if [[ -f "${workspace_marker}" ]]; then
  recorded_root=""
  IFS= read -r recorded_root < "${workspace_marker}" || true
  [[ "${recorded_root}" == "${PROJECT_ROOT}" ]] || workspace_needs_clean=true
elif [[ -d "${WORKSPACE}/build" || -d "${WORKSPACE}/install" ]]; then
  # Existing workspaces created before the marker may contain absolute paths.
  workspace_needs_clean=true
fi

if [[ ${workspace_needs_clean} == true ]]; then
  echo "Repository path changed; rebuilding generated ROS workspace files."
  for generated_path in \
    "${WORKSPACE}/build" \
    "${WORKSPACE}/install" \
    "${WORKSPACE}/log"; do
    if [[ -e "${generated_path}" || -L "${generated_path}" ]]; then
      find "${generated_path}" -depth -delete
    fi
  done
fi

colcon --log-base "${WORKSPACE}/log" build \
  --base-paths "${WORKSPACE}/src" \
  --build-base "${WORKSPACE}/build" \
  --install-base "${WORKSPACE}/install" \
  --merge-install \
  --symlink-install \
  --packages-select \
  bevfusion_bag_converter \
  bevfusion_full_pipeline \
  bevfusion_pipeline_runner

printf '%s\n' "${PROJECT_ROOT}" > "${workspace_marker}"

echo "ROS workspace built. In each new terminal run:"
echo "source /opt/ros/jazzy/setup.bash"
echo "source ${WORKSPACE}/install/setup.bash"
