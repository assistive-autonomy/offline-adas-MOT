#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 /absolute/path/to/INPUT_BAG [pipeline options]" >&2
  exit 2
fi

INPUT_BAG=$1
shift
if [[ "${INPUT_BAG}" != /* ]]; then
  echo "INPUT_BAG must be an absolute path: ${INPUT_BAG}" >&2
  exit 2
fi
if [[ ! -e "${INPUT_BAG}" ]]; then
  echo "INPUT_BAG does not exist: ${INPUT_BAG}" >&2
  exit 2
fi

PROJECT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
RUNNER="${PROJECT_DIR}/../bevfusion_pipeline_runner/run_pipeline.sh"
if [[ ! -x "${RUNNER}" ]]; then
  echo "Pipeline runner is not executable: ${RUNNER}" >&2
  exit 1
fi

exec "${RUNNER}" "${INPUT_BAG}" "$@"
