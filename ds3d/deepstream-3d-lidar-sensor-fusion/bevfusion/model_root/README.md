# Local BEVFusion model artifacts

This directory is intentionally empty in Git. On a fresh target machine, run
the repository's `scripts/bootstrap_bevfusion.sh`. It downloads the verified
NVIDIA model archive in temporary staging and generates that GPU's four
TensorRT plans. The audited original RTX machine already has these files and
does not need bootstrap.

Do not copy `build/*.plan` files between GPU architectures or force-add this
directory to Git.
