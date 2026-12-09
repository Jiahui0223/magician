#!/usr/bin/env bash
# One-command setup of the `magician` conda environment (closed-loop simulator and evaluator).
#
#   bash env/setup_magician.sh                                   # conda env named "magician"
#   ENV_PREFIX=/path/to/envs/magician bash env/setup_magician.sh # or: create it at a path
#
# Requirements: Linux x86-64, conda >= 23.1, an NVIDIA driver for CUDA 11.8 (>= 520), and a CUDA 11.8 toolkit (nvcc)
# for building PyTorch3D, e.g. `module load cuda11.8/toolkit` or CUDA_HOME=/usr/local/cuda-11.8. At run time no CUDA
# toolkit is needed: the torch 2.6.0+cu118 wheels bundle the CUDA runtime.
#
# GPU-specific settings:
#   TORCH_CUDA_ARCH_LIST  architectures PyTorch3D is compiled for. Default "6.0;7.0;8.0;8.9" (P100, V100, A100, L40S),
#                         which is what the paper runs used; add "9.0" for H100.
#   MAX_JOBS              parallel compile jobs; lower it if the build runs out of memory.
#
# The simulator also needs the MAGICIAN code (it imports `macarons`); see env/README.md.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="${ENV_NAME:-magician}"
ENV_PREFIX="${ENV_PREFIX:-}"
PYTORCH3D_COMMIT="${PYTORCH3D_COMMIT:-75ebeeaea0908c5527e7b1e305fbc7681382db47}"   # PyTorch3D 0.7.8
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-6.0;7.0;8.0;8.9}"
export MAX_JOBS="${MAX_JOBS:-8}"
CONDA="${CONDA_EXE:-$(command -v conda || true)}"
[[ -x "${CONDA}" ]] || { echo "ERROR: conda not found (set CONDA_EXE)" >&2; exit 1; }
source "$(dirname "$(dirname "${CONDA}")")/etc/profile.d/conda.sh"
command -v nvcc >/dev/null 2>&1 || { echo "ERROR: nvcc (CUDA 11.8 toolkit) not on PATH; needed to build PyTorch3D" >&2; exit 1; }
nvcc --version | grep -q "release 11.8" || echo "WARNING: nvcc is not CUDA 11.8; PyTorch3D must match torch's CUDA 11.8" >&2

if [[ -n "${ENV_PREFIX}" ]]; then TARGET=(--prefix "${ENV_PREFIX}"); WHERE="${ENV_PREFIX}"; else TARGET=(--name "${ENV_NAME}"); WHERE="${ENV_NAME}"; fi
if conda env list | awk '{print $1; print $NF}' | grep -qxF -- "${WHERE}"; then
  echo "ERROR: environment ${WHERE} already exists; remove it or choose another ENV_NAME / ENV_PREFIX" >&2; exit 1
fi

echo "== 1/4 create ${WHERE} from env/magician.yml (Python 3.9, gcc 11.4, torch 2.6.0+cu118 and pinned pip packages)"
conda env create "${TARGET[@]}" --file "${HERE}/magician.yml"
conda activate "${WHERE}"

echo "== 2/4 runtime hook (rtree needs libspatialindex_c from the environment)"
mkdir -p "${CONDA_PREFIX}/etc/conda/activate.d"
echo 'export SPATIALINDEX_C_LIBRARY="${CONDA_PREFIX}/lib/libspatialindex_c.so"' > "${CONDA_PREFIX}/etc/conda/activate.d/zz_magician_env.sh"
conda deactivate; conda activate "${WHERE}"

echo "== 3/4 build PyTorch3D ${PYTORCH3D_COMMIT:0:8} for TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}"
FORCE_CUDA=1 pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git@${PYTORCH3D_COMMIT}"

echo "== 4/4 check"
python "${HERE}/check_env.py" magician
echo "done: conda activate ${WHERE}"
