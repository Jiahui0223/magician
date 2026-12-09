#!/usr/bin/env bash
# One-command setup of the `seen2map` conda environment (Seen2Map model, training and planner).
#
#   bash env/setup_seen2map.sh                                   # conda env named "seen2map"
#   ENV_PREFIX=/path/to/envs/seen2map bash env/setup_seen2map.sh # or: create it at a path
#   WITH_UPSTREAM=1 bash env/setup_seen2map.sh                   # also build the CUDA extensions of the upstream code
#
# Requirements: Linux x86-64, conda >= 23.1, an NVIDIA driver for CUDA 12.0 (>= 525). Tested on CentOS 7 (glibc 2.17)
# with P100, V100, A100 and L40S GPUs. The PyTorch build itself needs no GPU-specific change.
#
# GPU-specific settings (only used with WITH_UPSTREAM=1, when fvdb / torchsparse / flash-attn are compiled):
#   TORCH_CUDA_ARCH_LIST  compute capability of your GPU(s): P100 "6.0", V100 "7.0", A100 "8.0", L40S "8.9", H100 "9.0";
#                         several at once, e.g. "7.0;8.0;8.9". flash-attn needs >= 8.0 (Ampere or newer).
#   MAX_JOBS              parallel compile jobs; lower it (e.g. 4) if the build runs out of memory.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="${ENV_NAME:-seen2map}"
ENV_PREFIX="${ENV_PREFIX:-}"
WITH_UPSTREAM="${WITH_UPSTREAM:-0}"
CONDA="${CONDA_EXE:-$(command -v conda || true)}"
[[ -x "${CONDA}" ]] || { echo "ERROR: conda not found (set CONDA_EXE)" >&2; exit 1; }
source "$(dirname "$(dirname "${CONDA}")")/etc/profile.d/conda.sh"

if [[ -n "${ENV_PREFIX}" ]]; then TARGET=(--prefix "${ENV_PREFIX}"); WHERE="${ENV_PREFIX}"; else TARGET=(--name "${ENV_NAME}"); WHERE="${ENV_NAME}"; fi
if conda env list | awk '{print $1; print $NF}' | grep -qxF -- "${WHERE}"; then
  echo "ERROR: environment ${WHERE} already exists; remove it or choose another ENV_NAME / ENV_PREFIX" >&2; exit 1
fi

echo "== 1/4 create ${WHERE} from env/seen2map.yml (conda + pip packages, exact versions)"
conda env create "${TARGET[@]}" --file "${HERE}/seen2map.yml"
conda activate "${WHERE}"

echo "== 2/4 runtime hook: the environment's lib/ first on LD_LIBRARY_PATH and its libtbb preloaded (as in every paper run)"
mkdir -p "${CONDA_PREFIX}/etc/conda/activate.d" "${CONDA_PREFIX}/etc/conda/deactivate.d"
cat > "${CONDA_PREFIX}/etc/conda/activate.d/seen2map-runtime.sh" <<'EOF'
export SEEN2MAP_OLD_LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export SEEN2MAP_OLD_LD_PRELOAD="${LD_PRELOAD:-}"
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export LD_PRELOAD="${CONDA_PREFIX}/lib/libtbb.so${LD_PRELOAD:+:${LD_PRELOAD}}"
EOF
cat > "${CONDA_PREFIX}/etc/conda/deactivate.d/seen2map-runtime.sh" <<'EOF'
export LD_LIBRARY_PATH="${SEEN2MAP_OLD_LD_LIBRARY_PATH:-}"; export LD_PRELOAD="${SEEN2MAP_OLD_LD_PRELOAD:-}"
unset SEEN2MAP_OLD_LD_LIBRARY_PATH SEEN2MAP_OLD_LD_PRELOAD
EOF
conda deactivate; conda activate "${WHERE}"

if [[ "${WITH_UPSTREAM}" == "1" ]]; then
  echo "== 3/4 optional CUDA extensions of the upstream Seen2Scene code (TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-default})"
  bash "${HERE}/install_fvdb_0_2_1.sh"          # with the multi-GPU patch in env/patches/
  bash "${HERE}/install_torchsparse_2_1_0.sh"
  bash "${HERE}/install_flash_attn_2_7_4.sh"
  bash "${HERE}/install_vdbfusion_0_1_6.sh"
else
  echo "== 3/4 skipped optional upstream extensions (set WITH_UPSTREAM=1 to build them)"
fi

echo "== 4/4 check"
python "${HERE}/check_env.py" seen2map
echo "done: conda activate ${WHERE}"
