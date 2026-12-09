#!/usr/bin/env bash
# Closed-loop evaluation of Seen2Map on one Matterport3D floor (150 steps) with the frozen paper chain:
# simulator experiments/cvpr_results/fig/experiments/mp3d_uav/scripts/sim_in_d.py (magician env) -> planner child
# d_in_planner.py (seen2map env), policy d1, configuration .../mp3d_uav/configs/d_config_mp3d.yaml (checksum-protected).
# Identical to the "OURS" job of experiments/cvpr_results/fig/experiments/mp3d_uav/scripts/mp3d_queue.sh.
#
#   bash evaluation/eval_indoor_seen2map.sh SCAN LEVEL START [OUT_DIR]
#   (the units of the paper: data/seen2map/benchmark/mp3d/manifests and the MP3D-150 manifest of EXP7)
#
# Settings:
#   MAGICIAN_PY           Python of the magician environment (default: <conda base>/envs/magician/bin/python)
#   CKPT                  model weights (default work_dirs/checkpoints/seen2map.pt)
#   MOVES                 number of steps (default 150)
#   CUDA_VISIBLE_DEVICES  GPU for simulator and planner (default 0); at most one or two episodes per GPU.
# The planner child's Python is taken from SEEN2SCENE_PYTHON in experiments/exp3b_macaronspp_transfer/m_t6_common.py.
set -euo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$R"
[[ $# -ge 3 ]] || { sed -n '2,15p' "$0"; exit 1; }
SCAN=$1; LEVEL=$2; START=$3; OUT="${4:-work_dirs/eval_seen2map/indoor/OURS}"
CKPT="${CKPT:-work_dirs/checkpoints/seen2map.pt}"; MOVES="${MOVES:-150}"
CONDA_BASE="$(dirname "$(dirname "${CONDA_EXE:-$(command -v conda)}")")"
MAGICIAN_PY="${MAGICIAN_PY:-${CONDA_BASE}/envs/magician/bin/python}"
[[ -x "$MAGICIAN_PY" ]] || { echo "ERROR: set MAGICIAN_PY to the python of the magician environment" >&2; exit 1; }
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$OUT"
env -u LD_PRELOAD -u PYTHONPATH "$MAGICIAN_PY" experiments/cvpr_results/fig/experiments/mp3d_uav/scripts/sim_in_d.py \
  --v3-ckpt "$CKPT" --scan "$SCAN" --level "$LEVEL" --start "$START" --group V2M --moves "$MOVES" --out "$(realpath -m "$OUT")"
