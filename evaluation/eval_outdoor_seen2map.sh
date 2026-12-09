#!/usr/bin/env bash
# Closed-loop evaluation of Seen2Map on one Macarons++ episode (MAGICIAN protocol, 100 steps) with the frozen paper chain:
# simulator experiments/exp6_v3/ablation_study/experiment_D_h3_lookahead/scripts/sim_out_d.py (magician env) -> planner child
# d_out_planner.py (seen2map env), policy d1, configuration experiments/exp6_v3/ablation_study/experiment_D_h3_lookahead/
# configs/d_config.yaml (checksum-protected). Identical to the "V3-T0-D1" launch in
# experiments/cvpr_results/fig/experiments/closed_loop/MODEL_REGISTRY.yaml.
#
#   bash evaluation/eval_outdoor_seen2map.sh SCENE START [OUT_ROOT]     # START = official start index 0..4
#   bash evaluation/eval_outdoor_seen2map.sh colosseum 0
#
# Settings:
#   MAGICIAN_PY           Python of the magician environment (default: <conda base>/envs/magician/bin/python)
#   CKPT                  model weights (default work_dirs/checkpoints/seen2map.pt)
#   MOVES                 number of steps (default 100, the protocol budget)
#   CUDA_VISIBLE_DEVICES  GPU for simulator and planner (default 0). The planner needs 2-7 GB on most scenes; dunnottar
#                         peaks at ~40 GB and must have a GPU to itself. Run at most one or two episodes per GPU.
# The planner child's Python is taken from SEEN2SCENE_PYTHON in experiments/exp3b_macaronspp_transfer/m_t6_common.py.
set -euo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$R"
[[ $# -ge 2 ]] || { sed -n '2,17p' "$0"; exit 1; }
SCENE=$1; START=$2; OUT_ROOT="${3:-work_dirs/eval_seen2map/outdoor/V2M}"
CKPT="${CKPT:-work_dirs/checkpoints/seen2map.pt}"; MOVES="${MOVES:-100}"
CONDA_BASE="$(dirname "$(dirname "${CONDA_EXE:-$(command -v conda)}")")"
MAGICIAN_PY="${MAGICIAN_PY:-${CONDA_BASE}/envs/magician/bin/python}"
[[ -x "$MAGICIAN_PY" ]] || { echo "ERROR: set MAGICIAN_PY to the python of the magician environment" >&2; exit 1; }
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$OUT_ROOT"
# the simulator runs with a clean environment; it builds the planner child's environment itself
env -u LD_PRELOAD -u PYTHONPATH -u T3_CKPT -u V4_P1_MODE -u V3_CKPT -u V4_CKPT "$MAGICIAN_PY" \
  experiments/exp6_v3/ablation_study/experiment_D_h3_lookahead/scripts/sim_out_d.py \
  --v3-ckpt "$CKPT" --policy d1 --group V2M --scene "$SCENE" --start "$START" --moves "$MOVES" --root "$(realpath -m "$OUT_ROOT")"
