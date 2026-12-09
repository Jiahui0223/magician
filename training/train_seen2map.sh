#!/usr/bin/env bash
# Train the Seen2Map model from scratch: the shared V3 trainer with --arm t0 and the frozen configuration
# experiments/exp6_v3/configs/train_v3.json (40,000 steps, global batch 64 views, AdamW 1e-4, bf16, EMA 0.999, seed 0).
# Paper run: 4 x L40S (48 GB) on one node, about 16 h. Run inside the `seen2map` environment.
#
#   bash training/train_seen2map.sh                          # NGPU GPUs of this node -> $OUT
#   OUT=work_dirs/my_run NGPU=2 bash training/train_seen2map.sh
#   NGPU=1 SMOKE=short bash training/train_seen2map.sh       # pipeline check: a few steps on one GPU, finite loss
#
# GPU-specific settings:
#   NGPU             number of GPUs (torchrun ranks). The global batch is fixed by the configuration and split across the
#                    ranks, so with fewer GPUs each GPU holds more views (4 GPUs: 16 views per GPU).
#   CUDA_VISIBLE_DEVICES   which GPUs to use (default: the first NGPU).
#   OMP_NUM_THREADS  CPU threads per rank (paper: 6); keep NGPU x OMP_NUM_THREADS below the number of CPU cores.
#
# After a full run the frozen selection rule (lowest normalised energy score on the held-out selection states, evaluated
# every 5,000 steps; ties -> later step) is applied and the chosen EMA checkpoint is copied to $OUT/final.pt.
set -euo pipefail

R="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"      # repository root
cd "$R"
NGPU="${NGPU:-4}"
OUT="${OUT:-work_dirs/train_seen2map/runs/main}"
SMOKE="${SMOKE:-none}"                                    # none | short | overfit | profile
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="${R}${PYTHONPATH:+:${PYTHONPATH}}"
if [[ -n "${CONDA_PREFIX:-}" && "${LD_PRELOAD:-}" != *libtbb.so* && -e "${CONDA_PREFIX}/lib/libtbb.so" ]]; then
  # runtime of every paper run (env/setup_seen2map.sh installs the same as an activation hook)
  export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  export LD_PRELOAD="${CONDA_PREFIX}/lib/libtbb.so${LD_PRELOAD:+:${LD_PRELOAD}}"
fi

# never write into the runs of the paper
case "$(realpath -m "$OUT")" in
  "$(realpath -m work_dirs/exp6_v3)"/*) echo "ERROR: OUT points into work_dirs/exp6_v3 (the paper runs); choose another OUT" >&2; exit 1 ;;
esac
mkdir -p "$OUT"
echo "start $(date '+%F %T') $(hostname -s) NGPU=${NGPU} GPUs=${CUDA_VISIBLE_DEVICES:-all} smoke=${SMOKE} out=${OUT}" | tee -a "$OUT/train_seen2map.log"

torchrun --standalone --nproc_per_node "$NGPU" experiments/exp6_v3/task0_vae/scripts/train.py \
  --out "$OUT" --smoke "$SMOKE" 2>&1 | tee -a "$OUT/train_seen2map.log"

if [[ "$SMOKE" == "none" ]]; then
  python - "$OUT" <<'PY'
import json, os, shutil, sys
from seen2scene.v3 import trainer as T          # the package still imports itself as seen2scene
run = sys.argv[1]
sc = T.selection_score([json.loads(x) for x in open(os.path.join(run, "eval.jsonl"))])
best = min(sc.values()); step = max(k for k, v in sc.items() if v == best)
src, dst = os.path.join(run, f"ema_{step:06d}.pt"), os.path.join(run, "final.pt")
if os.path.exists(dst):
    sys.exit(f"{dst} exists; not overwritten")
shutil.copy2(src, dst)
print(f"selected EMA step {step} (score {best:.4f}) -> {dst}")
PY
fi
