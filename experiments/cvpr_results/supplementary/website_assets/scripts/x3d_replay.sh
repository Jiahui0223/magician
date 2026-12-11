#!/bin/bash
# Website '3D exploration' -- launcher of x3d_replay.py on ONE L40S (read-only inference replay of logged episodes).
# Environment = the frozen planner children (same as la_replay.sh): seen2scene env, libtbb preload, PYTHONPATH = repo, T3_P1_MODE=b2,
# D_POLICY=d1, V3_CKPT = V3-T0 final.pt; indoor also D_CONFIG = EXP7 d_config_mp3d.yaml. Threads capped at 2; episodes sequential.
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene
S2E=/bsuscratch/jiahuizhang/envs/seen2scene
PY=$R/experiments/cvpr_results/supplementary/website_assets/scripts/x3d_replay.py
LOG=$R/work_dirs/cvpr_results/supplementary/website_assets/3d_exploration/replay/logs
mkdir -p $LOG
cd $R
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
echo "host $(hostname -s) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader)" | tee -a $LOG/launcher.log
for E in "$@"; do
  set -- $(echo $E | tr ':' ' ')
  echo "=== $1 $2 $3 start $(date '+%F %T')" | tee -a $LOG/launcher.log
  t0=$(date +%s)
  LD_PRELOAD=$S2E/lib/libtbb.so LD_LIBRARY_PATH=$S2E/lib PYTHONPATH=$R PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    T3_P1_MODE=b2 D_POLICY=d1 V3_CKPT=$R/work_dirs/exp6_v3/task0_vae/checkpoints/final.pt \
    D_CONFIG=$R/experiments/cvpr_results/fig/experiments/mp3d_uav/configs/d_config_mp3d.yaml \
    $S2E/bin/python $PY $1 $2 $3 > $LOG/${1}_${2}_s${3}.log 2>&1
  echo "=== $1 $2 $3 exit $? wall $(( $(date +%s) - t0 ))s" | tee -a $LOG/launcher.log
done
