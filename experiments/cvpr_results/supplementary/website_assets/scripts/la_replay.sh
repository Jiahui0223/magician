#!/bin/bash
# Website 'Looking Ahead' -- launcher of la_replay.py on ONE L40S (read-only replay; approved by the user 2026-12-06).
# Environment = the frozen planner children: seen2scene env, libtbb preload, PYTHONPATH = repo, T3_P1_MODE=b2, D_POLICY=d1,
# V3_CKPT = V3-T0 final.pt; indoor also D_CONFIG = EXP7 d_config_mp3d.yaml (outdoor reads the D-v1 config itself).
# Threads capped at 2 (user rule); one state per python process, states sequential.
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene
S2E=/bsuscratch/jiahuizhang/envs/seen2scene
PY=$R/experiments/cvpr_results/supplementary/website_assets/scripts/la_replay.py
LOG=$R/work_dirs/cvpr_results/supplementary/website_assets/looking_ahead/replay/logs
mkdir -p $LOG
cd $R
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
echo "host $(hostname -s) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES $(nvidia-smi -i $CUDA_VISIBLE_DEVICES --query-gpu=name,memory.used --format=csv,noheader)" | tee -a $LOG/launcher.log
while read -r DOM SC ST T; do
  [ -z "$DOM" ] && continue
  echo "=== $DOM $SC $ST $T start $(date '+%F %T')" | tee -a $LOG/launcher.log
  t0=$(date +%s)
  LD_PRELOAD=$S2E/lib/libtbb.so LD_LIBRARY_PATH=$S2E/lib PYTHONPATH=$R PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    T3_P1_MODE=b2 D_POLICY=d1 V3_CKPT=$R/work_dirs/exp6_v3/task0_vae/checkpoints/final.pt \
    D_CONFIG=$R/experiments/cvpr_results/fig/experiments/mp3d_uav/configs/d_config_mp3d.yaml \
    $S2E/bin/python $PY $DOM $SC $ST $T > $LOG/${DOM}_${SC}_s${ST}_t${T}.log 2>&1
  echo "=== $DOM $SC $ST $T exit $? wall $(( $(date +%s) - t0 ))s" | tee -a $LOG/launcher.log
done < ${STATES:-$R/experiments/cvpr_results/supplementary/website_assets/scripts/la_states.txt}
