#!/bin/bash
# T4-R1 outdoor fixed states (latent re-encoded at every state): confirm (Dev-5, main) then explore (Train). Tags are O_EXCL-claimed in
# t4_fixed.main, so any number of workers can share group lr1. Usage: t4r1_fixed_worker.sh GPU WID
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene; cd $R
S2E=/bsuscratch/jiahuizhang/envs/seen2scene; T4=$R/experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/table4
L=$R/work_dirs/cvpr_results/exp9_ablation_qualitative/table4/fixed/logs; mkdir -p $L
export LD_PRELOAD=$S2E/lib/libtbb.so LD_LIBRARY_PATH=$S2E/lib PYTHONPATH=$R CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
g=$1; w=$2; H=$(hostname -s)
for s in confirm explore; do
  echo "LR1_START $s $H gpu$g w$w $(date '+%F %T')" >> $L/worker_chain_lr1.log
  CUDA_VISIBLE_DEVICES=$g $S2E/bin/python $T4/t4r1_fixed.py --set $s --group lr1 --ckpts T0,T4E,T4L >> $L/lr1_${H}_g${g}_w${w}.log 2>&1
  echo "LR1_END $s rc $? $H gpu$g w$w $(date '+%F %T')" >> $L/worker_chain_lr1.log
done
