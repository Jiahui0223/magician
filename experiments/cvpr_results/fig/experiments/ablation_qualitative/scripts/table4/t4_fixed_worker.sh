#!/bin/bash
# EXP9 Table 4 V2 fixed-state worker: runs t4_fixed.py (D1 outdoor, H0 indoor; cores T0, T4E, T4L) over the confirm, explore and indoor sets.
# Tags are claimed with O_EXCL inside t4_fixed.py, so any number of workers on any node can share the group. Usage: t4_fixed_worker.sh GPU WID
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene; cd $R
S2E=/bsuscratch/jiahuizhang/envs/seen2scene
T4=$R/experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/table4
L=$R/work_dirs/cvpr_results/exp9_ablation_qualitative/table4/fixed/logs; mkdir -p $L
export LD_PRELOAD=$S2E/lib/libtbb.so LD_LIBRARY_PATH=$S2E/lib PYTHONPATH=$R CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
g=$1; w=$2; H=$(hostname -s)
for s in confirm explore indoor; do
  echo "START $s $H gpu$g w$w $(date '+%F %T')" >> $L/worker_chain.log
  CUDA_VISIBLE_DEVICES=$g $S2E/bin/python $T4/t4_fixed.py --set $s --group main --ckpts T0,T4E,T4L >> $L/main_${H}_g${g}_w${w}.log 2>&1
  echo "END $s rc $? $H gpu$g w$w $(date '+%F %T')" >> $L/worker_chain.log
done
