#!/bin/bash
# EXP9 Table 4 closed loops for ONE model id on ONE GPU via the Table 1 queue (t1_queue.sh: closed loop -> official coverage replay
# (bitwise) -> canonical record; noclobber claims; <= 3 tries; resumable).
# Usage: t4_closed_loop.sh MODEL_ID GPU MODE
#   MODE dun  : 1 worker runs the dunnottar list alone (peak ~40 GB), then the rest list; once the dunnottar list is exhausted
#               2 more rest-list workers are added on the same GPU.
#   MODE rest : 3 rest-list workers.
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene; cd $R
Q=$R/experiments/cvpr_results/fig/experiments/closed_loop/scripts/t1_queue.sh
C=$R/experiments/cvpr_results/fig/experiments/ablation_qualitative/configs
L=$R/work_dirs/cvpr_results/exp9_ablation_qualitative/logs; mkdir -p $L
M=$1; g=$2; mode=$3; H=$(hostname -s)
DUN=$C/jobs_${M}_dun.txt; REST=$C/jobs_${M}_rest.txt
log() { echo "$1 $M $H gpu$g $(date '+%F %T')" >> $L/t4_chain.log; }
log "T4CL_START mode=$mode pid=$$"
if [ "$mode" = dun ]; then
  bash $Q $g $DUN > /dev/null 2>&1
  log "T4CL_DUN_LIST_EXHAUSTED"
  for w in 2 3; do ( bash $Q $g $REST; log "T4CL_WORKER_END w$w" ) > /dev/null 2>&1 & sleep 3; done
  bash $Q $g $REST > /dev/null 2>&1; log "T4CL_WORKER_END w1"
else
  for w in 1 2 3; do ( bash $Q $g $REST; log "T4CL_WORKER_END w$w" ) > /dev/null 2>&1 & sleep 3; done
fi
wait
log "T4CL_DONE"
