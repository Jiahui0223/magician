#!/bin/bash
# Table 4 alignment T4-R1 (2026-11-14): main chain on ONE GPU (gpu115 GPU0, setsid inside job 3497835):
#   1) Explicit-only LR1 reuse check (2 episodes, 2 workers)  2) Latent-only LR1 (dunnottar alone, then 3 rest workers)
#   3) Full LR1 (same). Uses the Table 1 queue (t1_queue.sh: closed loop -> official replay (bitwise) -> canonical record; claims).
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene; cd $R
Q=$R/experiments/cvpr_results/fig/experiments/closed_loop/scripts/t1_queue.sh; C=$R/experiments/cvpr_results/fig/experiments/ablation_qualitative/configs
T4=$R/experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/table4
L=$R/work_dirs/cvpr_results/exp9_ablation_qualitative/logs; mkdir -p $L
g=$1; H=$(hostname -s)
log() { echo "$1 $H gpu$g $(date '+%F %T')" >> $L/t4r1_chain.log; }
log "T4R1_CHAIN_START pid=$$"
( bash $Q $g $C/jobs_V3-T0-EXPLICIT-ONLY-D1-LR1_check.txt ) > /dev/null 2>&1 & sleep 3
bash $Q $g $C/jobs_V3-T0-EXPLICIT-ONLY-D1-LR1_check.txt > /dev/null 2>&1; wait
log "T4R1_CHECK_DONE"
for M in V3-T0-LATENT-ONLY-D1-LR1 V3-T0-D1-LR1; do bash $T4/t4_closed_loop.sh $M $g dun; log "T4R1_MODEL_DONE $M"; done
log "T4R1_CHAIN_DONE"
