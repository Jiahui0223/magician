#!/bin/bash
# After the Fig. 5 timing on gpu114 GPU2 ends (its chained 3-worker closed loop is skipped by the flag SKIP_gpu114_g2), start ONE
# exclusive dunnottar worker there (dunnottar list first, then the rest list) to halve the dunnottar tail. Claims prevent duplicates.
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene; cd $R
L=$R/work_dirs/cvpr_results/exp9_ablation_qualitative/logs; J=$R/work_dirs/cvpr_results/exp9_ablation_qualitative/jobs
until grep -q "T9_SKIPPED gpu114 gpu2" $L/t9_chain.log; do sleep 60; done
rm -f $L/SKIP_gpu114_g2
bash $R/experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/table3_k/t9_closed_loop.sh 2 1 $J/t9_dun.txt,$J/t9_rest.txt
