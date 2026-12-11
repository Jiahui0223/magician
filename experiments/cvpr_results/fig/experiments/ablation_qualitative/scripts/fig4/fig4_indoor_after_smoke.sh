#!/bin/bash
# Run the Fig. 4 indoor replays on gpu114 GPU 0 right after the Table 4 smoke chain on that GPU has finished.
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene; cd $R
LOG=$R/work_dirs/cvpr_results/exp9_ablation_qualitative/table4/smoke_chain_gpu114_g0.log
until grep -q "^end " $LOG 2>/dev/null; do sleep 60; done
bash $R/experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/fig4/fig4_indoor_replay.sh 0
echo "fig4 indoor replays done $(date '+%F %T')" >> $R/work_dirs/cvpr_results/exp9_ablation_qualitative/fig4/indoor/logs/launcher.log
