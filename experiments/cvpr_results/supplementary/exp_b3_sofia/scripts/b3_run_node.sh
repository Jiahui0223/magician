#!/bin/bash
# B3 -- start N B3 workers per GPU on this node (default 1, next to the A1 / A3 workers). On a node that runs dunnottar jobs the
# workers first wait until all A1 / A3 dunnottar records exist (dunnottar must be alone on its GPU).
# Usage: b3_run_node.sh JOBFILE [N_PER_GPU] [WAIT_DUN_JOBFILE]
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene; cd $R
Q=$R/experiments/cvpr_results/supplementary/exp_b3_sofia/scripts/b3_queue.sh
W=$R/work_dirs/cvpr_results/supplementary/cl; EPI=$R/work_dirs/cvpr_results/supplementary/episodes; host=$(hostname -s)
JF=$(readlink -f $1); N=${2:-1}; DUN=${3:+$(readlink -f $3)}
if [ -n "$DUN" ]; then
  while true; do
    left=0
    while read -r m s k; do [ -z "$m" ] && continue; [ -f $EPI/$m/${s}_s$k.json ] || [ -f $W/claims/${m}_${s}_${k}.gaveup ] || left=1; done < $DUN
    [ $left = 0 ] && break; sleep 60
  done
fi
echo "B3_NODE_START $host n_per_gpu=$N jobs=$JF $(date '+%F %T')" >> $W/logs/chain.log
for g in 0 1 2 3; do for i in $(seq $N); do bash $Q $g $JF > /dev/null 2>&1 & sleep 3; done; done
wait
echo "B3_NODE_DONE $host $(date '+%F %T')" >> $W/logs/chain.log
