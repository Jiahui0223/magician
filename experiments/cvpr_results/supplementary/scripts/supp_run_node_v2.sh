#!/bin/bash
# Start N v2 workers per GPU on this node (memory-reserved claims, see supp_worker_v2.sh). Usage: supp_run_node_v2.sh N JOBFILE...
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene; cd $R
W=$R/work_dirs/cvpr_results/supplementary/cl; N=$1; shift
echo "V2_NODE_START $(hostname -s) n_per_gpu=$N deadline=${DEADLINE:-none} no_b3=${NO_B3:-0} jobs=$* $(date '+%F %T')" >> $W/logs/chain.log
for g in 0 1 2 3; do for i in $(seq $N); do bash $R/experiments/cvpr_results/supplementary/scripts/supp_worker_v2.sh $g "$@" > /dev/null 2>&1 & sleep 4; done; done
wait
echo "V2_NODE_DONE $(hostname -s) $(date '+%F %T')" >> $W/logs/chain.log
