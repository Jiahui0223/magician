#!/bin/bash
# Start N v6 workers per GPU on this node (v6 = v5 + planning-depth / GT-depth models, 2026-11-21). Raises the soft RLIMIT_NPROC (default
# 4096 per user and node; hard limit 2060344) to 32768 first: at 16 jobs per node the planner / simulator thread pools (torch, OpenBLAS)
# exceeded 4096 and new processes died in OpenBLAS thread creation (2026-11-19 17:23-17:37). No effect on any computation.
# Usage: supp_run_node_v3.sh N JOBFILE...
ulimit -Su 8192 || exit 1   # safety margin only; actual use is kept far below 4096 (1-2 jobs per GPU)
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene; cd $R
W=$R/work_dirs/cvpr_results/supplementary/cl; N=$1; shift
echo "V6_NODE_START $(hostname -s) gpus=${GPUS:-0 1 2 3} n_per_gpu=$N ulimit_u=$(ulimit -Su) deadline=${DEADLINE:-none} no_b3=${NO_B3:-0} maxj=${MAXJ:-1} caps=${CAPS:-0} jobs=$* $(date '+%F %T')" >> $W/logs/chain.log
for g in ${GPUS:-0 1 2 3}; do for i in $(seq $N); do bash $R/experiments/cvpr_results/supplementary/scripts/supp_worker_v6.sh $g "$@" > /dev/null 2>&1 & sleep 4; done; done
wait
echo "V6_NODE_DONE $(hostname -s) $(date '+%F %T')" >> $W/logs/chain.log
