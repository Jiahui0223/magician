#!/bin/bash
# EXP9 Table 4: wait until this node's 4 GPUs carry no compute process (Table 3 closed loops / Fig. 4 replays finished; checked twice,
# 2 min apart), then run the README S2 pipeline smoke (4 ranks, 2 steps) and, if it exits 0, the formal 40K run of ARM.
# Usage (on the node, via setsid): t4_launch_when_free.sh ARM
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene; cd $R
T4=$R/experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/table4
W=$R/work_dirs/cvpr_results/exp9_ablation_qualitative/table4
ARM=$1; LOG=$W/launch_${ARM}_$(hostname -s).log; mkdir -p $W/$ARM/runs/main $W/$ARM/smoke/pipe2
busy() { nvidia-smi --query-compute-apps=pid --format=csv,noheader -i 0,1,2,3 | grep -c .; }
echo "waiting $(date '+%F %T') on $(hostname -s)" >> $LOG
while true; do
  if [ "$(busy)" = 0 ]; then sleep 120; [ "$(busy)" = 0 ] && break; fi
  sleep 120
done
echo "node free $(date '+%F %T'); S2 pipeline smoke" >> $LOG
CUDA_VISIBLE_DEVICES=0,1,2,3 bash $T4/train_t4.sh $ARM $W/$ARM/smoke/pipe2 --override steps=2 eval_every=1 ckpt_every=1 eval_views=32
rc=$?; echo "S2 rc $rc $(date '+%F %T') | $(tail -n 1 $W/$ARM/smoke/pipe2/train.log)" >> $LOG
[ $rc = 0 ] || { echo "STOP: S2 failed, formal run not started" >> $LOG; exit 1; }
echo "formal 40K start $(date '+%F %T')" >> $LOG
CUDA_VISIBLE_DEVICES=0,1,2,3 bash $T4/train_t4.sh $ARM $W/$ARM/runs/main
echo "formal end rc $? $(date '+%F %T')" >> $LOG
