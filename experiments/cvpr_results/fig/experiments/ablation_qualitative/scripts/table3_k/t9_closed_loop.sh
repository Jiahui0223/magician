#!/bin/bash
# EXP9 Table 3 closed-loop workers on ONE GPU (Table 1 queue t1_queue.sh: closed loop -> official coverage replay (bitwise) ->
# canonical record; noclobber claims; <= 3 tries; resumable). Usage: t9_closed_loop.sh GPU NWORKERS LIST[,LIST2]
#   each worker runs the lists in order (e.g. dunnottar list first, then the rest list).
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene; cd $R
Q=$R/experiments/cvpr_results/fig/experiments/closed_loop/scripts/t1_queue.sh
L=$R/work_dirs/cvpr_results/exp9_ablation_qualitative/logs; mkdir -p $L
g=$1; n=$2; lists=${3//,/ }
[ -f $L/SKIP_$(hostname -s)_g$g ] && { echo "T9_SKIPPED $(hostname -s) gpu$g (flag $L/SKIP_$(hostname -s)_g$g) $(date '+%F %T')" >> $L/t9_chain.log; exit 0; }
echo "T9_START $(hostname -s) gpu$g workers $n lists $3 pid $$ $(date '+%F %T')" >> $L/t9_chain.log
for w in $(seq 1 $n); do
  ( for f in $lists; do bash $Q $g $f; done; echo "T9_WORKER_END $(hostname -s) gpu$g w$w $(date '+%F %T')" >> $L/t9_chain.log ) > /dev/null 2>&1 &
  sleep 3
done
wait
echo "T9_DONE $(hostname -s) gpu$g $(date '+%F %T')" >> $L/t9_chain.log
