#!/bin/bash
# Supplementary closed loops -- start the workers of one node (4 GPUs, 3 workers each). Usage: supp_run_node.sh REST_JOBS [DUN_JOBS]
# With DUN_JOBS (dunnottar, planner peak ~40 GB, must be alone on its GPU): per GPU worker A runs DUN_JOBS first, then REST_JOBS;
# workers B / C start after 120 s once this GPU holds no unfinished dunnottar claim (same gate as closed_loop/scripts/run_t0d1.sh).
# Env DEADLINE is passed to the workers (no new claims after it).
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene; cd $R
Q=$R/experiments/cvpr_results/supplementary/scripts/supp_queue.sh
W=$R/work_dirs/cvpr_results/supplementary/cl; EPI=$R/work_dirs/cvpr_results/supplementary/episodes; host=$(hostname -s)
REST=$(readlink -f $1); DUN=${2:+$(readlink -f $2)}
gate() {
  while true; do
    busy=0
    for c in $W/claims/*_dunnottar_*.claim; do
      [ -f "$c" ] || continue; grep -q "^$host:$1:" "$c" || continue
      b=$(basename $c .claim); m=${b%_dunnottar_*}; k=${b##*_}
      [ -f $EPI/$m/dunnottar_s$k.json ] || busy=1
    done
    [ $busy = 0 ] && return; sleep 60
  done
}
echo "NODE_START $host deadline=${DEADLINE:-none} rest=$REST dun=${DUN:-none} $(date '+%F %T')" >> $W/logs/chain.log
for g in 0 1 2 3; do
  if [ -n "$DUN" ]; then
    (bash $Q $g $DUN; bash $Q $g $REST) > /dev/null 2>&1 & sleep 5
    (sleep 120; gate $g; bash $Q $g $REST) > /dev/null 2>&1 & sleep 2
    (sleep 120; gate $g; bash $Q $g $REST) > /dev/null 2>&1 & sleep 2
  else
    for w in a b c; do bash $Q $g $REST > /dev/null 2>&1 & sleep 3; done
  fi
done
wait
echo "NODE_DONE $host $(date '+%F %T')" >> $W/logs/chain.log
