#!/bin/bash
# Submit job NAME with PLAN only when sbatch --test-only says it starts now WITHOUT preempting anyone; poll every 5 min for at most
# MAXH hours or until every replay of the R2 sets is done. A submitted job that is not RUNNING after 90 s is cancelled.
NAME=$1; PLAN=$2; MAXH=${3:-6}
E=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/experiments/cvpr_results/fig/experiments/efficiency/exp8_r2
W=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/work_dirs/cvpr_results/efficiency/exp8_r2
t_end=$(( $(date +%s) + MAXH * 3600 ))
while [ $(date +%s) -lt $t_end ]; do
  nd=$(ls $W/runs/*/*/summary.json $W/runs_in/*/*/summary.json $W/runs_in_magown/*/*/summary.json 2>/dev/null | wc -l)
  if [ "$nd" -ge 108 ]; then echo "$(date '+%T') all 108 replays done; stop"; exit 0; fi
  out=$(sbatch --test-only -p gpu --no-requeue -t 14:00:00 -J $NAME $E/scripts/r2_job.sbatch $PLAN 2>&1)
  st=$(echo "$out" | grep -o "start at [0-9T:-]*" | cut -d' ' -f3)
  now=$(date +%s); ts=$(date -d "${st/T/ }" +%s 2>/dev/null || echo 0)
  if ! echo "$out" | grep -q Preempts && [ "$ts" -gt 0 ] && [ $((ts - now)) -lt 120 ]; then
    jid=$(sbatch -p gpu --no-requeue -t 14:00:00 -J $NAME $E/scripts/r2_job.sbatch $PLAN | awk '{print $4}')
    sleep 90
    s=$(squeue -h -j $jid -o %T)
    if [ "$s" = RUNNING ]; then echo "$(date '+%T') submitted $jid RUNNING on $(squeue -h -j $jid -o %N)"; exit 0; fi
    scancel $jid; echo "$(date '+%T') $jid not running ($s) -> cancelled"
  else
    echo "$(date '+%T') not yet ($nd/108 done): $(echo "$out" | tail -n 1 | cut -c1-120)"
  fi
  sleep 300
done
echo "$(date '+%T') gave up after $MAXH h"
