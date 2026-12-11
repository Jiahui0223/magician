#!/bin/bash
# Submit the 3rd pool job (r2_C2) only when sbatch --test-only says it starts now WITHOUT preempting anyone; give up when the pool is
# fully claimed. A submitted job that does not reach RUNNING within 90 s is cancelled (it could otherwise preempt later).
E=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/experiments/cvpr_results/fig/experiments/efficiency/exp8_r2
W=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/work_dirs/cvpr_results/efficiency/exp8_r2
N=$(grep -c . $E/configs/r2_pool_C.txt)
while true; do
  nc=$(ls $W/claims 2>/dev/null | wc -l)
  if [ "$nc" -ge "$N" ]; then echo "$(date '+%T') pool fully claimed ($nc/$N); stop"; exit 0; fi
  out=$(sbatch --test-only -p gpu --no-requeue -t 14:00:00 -J r2_C2 $E/scripts/r2_job.sbatch $E/configs/r2_JC2.txt 2>&1)
  st=$(echo "$out" | grep -o "start at [0-9T:-]*" | cut -d' ' -f3)
  now=$(date +%s); ts=$(date -d "${st/T/ }" +%s 2>/dev/null || echo 0)
  if ! echo "$out" | grep -q Preempts && [ "$ts" -gt 0 ] && [ $((ts - now)) -lt 120 ]; then
    jid=$(sbatch -p gpu --no-requeue -t 14:00:00 -J r2_C2 $E/scripts/r2_job.sbatch $E/configs/r2_JC2.txt | awk '{print $4}')
    sleep 90
    s=$(squeue -h -j $jid -o %T)
    if [ "$s" = RUNNING ]; then echo "$(date '+%T') submitted $jid RUNNING"; exit 0; fi
    scancel $jid; echo "$(date '+%T') $jid not running ($s) -> cancelled"
  else
    echo "$(date '+%T') not yet: $(echo "$out" | tail -n 2 | tr '\n' ' ' | cut -c1-160)"
  fi
  sleep 600
done
