#!/bin/bash
# A2 -- one exclusive-GPU timing worker (EXP8-R2 protocol: one planner process at a time on this GPU, nothing else of ours on the
# node). First a 10-step warm-up replay (excluded), then the shared run list in order; run-level claims let the 4 workers of the
# node share the list. Before every replay the node load and the number of compute processes on this GPU are logged (must be 0).
# Usage: a2_worker.sh GPU RUNLIST   (lines: METHOD SRC SCENE START)
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene; cd $R
W=$R/work_dirs/cvpr_results/supplementary/a2_time; S=$R/experiments/cvpr_results/supplementary/exp_a2_time_to_target/scripts
PY="env -u LD_PRELOAD -u PYTHONPATH /bsuscratch/jiahuizhang/envs/magician/bin/python"
g=$1; host=$(hostname -s); LOG=$W/logs/worker_${host}_g$g.log
export CUDA_VISIBLE_DEVICES=$g
echo "start $(date '+%F %T') host $host gpu $g $(nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader -i $g)" >> $LOG
$PY $S/a2_replay_out.py --method OURS-K4D2 --src V3-T0-D1 --scene barts --start 0 --tmax 10 --out $W/warmup_${host}_g$g < /dev/null 2>&1 | grep -v Warning | tail -2 >> $LOG
while read -r m src s k; do
  [ -z "$m" ] && continue
  echo "=== $(date '+%F %T') $m $src $s $k | load $(cut -d' ' -f1-3 /proc/loadavg) | gpu-procs-before $(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i $g | wc -l) | our-sims $(pgrep -u $USER -fc 'e_sim.py|e3_sim.py|sim_out_d.py|t24_out_sim.py|m_t7_|scone_sim_out|fisherrf_sim_out')" >> $LOG
  $PY $S/a2_replay_out.py --method $m --src $src --scene $s --start $k --tmax 100 --out $W/runs < /dev/null 2>&1 | grep -v Warning | tail -2 >> $LOG
done < $2
echo "end $(date '+%F %T')" >> $LOG
