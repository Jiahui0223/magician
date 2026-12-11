#!/bin/bash
#SBATCH --gres=gpu:L40:1
#SBATCH -c 12
#SBATCH --mem=96G
#SBATCH -x gpu118
#SBATCH -o /bsuscratch/jiahuizhang/projects/occupancy/seen2scene/work_dirs/cvpr_results/efficiency/exp8_r2/logs/sbatch_%x_%j.out
# EXP8-R2: sequential exclusive-GPU replay runs (one planner process at a time on ONE dedicated L40S; nothing else runs on it).
# Usage: sbatch -p <partition> -t <time> [--no-requeue] -J NAME r2_job.sbatch PLANFILE
# PLANFILE lines:  out METHOD SRC SCENE START TMAX SUBDIR      |      in METHOD SRC SCAN LEVEL START TMAX SUBDIR
# SUBDIR WARMUP -> warmup_<jobid>_<restart> (excluded from statistics). A requeued job skips runs whose summary.json exists
# (the driver refuses to overwrite) and re-measures unfinished ones from t = 0.
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene
cd $R
W=$R/work_dirs/cvpr_results/efficiency/exp8_r2
S=$R/experiments/cvpr_results/fig/experiments/efficiency/exp8_r2/scripts
PY=/bsuscratch/jiahuizhang/envs/magician/bin/python
RC=${SLURM_RESTART_COUNT:-0}
echo "job $SLURM_JOB_ID restart $RC node $(hostname -s) gpu $CUDA_VISIBLE_DEVICES $(nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader -i $CUDA_VISIBLE_DEVICES) start $(date '+%F %T')"
runplan() {
while read -r kind m src a b c d e; do
  [ -z "$kind" ] && continue
  case "$kind" in \#*) continue;; esac
  if [ "$kind" = out ]; then sub=$d; elif [ "$kind" = in ]; then sub=$e; else sub=micro; fi
  [ "$sub" = WARMUP ] && sub=warmup_${SLURM_JOB_ID}_${RC}
  echo "=== $(date '+%F %T') $kind $m $src $a $b $c $d $e -> $sub | load $(cut -d' ' -f1-3 /proc/loadavg) | gpu-procs-before $(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i $CUDA_VISIBLE_DEVICES | wc -l)"
  if [ "$kind" = micro ]; then                       # micro SCRIPT ARGS...  (seen2scene env; single-view / component micro-benchmarks)
    env -u LD_PRELOAD -u PYTHONPATH bash $S/$m $src $a $b $c $d $e < /dev/null 2>&1 | grep -v Warning | tail -20
  elif [ "$kind" = out ]; then
    env -u LD_PRELOAD -u PYTHONPATH $PY $S/r2_replay_out.py --method $m --src $src --scene $a --start $b --tmax $c --out $W/$sub < /dev/null 2>&1 | grep -v Warning | tail -3
  else
    env -u LD_PRELOAD -u PYTHONPATH $PY $S/r2_replay_in.py --src $src --method $m --scan $a --level $b --start $c --tmax $d --out $W/$sub < /dev/null 2>&1 | grep -v Warning | tail -3
  fi
done < "$1"
}
runplan $1
[ -f $1.post ] && runplan $1.post   # optional lines appended later (checked only after the main plan is done)
echo "end $(date '+%F %T')"
