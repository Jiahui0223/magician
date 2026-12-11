#!/bin/bash
# EXP8-R2 shared work pool: several exclusive-GPU jobs run the same POOLFILE; each line is claimed atomically (mkdir on NFS) before it
# runs, so every replay is executed exactly once. Line format as in r2_job.sbatch (out ... | in ...). Called from r2_job.sbatch as
# "micro r2_pool.sh POOLFILE". A claim whose run has no summary.json after the job died stays claimed (reported by r2_status.py).
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene
cd $R
W=$R/work_dirs/cvpr_results/efficiency/exp8_r2
S=$R/experiments/cvpr_results/fig/experiments/efficiency/exp8_r2/scripts
PY=/bsuscratch/jiahuizhang/envs/magician/bin/python
mkdir -p $W/claims
while read -r kind m src a b c d e; do
  [ -z "$kind" ] && continue
  case "$kind" in \#*) continue;; esac
  key=$(echo "$kind $m $src $a $b $c $d $e" | md5sum | cut -c1-16)
  mkdir $W/claims/$key 2>/dev/null || { echo "skip (claimed) $kind $m $src $a $b $c"; continue; }
  echo "$SLURM_JOB_ID $(hostname -s) gpu$CUDA_VISIBLE_DEVICES $(date '+%F %T') $kind $m $src $a $b $c $d $e" > $W/claims/$key/owner
  if [ "$kind" = out ]; then sub=$d; else sub=$e; fi
  echo "=== $(date '+%F %T') [pool] $kind $m $src $a $b $c $d $e -> $sub | load $(cut -d' ' -f1-3 /proc/loadavg) | gpu-procs-before $(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i $CUDA_VISIBLE_DEVICES | wc -l)"
  if [ "$kind" = out ]; then
    env -u LD_PRELOAD -u PYTHONPATH $PY $S/r2_replay_out.py --method $m --src $src --scene $a --start $b --tmax $c --out $W/$sub < /dev/null 2>&1 | grep -v Warning | tail -3
  else
    env -u LD_PRELOAD -u PYTHONPATH $PY $S/r2_replay_in.py --src $src --method $m --scan $a --level $b --start $c --tmax $d --out $W/$sub < /dev/null 2>&1 | grep -v Warning | tail -3
  fi
done < "$1"
echo "pool done $(date '+%F %T')"
