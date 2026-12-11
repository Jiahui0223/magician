#!/bin/bash
# EXP8-R2 micro-benchmark run (called from r2_job.sbatch as "micro r2_micro.sh ..."):
#   r2_micro.sh out METHOD SRC SCENE START TMAX STEPS        (METHOD OURS-K4D2 | MAG-B, SRC V3-T0-D1)
#   r2_micro.sh in  METHOD SCAN LEVEL START TMAX STEPS       (METHOD OURS | MAG-B; source = RAYSCOUT trajectory)
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene
cd $R
W=$R/work_dirs/cvpr_results/efficiency/exp8_r2/micro
S=$R/experiments/cvpr_results/fig/experiments/efficiency/exp8_r2/scripts
PY=/bsuscratch/jiahuizhang/envs/magician/bin/python
mkdir -p $W
export MICRO_N=100 MICRO_WARM=10 MICRO_NSHARED=10 MICRO_NBATCH=20
if [ "$1" = out ]; then
  export MICRO_STEPS=$7 MICRO_OUT=$W/out_${2}_${4}_s${5}.jsonl
  env -u LD_PRELOAD -u PYTHONPATH $PY $S/r2_micro_drive.py out --method $2 --src $3 --scene $4 --start $5 --tmax $6 --out $W/runs < /dev/null 2>&1 | grep -v "Warning\|MICRO child: /sbin\|gcc\|MICRO child: ld" | tail -n 3
else
  export MICRO_STEPS=$7 MICRO_OUT=$W/in_${2}_${3}_L${4}_S${5}.jsonl
  env -u LD_PRELOAD -u PYTHONPATH $PY $S/r2_micro_drive.py in --src OURS --method $2 --scan $3 --level $4 --start $5 --tmax $6 --out $W/runs_in < /dev/null 2>&1 | grep -v "Warning\|MICRO child: /sbin\|gcc\|MICRO child: ld" | tail -n 3
fi
