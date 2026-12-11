#!/bin/bash
# EXP9 Fig. 5 timing worker: sequential exclusive-GPU replays (one planner process at a time on CUDA_VISIBLE_DEVICES).
# Usage: r9_timing.sh METHOD[,METHOD...]   (all 14 scenes, start 0, t = 0..99; one warm-up run of 10 steps first)
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene; cd $R
W=$R/work_dirs/cvpr_results/exp9_ablation_qualitative/timing
S=$R/experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/table3_k
PY="env -u LD_PRELOAD -u PYTHONPATH /bsuscratch/jiahuizhang/envs/magician/bin/python"
mkdir -p $W/logs
L=$W/logs/timing_$(hostname -s)_gpu${CUDA_VISIBLE_DEVICES}.log
echo "start $(date '+%F %T') $(hostname -s) gpu $CUDA_VISIBLE_DEVICES $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader -i $CUDA_VISIBLE_DEVICES) affinity $(taskset -cp $$ | cut -d: -f2)" >> $L
first=$(echo $1 | cut -d, -f1)
$PY $S/r9_replay_out.py --method $first --src V3-T0-D1 --scene barts --start 0 --tmax 10 --out $W/warmup_$(hostname -s)_g${CUDA_VISIBLE_DEVICES}_$$ < /dev/null 2>&1 | grep -v Warning | tail -n 1 >> $L
for m in ${1//,/ }; do
  for s in dunnottar colosseum bannerman pantheon redeemer liberty pisa fushimi alhambra neuschwanstein eiffel bridge barts sestino_museum; do
    [ -f $W/runs/$m/V3-T0-D1_${s}_s0/summary.json ] && continue
    echo "=== $(date '+%F %T') $m $s load $(cut -d' ' -f1-3 /proc/loadavg) gpu-procs-before $(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i $CUDA_VISIBLE_DEVICES | wc -l)" >> $L
    $PY $S/r9_replay_out.py --method $m --src V3-T0-D1 --scene $s --start 0 --tmax 100 --out $W/runs < /dev/null 2>&1 | grep -v Warning | tail -n 1 >> $L
  done
done
echo "end $(date '+%F %T')" >> $L
