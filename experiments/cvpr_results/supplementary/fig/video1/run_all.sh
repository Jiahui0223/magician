#!/bin/bash
# Video 1 pilot (user 2026-11-20): bridge s3 + barts s2 (first two scenes of the pre-declared Fig. 3 order), both methods, v1 + v2.
# One process per GPU, 2 threads each (low-thread rule). Frames are overwritten in place. Usage: bash run_all.sh   (gpu118, GPUs 0-3)
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
PY=/bsuscratch/jiahuizhang/envs/magician/bin/python
LOG=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/work_dirs/cvpr_results/supplementary/video1/logs
mkdir -p $LOG
job() { # gpu scene start method
  for v in v1 v2; do
    CUDA_VISIBLE_DEVICES=$1 $PY video1_render.py --scene $2 --start $3 --method $4 --version $v > $LOG/$2_s$3_$4_$v.log 2>&1
  done
}
job 0 barts 2 V3-T0-D1 &
job 1 barts 2 MAG-B &
job 2 bridge 3 V3-T0-D1 &
job 3 bridge 3 MAG-B &
wait
echo ALL_DONE > $LOG/ALL_DONE
