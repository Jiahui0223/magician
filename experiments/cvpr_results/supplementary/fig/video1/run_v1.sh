#!/bin/bash
# Video 1 pilot, v1 only (follow camera behind + above; user 2026-11-20). One process per GPU, 2 threads. Usage: bash run_v1.sh
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
PY=/bsuscratch/jiahuizhang/envs/magician/bin/python
LOG=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/work_dirs/cvpr_results/supplementary/video1/logs
mkdir -p $LOG
CUDA_VISIBLE_DEVICES=0 $PY video1_render.py --scene barts --start 2 --method V3-T0-D1 --version v1 > $LOG/barts_s2_V3-T0-D1_v1.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY video1_render.py --scene barts --start 2 --method MAG-B --version v1 > $LOG/barts_s2_MAG-B_v1.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 $PY video1_render.py --scene bridge --start 3 --method V3-T0-D1 --version v1 > $LOG/bridge_s3_V3-T0-D1_v1.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 $PY video1_render.py --scene bridge --start 3 --method MAG-B --version v1 > $LOG/bridge_s3_MAG-B_v1.log 2>&1 &
wait
echo V1_DONE > $LOG/V1_DONE
