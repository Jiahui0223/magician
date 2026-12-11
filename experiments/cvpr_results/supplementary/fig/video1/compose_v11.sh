#!/bin/bash
# Video 1 v1.1: compose + encode both pilot scenes (CPU). Usage: bash compose_v11.sh
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
PY=/bsuscratch/jiahuizhang/envs/seen2scene/bin/python
$PY video1_compose.py --scene bridge --start 3 --version v1 > /dev/null 2>&1 &
$PY video1_compose.py --scene barts --start 2 --version v1 > /dev/null 2>&1 &
wait
ls -la video1_v1.1_*.mp4
