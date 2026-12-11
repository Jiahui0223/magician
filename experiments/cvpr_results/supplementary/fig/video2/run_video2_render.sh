#!/bin/bash
# Video 2 renders (magician env): one process per GPU, 2 threads (low-thread rule). gpu114, 4 x L40S.
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
PY=/bsuscratch/jiahuizhang/envs/magician/bin/python
LOG=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/work_dirs/cvpr_results/supplementary/video2/logs
mkdir -p $LOG
(CUDA_VISIBLE_DEVICES=0 $PY video2_render.py outdoor neuschwanstein 1 > $LOG/out_neuschwanstein_s1.log 2>&1;
 CUDA_VISIBLE_DEVICES=0 $PY video2_render.py indoor QUCTc6BB5sX_L0_S31 > $LOG/in_QUCTc6BB5sX_L0_S31.log 2>&1) &
CUDA_VISIBLE_DEVICES=1 $PY video2_render.py outdoor alhambra 4 > $LOG/out_alhambra_s4.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 $PY video2_render.py outdoor bridge 1 > $LOG/out_bridge_s1.log 2>&1 &
CUDA_VISIBLE_DEVICES=3 $PY video2_render.py indoor TbHJrupSAjP_L1_S114 > $LOG/in_TbHJrupSAjP_L1_S114.log 2>&1 &
wait
grep -h "^wrote v2" $LOG/*.log | cut -c1-200
