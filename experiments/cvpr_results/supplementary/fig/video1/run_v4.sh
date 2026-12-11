#!/bin/bash
# Video 1 v4 (user 2026-11-23): render the new third segment (select_v4_segment.py -> eiffel s4) with the v1.1 renderer (real clock).
# Step 1: overview / orbit view = fig3_render.py view search with the SAME settings as the v3 Neuschwanstein s0 segment (Fig. 3 v5
#         '3/4 rule': az {30,60,120,150,210,240,300,330} x el {35,45,55}, argmax fill x vis, method-agnostic) -> f3_<scene>_s<k>.npz.
# Step 2: video1_render.py --version v1 for both methods, one process per GPU, 2 threads (low-thread rule).
# gpu113 (job 3555377). Usage: srun --jobid=3555377 --overlap bash run_v4.sh eiffel 4
cd "$(dirname "$0")"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
PY=/bsuscratch/jiahuizhang/envs/magician/bin/python
LOG=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/work_dirs/cvpr_results/supplementary/video1/logs
F3=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/work_dirs/cvpr_results/supplementary/renders/fig3
S=$1; K=$2
if [ ! -f $F3/f3_${S}_s${K}.npz ]; then
  CUDA_VISIBLE_DEVICES=0 $PY ../fig3/fig3_render.py --scene $S --start $K --search --search_tag rule34 --view_note "3/4 rule (v5), video1 v4" \
    --grid_az 30 60 120 150 210 240 300 330 --grid_el 35 45 55 --name f3_${S}_s${K} > $LOG/${S}_s${K}_f3view.log 2>&1 || { echo F3FAIL; exit 1; }
fi
CUDA_VISIBLE_DEVICES=0 $PY video1_render.py --scene $S --start $K --method V3-T0-D1 --version v1 > $LOG/${S}_s${K}_V3-T0-D1_v1rt.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 $PY video1_render.py --scene $S --start $K --method MAG-B --version v1 > $LOG/${S}_s${K}_MAG-B_v1rt.log 2>&1 &
wait
echo DONE > $LOG/V4_${S}_s${K}_DONE
