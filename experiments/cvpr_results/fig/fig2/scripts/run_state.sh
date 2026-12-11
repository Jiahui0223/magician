#!/bin/bash
# run_state.sh GPU SCENE START T AZ [DIST] [ELEV]  -- all Fig. 2 assets of one real decision step (no env changes)
#   seen2scene env: partial TSDF of t and t+1, model internals (planner-exact), exact planner replay, CPU figures
#   magician env  : Stage 1 panels, Stage 2 views (rays, latent), Stage 3 views -- all in one viewpoint (AZ / DIST / ELEV)
set -e
G=$1; SC=$2; K=$3; T=$4; AZ=$5; DIST=${6:-1.9}; ELEV=${7:-0.45}
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene; F=$R/experiments/cvpr_results/fig/fig2/scripts
S2=$R/work_dirs/exp6_v3/run_py.sh; MG=/bsuscratch/jiahuizhang/envs/magician/bin/python; PY=/bsuscratch/jiahuizhang/envs/seen2scene/bin/python
cd $R
A="--scene $SC --start $K --t $T"
bash $S2 $G $F/t1_partial_tsdf.py $A | grep "band cells"
bash $S2 $G $F/t1_partial_tsdf.py --scene $SC --start $K --t $((T+1)) | grep "band cells"
bash $S2 $G $F/m1_model_internals.py $A 2>&1 | grep "^mu"
bash $S2 $G $F/m3_planner_replay.py $A 2>&1 | grep "max |replay\|novel points"
$PY $F/m2_internals_figures.py $A | tail -1
$PY $F/m4_replay_depth_figures.py $A | tail -1
V="--az $AZ --dist $DIST --elev $ELEV --size 2160 3840"
CUDA_VISIBLE_DEVICES=$G $MG $F/s3_stage1_panels.py $A $V --bg color --free 0 --p13 main 2>&1 | grep "^done" | cut -c1-40
CUDA_VISIBLE_DEVICES=$G $MG $F/s4_stage2_views.py $A $V 2>&1 | grep "rays drawn"
CUDA_VISIBLE_DEVICES=$G $MG $F/s5_stage3_views.py $A $V 2>&1 | grep "ranking"
