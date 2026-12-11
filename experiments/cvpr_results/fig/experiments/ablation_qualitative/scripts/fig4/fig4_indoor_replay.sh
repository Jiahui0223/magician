#!/bin/bash
# EXP9 Fig. 4 indoor -- launcher of fig4_indoor_replay.py on ONE GPU (L40S; planner peak ~19.6 GB, fvdb does not run on P100).
# WRITTEN, NOT RUN (2026-11-11). One python process per level (the capture-once state and the pose table are per process),
# levels run sequentially; a finished level (<tag>.done.json) is skipped unless FORCE=1.
# Environment = the EXP7 planner child (experiments/cvpr_results/fig/experiments/mp3d_uav/scripts/sim_in_d.py: child): seen2scene env, libtbb preload,
# PYTHONPATH = repo, T3_P1_MODE=b2, D_POLICY=d1, D_CONFIG=exp7 d_config_mp3d.yaml, V3_CKPT = V3-T0 final.pt, expandable segments.
# OMP_NUM_THREADS is deliberately NOT set (the EXP7 child did not set it).
# Usage:  bash fig4_indoor_replay.sh GPU [LEVEL ...]        (default: all 12 HO levels, first EXP7 start each)
#         CHECK=1 bash fig4_indoor_replay.sh 0               (CPU input check only, no GPU use)
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene
S2E=/bsuscratch/jiahuizhang/envs/seen2scene
G=$1; shift
LEVELS=${@:-"2azQ1b91cZZ_L0 2azQ1b91cZZ_L1 QUCTc6BB5sX_L0 QUCTc6BB5sX_L1 TbHJrupSAjP_L0 TbHJrupSAjP_L1 TbHJrupSAjP_L2 Z6MFQCViBuw_L0 oLBMNvg9in8_L0 oLBMNvg9in8_L1 oLBMNvg9in8_L2 oLBMNvg9in8_L3"}
PY=$R/experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/fig4/fig4_indoor_replay.py
LOG=$R/work_dirs/cvpr_results/exp9_ablation_qualitative/fig4/indoor/logs
mkdir -p $LOG
cd $R
for LV in $LEVELS; do
  if [ "${CHECK:-0}" = 1 ]; then
    $S2E/bin/python $PY --level $LV --check-inputs
    continue
  fi
  echo "=== $LV start $(date '+%F %T') host $(hostname -s) gpu $G" | tee -a $LOG/launcher.log
  t0=$(date +%s)
  CUDA_VISIBLE_DEVICES=$G LD_PRELOAD=$S2E/lib/libtbb.so LD_LIBRARY_PATH=$S2E/lib PYTHONPATH=$R \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True T3_P1_MODE=b2 D_POLICY=d1 \
    D_CONFIG=$R/experiments/cvpr_results/fig/experiments/mp3d_uav/configs/d_config_mp3d.yaml \
    V3_CKPT=$R/work_dirs/exp6_v3/task0_vae/checkpoints/final.pt \
    $S2E/bin/python $PY --level $LV $([ "${FORCE:-0}" = 1 ] && echo --force) > $LOG/$LV.log 2>&1
  rc=$?
  echo "=== $LV exit $rc wall $(( $(date +%s) - t0 ))s $(date '+%F %T')" | tee -a $LOG/launcher.log
done
