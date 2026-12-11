#!/bin/bash
# EXP9 Fig. 4 indoor rows -- run AFTER the indoor replays (fig4_indoor_replay.sh via fig4_indoor_after_smoke.sh) have finished.
# Updated 2026-11-11 22:25 for v3 (user decision "Fig. 4 v3"); the v2 indoor steps are superseded and no longer run. Steps:
#   0. wait for "fig4 indoor replays done" in fig4/indoor/logs/launcher.log (WAIT=1 polls every 2 min) and check 12 <tag>.done.json
#   1. fig4_select.py --domain indoor with the v1 rule (kept), --rule max_p90 (v2) and --rule max_p90_inbox (v3)   CPU, seen2scene env
#   2. fig4_v3_camview.py --domain indoor: RGB of the candidate view + supplementary overview        gpu115 physical GPU 1 ONLY (< 8 GB)
#   3. fig4_v3_panels.py --domain indoor                                                               CPU, seen2scene env
#   4. fig4_v3_layout.py --domains outdoor indoor  -> raw/fig4_v3_draft/ (4 rows)                     CPU, seen2scene env
# Usage:  bash fig4_v2_indoor_chain.sh            (stops if the replay is not finished)
#         WAIT=1 bash fig4_v2_indoor_chain.sh
set -e
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene
D=$R/experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/fig4
IND=$R/work_dirs/cvpr_results/exp9_ablation_qualitative/fig4/indoor
PY=/bsuscratch/jiahuizhang/envs/seen2scene/bin/python
MPY=/bsuscratch/jiahuizhang/envs/magician/bin/python
TAGS="2azQ1b91cZZ_L0_S60 2azQ1b91cZZ_L1_S53 QUCTc6BB5sX_L0_S31 QUCTc6BB5sX_L1_S34 TbHJrupSAjP_L0_S21 TbHJrupSAjP_L1_S112 TbHJrupSAjP_L2_S2 Z6MFQCViBuw_L0_S6 oLBMNvg9in8_L0_S12 oLBMNvg9in8_L1_S36 oLBMNvg9in8_L2_S50 oLBMNvg9in8_L3_S8"
finished() { grep -q "fig4 indoor replays done" $IND/logs/launcher.log 2>/dev/null; }
missing() { n=0; for t in $TAGS; do [ -f $IND/$t.done.json ] || n=$((n + 1)); done; echo $n; }
if [ "${WAIT:-0}" = 1 ]; then
  until finished; do sleep 120; done
fi
finished || { echo "STOP: 'fig4 indoor replays done' not in $IND/logs/launcher.log"; exit 1; }
[ "$(missing)" = 0 ] || { echo "STOP: $(missing) of 12 indoor replays have no <tag>.done.json"; exit 1; }
cd $D
$PY -I -B fig4_select.py --domain indoor
$PY -I -B fig4_select.py --domain indoor --rule max_p90
$PY -I -B fig4_select.py --domain indoor --rule max_p90_inbox
ssh -o BatchMode=yes gpu115 "cd $R; CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8 $MPY -I -B $D/fig4_v3_camview.py --domain indoor"
$PY -I -B fig4_v3_panels.py --domain indoor
$PY -I -B fig4_v3_layout.py --domains outdoor indoor
echo "fig4 v3 indoor chain done $(date '+%F %T')"
