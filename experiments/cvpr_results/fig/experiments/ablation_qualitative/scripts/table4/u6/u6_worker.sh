#!/bin/bash
# Table 4 Unseen-6 fixed states: one worker per GPU process. Stage oracle | backface | frun | t4 (claims make any number of workers safe).
# Usage: u6_worker.sh GPU WID STAGE
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene; cd $R
U=$R/experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/table4/u6
W6=$R/work_dirs/cvpr_results/exp9_ablation_qualitative/table4/fixed_u6; mkdir -p $W6/logs $W6/oracle $W6/claims $W6/backface
S2E=/bsuscratch/jiahuizhang/envs/seen2scene
MG="env -u LD_PRELOAD -u PYTHONPATH /bsuscratch/jiahuizhang/envs/magician/bin/python"
g=$1; w=$2; st=$3; H=$(hostname -s); L=$W6/logs/${st}_${H}_g${g}_w${w}.log
echo "START $st $H gpu$g w$w $(date '+%F %T')" >> $W6/logs/chain.log
EPS=$($S2E/bin/python -I -c "import json;[print(e['scene'],e['start'],int(e['reuse_experiment_F'])) for e in json.load(open('$R/experiments/cvpr_results/fig/experiments/ablation_qualitative/configs/table4_u6_fixed_set.json'))['episodes']]")
case $st in
  oracle|backface)
    while read -r s k reuse; do
      [ $st = oracle ] && [ $reuse = 1 ] && continue
      mkdir $W6/claims/${st}_${s}_s${k} 2>/dev/null || continue
      echo "$H g$g $(date +%FT%T)" > $W6/claims/${st}_${s}_s${k}/who
      t0=$(date +%s)
      if [ $st = oracle ]; then
        ep=$R/$($S2E/bin/python -I -c "import json;print(json.load(open('$R/work_dirs/cvpr_results/table1/episodes/V3-DV2-KSV/${s}_s${k}.json'))['episode_file'])")
        CUDA_VISIBLE_DEVICES=$g $MG $R/experiments/exp6_v3/ablation_study/experiment_E_stability_plateau/scripts/e_oracle.py --episode $ep --out $W6/oracle/${s}_s${k}_r0.npz >> $L 2>&1
      else
        CUDA_VISIBLE_DEVICES=$g $MG $U/u6_backface.py --scene $s --start $k >> $L 2>&1
      fi
      echo "exit $? $st ${s}_s${k} $H g$g $(( $(date +%s) - t0 ))s $(date +%FT%T)" >> $W6/logs/chain.log
    done <<< "$EPS" ;;
  frun|t4)
    export LD_PRELOAD=$S2E/lib/libtbb.so LD_LIBRARY_PATH=$S2E/lib PYTHONPATH=$R CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
    [ $st = frun ] && py=$U/u6_f_run.py || py=$U/u6_t4r1.py
    CUDA_VISIBLE_DEVICES=$g $S2E/bin/python $py >> $L 2>&1
    echo "exit $? $st $H g$g w$w $(date '+%F %T')" >> $W6/logs/chain.log ;;
esac
echo "END $st $H gpu$g w$w $(date '+%F %T')" >> $W6/logs/chain.log
