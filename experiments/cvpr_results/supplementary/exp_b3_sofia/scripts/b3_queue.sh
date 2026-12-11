#!/bin/bash
# B3 (St. Sofia, Macarons++ protocol v1.1) -- one worker on one GPU. Every process runs through b3_launch.py (hooks: loader without
# the stray torch.tensor() for multi-texture meshes, v1.1 em2 entry for sofia_church, children wrapped). Same job logic as
# supplementary/scripts/supp_queue.sh (closed loop -> official coverage replay -> canonical record; noclobber claims; failed jobs
# moved to cl/failed/<model>_<scene>_s<k>_tryN; <= 3 tries). Job lines: MODEL SCENE START.
# Models: V3-T0-D1-B3REG (barts s0 regression, must equal Table 1 bitwise; runs first, sofia jobs wait for it),
#         V3-T0-D1, V3-T0-D1-REP1, V3-T0-D1-REP2, V3-T0-DV2, MAG-B, RANDOM, MACARONS, SCONE, FISHERRF (= FisherRF-full f1c4).
# Usage: b3_queue.sh GPU JOBFILE
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene; cd $R
X=$R/experiments; S=$X/cvpr_results/supplementary/scripts; B=$X/cvpr_results/supplementary/exp_b3_sofia/scripts
L="$B/b3_launch.py"
ENVX="env -u LD_PRELOAD -u PYTHONPATH -u T3_CKPT -u V4_P1_MODE -u V3_CKPT -u V4_CKPT -u H_POLICY -u D_POLICY"
MG="$ENVX /bsuscratch/jiahuizhang/envs/magician/bin/python $L"
PY=/bsuscratch/jiahuizhang/envs/seen2scene/bin/python
CK=$R/work_dirs/exp6_v3/task0_vae/checkpoints/final.pt
W=$R/work_dirs/cvpr_results/supplementary/cl; EPI=$R/work_dirs/cvpr_results/supplementary/episodes
FRS=$X/cvpr_results/fisherrf_reproduction/scripts; SCS=$X/cvpr_results/scone_baseline/scripts
g=$1; jf=$(readlink -f $2); host=$(hostname -s)
mkdir -p $W/claims $W/logs $W/failed; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
grp() { case $1 in MAG-B) echo MAG-B ;; RANDOM) echo random ;; MACARONS) echo macarons ;; SCONE) echo scone ;; FISHERRF) echo FisherRF ;; *) echo V2M ;; esac; }
rep_of() { case $1 in V3-T0-D1-REP[0-9]) echo ${1: -1} ;; *) echo 0 ;; esac; }
run_job() {   # model scene start -> closed loop + official coverage replay
  local m=$1 s=$2 k=$3 G=$(grp $1) root=$W/closed_loop/$1/$(grp $1)
  case $m in
    V3-T0-D1|V3-T0-D1-B3REG) $MG $X/exp6_v3/ablation_study/experiment_D_h3_lookahead/scripts/sim_out_d.py --v3-ckpt $CK --policy d1 --group V2M --scene $s --start $k --root $root ;;
    V3-T0-D1-REP[12]) $MG $X/exp6_v3/ablation_study/experiment_E_stability_plateau/scripts/e_sim.py --family d --policy d1 --v3-ckpt $CK --scene $s --start $k --rep $(rep_of $m) --root $root ;;
    V3-T0-DV2) $MG $X/exp6_v3/ablation_study/experiment_E_stability_plateau/E3_dv2_closed_loop/scripts/e3_sim.py --v3-ckpt $CK --dv2 full --scene $s --start $k --rep 0 --root $root ;;
    MAG-B) $MG $X/exp5_future_view/task2/scripts/t24_out_sim.py --group MAG-B --scene $s --start $k --root $root ;;
    RANDOM) $MG $X/exp3b_macaronspp_transfer/m_t7_sim.py --method random --scene $s --start $k --seed 0 --out $root ;;
    MACARONS) $MG $X/exp3b_macaronspp_transfer/m_t7_macarons.py --scene $s --start $k --seed 0 --out $root ;;
    SCONE) $MG $SCS/scone_sim_out.py --scene $s --start $k --seed 0 --moves 100 --out $W/closed_loop/SCONE ;;
    FISHERRF) env SLURM_JOB_QOS=kd-high FRF_FRONTIER_MODE=magician FRF_REACH_FILTER=1 $MG $FRS/fisherrf_sim_out.py --scene $s --start $k --moves 100 \
                --root $W/closed_loop/FISHERRF/${s}_s$k --init-pose docstring --verify-every 0 --planner fisherrf_full_planner.py ;;
    *) echo "unknown model $m"; return 2 ;;
  esac || return 1
  case $m in
    SCONE) mkdir -p $W/cov_tmp/SCONE; $MG $SCS/scone_out_cov.py --tag scone_${s}_s${k}_r0 --root $W/closed_loop/SCONE --out $W/metrics/SCONE --work $W/cov_tmp/SCONE/${s}_s$k > $W/logs/cov_${m}_${s}_s${k}.log 2>&1 ;;
    FISHERRF) $MG $FRS/fisherrf_out_cov.py --root $W/closed_loop/FISHERRF/${s}_s$k --out $W/closed_loop/FISHERRF/${s}_s$k/metrics --scene $s --start $k > $W/logs/cov_${m}_${s}_s${k}.log 2>&1 ;;
    *) $MG $S/supp_out_cov.py --model $m --group $G --scene $s --start $k --rep $(rep_of $m) > $W/logs/cov_${m}_${s}_s${k}.log 2>&1 ;;
  esac
}
release() {   # model scene start reason
  local m=$1 s=$2 k=$3 n dst
  n=$(ls -d $W/failed/${m}_${s}_s${k}_try* 2>/dev/null | wc -l); dst=$W/failed/${m}_${s}_s${k}_try$((n+1)); mkdir -p $dst
  case $m in
    FISHERRF) [ -d $W/closed_loop/FISHERRF/${s}_s$k ] && mv $W/closed_loop/FISHERRF/${s}_s$k $dst/ ;;
    SCONE) for f in $W/closed_loop/SCONE/*/*scone_${s}_s${k}_r0*; do [ -e "$f" ] && mv "$f" $dst/; done ;;
    *) local G=$(grp $m) tag=$(grp $m)_${s}_s${k}_r$(rep_of $m)
       for sub in frames svc ckpt planner_logs episodes; do
         for f in $W/closed_loop/$m/$G/$sub/*${tag}*; do [ -e "$f" ] && mkdir -p $dst/$sub && mv "$f" $dst/$sub/; done
       done ;;
  esac
  for f in $W/metrics/$m/*/*${s}_s${k}_r*.json; do [ -e "$f" ] && mv "$f" $dst/; done
  mv $W/claims/${m}_${s}_${k}.claim $dst/ 2>/dev/null
  echo "released $m:$s:$k ($4) -> $dst $(date '+%F %T')" >> $W/logs/requeue.log
  [ $((n+1)) -ge 3 ] && { touch $W/claims/${m}_${s}_${k}.gaveup; echo "GAVE_UP $m:$s:$k $(date '+%F %T')" >> $W/logs/gave_up.log; }
}
while true; do
  progress=0; open=0
  while read -r m s k; do
    [ -z "$m" ] && continue; [[ $m == \#* ]] && continue
    [ -f $EPI/$m/${s}_s${k}.json ] && continue
    [ -f $W/claims/${m}_${s}_${k}.gaveup ] && continue
    [ -f $W/STOP ] || [ -f $W/STOP_B3 ] || [ -f $W/B3_REGRESSION_FAIL ] && continue
    open=1
    # sofia jobs only after the launcher regression has a bitwise-equal record
    [ $s = sofia_church ] && [ ! -f $EPI/V3-T0-D1-B3REG/barts_s0.json ] && continue
    ( set -o noclobber; echo "$host:$g:$$" > $W/claims/${m}_${s}_${k}.claim ) 2>/dev/null || continue
    t0=$(date +%s)
    CUDA_VISIBLE_DEVICES=$g run_job $m $s $k > $W/logs/sim_${m}_${s}_s${k}.log 2>&1 < /dev/null; rc=$?
    [ $rc -eq 0 ] && { $PY $B/b3_import.py $m $s $k >> $W/logs/b3_import.log 2>&1; rc=$?; }
    echo "exit $rc $m:$s:$k $host gpu$g $(( $(date +%s) - t0 ))s $(date '+%F %T')" >> $W/logs/b3_queue_${host}_$g.log
    [ $rc -ne 0 ] && release $m $s $k "rc=$rc"
    progress=1
  done < $jf
  [ $open = 0 ] && break
  [ $progress = 0 ] && sleep 60
done
echo "worker end gpu$g pid $$ $(date '+%F %T')" >> $W/logs/b3_queue_${host}_$g.log
