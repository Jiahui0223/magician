#!/bin/bash
# Supplementary closed loops (A1 seed replicates, A3 T0 + D-v2) -- one worker on one GPU. Same logic as the Table 1 worker
# fig/experiments/closed_loop/scripts/t1_queue.sh (frozen simulators / planners; closed loop -> coverage replay, official curve
# must equal the stored one -> canonical record; noclobber claims; a failed job moves its partial outputs to cl/failed/<model>_<tag>_tryN,
# <= 3 tries, nothing deleted), but the tag carries rep and everything lives in work_dirs/cvpr_results/supplementary/.
# Job lines: MODEL SCENE START. Models: V3-T0-D1-REP0 (A1 smoke) / V3-T0-D1-REP1 / V3-T0-D1-REP2 (A1), V3-T0-DV2 (A3).
# Env DEADLINE (epoch s, optional): no new claims after it. Stop one model: touch cl/STOP_<MODEL>; stop all: touch cl/STOP.
# The worker keeps polling while unfinished jobs are claimed elsewhere (so released claims are picked up). Usage: supp_queue.sh GPU JOBFILE
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene; cd $R
X=$R/experiments; S=$X/cvpr_results/supplementary/scripts
MG="env -u LD_PRELOAD -u PYTHONPATH -u T3_CKPT -u V4_P1_MODE -u V3_CKPT -u V4_CKPT -u H_POLICY -u D_POLICY /bsuscratch/jiahuizhang/envs/magician/bin/python"
PY=/bsuscratch/jiahuizhang/envs/seen2scene/bin/python
CK=$R/work_dirs/exp6_v3/task0_vae/checkpoints/final.pt
W=$R/work_dirs/cvpr_results/supplementary/cl; EPI=$R/work_dirs/cvpr_results/supplementary/episodes
g=$1; jf=$(readlink -f $2); host=$(hostname -s)
mkdir -p $W/claims $W/logs $W/failed; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
rep_of() { case $1 in V3-T0-D1-REP[0-9]) echo ${1: -1} ;; *) echo 0 ;; esac; }
run_sim() {   # model scene start root
  local m=$1 s=$2 k=$3 root=$4
  case $m in
    V3-T0-D1-REP[0-9]) $MG $X/exp6_v3/ablation_study/experiment_E_stability_plateau/scripts/e_sim.py --family d --policy d1 --v3-ckpt $CK --scene $s --start $k --rep $(rep_of $m) --root $root ;;
    V3-T0-DV2) $MG $X/exp6_v3/ablation_study/experiment_E_stability_plateau/E3_dv2_closed_loop/scripts/e3_sim.py --v3-ckpt $CK --dv2 full --scene $s --start $k --rep 0 --root $root ;;
    *) echo "unknown model $m"; return 2 ;;
  esac
}
release() {   # model scene start reason
  local m=$1 s=$2 k=$3 tag=V2M_${2}_s${3}_r$(rep_of $1) root=$W/closed_loop/$1/V2M n dst
  n=$(ls -d $W/failed/${m}_${tag}_try* 2>/dev/null | wc -l)
  dst=$W/failed/${m}_${tag}_try$((n+1)); mkdir -p $dst
  for sub in frames svc ckpt planner_logs episodes; do
    for f in $root/$sub/*${tag}*; do [ -e "$f" ] && mkdir -p $dst/$sub && mv "$f" $dst/$sub/; done
  done
  [ -f $W/metrics/$m/V2M/$tag.json ] && mv $W/metrics/$m/V2M/$tag.json $dst/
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
    [ -f $W/STOP ] || [ -f $W/STOP_$m ] && continue
    open=1
    [ -n "$DEADLINE" ] && [ $(date +%s) -ge $DEADLINE ] && break 2
    ( set -o noclobber; echo "$host:$g:$$" > $W/claims/${m}_${s}_${k}.claim ) 2>/dev/null || continue
    root=$W/closed_loop/$m/V2M; rep=$(rep_of $m); t0=$(date +%s)
    CUDA_VISIBLE_DEVICES=$g run_sim $m $s $k $root > $W/logs/sim_${m}_${s}_s${k}.log 2>&1 < /dev/null; rc=$?
    [ $rc -eq 0 ] && { CUDA_VISIBLE_DEVICES=$g $MG $S/supp_out_cov.py --model $m --group V2M --scene $s --start $k --rep $rep > $W/logs/cov_${m}_${s}_s${k}.log 2>&1 < /dev/null; rc=$?; }
    [ $rc -eq 0 ] && { $PY $S/supp_import.py $m $s $k $rep >> $W/logs/import.log 2>&1; rc=$?; }
    echo "exit $rc $m:$s:$k $host gpu$g $(( $(date +%s) - t0 ))s $(date '+%F %T')" >> $W/logs/queue_${host}_$g.log
    [ $rc -ne 0 ] && release $m $s $k "rc=$rc"
    progress=1
  done < $jf
  [ $open = 0 ] && break
  [ $progress = 0 ] && sleep 120
done
echo "worker end gpu$g pid $$ $(date '+%F %T')" >> $W/logs/queue_${host}_$g.log
