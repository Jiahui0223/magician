#!/bin/bash
# Supplementary closed loops, worker v6 (2026-11-21) = v5 + the planning-depth / GT-depth ablation models (exp_d_depth_gt, protocols PD-v1 /
# DGT-v1): V3-T0-DEPTH3-B3 / -DEPTH4-B3 (frozen D-v1 policies d2 / d4 with the V3-T0 checkpoint), V3-T0-DEPTH5-B3 (PD-v1 policy d5),
# V3-T0-D1-GTOFF (regression: sim_out_dgt.py with the GT side channel but the model's predictions -> must equal Table 1 V3-T0-D1),
# V3-T0-D1-GT / V3-T0-DEPTH1-GT (GT first-surface depth instead of the generated samples; two-step D1 / one-step depth1). GT models are
# claimed only after the GTOFF regression record exists and DGT_REGRESSION_FAIL does not. Stop files cl/STOP6, cl/STOP6_<MODEL>.
# Everything else (claims, memory reservation, MAXJ, CAPS, release) is v5 unchanged. Usage: supp_worker_v6.sh GPU JOBFILE [JOBFILE ...]
# Supplementary closed loops, worker v5 = v4 with stop files STOP5 (2026-11-19 18:14, CAPS regression barts s0 rep 0 bitwise = Table 1); v4 (2026-11-19 18:05, user: at most 1-2 jobs per GPU, few threads) = v3 + MAXJ (max unfinished
# claims per GPU, default 1) + CAPS=1 (OMP / OpenBLAS / MKL / NumExpr threads = 2 per process); stop files STOP5. v3 = v2 with stop files STOP3 (2026-11-19 17:45, after the RLIMIT_NPROC incident); v2 (2026-11-19 17:15, after two GPU-OOM failures of bridge D-v2 jobs on gpu114: three bridge
# planners (~12.4 GB peak each) + three simulators on one 44.5 GiB L40S). Same job pipelines as v1, no change to any run:
#   A jobs (V3-T0-D1-REP0/1/2, V3-T0-DV2 on the 14 scenes): supp_queue.sh pipeline (frozen e_sim.py / e3_sim.py -> supp_out_cov.py ->
#     supp_import.py), no launcher;
#   B3 jobs (sofia_church, the launcher regression V3-T0-D1-B3REG, and the baselines): exp_b3_sofia/b3_queue.sh pipeline (b3_launch.py
#     -> official coverage replay -> b3_import.py).
# New: a per-GPU memory reservation. A job is claimed only if the sum of the reserved GB of the unfinished claims on this GPU (claims of
# v1 and v2 workers alike; claim content host:gpu:pid) plus its own reserve <= BUDGET (42 of 44.5 GiB). Reserve = historical peak
# (planner torch peak per scene from the Table 1 / E3 logs + ~3 GB simulator + ~2.5 GB context; MACARONS 23 GB per memory notes).
# The check and the claim run under a per-GPU mkdir lock. Jobs that do not fit are skipped in this pass (smaller jobs fill the gap).
# Stop files: cl/STOP5 (all v2 workers), cl/STOP5_<MODEL>. v1 stop files (STOP_<MODEL>, STOP_B3) are NOT honoured by v2.
# Env: DEADLINE (epoch s; no new claims after it), NO_B3=1 (A jobs only; used on gpu114, whose claims are released by
# supp_release_host.sh, which knows only the A models). Usage: supp_worker_v2.sh GPU JOBFILE [JOBFILE ...]
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene; cd $R
X=$R/experiments; S=$X/cvpr_results/supplementary/scripts; B=$X/cvpr_results/supplementary/exp_b3_sofia/scripts
ENVX="env -u LD_PRELOAD -u PYTHONPATH -u T3_CKPT -u V4_P1_MODE -u V3_CKPT -u V4_CKPT -u H_POLICY -u D_POLICY"
MG="$ENVX /bsuscratch/jiahuizhang/envs/magician/bin/python"
ML="$MG $B/b3_launch.py"
PY=/bsuscratch/jiahuizhang/envs/seen2scene/bin/python
CK=$R/work_dirs/exp6_v3/task0_vae/checkpoints/final.pt
W=$R/work_dirs/cvpr_results/supplementary/cl; EPI=$R/work_dirs/cvpr_results/supplementary/episodes
FRS=$X/cvpr_results/fisherrf_reproduction/scripts; SCS=$X/cvpr_results/scone_baseline/scripts
EST=$X/exp6_v3/ablation_study/experiment_E_stability_plateau
DS=$X/exp6_v3/ablation_study/experiment_D_h3_lookahead/scripts; PD=$X/cvpr_results/supplementary/exp_d_depth_gt
KD=$X/cvpr_results/fig/scripts/table3/kd_config.yaml   # fixed 2026-11-21 21:30: was cvpr_results/scripts/..., every DEPTH1-GT planner exited at start
g=$1; shift; host=$(hostname -s); BUDGET=42
MODELS="V3-T0-DEPTH3-B3 V3-T0-DEPTH4-B3 V3-T0-DEPTH5-B3 V3-T0-D1-GTOFF V3-T0-D1-GT V3-T0-DEPTH1-GT V3-T0-D1-B3REG V3-T0-D1-REP0 V3-T0-D1-REP1 V3-T0-D1-REP2 V3-T0-DV2 V3-T0-D1 MAG-B RANDOM MACARONS SCONE FISHERRF"
mkdir -p $W/claims $W/logs $W/failed $W/locks; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ "$CAPS" = 1 ] && export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
LOG=$W/logs/v6_${host}_$g.log

reserve() {   # model scene -> GB
  case $1 in
    MACARONS) echo 23 ;; MAG-B) echo 8 ;; SCONE) echo 10 ;; FISHERRF) echo 6 ;; RANDOM) echo 4 ;;
    *) case $2 in dunnottar) echo 36 ;; bridge|sofia_church) echo 18 ;; colosseum) echo 15 ;; sestino_museum) echo 14 ;;
                  pisa) echo 12 ;; alhambra) echo 11 ;; *) echo 9 ;; esac ;;
  esac
}
split_claim() {   # claim basename (without .claim) -> "model scene start"
  local b=$1 k=${1##*_} rest=${1%_*} mm
  for mm in $MODELS; do [[ $rest == ${mm}_* ]] && { echo "$mm ${rest#${mm}_} $k"; return; }; done
}
njobs() {     # unfinished claims on this GPU
  local n=0 c m s k
  for c in $W/claims/*.claim; do
    [ -f "$c" ] || continue; grep -q "^$host:$g:" "$c" 2>/dev/null || continue
    read -r m s k <<< "$(split_claim $(basename $c .claim))"
    [ -z "$m" ] && continue; [ -f $EPI/$m/${s}_s$k.json ] && continue
    n=$((n + 1))
  done
  echo $n
}
committed() {
  local tot=0 c m s k
  for c in $W/claims/*.claim; do
    [ -f "$c" ] || continue; grep -q "^$host:$g:" "$c" 2>/dev/null || continue
    read -r m s k <<< "$(split_claim $(basename $c .claim))"
    [ -z "$m" ] && continue; [ -f $EPI/$m/${s}_s$k.json ] && continue
    tot=$((tot + $(reserve $m $s)))
  done
  echo $tot
}
is_b3() { [ "$2" = sofia_church ] || [[ " V3-T0-D1-B3REG MAG-B RANDOM MACARONS SCONE FISHERRF " == *" $1 "* ]]; }
rep_of() { case $1 in V3-T0-D1-REP[0-9]) echo ${1: -1} ;; *) echo 0 ;; esac; }
grp() { case $1 in MAG-B) echo MAG-B ;; RANDOM) echo random ;; MACARONS) echo macarons ;; SCONE) echo scone ;; FISHERRF) echo FisherRF ;; *) echo V2M ;; esac; }

run_a() {   # identical commands to supp_queue.sh
  local m=$1 s=$2 k=$3 root=$W/closed_loop/$1/V2M
  case $m in
    V3-T0-D1-REP[0-9]) $MG $EST/scripts/e_sim.py --family d --policy d1 --v3-ckpt $CK --scene $s --start $k --rep $(rep_of $m) --root $root ;;
    V3-T0-DV2) $MG $EST/E3_dv2_closed_loop/scripts/e3_sim.py --v3-ckpt $CK --dv2 full --scene $s --start $k --rep 0 --root $root ;;
    V3-T0-DEPTH3-B3) $MG $DS/sim_out_d.py --v3-ckpt $CK --policy d2 --group V2M --scene $s --start $k --root $root ;;
    V3-T0-DEPTH4-B3) $MG $DS/sim_out_d.py --v3-ckpt $CK --policy d4 --group V2M --scene $s --start $k --root $root ;;
    V3-T0-DEPTH5-B3) env D_CONFIG=$PD/configs/pd_config.yaml $MG $DS/sim_out_d.py --v3-ckpt $CK --policy d5 --group V2M --scene $s --start $k --root $root ;;
    V3-T0-D1-GTOFF) $MG $PD/scripts/sim_out_dgt.py --v3-ckpt $CK --policy d1 --mode off --group V2M --scene $s --start $k --root $root ;;
    V3-T0-D1-GT) $MG $PD/scripts/sim_out_dgt.py --v3-ckpt $CK --policy d1 --mode on --group V2M --scene $s --start $k --root $root ;;
    V3-T0-DEPTH1-GT) env D_CONFIG=$KD $MG $PD/scripts/sim_out_dgt.py --v3-ckpt $CK --policy depth1 --mode on --group V2M --scene $s --start $k --root $root ;;
    *) echo "unknown A model $m"; return 2 ;;
  esac || return 1
  $MG $S/supp_out_cov.py --model $m --group V2M --scene $s --start $k --rep $(rep_of $m) > $W/logs/cov_${m}_${s}_s${k}.log 2>&1 || return 1
  $PY $S/supp_import.py $m $s $k $(rep_of $m) >> $W/logs/import.log 2>&1
}
run_b3() {  # identical commands to exp_b3_sofia/b3_queue.sh
  local m=$1 s=$2 k=$3 G=$(grp $1) root=$W/closed_loop/$1/$(grp $1)
  case $m in
    V3-T0-D1|V3-T0-D1-B3REG) $ML $X/exp6_v3/ablation_study/experiment_D_h3_lookahead/scripts/sim_out_d.py --v3-ckpt $CK --policy d1 --group V2M --scene $s --start $k --root $root ;;
    V3-T0-D1-REP[12]) $ML $EST/scripts/e_sim.py --family d --policy d1 --v3-ckpt $CK --scene $s --start $k --rep $(rep_of $m) --root $root ;;
    V3-T0-DV2) $ML $EST/E3_dv2_closed_loop/scripts/e3_sim.py --v3-ckpt $CK --dv2 full --scene $s --start $k --rep 0 --root $root ;;
    MAG-B) $ML $X/exp5_future_view/task2/scripts/t24_out_sim.py --group MAG-B --scene $s --start $k --root $root ;;
    RANDOM) $ML $X/exp3b_macaronspp_transfer/m_t7_sim.py --method random --scene $s --start $k --seed 0 --out $root ;;
    MACARONS) $ML $X/exp3b_macaronspp_transfer/m_t7_macarons.py --scene $s --start $k --seed 0 --out $root ;;
    SCONE) $ML $SCS/scone_sim_out.py --scene $s --start $k --seed 0 --moves 100 --out $W/closed_loop/SCONE ;;
    FISHERRF) env SLURM_JOB_QOS=kd-high FRF_FRONTIER_MODE=magician FRF_REACH_FILTER=1 $ML $FRS/fisherrf_sim_out.py --scene $s --start $k --moves 100 \
                --root $W/closed_loop/FISHERRF/${s}_s$k --init-pose docstring --verify-every 0 --planner fisherrf_full_planner.py ;;
    *) echo "unknown B3 model $m"; return 2 ;;
  esac || return 1
  case $m in
    SCONE) mkdir -p $W/cov_tmp/SCONE; $ML $SCS/scone_out_cov.py --tag scone_${s}_s${k}_r0 --root $W/closed_loop/SCONE --out $W/metrics/SCONE --work $W/cov_tmp/SCONE/${s}_s$k > $W/logs/cov_${m}_${s}_s${k}.log 2>&1 ;;
    FISHERRF) $ML $FRS/fisherrf_out_cov.py --root $W/closed_loop/FISHERRF/${s}_s$k --out $W/closed_loop/FISHERRF/${s}_s$k/metrics --scene $s --start $k > $W/logs/cov_${m}_${s}_s${k}.log 2>&1 ;;
    *) $ML $S/supp_out_cov.py --model $m --group $G --scene $s --start $k --rep $(rep_of $m) > $W/logs/cov_${m}_${s}_s${k}.log 2>&1 ;;
  esac || return 1
  $PY $B/b3_import.py $m $s $k >> $W/logs/b3_import.log 2>&1
}
release() {   # model scene start reason  (A: supp_queue.sh naming; B3: b3_queue.sh naming)
  local m=$1 s=$2 k=$3 n dst
  if is_b3 $m $s; then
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
  else
    local tag=V2M_${s}_s${k}_r$(rep_of $m) root=$W/closed_loop/$m/V2M
    n=$(ls -d $W/failed/${m}_${tag}_try* 2>/dev/null | wc -l); dst=$W/failed/${m}_${tag}_try$((n+1)); mkdir -p $dst
    for sub in frames svc ckpt planner_logs episodes; do
      for f in $root/$sub/*${tag}*; do [ -e "$f" ] && mkdir -p $dst/$sub && mv "$f" $dst/$sub/; done
    done
    [ -f $W/metrics/$m/V2M/$tag.json ] && mv $W/metrics/$m/V2M/$tag.json $dst/
  fi
  mv $W/claims/${m}_${s}_${k}.claim $dst/ 2>/dev/null
  echo "released $m:$s:$k ($4) -> $dst $(date '+%F %T')" >> $W/logs/requeue.log
  [ $((n+1)) -ge 3 ] && { touch $W/claims/${m}_${s}_${k}.gaveup; echo "GAVE_UP $m:$s:$k $(date '+%F %T')" >> $W/logs/gave_up.log; }
}

echo "start $(date '+%F %T') pid $$ jobs $* deadline=${DEADLINE:-none} no_b3=${NO_B3:-0} maxj=${MAXJ:-1} caps=${CAPS:-0}" >> $LOG
while true; do
  progress=0; open=0
  for jf in "$@"; do
    while read -r m s k; do
      [ -z "$m" ] && continue; [[ $m == \#* ]] && continue
      [ -f $EPI/$m/${s}_s${k}.json ] && continue
      [ -f $W/claims/${m}_${s}_${k}.gaveup ] && continue
      [ -f $W/STOP6 ] || [ -f $W/STOP6_$m ] && continue
      if [[ $m == V3-T0-D1-GT || $m == V3-T0-DEPTH1-GT ]]; then
        [ -f $W/DGT_REGRESSION_FAIL ] && continue
        [ -f $EPI/V3-T0-D1-GTOFF/barts_s0.json ] || { open=1; continue; }
      fi
      if is_b3 $m $s; then
        [ "$NO_B3" = 1 ] && continue
        [ -f $W/B3_REGRESSION_FAIL ] && continue
        [ $s = sofia_church ] && [ ! -f $EPI/V3-T0-D1-B3REG/barts_s0.json ] && { open=1; continue; }
      fi
      open=1
      [ -n "$DEADLINE" ] && [ $(date +%s) -ge $DEADLINE ] && break 3
      [ -f $W/claims/${m}_${s}_${k}.claim ] && continue
      need=$(reserve $m $s)
      until mkdir $W/locks/${host}_$g 2>/dev/null; do sleep 2; done
      used=$(committed)
      if [ $((used + need)) -le $BUDGET ] && [ $(njobs) -lt ${MAXJ:-1} ]; then
        ( set -o noclobber; echo "$host:$g:$$" > $W/claims/${m}_${s}_${k}.claim ) 2>/dev/null; got=$?
      else
        got=1
      fi
      rmdir $W/locks/${host}_$g
      [ $got -ne 0 ] && continue
      t0=$(date +%s)
      echo "claim $m:$s:$k reserve $need committed_before $used $(date '+%F %T')" >> $LOG
      if is_b3 $m $s; then
        CUDA_VISIBLE_DEVICES=$g run_b3 $m $s $k > $W/logs/sim_${m}_${s}_s${k}.log 2>&1 < /dev/null; rc=$?
      else
        CUDA_VISIBLE_DEVICES=$g run_a $m $s $k > $W/logs/sim_${m}_${s}_s${k}.log 2>&1 < /dev/null; rc=$?
      fi
      echo "exit $rc $m:$s:$k $host gpu$g $(( $(date +%s) - t0 ))s $(date '+%F %T')" >> $LOG
      [ $rc -ne 0 ] && release $m $s $k "rc=$rc"
      progress=1
    done < $jf
  done
  [ $open = 0 ] && break
  [ $progress = 0 ] && sleep 60
done
echo "worker end pid $$ $(date '+%F %T')" >> $LOG
