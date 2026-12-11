#!/bin/bash
# Release the claims of jobs that were running on HOST when its allocation ended (no record yet): partial outputs move to
# cl/failed/... exactly as the workers' release() does (A naming <model>_<tag>_tryN; B3 naming <model>_<scene>_s<k>_tryN), so the
# remaining workers pick the jobs up again. 2026-11-19 19:52: B3 models added (gpu114 also runs St. Sofia jobs before its deadline).
# Usage: supp_release_host.sh HOST   (run only after HOST's workers are gone)
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene
W=$R/work_dirs/cvpr_results/supplementary/cl; EPI=$R/work_dirs/cvpr_results/supplementary/episodes
MODELS="V3-T0-D1-B3REG V3-T0-D1-REP0 V3-T0-D1-REP1 V3-T0-D1-REP2 V3-T0-DV2 V3-T0-D1 MAG-B RANDOM MACARONS SCONE FISHERRF"
grp() { case $1 in MAG-B) echo MAG-B ;; RANDOM) echo random ;; MACARONS) echo macarons ;; SCONE) echo scone ;; FISHERRF) echo FisherRF ;; *) echo V2M ;; esac; }
rep_of() { case $1 in V3-T0-D1-REP[0-9]) echo ${1: -1} ;; *) echo 0 ;; esac; }
is_b3() { [ "$2" = sofia_church ] || [[ " V3-T0-D1-B3REG MAG-B RANDOM MACARONS SCONE FISHERRF " == *" $1 "* ]]; }
for c in $W/claims/*.claim; do
  [ -f "$c" ] || continue; grep -q "^$1:" "$c" || continue
  b=$(basename $c .claim); k=${b##*_}; rest=${b%_*}; m=""
  for mm in $MODELS; do [[ $rest == ${mm}_* ]] && { m=$mm; s=${rest#${mm}_}; break; }; done
  [ -z "$m" ] && continue
  [ -f $EPI/$m/${s}_s$k.json ] && continue
  if is_b3 $m $s; then
    n=$(ls -d $W/failed/${m}_${s}_s${k}_try* 2>/dev/null | wc -l); dst=$W/failed/${m}_${s}_s${k}_try$((n+1)); mkdir -p $dst
    case $m in
      FISHERRF) [ -d $W/closed_loop/FISHERRF/${s}_s$k ] && mv $W/closed_loop/FISHERRF/${s}_s$k $dst/ ;;
      SCONE) for f in $W/closed_loop/SCONE/*/*scone_${s}_s${k}_r0*; do [ -e "$f" ] && mv "$f" $dst/; done ;;
      *) G=$(grp $m); tag=${G}_${s}_s${k}_r$(rep_of $m)
         for sub in frames svc ckpt planner_logs episodes; do
           for f in $W/closed_loop/$m/$G/$sub/*${tag}*; do [ -e "$f" ] && mkdir -p $dst/$sub && mv "$f" $dst/$sub/; done
         done ;;
    esac
    for f in $W/metrics/$m/*/*${s}_s${k}_r*.json; do [ -e "$f" ] && mv "$f" $dst/; done
  else
    tag=V2M_${s}_s${k}_r$(rep_of $m); root=$W/closed_loop/$m/V2M
    n=$(ls -d $W/failed/${m}_${tag}_try* 2>/dev/null | wc -l); dst=$W/failed/${m}_${tag}_try$((n+1)); mkdir -p $dst
    for sub in frames svc ckpt planner_logs episodes; do
      for f in $root/$sub/*${tag}*; do [ -e "$f" ] && mkdir -p $dst/$sub && mv "$f" $dst/$sub/; done
    done
    [ -f $W/metrics/$m/V2M/$tag.json ] && mv $W/metrics/$m/V2M/$tag.json $dst/
  fi
  mv $c $dst/
  echo "released $m:$s:$k (host $1 ended) -> $dst $(date '+%F %T')" | tee -a $W/logs/requeue.log
done
