#!/bin/bash
# T4-R1: start one fixed-state worker on each GPU (gpu114 0-3, gpu115 1-3) that has no compute process in two consecutive checks
# (2 min apart), at most MAXW workers in total; exits when the lr1 group has every outdoor tag of the main group.
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene; cd $R
T4=$R/experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/table4; F=$R/work_dirs/cvpr_results/exp9_ablation_qualitative/table4/fixed/states
L=$R/work_dirs/cvpr_results/exp9_ablation_qualitative/logs; MAXW=${1:-3}
need=$(ls $F/main | grep -c -E "^(conf|e3|g2)_")
declare -A seen started; nw=0
nproc_on() { if [ "$1" = gpu114 ]; then nvidia-smi --query-compute-apps=pid --format=csv,noheader -i $2 | grep -c .; else r=$(ssh -n -o BatchMode=yes -o ConnectTimeout=10 $1 "nvidia-smi --query-compute-apps=pid --format=csv,noheader -i $2 | grep -c . ; true" 2>/dev/null | tail -n 1); echo ${r:-99}; fi; }   # fix 11-14 19:10: grep -c exit 1 on 0 matches made ssh fail -> "0\n99"
echo "T4R1_FIXED_WATCH_START need=$need $(date '+%F %T')" >> $L/t4r1_chain.log
while [ "$(ls $F/lr1 2>/dev/null | grep -c -E '^(conf|e3|g2)_.*\.jsonl$')" -lt "$need" ]; do
  for slot in gpu115:1 gpu115:2 gpu115:3 gpu114:0 gpu114:1 gpu114:2 gpu114:3; do
    [ $nw -ge $MAXW ] && break
    [ -n "${started[$slot]}" ] && continue
    h=${slot%%:*}; g=${slot#*:}
    if [ "$(nproc_on $h $g)" = 0 ]; then
      if [ -n "${seen[$slot]}" ]; then
        cmd="bash $T4/t4r1_fixed_worker.sh $g $nw"
        if [ $h = gpu114 ]; then (setsid nohup $cmd > /dev/null 2>&1 < /dev/null &)
        else ssh -n -f -o BatchMode=yes $h "cd $R && setsid nohup $cmd > /dev/null 2>&1 < /dev/null &"; fi
        started[$slot]=1; nw=$((nw+1)); echo "T4R1_FIXED_WORKER_START $slot $(date '+%F %T')" >> $L/t4r1_chain.log
      else seen[$slot]=1; fi
    else unset seen[$slot]; fi
  done
  sleep 150
done
echo "T4R1_FIXED_WATCH_END $(date '+%F %T')" >> $L/t4r1_chain.log
