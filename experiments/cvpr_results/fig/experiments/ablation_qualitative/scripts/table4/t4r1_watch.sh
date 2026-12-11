#!/bin/bash
# Table 4 alignment T4-R1: opportunistic helpers. Every 2 min check gpu114 GPU0-3 and gpu115 GPU1-3; a GPU with no compute process
# in two consecutive checks gets 2 queue workers on the REST lists (Latent-only LR1, then Full LR1; claims prevent duplicates).
# Never starts on a GPU that has any process. Exits when all 140 records exist. Run on gpu114 with setsid.
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene; cd $R
Q=$R/experiments/cvpr_results/fig/experiments/closed_loop/scripts/t1_queue.sh; C=$R/experiments/cvpr_results/fig/experiments/ablation_qualitative/configs
E=$R/work_dirs/cvpr_results/table1/episodes; L=$R/work_dirs/cvpr_results/exp9_ablation_qualitative/logs
declare -A seen started
nproc_on() { if [ "$1" = gpu114 ]; then nvidia-smi --query-compute-apps=pid --format=csv,noheader -i $2 | grep -c .; else r=$(ssh -n -o BatchMode=yes -o ConnectTimeout=10 $1 "nvidia-smi --query-compute-apps=pid --format=csv,noheader -i $2 | grep -c . ; true" 2>/dev/null | tail -n 1); echo ${r:-99}; fi; }   # fix 11-14 19:10: grep -c exit 1 on 0 matches made ssh fail -> "0\n99"
done_all() { n=$(ls $E/V3-T0-LATENT-ONLY-D1-LR1/*.json $E/V3-T0-D1-LR1/*.json 2>/dev/null | wc -l); [ $n -ge 140 ]; }
W="for w in 1 2; do ( bash $Q GG $C/jobs_V3-T0-LATENT-ONLY-D1-LR1_rest.txt; bash $Q GG $C/jobs_V3-T0-D1-LR1_rest.txt ) > /dev/null 2>&1 & sleep 3; done; wait"
echo "T4R1_WATCH_START $(date '+%F %T')" >> $L/t4r1_chain.log
while ! done_all; do
  for slot in gpu114:0 gpu114:1 gpu114:2 gpu114:3 gpu115:1 gpu115:2 gpu115:3; do
    [ -n "${started[$slot]}" ] && continue
    h=${slot%%:*}; g=${slot#*:}
    if [ "$(nproc_on $h $g)" = 0 ]; then
      if [ -n "${seen[$slot]}" ]; then
        cmd=${W//GG/$g}
        if [ $h = gpu114 ]; then setsid bash -c "$cmd" > /dev/null 2>&1 < /dev/null &
        else ssh -n -f -o BatchMode=yes $h "cd $R && setsid bash -c '$cmd' > /dev/null 2>&1 < /dev/null &" ; fi
        started[$slot]=1; echo "T4R1_HELPER_START $slot $(date '+%F %T')" >> $L/t4r1_chain.log
      else seen[$slot]=1; fi
    else unset seen[$slot]; fi
  done
  sleep 120
done
echo "T4R1_WATCH_END $(date '+%F %T')" >> $L/t4r1_chain.log
