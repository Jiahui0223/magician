#!/bin/bash
# A2 chain on one node: wait until every A1 / A3 / B3 job has a record (or gave up) and none of our closed-loop processes runs on
# this node, then start one exclusive timing worker per GPU. Usage: a2_chain.sh RUNLIST JOBFILE...
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene; cd $R
CL=$R/work_dirs/cvpr_results/supplementary/cl; EPI=$R/work_dirs/cvpr_results/supplementary/episodes; W=$R/work_dirs/cvpr_results/supplementary/a2_time
S=$R/experiments/cvpr_results/supplementary/exp_a2_time_to_target/scripts; RL=$(readlink -f $1); shift
echo "A2_CHAIN_WAIT $(hostname -s) $(date '+%F %T')" >> $CL/logs/chain.log
while true; do
  left=0
  for jf in "$@"; do
    while read -r m s k; do [ -z "$m" ] && continue; [[ $m == \#* ]] && continue
      [ -f $EPI/$m/${s}_s$k.json ] || [ -f $CL/claims/${m}_${s}_${k}.gaveup ] || [ -f $CL/STOP ] || left=1; done < $jf
  done
  [ $left = 0 ] && [ $(pgrep -u $USER -fc 'e_sim.py|e3_sim.py|sim_out_d.py|t24_out_sim.py|m_t7_|scone_sim_out|fisherrf_sim_out|supp_queue.sh|b3_queue.sh') = 0 ] && break
  sleep 120
done
[ -f $W/STOP ] && { echo "A2 STOP file present, not starting" >> $CL/logs/chain.log; exit 0; }
echo "A2_START $(hostname -s) $(date '+%F %T')" >> $CL/logs/chain.log
for g in 0 1 2 3; do bash $S/a2_worker.sh $g $RL & sleep 20; done
wait
echo "A2_DONE $(hostname -s) $(date '+%F %T')" >> $CL/logs/chain.log
