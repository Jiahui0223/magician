#!/bin/bash
# Generic exclusive-GPU queue worker (2026-11-11). Keeps an allocation alive between experiments and runs task scripts one at a time on
# this worker's GPU: tasks are bash files in $Q/pending/ (taken in name order, claimed by an atomic mv), logs in $Q/logs/<task>.log,
# finished tasks move to done/ or failed/. Stop all workers: touch $Q/STOP; stop one: touch $Q/STOP_<worker id>.
Q=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/work_dirs/cvpr_results/gpu_queue
mkdir -p $Q/pending $Q/running $Q/done $Q/failed $Q/logs
ID=${SLURM_JOB_ID:-$(hostname -s)}_gpu${CUDA_VISIBLE_DEVICES}
echo "$(date '+%F %T') worker $ID on $(hostname -s) gpu $CUDA_VISIBLE_DEVICES started" >> $Q/workers.log
while [ ! -f $Q/STOP ] && [ ! -f $Q/STOP_$ID ]; do
  t=$(ls $Q/pending/*.sh 2>/dev/null | sort | head -n 1)
  if [ -z "$t" ]; then sleep 60; continue; fi
  b=$(basename $t .sh)
  mv $t $Q/running/${b}__$ID.sh 2>/dev/null || continue
  echo "$(date '+%F %T') $ID start $b" >> $Q/workers.log
  WORKER_ID=$ID bash $Q/running/${b}__$ID.sh > $Q/logs/$b.log 2>&1 < /dev/null
  rc=$?
  [ $rc = 0 ] && mv $Q/running/${b}__$ID.sh $Q/done/ || mv $Q/running/${b}__$ID.sh $Q/failed/
  echo "$(date '+%F %T') $ID end $b rc=$rc" >> $Q/workers.log
done
echo "$(date '+%F %T') worker $ID stopped" >> $Q/workers.log
