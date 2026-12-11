#!/bin/bash
#SBATCH -J exp9_gpu115
#SBATCH -p gpu
#SBATCH -w gpu115
#SBATCH --gres=gpu:L40:4
#SBATCH -c 52
#SBATCH --mem=400G
#SBATCH -t 5-00:00:00
#SBATCH --no-requeue
#SBATCH -o /bsuscratch/jiahuizhang/projects/occupancy/seen2scene/work_dirs/cvpr_results/gpu_queue/sbatch_%x_%j.out
# 4 x L40S node allocation (user request 2026-11-11; 52 CPUs instead of 60 because 60 would preempt 3 OSG jobs of another user): one exclusive-GPU queue worker per GPU (experiments/cvpr_results/fig/scripts/
# gpu_queue_worker.sh, queue work_dirs/cvpr_results/gpu_queue/). The job stays alive while the workers wait for tasks; ad-hoc work
# can also be started with ssh + setsid on gpu115 (set CUDA_VISIBLE_DEVICES explicitly: ConstrainDevices = no).
echo "job $SLURM_JOB_ID node $(hostname -s) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES start $(date '+%F %T')"
nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader
for g in ${CUDA_VISIBLE_DEVICES//,/ }; do
  CUDA_VISIBLE_DEVICES=$g bash /bsuscratch/jiahuizhang/projects/occupancy/seen2scene/experiments/cvpr_results/fig/scripts/gpu_queue_worker.sh &
  sleep 2
done
wait
echo "end $(date '+%F %T')"
