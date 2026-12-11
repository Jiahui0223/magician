#!/bin/bash
#SBATCH -J supp_dgt_gpu113
#SBATCH -p gpu
#SBATCH -w gpu113
#SBATCH --gres=gpu:L40:4
#SBATCH -c 32
#SBATCH --mem=256G
#SBATCH -t 3-00:00:00
#SBATCH --no-requeue
#SBATCH -o /bsuscratch/jiahuizhang/projects/occupancy/seen2scene/work_dirs/cvpr_results/supplementary/depth_gt/sbatch/%x_%j.out
# Holder for the supplementary planning-depth / GT-depth ablation (user 2026-11-21: one more 4-GPU node, 8 GPUs in total).
# The job only sleeps; queue workers are started with ssh + setsid (CUDA_VISIBLE_DEVICES set explicitly: ConstrainDevices = no),
# at most 2 planner processes per GPU, 2 threads each. scancel the job when the queue is finished.
echo "job $SLURM_JOB_ID node $(hostname -s) CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES start $(date '+%F %T')"
sleep 3d
