#!/bin/bash
#SBATCH --job-name=x3d_replay
#SBATCH --partition=gpu
#SBATCH --gres=gpu:L40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --no-requeue
#SBATCH --exclude=gpu114,gpu118
#SBATCH --output=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/work_dirs/cvpr_results/supplementary/website_assets/3d_exploration/replay/logs/slurm_%j.out
bash /bsuscratch/jiahuizhang/projects/occupancy/seen2scene/experiments/cvpr_results/supplementary/website_assets/scripts/x3d_replay.sh "$@"
