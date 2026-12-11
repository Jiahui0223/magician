#!/bin/bash
#SBATCH --job-name=x3d_render
#SBATCH --partition=gpu
#SBATCH --gres=gpu:L40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --exclude=gpu114,gpu118
#SBATCH --output=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/work_dirs/cvpr_results/supplementary/website_assets/3d_exploration/render/logs/slurm_%j.out
# Website '3D exploration' -- RGB renders of the observations (magician env, read-only, 2 threads, episodes sequential).
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene
LOG=$R/work_dirs/cvpr_results/supplementary/website_assets/3d_exploration/render/logs
cd $R
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
for E in "$@"; do
  set -- $(echo $E | tr ':' ' ')
  t0=$(date +%s)
  env -u LD_PRELOAD -u PYTHONPATH /bsuscratch/jiahuizhang/envs/magician/bin/python \
    $R/experiments/cvpr_results/supplementary/website_assets/scripts/x3d_render.py $1 $2 $3 > $LOG/${1}_${2}_s${3}.log 2>&1
  echo "=== $1 $2 $3 exit $? wall $(( $(date +%s) - t0 ))s" | tee -a $LOG/launcher.log
done
