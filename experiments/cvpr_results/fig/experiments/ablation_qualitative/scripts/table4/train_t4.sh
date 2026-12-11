#!/bin/bash
# EXP9 Table 4 -- formal 40K scratch run of one conditioning-ablation arm of V3-T0 on 4 GPUs (torchrun, 4 ranks; the world size
# is part of the recipe: trajectories are sharded sorted()[rank::4] and the per-rank batch is derived from it).
# Same environment as the V3-T0 launcher work_dirs/exp6_v3/train_arm.sh (seen2scene env, LD_PRELOAD libtbb, OMP_NUM_THREADS=6).
# Usage: CUDA_VISIBLE_DEVICES=a,b,c,d [PORT=29xyz] train_t4.sh ARM OUTDIR [trainer args, e.g. --smoke short]
#   ARM     t4_explicit_only | t4_latent_only
#   OUTDIR  run directory, e.g. work_dirs/cvpr_results/exp9_ablation_qualitative/table4/<ARM>/runs/main
#   PORT    optional: c10d rendezvous port (needed only when two torchrun jobs share a node); default --standalone
# Resume: run the same command again (the trainer resumes from OUTDIR/ckpt_last.pt). The log OUTDIR/train.log gets one
# "start ..." and one "EXIT <rc> ..." line per attempt (select_final_t4.py requires an "EXIT 0" line).
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene
S2E=/bsuscratch/jiahuizhang/envs/seen2scene
ARM=$1; OUT=$2
[ $# -ge 2 ] && shift 2
case "$ARM" in t4_explicit_only|t4_latent_only) ;; *) echo "usage: train_t4.sh t4_explicit_only|t4_latent_only OUTDIR [args]"; exit 2 ;; esac
[ -n "$OUT" ] || { echo "OUTDIR missing"; exit 2; }
[ -n "$CUDA_VISIBLE_DEVICES" ] || { echo "set CUDA_VISIBLE_DEVICES to the 4 GPUs of this run"; exit 2; }
[ $(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .) -eq 4 ] || { echo "CUDA_VISIBLE_DEVICES must list exactly 4 GPUs (got $CUDA_VISIBLE_DEVICES)"; exit 2; }
case "$OUT" in /*) ;; *) OUT=$R/$OUT ;; esac
mkdir -p "$OUT"; cd $R
export LD_PRELOAD=$S2E/lib/libtbb.so LD_LIBRARY_PATH=$S2E/lib PYTHONPATH=$R PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 PYTHONUNBUFFERED=1
if [ -n "$PORT" ]; then RDZV="--rdzv-backend=c10d --rdzv-endpoint=localhost:$PORT --nnodes 1"; else RDZV="--standalone"; fi
echo "start $ARM $(hostname -s) GPUs $CUDA_VISIBLE_DEVICES job ${SLURM_JOB_ID:-interactive} git $(git rev-parse --short HEAD) $(date '+%F %T') args: $*" >> "$OUT/train.log"
$S2E/bin/torchrun $RDZV --nproc_per_node 4 $R/experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/table4/train_t4.py \
  --variant $ARM --out "$OUT" "$@" >> "$OUT/train.log" 2>&1
rc=$?
echo "EXIT $rc $ARM $(hostname -s) $(date '+%F %T')" >> "$OUT/train.log"
exit $rc
