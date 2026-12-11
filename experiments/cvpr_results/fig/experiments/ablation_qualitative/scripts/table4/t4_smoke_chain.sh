#!/bin/bash
# EXP9 Table 4 GPU smokes on ONE GPU (README S1 overfit, S3 closed-loop regression of the new entry with T0 weights, S4 3-step closed
# loop of each ablation arm). Waits for the Fig. 5 timing task on the same GPU to finish first. Usage: t4_smoke_chain.sh GPU
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene; cd $R
S2E=/bsuscratch/jiahuizhang/envs/seen2scene
T4=$R/experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/table4
W=$R/work_dirs/cvpr_results/exp9_ablation_qualitative/table4
MG="env -u LD_PRELOAD -u PYTHONPATH -u T3_CKPT -u V4_P1_MODE -u V3_CKPT -u V4_CKPT -u D_CONFIG /bsuscratch/jiahuizhang/envs/magician/bin/python"
G=$1; LOG=$W/smoke_chain_$(hostname -s)_g$G.log; mkdir -p $W
TL=$R/work_dirs/cvpr_results/exp9_ablation_qualitative/timing/logs/timing_$(hostname -s)_gpu$G.log
until grep -q "^end " $TL 2>/dev/null; do sleep 60; done
echo "start $(date '+%F %T') gpu$G (timing finished); gpu procs: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i $G | wc -l)" >> $LOG
for A in t4_explicit_only t4_latent_only; do                                   # S1 overfit smoke
  O=$W/$A/smoke/overfit; mkdir -p $O
  env CUDA_VISIBLE_DEVICES=$G LD_PRELOAD=$S2E/lib/libtbb.so LD_LIBRARY_PATH=$S2E/lib PYTHONPATH=$R PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 PYTHONUNBUFFERED=1 \
    $S2E/bin/python $T4/train_t4.py --variant $A --out $O --smoke overfit > $O/train.log 2>&1
  echo "S1 $A exit $? $(date '+%T') | $(python3 -c 1 2>/dev/null; $S2E/bin/python -c "import json,glob;f=glob.glob('$O/run_overfit.json');g=glob.glob('$O/t4_grad_check.json');m=glob.glob('$O/t4_manifest_*.json');print('overfit',json.load(open(f[0])).get('overfit') if f else None,'| grad',json.load(open(g[0])).get('pass') if g else None,'| init',json.load(open(m[0])).get('init_audit',{}).get('pass') if m else None)")" >> $LOG
done
O=$W/regression/t0_liberty_s0; mkdir -p $O                                   # S3 regression (T0 weights through the new entry)
CUDA_VISIBLE_DEVICES=$G $MG $T4/sim_out_t4.py --v3-ckpt $R/work_dirs/exp6_v3/task0_vae/checkpoints/final.pt --policy d1 --group V2M --scene liberty --start 0 --root $O > $O/sim.log 2>&1
echo "S3 rc $? $(date '+%T') | $($S2E/bin/python - <<PY
import glob, json, os
ep = json.load(open(glob.glob("$O/episodes/ep_*.json")[0])); r = json.load(open("$R/work_dirs/cvpr_results/table1/episodes/V3-T0-D1/liberty_s0.json"))
ref = json.load(open(os.path.join("$R", r["episode_file"])))
print("executed_keys equal", sum(a == b for a, b in zip(ep["executed_keys"], r["executed_keys"])), "/", len(r["executed_keys"]), "| max |coverage diff|", max(abs(a - b) for a, b in zip(ep["coverage"], ref["coverage"])))
PY
) | $(grep -h T4_MODEL $O/planner_logs/*.stderr 2>/dev/null | head -n 1 | cut -c1-160)" >> $LOG
for A in t4_explicit_only t4_latent_only; do                                   # S4 3-step closed loop with the smoke EMA
  O=$W/$A/smoke/closed_loop; mkdir -p $O
  CUDA_VISIBLE_DEVICES=$G $MG $T4/sim_out_t4.py --v3-ckpt $W/$A/smoke/overfit/ema_smoke.pt --group V2M --scene liberty --start 0 --moves 3 --root $O > $O/sim.log 2>&1
  echo "S4 $A rc $? $(date '+%T') | $(grep -h T4_MODEL $O/planner_logs/*.stderr 2>/dev/null | head -n 1 | cut -c1-200)" >> $LOG
done
echo "end $(date '+%F %T')" >> $LOG
