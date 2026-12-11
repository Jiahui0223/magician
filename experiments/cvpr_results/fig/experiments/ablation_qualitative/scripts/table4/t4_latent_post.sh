#!/bin/bash
# EXP9 Table 4, latent-only arm, run on gpu114 with setsid: wait for the 40K training to end -> publish final.pt (select_final_t4.py,
# same rule as T0 / explicit-only) -> append the V3-T0-LATENT-ONLY-D1 registry entry (yaml must parse, earlier lines unchanged) ->
# closed loops on gpu114 GPUs 0-3 (GPU 0-2 dunnottar-first, GPU 3 rest), each GPU pinned to 12 cores. Stops on any failed step.
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene; cd $R
T4=$R/experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/table4
W=$R/work_dirs/cvpr_results/exp9_ablation_qualitative/table4
L=$R/work_dirs/cvpr_results/exp9_ablation_qualitative/logs/t4_chain.log
PY=/bsuscratch/jiahuizhang/envs/seen2scene/bin/python
REG=$R/experiments/cvpr_results/fig/experiments/closed_loop/MODEL_REGISTRY.yaml
log() { echo "$1 V3-T0-LATENT-ONLY-D1 $(hostname -s) $(date '+%F %T')" >> $L; }
log "T4POST_WAIT"
until grep -q "formal end rc" $W/launch_t4_latent_only_gpu114.log; do sleep 120; done
grep -q "formal end rc 0" $W/launch_t4_latent_only_gpu114.log || { log "T4POST_STOP training rc != 0"; exit 1; }
while nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -q .; do sleep 30; done   # trainer processes gone
log "T4POST_TRAIN_DONE"
PYTHONPATH=$R CUDA_VISIBLE_DEVICES= $PY $T4/select_final_t4.py t4_latent_only > $W/t4_latent_only/select_final.log 2>&1 || { log "T4POST_STOP select_final failed"; exit 1; }
SHA=$(sha256sum $W/t4_latent_only/checkpoints/final.pt | cut -d' ' -f1)
STEP=$($PY -c "import json;print(json.load(open('$W/t4_latent_only/checkpoints/final.json'))['chosen_step'])")
JSHA=$($PY -c "import json;print(json.load(open('$W/t4_latent_only/checkpoints/final.json'))['sha256'])")
[ "$SHA" = "$JSHA" ] || { log "T4POST_STOP sha mismatch $SHA vs $JSHA"; exit 1; }
log "T4POST_FINAL step=$STEP sha=$SHA"
$PY - "$REG" "$SHA" "$STEP" <<'EOF' || { log "T4POST_STOP registry"; exit 1; }
import sys, yaml
reg, sha, step = sys.argv[1:]
txt = open(reg).read()
if "id: V3-T0-LATENT-ONLY-D1" in txt:
    sys.exit(0)
y = txt.split("\n")
j = next(n for n, l in enumerate(y) if l.strip() == "- id: V3-T0-EXPLICIT-ONLY-D1")
k = next(n for n in range(j, len(y)) if y[n].strip().startswith("historical_outdoor"))
entry = f'''  - id: V3-T0-LATENT-ONLY-D1
    label: "Table 4 Latent-only: V3-T0 without the 11 explicit-geometry channels + D1"
    role: t4
    status: READY
    status_reason: 2026-11-12 EXP9 Table 4（同 V3-T0-EXPLICIT-ONLY-D1）：从零训练 40K（gpu114 4 × L40S，2026-11-11 23:47 起），同 train_v3.json、seed 0、4 rank、同数据流，选模规则同 T0（选中 EMA {step}）。模型 = V3-T0 构造后去掉全部 11 个显式几何通道 ch（U-Net 输入 67），rf + valid 保留；23,533,286 参数。闭环同 V3-T0-EXPLICIT-ONLY-D1。
    sha256: {sha}
    checkpoint: work_dirs/cvpr_results/exp9_ablation_qualitative/table4/t4_latent_only/checkpoints/final.pt (EMA step {step}, model_cfg.cond = latent true, explicit false)
    policy: {{id: d1, code: experiments/exp6_v3/ablation_study/experiment_D_h3_lookahead/scripts/d_policy.py, hashes: "规划器 stderr 的 D_POLICY 行"}}
    model_hook: {{code: experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/table4/planner_t4.py, log: "规划器 stderr 的 T4_MODEL 行"}}
    inference: {{p1_mode: b2, inference_density: D100, scoring_density: S10, refresh: R10, planner: "Greedy-NV + d1", K: 4, euler_steps: 10, planning_region: 整个场景}}
    launch:
      command: |
        CUDA_VISIBLE_DEVICES=$G $MG experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/table4/sim_out_t4.py --v3-ckpt $R/work_dirs/cvpr_results/exp9_ablation_qualitative/table4/t4_latent_only/checkpoints/final.pt --policy d1 --group V2M --scene $S --start $K --root $T1W/closed_loop/outdoor/V3-T0-LATENT-ONLY-D1/V2M
    historical_outdoor: {{reusable_episodes: 0}}'''
new = y[:k + 1] + entry.split("\n") + y[k + 1:]
d = yaml.safe_load("\n".join(new))
m = [x for x in d["models"] if x["id"] == "V3-T0-LATENT-ONLY-D1"]
assert len(m) == 1 and m[0]["sha256"] == sha
assert new[:k + 1] == y[:k + 1]
open(reg, "w").write("\n".join(new))
EOF
log "T4POST_REGISTERED"
for g in 0 1 2 3; do
  mode=dun; [ $g = 3 ] && mode=rest
  setsid nohup taskset -c $((12*g))-$((12*g+11)) bash $T4/t4_closed_loop.sh V3-T0-LATENT-ONLY-D1 $g $mode > /dev/null 2>&1 < /dev/null &
  sleep 2
done
log "T4POST_LAUNCHED"
