# EXP9 Table 4：RayForge 条件分支消融（V3-T0）代码

规格见 `reports/audit_parts/B_table4.md` §1 / §3 / §4。实现方式为 (b)：`seen2scene/v3/*`、`experiments/exp6_v3/**` 和已有的 cvpr_results 脚本都没有改动，新代码全部在本目录。CPU 检查结果见 `reports/table4_code_check.md`。

| 文件 | 作用 |
|---|---|
| `model_t4.py` | `V3ModelT4(V3Model)`：先完整构造 T0，再修剪。Explicit-only：`rays = None`；两个消融臂都在 `torch.manual_seed(seed)` 之后新建 `unet.inp`（放在 `fork_rng` 内）。还包括 `view_cond`（按开关拼接，valid 通道始终保留）、`build`、`load_core` |
| `configs/model_t4_{explicit_only,latent_only}.json` | `model_v3.json` 的逐字节副本，只改 `version` / `note`，并增加 `cond` |
| `train_t4.py` / `train_t4.sh` | 包装不改动的 `seen2scene.v3.trainer`，走 arm t0，配置为 `train_v3.json`（sha 已校验）。hook：`model_cfg`、`make_model`（含 init 审计）、`getattr`（梯度检查）。`.sh` 是 4 卡 torchrun 启动器 |
| `select_final_t4.py` | `exp6_v3/shared/select_final.py` 的参数化副本，选模规则不变 |
| `planner_t4.py` / `t4_out_planner.py` / `sim_out_t4.py` | 规划器 hook（`PC.Core = T4Core`）、规划器子进程，以及等价于 `sim_out_d.py --policy d1` 的闭环入口 |
| `test_t4_cpu.py` | CPU 检查，生成 `reports/table4_code_check.md` |

冻结约定：
- 训练配置为 `train_v3.json`：40K 步、seed 0、4 rank。早停与选模规则和 T0 相同。T0 没有触发早停，选中的是 EMA@40000，分数 1.38033（`work_dirs/exp6_v3/task0_vae/checkpoints/final.json`）。
- Latent-only 去掉全部 11 个显式通道，U-Net 输入 67。
- Explicit-only 保留 VAE 和 `L_recon + KL`，U-Net 输入 14。
- 参数量：T0 23,539,622；Explicit-only 23,441,894；Latent-only 23,533,286。

论文里要披露的两点（审计 §1.3 / §5）：
- Latent-only 仍能通过 `x_τ` 的掩码零值知道 UNKNOWN 支持集。
- Explicit-only 的 VAE 收不到 L_FM 梯度，只是一个副任务，但它与生成器共享全局梯度裁剪。

公共变量（以下命令都假定已设置）。所有命令都在 **bash** 中运行，因为 zsh 不会对未加引号的 `$MG` / `$TRAIN_ENV` 分词。可以先执行 `bash`，再粘贴命令：
```bash
R=/bsuscratch/jiahuizhang/projects/occupancy/seen2scene; cd $R
S2E=/bsuscratch/jiahuizhang/envs/seen2scene
T4=$R/experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/table4
W=$R/work_dirs/cvpr_results/exp9_ablation_qualitative/table4
MG="env -u LD_PRELOAD -u PYTHONPATH -u T3_CKPT -u V4_P1_MODE -u V3_CKPT -u V4_CKPT -u D_CONFIG /bsuscratch/jiahuizhang/envs/magician/bin/python"
TRAIN_ENV="LD_PRELOAD=$S2E/lib/libtbb.so LD_LIBRARY_PATH=$S2E/lib PYTHONPATH=$R PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=6 PYTHONUNBUFFERED=1"
```

## 0. CPU 检查（已运行，66 / 66 通过）
```bash
CUDA_VISIBLE_DEVICES= PYTHONPATH=$R taskset -c 50-55 $S2E/bin/python -W ignore $T4/test_t4_cpu.py --threads 6
```

## 1. GPU 冒烟（尚未运行）
**S1：overfit。** 1 卡，200 步固定 batch，per-rank 尺寸模拟 4 卡，第 10 步做梯度检查。每个臂约 5–10 分钟。
```bash
for A in t4_explicit_only t4_latent_only; do
  O=$W/$A/smoke/overfit; mkdir -p $O
  env CUDA_VISIBLE_DEVICES=$G $TRAIN_ENV $S2E/bin/python $T4/train_t4.py --variant $A --out $O --smoke overfit > $O/train.log 2>&1; echo "exit $? $A"
done
```
通过标准：
- `run_overfit.json` 里 `overfit.drop > 0`。
- `t4_grad_check.json` 里 `pass = true`。
- `t4_manifest_*.json` 里 `init_audit.pass = true`。
- Explicit-only 的训练器自身字段 `grad_check_step10.pass` 会是 false，因为按设计 `rays` 的范数为 0.0。这一项以 `t4_grad_check.json` 为准。

**S2：2 步完整流程（可选，建议在正式训练前于同一节点运行）。** 4 卡 DDP，覆盖第 0 / 1 / 2 步的 `eval_dev` 评估、写出 `ema_00000{0,1,2}.pt`（`model_cfg` 含 `cond`）以及 `ckpt_last.pt`。
```bash
for A in t4_explicit_only t4_latent_only; do
  CUDA_VISIBLE_DEVICES=0,1,2,3 bash $T4/train_t4.sh $A $W/$A/smoke/pipe2 --override steps=2 eval_every=1 ckpt_every=1 eval_views=32
done
```

**S3：闭环回归。** 用 V3-T0 `final.pt`（没有 `cond`，所以 hook 建的就是 `V3Model`），通过 `sim_out_t4.py` 跑 liberty_s0 的 100 步（约 17 分钟）。执行键必须 101 / 101 与 Table 1 中 V3-T0-D1 的记录一致，覆盖率差应为 0。
```bash
O=$W/regression/t0_liberty_s0; mkdir -p $O
CUDA_VISIBLE_DEVICES=$G $MG $T4/sim_out_t4.py --v3-ckpt $R/work_dirs/exp6_v3/task0_vae/checkpoints/final.pt --policy d1 --group V2M --scene liberty --start 0 --root $O > $O/sim.log 2>&1; echo "rc $?"
$S2E/bin/python - <<PY
import glob, json, os
ep = json.load(open(glob.glob("$O/episodes/ep_*.json")[0])); r = json.load(open("$R/work_dirs/cvpr_results/table1/episodes/V3-T0-D1/liberty_s0.json"))
ref = json.load(open(os.path.join("$R", r["episode_file"])))
print("executed_keys equal", sum(a == b for a, b in zip(ep["executed_keys"], r["executed_keys"])), "/", len(r["executed_keys"]),
      "| max |coverage diff|", max(abs(a - b) for a, b in zip(ep["coverage"], ref["coverage"])))
PY
grep -h T4_MODEL $O/planner_logs/*.stderr | head -1      # 应为 "class": "V3Model"
```

**S4：消融臂闭环冒烟。** 用 S1 得到的 `ema_smoke.pt` 跑 3 步，确认规划器建出 `V3ModelT4`，并记录峰值显存。
```bash
for A in t4_explicit_only t4_latent_only; do
  O=$W/$A/smoke/closed_loop; mkdir -p $O
  CUDA_VISIBLE_DEVICES=$G $MG $T4/sim_out_t4.py --v3-ckpt $W/$A/smoke/overfit/ema_smoke.pt --group V2M --scene liberty --start 0 --moves 3 --root $O > $O/sim.log 2>&1; echo "rc $? $A"
  grep -h T4_MODEL $O/planner_logs/*.stderr | head -1  # "class": "V3ModelT4" 和对应的 cond / unet_in_ch（14 或 67）
done
```

## 2. 正式训练：每个臂 40K 步，4 卡（只在用户批准后启动，不要和主作业抢卡）
每个臂约 16 小时墙钟，约 64 GPU-h（参照 T0：4 × L40S，每步 1.34–1.37 s）。在节点分配内用 setsid 启动。两个臂可以在两台节点上并行，也可以在同一节点上先后运行。同一节点同时跑两个 torchrun 时，要给它们设置不同的 `PORT`。
```bash
for A in t4_explicit_only t4_latent_only; do mkdir -p $W/$A/runs/main; done
CUDA_VISIBLE_DEVICES=0,1,2,3 setsid nohup bash $T4/train_t4.sh t4_explicit_only $W/t4_explicit_only/runs/main > /dev/null 2>&1 &
# 另一台节点（或上一个臂结束后）：
CUDA_VISIBLE_DEVICES=0,1,2,3 setsid nohup bash $T4/train_t4.sh t4_latent_only $W/t4_latent_only/runs/main > /dev/null 2>&1 &
```
- 日志在 `$W/<arm>/runs/main/train.log`，每次尝试记一行 `start …` 和一行 `EXIT rc …`。
- 中断后重跑同一命令即可，训练器会从 `ckpt_last.pt` 续跑。续跑后的随机流按训练器的规则改变，要如实记录。
- 不要加 `--override`，否则配方就不再是 T0 配方。

## 3. 选模（CPU）
```bash
for A in t4_explicit_only t4_latent_only; do
  PYTHONPATH=$R CUDA_VISIBLE_DEVICES= $S2E/bin/python $T4/select_final_t4.py $A --dry      # 先看分数
  PYTHONPATH=$R CUDA_VISIBLE_DEVICES= $S2E/bin/python $T4/select_final_t4.py $A            # 发布 $W/$A/checkpoints/final.pt + final.json
done
```
- `final.json` 记录 `chosen_step`、`early_stopped`、`ema_at_budget_exists`、sha256，以及 T0 的参照值。
- 如果选中的不是 40K，按审计 §5.4 如实报告，可以附上 EMA@40K 作敏感性分析。

## 4. MODEL_REGISTRY.yaml 条目（草稿，由用户在发布 final.pt 后加入，本次没有编辑）
`<SHA_*>` 和 `<STEP_*>` 取自 `$W/<arm>/checkpoints/final.json`。
```yaml
  - id: V3-T0-EXPLICIT-ONLY-D1
    label: "Table 4 Explicit-only: V3-T0 without the 64-d latent ray features (LatentRayEncoder removed) + D1"
    role: t4
    status: READY
    status_reason: 2026-11-?? EXP9 Table 4（RayForge 条件分支消融，reports/audit_parts/B_table4.md §4，实现 (b)）：从零训练 40K。train_v3.json 不变（sha a076e088…），同 seed 0、4 rank、同数据流，早停 / 选模规则同 T0。模型 = V3-T0 构造后去掉 rf 与 LatentRayEncoder（rays = None，U-Net 输入 14），VAE 与 L_recon + KL 保留；其余参数初值与 T0 逐位相同；23,441,894 参数。闭环与 V3-T0-D1 相同（sim_out_t4.py = sim_out_d.py --policy d1 + planner_t4 模型 hook）；回归：T0 final.pt 经 sim_out_t4 跑 liberty_s0，与 V3-T0-D1 逐步一致。
    sha256: <SHA_EXPLICIT>
    checkpoint: work_dirs/cvpr_results/exp9_ablation_qualitative/table4/t4_explicit_only/checkpoints/final.pt (EMA step <STEP_EXPLICIT>, model_cfg.cond = {latent: false, explicit: true})
    policy: {id: d1, code: experiments/exp6_v3/ablation_study/experiment_D_h3_lookahead/scripts/d_policy.py, hashes: "规划器 stderr 的 D_POLICY 行"}
    model_hook: {code: experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/table4/planner_t4.py, log: "规划器 stderr 的 T4_MODEL 行"}
    inference: {p1_mode: b2, inference_density: D100, scoring_density: S10, refresh: R10, planner: "Greedy-NV + d1", K: 4, euler_steps: 10, planning_region: 整个场景}
    launch:
      command: |
        CUDA_VISIBLE_DEVICES=$G $MG experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/table4/sim_out_t4.py --v3-ckpt $R/work_dirs/cvpr_results/exp9_ablation_qualitative/table4/t4_explicit_only/checkpoints/final.pt --policy d1 --group V2M --scene $S --start $K --root $T1W/closed_loop/outdoor/V3-T0-EXPLICIT-ONLY-D1/V2M
    historical_outdoor: {reusable_episodes: 0}
  - id: V3-T0-LATENT-ONLY-D1
    label: "Table 4 Latent-only: V3-T0 without the 11 explicit-geometry channels + D1"
    role: t4
    status: READY
    status_reason: 2026-11-?? EXP9 Table 4（同上）：模型 = V3-T0 构造后去掉全部 11 个显式几何通道 ch（U-Net 输入 67），rf + valid 保留；其余参数初值与 T0 逐位相同；23,533,286 参数。训练 / 选模 / 闭环同 V3-T0-EXPLICIT-ONLY-D1。
    sha256: <SHA_LATENT>
    checkpoint: work_dirs/cvpr_results/exp9_ablation_qualitative/table4/t4_latent_only/checkpoints/final.pt (EMA step <STEP_LATENT>, model_cfg.cond = {latent: true, explicit: false})
    policy: {id: d1, code: experiments/exp6_v3/ablation_study/experiment_D_h3_lookahead/scripts/d_policy.py, hashes: "规划器 stderr 的 D_POLICY 行"}
    model_hook: {code: experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/table4/planner_t4.py, log: "规划器 stderr 的 T4_MODEL 行"}
    inference: {p1_mode: b2, inference_density: D100, scoring_density: S10, refresh: R10, planner: "Greedy-NV + d1", K: 4, euler_steps: 10, planning_region: 整个场景}
    launch:
      command: |
        CUDA_VISIBLE_DEVICES=$G $MG experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/table4/sim_out_t4.py --v3-ckpt $R/work_dirs/cvpr_results/exp9_ablation_qualitative/table4/t4_latent_only/checkpoints/final.pt --policy d1 --group V2M --scene $S --start $K --root $T1W/closed_loop/outdoor/V3-T0-LATENT-ONLY-D1/V2M
    historical_outdoor: {reusable_episodes: 0}
```
Full RayForge 行直接复用 `V3-T0-D1`（审计 §0：REUSED_VERIFIED 候选）。

## 5. 通过 t1_queue.sh 跑闭环（草稿，本次没有编辑 t1_queue.sh）
**第一步：加 case 行。** 在 `run_sim()` 的 `V3-T0-K[28]D[12])` 一行之后加入下面两行。按 EXP9 先例，先把原文件备份到 `manifests/backup_<date>/` 并记录 SHA256。
```bash
    V3-T0-EXPLICIT-ONLY-D1) $MG $X/cvpr_results/exp9_ablation_qualitative/scripts/table4/sim_out_t4.py --v3-ckpt $R/work_dirs/cvpr_results/exp9_ablation_qualitative/table4/t4_explicit_only/checkpoints/final.pt --policy d1 --group V2M --scene $s --start $k --root $root ;;   # EXP9 Table 4
    V3-T0-LATENT-ONLY-D1) $MG $X/cvpr_results/exp9_ablation_qualitative/scripts/table4/sim_out_t4.py --v3-ckpt $R/work_dirs/cvpr_results/exp9_ablation_qualitative/table4/t4_latent_only/checkpoints/final.pt --policy d1 --group V2M --scene $s --start $k --root $root ;;   # EXP9 Table 4
```
`group_of()` 对这两个 ID 返回 V2M，无需修改。`import_episodes.py` 从 registry 取 sha256，所以第 4 步的条目要先加入。

**第二步：生成作业文件。** 每个 ID 70 条，由 V3-T0-D1 的作业文件改名得到（dunnottar 5 条单列）：
```bash
C=$R/experiments/cvpr_results/fig/experiments/ablation_qualitative/configs
for M in V3-T0-EXPLICIT-ONLY-D1 V3-T0-LATENT-ONLY-D1; do
  sed "s/^V3-T0-D1:/$M:/" $R/experiments/cvpr_results/fig/experiments/closed_loop/configs/jobs_t0d1_dun.txt  > $C/jobs_${M}_dun.txt
  sed "s/^V3-T0-D1:/$M:/" $R/experiments/cvpr_results/fig/experiments/closed_loop/configs/jobs_t0d1_rest.txt > $C/jobs_${M}_rest.txt
done
```

**第三步：在一台 4 卡节点上运行。** 一个 ID 约 2 小时墙钟，与 `run_t0d1.sh` 相同。先跑 dunnottar，每卡只放一个规划器（峰值约 40 GB），再按每卡 3 个 worker 跑其余场景。
```bash
Q=$R/experiments/cvpr_results/fig/experiments/closed_loop/scripts/t1_queue.sh; M=V3-T0-EXPLICIT-ONLY-D1    # 然后 M=V3-T0-LATENT-ONLY-D1
setsid nohup bash -c "for g in 0 1 2 3; do bash $Q \$g $C/jobs_${M}_dun.txt & done; wait;
  for g in 0 1 2 3; do for w in 1 2 3; do bash $Q \$g $C/jobs_${M}_rest.txt & sleep 2; done; done; wait" > /dev/null 2>&1 &
```
输出位置：
- episode 记录：`work_dirs/cvpr_results/table1/episodes/<ID>/`，目标 70 / 70。
- 队列日志：`work_dirs/cvpr_results/table1/g3/logs/queue_<host>_<g>.log`。
- 失败的作业会被 release 并重试（最多 3 次）。
