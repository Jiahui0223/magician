# 历史运行时间测量审计（EXP8-R2，只读 CPU 审计，2026-11-11）

**目的：** 找出本项目中所有历史运行时间、延迟和效率测量，判断哪些能用于 CVPR Table 2。Table 2 针对当前模型 RAYSCOUT，即 V3-T0@40K + D1，K = 4，10 步 Euler，两步 CDGR。

**方式：**
- 只读，没有运行 GPU 代码，没有修改任何已有文件。
- 文中标注"本审计重算"的数字，都用 `/bsuscratch/jiahuizhang/envs/seen2scene/bin/python` 在 CPU 上解析已有日志得到。

**检索范围：**
- 关键词（不区分大小写）：efficiency_coverage、coverage_gain、value_cov、runtime、latency、raymarch、speed、profil*、ms/candidate、s/step、decision_s、timing；中文：每步决策、决策时间、耗时、计时、独占、墙钟。
- 文件：`experiments/**/*.md`、被引用的计时脚本、`work_dirs` 下的 `timing/`、`planner_logs/`、`episodes/` 目录。
- `git log --all`，共 161 个提交。与效率相关的提交只有：
  - `d91d330`（F1 runtime）
  - `8eef1ce`（H 受控计时）
  - `6b58667` / `e878e3b`（Table 1 COMPUTE_COST）
  - `54917d0` / `300076b`（EXP8）
- `experiments/exp1_infra`、`exp2_baseline`、`exp3*`、`exp4_*` **不在 git 中**（`git ls-files experiments` 不含这些目录），日期按报告正文和文件时间确定。

---

## 0. 结论

1. **两条指定声明都找到了原始报告、原始日志和计时代码，但都不能用于当前模型。**
   - "64 candidates × 8 worlds × 128² rays：0.57 s / 1.52 s"
     - 出处：EXP1 task4（2026-09-26）。
     - 测的是 3D-FRONT patch 上自写 TSDF 光线步进器 `PatchRaycaster.cast`，对 **8 份同一个解码世界**的投射。
     - 1.52 s 实际包含 G_cov **和 G_free**，而不只是 G_cov。
     - 与 RAYSCOUT 的生成链路无关。
   - "V2 K4 ≈ 42–47 ms/candidate"
     - 出处：EXP5 T0.10（2026-10-25），V2 Original EMA@60k，MP3D 站点图，独占 L40S。
     - 报告没有写计算公式。本审计从原始 `planner.jsonl` 按 Σ(`projection_s` + `sampling_s`) / Σ候选数 精确复现为 41.6 / 47.3 ms。
     - 它**只包含投影和 Flow 采样**，不含条件编码和解码。
2. **历史测量中没有任何一条能直接作为 RAYSCOUT 的 Table 2 数值。** 唯一可用的是 EXP8（独占 L40S、真实状态配对重放）。
3. **有 4 条受控历史测量与 EXP8 在量级上一致，可作为交叉核对**（只放在审计或补充材料，不进 Table 2）：
   - **两步前瞻：** H3（V3-T1 + 两步前瞻）在 barts_s0 上独占计时，每步计算周期中位数 3.86 s；EXP8 同一场景 V3-T0 + D1 为 3.76 s，相差 2.6%。
   - **一步规划：** V2 系列一步 K = 4 为 0.39–0.54 s（T1.3、F1 B0）；EXP8 的 R2（V3-T0，一步，K = 4）为 0.563 s。
   - **每视角 Flow 采样：** V5 微基准用同尺寸的 2D flow U-Net（K = 4，10 步 Euler，7,296 射线），每视角 39 ms；EXP8 第一层每候选 42.5 ms。
   - **每候选成本：** T0.10 的 V2 每候选（投影 + 采样）41.6–47.3 ms；EXP8 第一层每候选 50.2 ms。
4. **闭环 episode 自带的逐步计时**（Table 1、Table 3、EXP7 MP3D）覆盖真实 episode 的每一步，但都是共享 GPU 下测得的（每卡 2–3 个进程）。
   - 绝对值比 EXP8 的独占测量高约 1.8–2.7 倍。
   - 室内刷新步的中位数被放大到约 50 s。
   - 只能作为"生产负载下排序相同"的旁证。

---

## 1. 当前参照：EXP8（简述）

| 项 | 内容 | 出处 |
|---|---|---|
| 被测对象 | V3-T0@40K（sha `7ed0ddd7…`），bf16 autocast，10 步 Euler，K = 4，R10（GeoAnchor 每 10 步刷新），D1 两步前瞻；MAGICIAN beam 10 × 10（官方 e697009 核心） | `efficiency/report/BENCHMARK_PROTOCOL.md:8,11` |
| 输入状态 | 重放 Table 1 的真实轨迹。室外 7 条 × t = 10..99（n = 630）；室内 EXP7 MP3D 8 条 × t = 10..149（n = 1,120）；两种方法逐步收到相同的观测 | `BENCHMARK_PROTOCOL.md:13-22`；`MP3D_RUNTIME.md:3-12` |
| 硬件 | NVIDIA L40S 46 GB，每个作业独占 1 张卡，作业内各次运行顺序执行 | `RESOURCE_AUDIT.md:19-21`；`BENCHMARK_PROTOCOL.md:24-27` |
| 计时口径 | 决策延迟：RAYSCOUT 为 `decision_s − p1_s`，MAGICIAN 为 `occ_s + novelty_s + beam_s`；计算周期为 `decision_s`。RAYSCOUT 在每个阶段边界 `torch.cuda.synchronize()`；MAGICIAN 靠隐式同步，并用往返墙钟交叉核对 | `BENCHMARK_PROTOCOL.md:32-36` |
| 主结果（决策延迟中位数） | 室外：RAYSCOUT 3.30 s（均值 3.35 ± 0.74，P95 4.68），MAGICIAN 5.96 s。室内：3.57 s 对 4.56 s。室内计算周期均值 RAYSCOUT 反而更慢（5.12 对 4.74 s） | `tables/T2_indoor_outdoor.md:3-6`；`report/FINAL_REPORT.md:30-33,133-137` |
| 缩放（redeemer + eiffel） | R1（K1，一步）0.305 s；R2（K4，一步）0.563 s；R3（K1，CDGR）0.975 s；R4（K4，CDGR）2.782 s | `report/RUNTIME_RESULTS.md:30-33` |
| 原始数据 | `efficiency/raw/*.jsonl`、`raw_in/*.jsonl`。字段：`decision`、`cycle`、`roundtrip`、`map_update`、`geometry`、`geoanchor_refresh`、`l1_projection`、`l1_conditioning`、`l1_flow_sampling`、`l1_decode_and_distp1`、`policy`、`n_legal`、`l2_predicted_views`、`search_nodes`、`pick_equal`；带 `-PROF` 的文件另有 `eff.*` 模块计时 | 例：`experiments/cvpr_results/fig/experiments/efficiency/raw/OURS-K4D2__V3-T0-D1_barts_s0.jsonl` |
| 已知局限 | 只测了一种 GPU；每条轨迹只跑一次；没有测 Euler 5 / 20 步（历史上也没有找到任何 Euler 步数的计时消融） | `FINAL_REPORT.md:91,125` |

**派生量（本审计按 EXP8 原始数据重算，供下文比较）：**
- 7 条室外轨迹、t ≥ 10 合计：第一层每候选 Σ(`l1_projection` + `l1_flow_sampling`) / Σ`n_legal` = **50.2 ms**，其中只算 Flow 采样为 **42.5 ms**；四段全部（含条件编码与解码）为 55.7 ms。
- barts_s0 的计算周期 `cycle`，全部 100 步取中位数为 **3.76 s**，100 步合计 365 s。

---

## 2. 两条指定声明的定位

### 2.1 "64 candidates × 8 worlds × 128² rays：Depth-only ≈ 0.57 s，Depth + G_cov ≈ 1.52 s" —— 找到

| 项 | 内容 |
|---|---|
| 报告原文 | `experiments/exp1_infra/results.md:190`："耗时（64 个视角 × 8 个世界）：只算深度 0.57 s；加上 G_cov 和 G_free 共 1.52 s"；同一结论另见 `results.md:212`、`exp1_summary.md:465`、`results.md:482` |
| 原始数值 | `work_dirs/exp1_infra/task4_raycast/report.json:264-265`：`timing_64views_K8_depth_only_s` = 0.5696，`timing_64views_K8_with_scores_s` = 1.5195（文件时间 2026-09-26 21:32） |
| 计时代码 | `experiments/exp1_infra/task4_raycast.py:179-197`（脚本说明见 :17） |
| 日期 / 提交 | 2026-09-26（`results.md` 写明"task4 通过标准（2026-09-26 你已确认）"）；不在 git 中 |
| 被测对象 | `seen2scene/active/raycast.py` 的 `PatchRaycaster.cast`：GPU 光线步进，步长 0.5 体素，三线性插值，取第一个正到负的过零点（`results.md:168-171`）。这一步**不涉及任何生成模型** |
| 输入形状 | 3D-FRONT 一个 dev patch；N = 64 个候选（`CandidateGenerator.generate(0, 0)`）；8 个"世界"是同一个解码世界复制 8 份（`decoded_world(rec_dir)[None].repeat(8, 1, 1, 1)`，:183）；每个候选 128² = 16,384 条光线（`RES = 128`，:43），60° 视场 |
| 计时方式 | 两个循环，各对 64 个候选调用一次 `rc.cast`：第一个只算深度，第二个传入 `observed_structure=obs`，因此会算 G_cov 和 G_free。前后都有 `torch.cuda.synchronize()`（:190-197）。只跑一次，没有预热，没有重复；第一个循环可能包含 CUDA 首次调用开销 |
| 硬件 | 没有记录（`report.json` 和 `run.log` 都没有 GPU 型号、主机或独占状态） |
| K / Euler / 规划 | 不适用（没有 flow）；没有规划，只有投射和打分 |
| 判定 | **REFERENCE ONLY**。有原始数值和代码，可以复现，但测的是另一条链路：显式 3D TSDF 世界上的光线步进。当前 RAYSCOUT 不对 3D 世界做光线投射，而是由 2D flow 直接生成每条射线的首次命中深度。光线数（16,384 对 7,296）、"世界"的含义（8 份相同世界对 K = 4 个噪声样本）、数据集（3D-FRONT 对 Macarons++ / MP3D）、打分（G_cov + G_free 对 DistP1 + value_cov）都不同 |
| 措辞更正 | 不应写成 "Depth + G_cov"：1.52 s 包含 G_cov **和** G_free（`results.md:190`） |

### 2.2 "早期 V2 K4 flow 推理 ≈ 42–47 ms/candidate" —— 找到

| 项 | 内容 |
|---|---|
| 报告原文 | `experiments/exp5_future_view/task0/reports/T0.10_fair_comparison.md:40,210`："V2 每个候选（K = 4，含投影）为 42–47 ms，其中 flow 采样占约 80%"；转述见 `T0.11_final_comparison.md:14,74,101`、`task0/TASK0_FINAL_REPORT.md:318` |
| 日期 / 提交 | 计时 2026-10-25 01:10–01:23（`T0.10_fair_comparison.md:201`；`magician_comparison/RUN_MANIFEST.json` 中的 "T0.10 timing" 记录）；报告随 `9fcbdb2`（2026-10-29，EXP5 归档）提交 |
| 原始日志 | `work_dirs/exp5_future_view/task0/magician_comparison/shared_protocol/timing/V2K4/{8194nk5LbLH_L1_S2,2azQ1b91cZZ_L0_S60}/planner.jsonl`（各 20 行，t = 0..19）。字段：`timing.projection_s`、`cond_s`、`sampling_s`、`decode_score_s`、`decision_s`、`refresh.refresh_s`、`peak_mem_gb` |
| 运行脚本 | `work_dirs/.../magician_comparison/run_timing.sh`：在一张 GPU 上依次运行 `t06_sim.py --method V2K4 --moves 20`，然后是 MAG-G、MAG-B；运行前的 GPU 状态见 `shared_protocol/timing.gpu_state_before.txt`（gpu115 的 4 张 NVIDIA L40S，0 MiB，利用率 0%） |
| 模型 | V2 Original EMA@60k（`exp5_future_view/task1/FROZEN_MANIFEST.json:77-78`，sha `a379c0fb…`；`t06_planner.py:71-78` 通过 `v2_frozen` 加载） |
| 输入形状 | MP3D 站点图，每步 5–13 个合法候选（小楼层平均 6.1 个，大楼层 9.6 个）；K = 4；10 步 Euler（`v2_plan_core.Core(steps=10)`）；每视角 7,296 条射线（噪声张量 `[K, 2, 64, 128]`） |
| 同步 | `v2_plan_core.score_state` 的各段都用 `sync()` 包住（`task1/scripts/v2_plan_core.py:63-65,72-125`）。`t06_planner.py:131` 的 `decision_s` 末尾没有显式同步，但分数此前已转成 Python float，等于隐式同步 |
| 规划 | 一步 greedy（DistP1 取 argmax），没有 beam，也没有 CDGR |
| 原始公式 | 报告没有写。本审计重算，t = 1..19：Σ(`projection_s` + `sampling_s`) / Σ候选数 = **41.6 ms**（小楼层）/ **47.3 ms**（大楼层），与报告的 "42–47 ms" 一致；其中 Flow 采样占 80.5% / 83.3%，与"约 80%"一致。只算 Flow 采样为 33.5 / 39.4 ms；四段全部为 48.5 / 58.2 ms。用其他组合都对不上 42–47 |
| 同时期的整步数值 | 每步决策 0.52 s / 0.77 s（t = 1..19 均值，含 R10 刷新的摊销）；本审计重算为 0.520 / 0.770 s，与报告一致 |
| 判定 | **REFERENCE ONLY**。数值能由原始日志精确复现，但：(1) 模型是 V2，3D U-Net 编码器加 32 点射线编码器，而不是 V3-T0 的 VAE 潜空间加潜空间射线编码器；(2) 场景是室内站点图；(3) 规划是一步 greedy；(4) "每候选"只包含投影和采样 |
| 与当前模型的数量级对照 | 两者的 2D flow U-Net 尺寸相同（V2 为 22.33 M，`task1/architecture_measured.md:10`；V3-T0 的 `unet` 为 22,333,890，`efficiency/tables/model_params.json`），射线数也相同（7,296）。EXP8 第一层每候选（投影 + 采样）50.2 ms、只算采样 42.5 ms，与 V2 同一量级 |

---

## 3. 历史测量总表

**表中的缩写：**
- **独占**：该 GPU 上只有这一个计时进程。
- **共享**：同一张卡上有其他 worker 或作业。
- **同步**：计时代码在计时边界处调用了 `torch.cuda.synchronize`。
- **计算周期**：含在线地图更新（P1 融合）。
- **决策延迟**：不含地图更新。

**判定标签：**
- REUSABLE：可直接用于当前 RAYSCOUT。
- REFERENCE ONLY：模型或协议不同，只能作参考。
- NOT REPRODUCIBLE：找不到原始日志或代码，或者只是估计值。

### 3.1 受控 / 独占测量

| # | 来源（path:line） | 日期 / 提交 | 模型 | 硬件 | 输入形状 | K | Euler | 覆盖评分 | 规划 | 同步 | 数值 | 判定 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A1 | `exp1_infra/results.md:190`；`task4_raycast.py:179-197`；`work_dirs/exp1_infra/task4_raycast/report.json:264-265` | 2026-09-26，无提交 | 无生成模型；在 VAE 解码世界上做 TSDF 光线步进 | 未记录 | 3D-FRONT patch，64 候选 × 8 份相同世界 × 128² 射线 | 8（相同副本） | 不适用 | 1.52 s 含 G_cov + G_free；0.57 s 只有深度 | 无 | 有 | 0.57 s / 1.52 s（见 §2.1） | REFERENCE ONLY |
| A2 | `exp1_infra/results.md:426` | 2026-09-27（task7），无提交 | Random / Oracle（GT 网格渲染打分） | dev50 运行用 4 张 GPU（`results.md:398`），独占情况未记录 | 3D-FRONT，N = 64，128² 打分渲染 | — | — | Oracle 有（GT） | 一步 | 未核对 | 决策 Random 0.36 s，Oracle 0.52 s；执行 0.4–0.57 s | REFERENCE ONLY（仿真基础设施，不是模型） |
| A3 | `exp5_future_view/task1/reports/T1.3_report.md:136-161`；原始数据 `work_dirs/exp5_future_view/task1/timing/v2_{barts,pantheon,colosseum}.json`；脚本 `task1/scripts/t13_timing.py:3-5,35-37` | 2026-10-22/23；`9fcbdb2` | V2 Original EMA@60k（`ckpt_sha256` a379c0fb…） | gpu112，NVIDIA L40S，**独占**（json 中 `gpu`、`host` 字段） | Macarons++ Dev-3 × t ∈ {0, 10, …, 90}，每状态约 8 个候选（中位数），7,296 射线 | 4 / 1 | 10 | DistP1 | 一步 | 有；预热 1 次，重复 3 次取中位数 | V2-K4 完整决策 0.39 / 0.45 / 0.51 s；K4 采样 0.286 s；K1 0.19–0.31 s（:141-151） | REFERENCE ONLY |
| A4 | `exp5_future_view/task0/reports/T0.10_fair_comparison.md:201-216`；原始日志 `work_dirs/exp5_future_view/task0/magician_comparison/shared_protocol/timing/*/*/planner.jsonl` | 2026-10-25；`9fcbdb2` | V2 Original EMA@60k；MAGICIAN（官方核心） | gpu115 GPU 0，L40S，**独占**（4 张卡开始时都空闲） | MP3D 站点图，前 20 步，取 t = 1..19 | 4 | 10 | DistP1 | 一步 greedy；MAG-B 为 beam 10 × 10 | V2 有；MAG 隐式 | V2K4 0.52 / 0.77 s；MAG-G 1.58 / 0.71 s；MAG-B 2.87 / 2.87 s；MAG beam 每节点 3.8 ms（本审计重算 3.80 / 3.82 ms） | REFERENCE ONLY |
| A5 | 同 A4，派生量（`T0.10_fair_comparison.md:210`） | 同 A4 | V2 Original | 同 A4 | 同 A4 | 4 | 10 | 不含解码和打分 | — | 有 | 42–47 ms / 候选（见 §2.2） | REFERENCE ONLY |
| A6 | `exp5_future_view/task1/reports/T1.4_report.md:135` | 2026-10-23；`9fcbdb2` | V2 Original | gpu115 L40S，正式闭环（"同样每卡一个重任务"，:125） | Dev-3 闭环 100 步 | 4 / 1 | 10 | DistP1 | 一步 | v2_planner 有 | K4 0.61 s / 步（采样 0.29 s，投影 0.05 s）；K1 0.42 s | REFERENCE ONLY |
| A7 | `exp5_future_view/task3_full_depth_p1/reports/T3_E1_B2_CLOSED_LOOP.md:35-40`；`DEVIATIONS.md:10`；原始数据 `work_dirs/exp5_future_view/task3_full_depth_p1/timing/{indoor,outdoor}_{B0,B2}/` | 2026-10-28；`9fcbdb2` | V2-Mix EMA@17.5k：B0 为 S10/S10，B2 为 D100/S10 | 4 张空闲 GPU 上各跑一条，**每卡独占**，同节点并行 | 各一条 30 步：Z6MF S17、colosseum s0 | 4 | 10 | DistP1 | 一步 | 有（v2_planner） | 室内 B0 0.85 s，B2 1.33 s；室外 B0 0.78 s，B2 1.27 s | REFERENCE ONLY |
| A8 | `exp6_v4/report/G1_G2_EVAL.md:38`；计时代码 `exp6_v3/shared/eval_fixed.py:81-86`；运行 `exp6_v4/scripts/run_g12_v4.sh` | 2026-11-01；`79ad293` | **V3.1（与 V3-T0 结构相同，只用室外数据训练）**、V4、B2 | 4 个进程分别在 GPU 0–3 上并行；独占情况未记录 | 固定状态（VALSEL / Dev-3），每状态对全部合法候选打分 | 4 | 10 | DistP1 | 一步（固定状态） | 有（`score_state` 之后 `synchronize`） | 每状态：V3.1 0.48 / 0.39 s（室内 / 室外）；B2 0.52 / 0.42 s；V4 0.54 / 0.44 s | REFERENCE ONLY（结构与 V3-T0 相同，但权重不同，且只有一步） |
| A9 | `exp6_v5/reports/V5_RESOURCES.md:12-16`；`FINAL_REPORT.md:74`；脚本 `exp6_v5/scripts/bench_cond.py:22-24` | 2026-11-01；`8931c9e` | V4/V4C、V5（2D flow U-Net 与 V2 / V3-T0 同尺寸） | gpu115，**空闲 L40S**，bf16 | **合成输入**，10 视角 × 7,296 射线 | 4 | 10 | 无 | 无 | 有 | Flow 采样（10 视角 × K4 × 10 步 Euler）0.391 s，约 39 ms / 视角；射线条件 V4 0.119 s，V5 0.073 s | REFERENCE ONLY（微基准） |
| A10 | `exp6_v5/F1/reports/RUNTIME.md:3-18`；脚本 `F1/scripts/runtime_report.py`、`timing_runs.sh`；原始数据 `work_dirs/exp6_v5/F1/g3/timing/{B0,A2k,A5k,B5k}/` | 2026-11-03；`d91d330` | B0 = V2-Mix EMA@17.5k；F1-A / F1-B | gpu115，每个模型**独占一张空闲 L40**，4 个并行，同节点没有其他 GPU 任务 | barts_s0，100 步 | 4 | 10 | DistP1 | 一步 greedy | 有（t24_v2_out_planner → `v2_planner.py:182-223`） | 计算周期中位数：B0 0.541 s，B5k 0.588 s | REFERENCE ONLY |
| A11 | `exp6_v3/H/reports/RUNTIME_CONTROLLED.md:1-10`；脚本 `exp6_v3/H/scripts/runtime_controlled.py`；原始数据 `work_dirs/exp6_v3/H/timing/h{0,1,2,3}/V2M/planner_logs/pl_V2M_barts_s0_r0.steps.jsonl` | 2026-11-04；`8eef1ce` | **V3-T1@40K** + H0 / H1 / H2 / H3（H3 = 两步前瞻带风险项；D1 = H3 去掉风险项，λ = 0） | gpu115，每个策略**独占一张空闲 L40**（同节点 GPU 上没有其他任务） | barts_s0，100 步（含 t < 10） | 4 | 10 | DistP1 + 两步价值 | H3：两步，每步第二层约 30.9 个视角 | 有（`v2_planner.py:182-223`） | 计算周期中位数：H0 0.77 s，H3 3.86 s（P90 4.62 s）；100 步累计 78 / 390 s；动作和覆盖率与 Table 1 逐位一致 | REFERENCE ONLY；**是最接近的交叉核对**：EXP8 同场景 V3-T0 + D1 的 `cycle` 中位数 3.76 s、累计 365 s，相差 2.6% / 6.4% |
| A12 | `exp6_v3/multiview_coverage_study/FINAL_REPORT.md:85`；原始数据 `logs/mv_summary.log:228-229`；代码 `scripts/mv_core.py:47-48,111-113` | 2026-11-05；`e1d73d8` | V3-T1@40K + D-v2 | 8 个进程分布在 8 张 GPU 上（`logs/EVENTS.md:7`），独占情况未记录 | 395 个固定状态 | 4 / 8 | 10 | D-v2 价值 | 两步 | 有 | 每状态 K = 4 为 3.48 s，K = 8 为 6.33 s（含记录用的钩子开销） | REFERENCE ONLY |
| A13 | `exp6_v2/temporal_refresh/COMPUTE_COST.md:6-10` | 2026-11-03；`254d614` | V2 结构（B2 / E2D） | 文中未说明 | 固定状态，单次编码器前向 | — | — | — | — | 文中写"含同步" | 编码器单次前向：室内 0.018 s，室外 0.007 s | REFERENCE ONLY（对照：EXP8 GeoAnchor 编码室外 3.8 ms，室内 44 ms） |

### 3.2 共享 GPU 下的生产记录（全部为 REFERENCE ONLY，不能作 Table 2 的数值）

| # | 来源（path:line） | 日期 / 提交 | 模型 | 负载 | 数值（每步） |
|---|---|---|---|---|---|
| B1 | `exp5_future_view/task0/reports/T0.6_report.md:19-20` | 2026-10-24；`9fcbdb2` | V2K4 对比 3D 世界模型（Frozen / T1-C） | 共享 | V2 约 1.9 s；世界模型约 77 s |
| B2 | `T0.10_fair_comparison.md:190-199` | 2026-10-25 | V2K4 / MAG-G / MAG-B / V2K4-NV | 4 张 GPU 同时运行 | 1.85 / 2.14 / 3.93 / 0.90 s。V2K4 与 V2K4-NV 的计算完全相同，但墙钟相差约 2 倍，原因只是负载不同（:199） |
| B3 | `T0.12_grid_alignment.md:141` | 2026-10-25 | V2 / MAG-G / MAG-B（网格协议） | 同一节点 4 个作业 | 1.1 / 1.8 / 4.7 s |
| B4 | `exp5_future_view/task2/reports/TASK2_FINAL_REPORT.md:34,251-254` | 2026-10-27 | V2-Mix；MAGICIAN 拆分 | 非独占（与 3–7 个作业同节点，:257） | V2-Mix 室内 1.3 s，室外 0.66 s；MAG-B 室内 11.72 s，Dev-3 14.28 s，Test-3 16.80 s；beam 每节点 11.6–16.9 ms |
| B5 | `exp5_future_view/ablation_study/A2_stochastic_future_views/tables/A2_tables.md:23-26,50-53`；`ablation_study/protocol.md:136`；`DEVIATIONS.md:7` | 2026-10-28 | V2M、V2O，K ∈ {1, 4, 8, 16} | 共享 GPU，CPU 负载 70–85 | V2M 每候选：MP3D 0.036 / 0.070 / 0.134 / 0.242 s；Macarons++ 0.032 / 0.059 / 0.121 / 0.228 s |
| B6 | `cvpr_results/fig/experiments/closed_loop/reports/COMPUTE_COST.md:3-35`；`table1/EVALUATION_AUDIT.md:166-190`；脚本 `table1/scripts/compute_cost.py` | 2026-11-04；`6b58667` | 全部 Table 1 行；**不含 V3-T0-D1**（该行 11-08 才加入） | 每卡 2–3 个 worker，两台节点（:4） | 中位数：MAG-B 15.85 s；V3-T1（H0）1.44 s；V3-H3 5.29 s；V3-D1（T1 + D1）5.66 s；B0 0.86 s；B2 1.65 s |
| B7 | `exp6_v3/overnight/OVERNIGHT_8H_SUMMARY.md:91-100`；`experiment_D_h3_lookahead/reports/G3_DEV_AND_ALL14.md` 的 s/step 列；`Y/reports/G3_DEV_AND_ALL14.md` 的 s/step 列 | 2026-11-04 | V3-T1 + H0 / H3 / D1 / D2–D4 / Y | 共享 GPU | P50：H0 1.4 s；H3 5.3 s；D1 5.7 s；D2 14.0 s；D3 15.4 s；D4 18.5 s |
| B8 | `experiment_XA_multiscale_ray_scene/results/<variant>/report.md:7` | 2026-11-06 至 11-08 | XA 的 6 个变体 + D1 / H0 | 每卡 3 个 worker（`3ec2c76`） | 室外 D1 8.25–10.04 s / 步；室内 H0 2.50–2.66 s / 步 |
| B9 | `cvpr_results/report/RESULTS.md:58-63`；`scripts/make_tables.py:176-183`；`report/MISSING.md:38` | 2026-11-10；`f3007a0` / `c470670` | Table 3：V3-T0 的 K × 深度 | **各行负载不同**：D1 行来自 11-08 的 gpu115（每卡 3 个），其余来自 11-10 的 gpu114（4 卡共 10 个 worker） | `planner.decision_s` 的均值：K1D1 1.401 s；K4D1 2.414 s；K1D2 3.367 s；K4D2 8.162 s |
| B10 | `exp6_v5_2/reports/V52_RESOURCES.md:14`；`exp6_v2/camera_pose/reports/RESULTS.md:50`；`exp6_v2/density_ab/G3_*.md:26` | 11-02 至 11-03 | V5.2、C1 先验、B2 / E2D 密度 | 共享 | V5.2 打分 0.11–0.19 s / 状态；C1 先验 0.05–0.07 s / 步；其余只有相对数字 |
| B11 | Table 1 V3-T0-D1、Table 3、EXP7 MP3D 的逐步日志 | — | 当前模型 | 共享 | 见 §4 |

### 3.3 显式 3D 世界生成时代（EXP2–EXP4，不同范式）

| # | 来源（path:line） | 日期 | 模型 | 数值 | 判定 |
|---|---|---|---|---|---|
| C1 | `exp2_baseline/results.md:657-684`；`exp2.md:186`；脚本 `exp2_baseline/task7_profile.py:7-9,105` | 2026-10-01，无提交 | Seen2Scene 3D 世界扩散（DiT + ControlNet，S = 10），3D-FRONT patch。4 张 L40S，每卡一个进程 | 热态中位数：S1（K = 1）20.26 s，S2（K = 4）80.12 s；每多一个世界 +19.95 s。光线投射 + G_cov（64 候选 × K）：K = 1 为 0.42 s，K = 4 为 1.70 s。阶段拆分用同步计时，总延迟用生产计时 | REFERENCE ONLY |
| C2 | `exp3b_macaronspp_transfer/results.md:1211-1212,1514,1651` | 2026-10 上旬，无提交 | 同 C1，Macarons++ 多窗口 | 每个窗口每个世界约 19.5–21 s | REFERENCE ONLY |
| C3 | `exp4_multiworld_belief/exp4_hpc_feasibility.md:20`；`exp4_architecture.md:379-380`；`task2/T2_C1_training_design.md:751` | 2026-10-14 至 10-18，无提交 | T1-C 世界模型 | 生成每个窗口每个世界 20.8–22 s（G1 记录了 292 个世界）；投射每个（世界, 动作）5–30 ms；每步打分 0.2–0.35 s | REFERENCE ONLY；本审计没有逐条打开原始记录 |
| C4 | `exp5_future_view/task1/reports/T1.3_report.md:141-158` | 2026-10-22/23 | B0 = T1-C 世界加 DistP1（**与 F1 和 Table 1 里的"B0"不是同一个模型**） | 每次 K = 4 刷新 82.6–1,030 s（独占 gpu116） | REFERENCE ONLY |

### 3.4 基线方法与论文报告值（不是 RAYSCOUT，仅供 Table 2 的基线行参考）

- **FisherRF-score-1step：** 独占 L40S 上每步中位数 1.37 s（室外）/ 1.41 s（室内），各只有 1 条 episode；全量运行时每卡 4 个进程。
  - 出处：`cvpr_results/fisherrf_reproduction/RUNTIME_RESULTS.md`（**尚未提交**，`git status` 显示 `??`）。
  - 文件自己注明：这不是论文版的 FisherRF，不能当作 FisherRF 行。
- **MAGICIAN 论文的 "0.002 s"：** 这是单个候选的覆盖增益计算时间，不是每步完整决策的时间。
  - 出处：`exp5_future_view/task2/reports/TASK2_FINAL_REPORT.md:243-259`。
  - 同目录的 `MAGICIAN_25X_AUDIT.md` 另行审计了这一点，本文不重复。

### 3.5 估计值与不可复现项

| # | 来源 | 内容 | 判定 |
|---|---|---|---|
| D1 | `exp5_future_view/task1/architecture_measured.md:23-26` | 推理初测：随机初始化的模型，与训练共用一张卡（barts，K = 4，采样 0.32–1.02 s）。没有找到对应的原始日志；文件自己写"仅供参考，正式计时见 T1.3" | NOT REPRODUCIBLE |
| D2 | `exp5_future_view/task0/reports/T0.11_final_comparison.md:76` | "照搬 10 × 10 beam 时 V2 每步约 424 × 45 ms ≈ 19 s"：外推值，没有测量 | NOT REPRODUCIBLE（估计） |
| D3 | `exp2_baseline/results.md:669,761` | S = 50 时 K = 4 每次决策约 6.6 min；K = 8 / 16 的 GPU-h：外推值 | NOT REPRODUCIBLE（估计） |
| D4 | `exp6_v2/model_diagnostics/REFRESH_AUDIT.md:87`、`ABLATION_PLAN.md:51` | R1 刷新"增加不超过 20%"：原文标注"假设：未实测" | NOT REPRODUCIBLE（估计） |
| D5 | `exp4_multiworld_belief/task2/T2_C1_pilot_recommendation.md:58` | C1 前向 < 1 s、解码约 0.5 s / 世界：原文标注【估计】 | NOT REPRODUCIBLE（估计） |
| D6 | `exp6_v2/README.md:131-133,205` | 迁移冒烟测试中单个 episode 的耗时（Dev-3 47 / 41 s，MP3D 约 160 s） | REFERENCE ONLY（只是冒烟级） |
| — | Euler 步数（5 / 20）的计时消融 | 全仓库没有找到（`CVPR_MODEL_AUDIT.md:172` 只说明步数取自 `planner_v3.py:35` 的默认值 10） | NOT FOUND |

---

## 4. 闭环 episode 自带的逐步计时（in-situ）

**结论：** 这三类日志都覆盖真实 episode 的每一步，但全部在共享 GPU 上测得。它们可以说明"在生产负载下排序相同"，不能作为 Table 2 的数值。EXP8 已规定不得与独占测量混用（`BENCHMARK_PROTOCOL.md:46`；`RESOURCE_AUDIT.md:21,32`）。

### 4.1 Table 1：V3-T0-D1（室外 Macarons++，70 条 × 100 步）

**规范记录没有计时字段：** `work_dirs/cvpr_results/table1/episodes/V3-T0-D1/<scene>_s<k>.json` 只用 `episode_file` 指向下面的原始文件。

**规划器逐步日志：** `work_dirs/cvpr_results/table1/g3/closed_loop/outdoor/V3-T0-D1/V2M/planner_logs/pl_V2M_<scene>_s<k>_r0.steps.jsonl`
- 例：`.../pl_V2M_eiffel_s0_r0.steps.jsonl`。
- 每行一步，共 100 行（t = 0..99）。本审计核对 70 / 70 条都完整。
- 字段：
  - `decision_s`：计算周期，含 P1 融合，有同步（`exp5_future_view/task1/scripts/v2_planner.py:182-223`）。
  - `p1_s`：地图更新。
  - `geometry_s`。
  - `refresh`：在 t % 10 == 0 时为 {`t`, `encode_s`, `coarse_sha256`}。
  - `timing`：{`projection_s`, `cond_s`, `sampling_s`, `decode_score_s`, `frozen_score_state_s`, `policy_s`}。
  - `peak_mem_gb`。

**每条 episode 的汇总：** `.../planner_logs/pl_V2M_<scene>_s<k>_r0.json`，字段 `decision_s_total`、`boot_s`、`peak_mem_gb_this_process`。

**模拟器侧：** `.../V2M/episodes/ep_V2M_<scene>_s<k>_r0.json`
- `steps[i].decide_wall_s`：往返墙钟。
- `steps[i].observe_s`。
- `steps[i].planner.decision_s`。
- `planner_bye.decision_s_total`、`seconds_this_process`、`host`（全部为 gpu115）、`sim_gpu`。

**负载：** gpu115 的 4 张 GPU，每卡 3 个 worker；dunnottar 先单独跑（`experiments/exp6_v3/STATUS.md:227`）。

**本审计重算（t = 10..99，n = 6,300）：**

| 量 | 生产日志（共享） | EXP8（独占） | 倍数 |
|---|---|---|---|
| 决策延迟（`decision_s − p1_s`）中位数 / 均值 / P95 | 6.12 / 6.25 / 9.84 s | 3.30 / 3.35 / 4.68 s | 约 1.85 |
| 计算周期（`decision_s`）中位数 | 8.14 s | 3.67 s | 约 2.2 |
| 地图更新（`p1_s`）中位数 | 1.84 s | 均值 0.39 s | 约 5 |

- 每条 episode 的 `decision_s` 均值为 2.93–10.84 s。dunnottar_s0 最低，为 4.82 s，因为它是单独跑的。
- 对照 MAG-B：生产中位数 15.85 s（`COMPUTE_COST.md:10`），EXP8 独占为 5.96 s，约 2.7 倍。MAG-B 的 70 条记录中，40 条是 11-03 的 Table 1 新跑，30 条复用 EXP5 Task 2（10-27），两批负载不同。

### 4.2 Table 3：V3-T0-K1D1 / K4D1 / K1D2

- 文件结构同 §4.1，路径为 `.../closed_loop/outdoor/V3-T0-K1D1/V2M/...`，`host` 为 gpu114，2026-11-10 夜间运行，4 张卡共 10 个 worker（`cvpr_results/OVERNIGHT_RUN_PLAN.md:10`）。
- 本审计重算的决策延迟中位数（t ≥ 10）：K1D1 0.60 s、K4D1 1.09 s、K1D2 2.09 s。EXP8 独占的对应值为 0.305 / 0.563 / 0.975 s（只有 redeemer 和 eiffel），约 2 倍。
- Table 3 CSV 里的 `planner_decision_s_per_step_shared_gpu`（`fig/table3/table3_ablation.csv`）是 `steps[].planner.decision_s` 的均值。K4D2 那一行来自另一批负载（§4.1），**各行之间不能比较**。

### 4.3 EXP7 MP3D-150（室内，44 条 × 150 步）

**OURS 规划器日志：** `work_dirs/cvpr_results/exp7/episodes/mp3d150/raw/OURS/V2M/<tag>/planner.jsonl`
- 例：`.../raw/OURS/V2M/2azQ1b91cZZ_L0_S60/planner.jsonl`。
- 每行一步。字段：
  - `timing`：{`projection_s`, `cond_s`, `sampling_s`, `decode_score_s`, `frozen_score_state_s`, `policy_s`, `decision_s`}。
  - `refresh`：{`t`, `n_windows`, `box_m`, `refresh_s`, `region_box_m`}。
  - `peak_mem_gb`。
- 44 / 44 条都覆盖 t = 0..149。

**OURS 模拟器侧：** `.../raw/OURS/V2M/<tag>/episode.json`，字段 `steps[i].decision_s`、`steps[i].roundtrip_s`、`wall_s`。

**规范记录：** `work_dirs/cvpr_results/exp7/episodes/mp3d150/OURS/<tag>.json`，只有汇总字段 `decision_s_mean` 和 `wall_s`。

**MAG-B：** `.../raw/MAG-B/MAG-B/<tag>/planner.jsonl`，`timing` 为 {`decision_s`, `observe_s`, `occ_s`, `novelty_s`, `beam_s`}。
- 44 条规范记录中，34 条是 EXP7 新跑的，10 条复用 EXP5 Task 2（`work_dirs/exp5_future_view/task2/eval/indoor/closed_loop/...`）。
- OURS-H0 也有 10 条复用自 `work_dirs/exp6_v3/eval/closed_loop/indoor/T0/`。
- OURS 的 44 条全部是新跑的。

**负载：**
- 每张卡 1 个 OURS worker 加 1 个 MAG-B worker（`cvpr_results/fig/experiments/mp3d_uav/report/EXP7_AUDIT.md:80`）。
- 两个资源池：gpu114 的 4 × L40S 和 gpu115 的 3 × L40（`EXP7_AUDIT.md:9-10`）。
- 启动后实测：Ours 约 6 s / 步，MAG-B 约 12 s / 步（`EXP7_AUDIT.md:81`）。

**本审计重算（t ≥ 10，`steps[].decision_s`）：**

| 方法 | n | 中位数 | 均值 | P95 |
|---|---|---|---|---|
| OURS | 6,160 | 5.57 s | 15.93 s | 49.89 s |
| MAG-B（新跑的 34 条） | 4,760 | 11.05 s | 23.16 s | — |

- OURS 的刷新步（n = 616）中位数为 **49.96 s**，非刷新步为 5.34 s。
- 原因：室内链路（`fig/experiments/mp3d_uav/scripts/d_in_planner.py` → T0.6 规划器）在刷新时会重建区域地图，并重放 0..t 的全部记录，这部分计入 `decision_s`。
- EXP8 独占时这部分被归为地图更新：计算周期均值 5.12 s，P95 17.64 s。共享负载把它放大了约 3 倍。

---

## 5. 历史测量与当前模型的差异

| 维度 | 当前 RAYSCOUT（EXP8） | 历史测量 |
|---|---|---|
| 生成模型 | V3-T0：VAE 潜空间 GeoAnchor + 潜空间射线编码器 + 2D flow U-Net，23.54 M 参数，推理用 22.95 M | V2 Original / V2-Mix：3D U-Net 编码器 + 32 点射线编码器 + 同尺寸 2D flow U-Net，24.82 M；V3-T1 = V3-T0 + 交叉注意力（推理时惰性），23.73 M；EXP1–EXP4 是显式 3D 世界扩散，或者根本没有生成模型 |
| 射线 | 每视角 7,296 条（456 × 256 传感器取 4 × 4 像素块 → 64 × 114，补到 64 × 128；`V3_T0_D1_MODEL_ARCHITECTURE.md:155`） | V2 系列同为 7,296；EXP1 / EXP2 为 128² = 16,384 条，在 3D TSDF 世界中做光线步进 |
| "世界" / K | K = 4 个 flow 噪声样本，在一个批次里一起计算；K4 / K1 的耗时比为 1.85（一步）和 2.85（CDGR），不是 4 倍 | EXP1：8 份相同世界；EXP2：K 个独立生成的 3D 世界，每多一个 +20 s；V2：K = 4 噪声样本，与当前相同 |
| Euler | 10 步 | V2 / V3 系列都是 10 步；EXP2–EXP4 的世界扩散为 S = 10 |
| 规划 | D1 两步 CDGR：第一层约 7.1 个候选，第二层约 31.4 个预测视角，value_cov 打分；Flow 采样占 68.5%，其中第二层占 57.8% | V2 系列多为一步 greedy（每步只有 6–10 次查询）；同一模型下一步规划约为两步 CDGR 的 1/5（EXP8 R2 对 R4：0.563 对 2.782 s）；只有 H3 / D1（V3-T1）和多视角研究与当前规划相同 |
| 地图更新 | P1 融合，室外每步约 0.39 s；室内每 10 步重建一次区域地图 | 生产日志的 `decision_s` 把地图更新算在内，又处于共享负载下，因此被放大最多 |

---

## 6. 对 CVPR Table 2 的建议

1. **只用 EXP8 的数值：**
   - 室外：7 条轨迹、630 个配对决策。
   - 室内：8 条轨迹、1,120 个配对决策。
   - 都在独占 L40S 上测得。
   - 历史测量没有一条是 REUSABLE 的。
2. **可以写进补充材料或审计作为独立的一致性证据**（标注"不同模型或场景，仅作量级核对"）：
   - A11：V3-T1 + H3，barts_s0 独占，3.86 s；EXP8 同场景 3.76 s。
   - A3 / A10：V2 一步 K = 4，0.39–0.54 s；EXP8 R2 0.563 s。
   - A9：每视角 Flow 采样 39 ms；EXP8 第一层每候选 42.5 ms。
   - A4：MAG-B 在 MP3D 站点图上独占、前 20 步 2.87 s。T0.10 自己指出只测前 20 步会低估 MAGICIAN（`T0.10_fair_comparison.md:212`），这与 EXP8 室内 150 步的 4.56 s 方向一致。
3. **不要使用：**
   - 0.57 / 1.52 s（A1）、42–47 ms（A5）、EXP2–EXP4 的世界生成时间：都是不同范式或不同模型。
   - 如果在引言或相关讨论中提到"显式 3D 世界生成每步需要几十秒"，只能引用 C1 / C4，并写清楚是 Seen2Scene 3D 世界模型、3D-FRONT 或 Macarons++、本项目早期原型。
4. **生产日志**（§4，以及 B 组所有行）只能写成"生产负载下 RAYSCOUT 同样快于 MAGICIAN"。例如：
   - 室外：每步 `decision_s` 中位数 8.14 s 对 MAG-B 15.85 s。
   - 室内：中位数 5.57 s 对 11.05 s。
   - 必须同时注明是共享 GPU，并且两种方法的同卡负载不完全相同。不能与 EXP8 混在同一张表里。
5. **Table 3 的耗时列**（`RESULTS.md:58-63`）各行负载不同。如果论文要给 K × 深度的耗时，应改用 EXP8 E3（`RUNTIME_RESULTS.md:30-33`）。

---

## 7. 本审计重算的数字与局限

**本审计新算的数字都只来自已有文件：**
- §2.2：V2 每候选 41.6 / 47.3 ms，以及其他组合。
- §1：EXP8 第一层每候选 50.2 / 42.5 / 55.7 ms，barts 计算周期 3.76 s。
- §4 的全部统计。
- A4 中 MAG beam 每节点 3.80 / 3.82 ms。

**局限：**
- EXP1 的 A2 行和 EXP4 的 C3 行没有逐一核对计时代码中的同步。
- A2、A8、A13 的独占状态没有记录。
- EXP1–EXP4 不在 git 中，日期取自报告正文或文件时间。
- 审计期间 `exp8_r2/` 下已有另一份并行写入的审计（`MAGICIAN_25X_AUDIT.md`）和 R2 脚本，本文没有读取或修改它们的运行结果。
