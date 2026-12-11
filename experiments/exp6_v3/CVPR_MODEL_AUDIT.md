# CVPR V3 Model & End-to-End Pipeline Audit

2026-11-05 · 审计协议：`experiments/cvpr_results/CVPR_V3_Model_Audit_Protocol.md` · 代码基线：commit `f7d8f06`（`seen2scene` 分支，工作区干净，只有用户自己的未跟踪文档）

**审计方式**：只读。没有训练，没有重跑闭环，没有改动任何代码、权重、配置、表格或历史结果；本文件是唯一新增内容。最小验证（Phase G）在空闲的 gpu115 GPU 0 上运行，共约 2 分钟。

**证据标记**：
- 【代码】路径:行号 ·【配置】路径:key ·【日志】运行产物 ·【实测】本次运行的输出 ·【推导】由公式或数据算出 ·【报告】历史报告（只作线索）
- `UNKNOWN` = 无法核实；`NOT_FOUND` = 仓库中不存在；`NOT_RUN` = 没有做过

**路径缩写**：

| 缩写 | 路径 |
|---|---|
| `V3/` | `seen2scene/v3/` |
| `FV/` | `seen2scene/futureview/` |
| `T1S/` `T2S/` `T3S/` | `experiments/exp5_future_view/{task1,task2,task3_full_depth_p1}/scripts/` |
| `X3B/` | `experiments/exp3b_macaronspp_transfer/` |
| `SH/` | `experiments/exp6_v3/shared/` |
| `HP/` | `experiments/exp6_v3/H/` |
| `DP/` | `experiments/exp6_v3/ablation_study/experiment_D_h3_lookahead/` |
| `EP/` | `experiments/exp6_v3/ablation_study/experiment_E_stability_plateau/` |
| `TB/` | `experiments/cvpr_results/fig/experiments/closed_loop/` |

---

## 1. Executive Summary

**主系统的真实定义。** 权重 = V3-T1 的 EMA@40000（`final.pt`，sha256 `639c9d3a…`），规划器 = D1（depth 2、λ = 0 的两步覆盖对齐规划）。D1 是规划策略，没有任何可训练参数。Table 1 中的 ID 是 `V3-D1-H3-NORISK`。

**一句话的网络描述。** 网络把当前部分 TSDF 编码成 3D 潜变量 μ，为每个候选相机的 64 × 114 条射线预测“这条射线在未知区域是否命中、命中在未知弧长的哪个位置”。随机性只来自 Rectified Flow 的初始噪声。它**不生成完整 3D 场景**，VAE 也只重建当前已观测的状态。

**有证据的贡献（All-14，官方覆盖，场景级配对 bootstrap，14 个场景）：**

| 比较 | 改变的因素 | AUC@20 | AUC@100 | Final |
|---|---|---|---|---|
| D1 − MAGICIAN Beam | 系统级 | **+0.118** [+0.081, +0.157] | **+0.054** [+0.023, +0.092] | +0.004 [−0.020, +0.028] |
| D1 − H0 | 只改规划器 | **+0.042** [+0.023, +0.062] | **+0.022** [+0.008, +0.036] | +0.007 [−0.009, +0.025] |
| D1 − H1 | 只改前瞻深度（2 vs 1） | **+0.029** [+0.012, +0.048] | **+0.023** [+0.012, +0.035] | **+0.016** [+0.008, +0.028] |

**5 个最重要的发现：**

1. **主要增益来自规划器，具体来自两步前瞻。** 单独改价值函数（H1 − H0）和风险项（H2 − H1、D1 − H3）的 CI 都含 0（§10）。
2. **V3 网络相对 V2 系列的收益没有证据。** 同为 H0 时，V3-T1 ≈ B2（AUC@100 +0.001），AUC@20 低于 B0（−0.019 [−0.032, −0.005]）。**仓库中没有 “V2 权重 + D1” 这一行（`NOT_RUN`）**，所以 D1 − B0 / B2 同时混杂了网络和规划器，不能归因。
3. **Cross-Attention 的证据只有 EXP6 G3。** V3-T0 没有进入 Table 1。T1 − T0 只在 H0、单调覆盖、40 个 episode 上测过，效应小：MP3D ΔAUC +0.020 [−0.003, +0.042]，Macarons++ ΔFinal +0.011 [+0.005, +0.017]。
4. **“VAE” 的作用没有被隔离。** β = 0 或无重建的消融从未运行（`NOT_RUN`，README 明确排除）。推理只用 μ，解码器不参与。
5. **D1 只在室外评估过。** 室内 H3 / D1 的入口 `NOT_FOUND`；MP3D 只有 H0 的结果（150 步，另一种覆盖口径）。All-14 里 30 / 70 个 episode 来自训练场景，Test-3 也不是盲测。

**论文风险（详见 §13）：**
- 把 V3 网络写成主要贡献，而归因证据缺失。
- 把 “VAE 生成 / 补全场景” 或 “multi-world” 写进 Method，代码不支持。
- 声称 Final 优于 MAGICIAN：D1 − MAG-B 的 Final 不显著（6 胜 8 负）。
- 把 D-v2 写成 D1 的组件。D-v2 是单独的 `V3-DV2-KSV` 行，主表用哪一行尚待决定。
- 引用 “价值函数是瓶颈”：Experiment F 已更正（§11）。

**协议验收（§4 Acceptance Criteria）：**

| 标准 | 结论 | 位置 |
|---|---|---|
| 复述一条训练样本到全部 loss 的路径 | ✅ | §3.3、§7.3 |
| 复述一次在线 NBV 决策，且证明无未来 GT | ✅ | §3.4、§8 |
| 区分 V3-T1 40K / Y50K / H0 / H3 / D1 及 Table 1 行映射 | ✅ | §2.3 |
| 可据此绘制不含虚构模块的 Method Figure | ✅ | §12.3 |
| 主要公式对应代码，主要 claim 对应实验 | ✅（部分 claim 无实验，已列出） | §6、§10 |
| 数据、split、density、选模、All-14 来源无歧义 | ✅ | §2、§4、§9 |
| 只生成一份 `.md`，并分级 BLOCKER / IMPORTANT / OPTIONAL | ✅ | §13 |

---

## 2. Version & Evidence Manifest

### 2.1 Git 与代码

| 项 | 值 | 证据 |
|---|---|---|
| 审计时 HEAD | `f7d8f06` | 【实测】`git log -1` |
| V3-T1 训练时的 commit | `2021604`（2026-10-30 06:26），**`dirty: true`**，`diff_sha256 bc222222…` | 【日志】`work_dirs/exp6_v3/task1_xattn/runs/main/run_none.json` 的 `git` |
| 训练时未提交改动的内容 | **UNKNOWN**：manifest 只存了 diff 的哈希 | 同上 |
| `seen2scene/v3/` 训练后是否改过 | 没有：`git diff 2021604 HEAD -- seen2scene/v3` 为空，唯一提交是 `7de02cc` | 【实测】 |
| 共享代码 `FV/model.py` 训练后的改动 | 把 `RayEncoder.forward` 拆为 `point_features` + `head`，新增 V4 的 `RayXAttn`；V3 的 `LatentRayEncoder.forward` 有自己的实现（`V3/model.py:27-39`），不走这些改动 | 【实测】`git diff` |

### 2.2 配置与权重（完整 sha256 前 16 位，本次重算）

| 对象 | 路径 | sha256 | 关键内容 |
|---|---|---|---|
| 模型配置 | `experiments/exp6_v3/configs/model_v3.json` | `d42e5d2671005520` | T0 / T1 共用，只有 `xattn.enabled` 不同（`V3/trainer.py:105-108`） |
| 训练配置 | `experiments/exp6_v3/configs/train_v3.json` | `a076e0880f20730c` | 与 `FROZEN_SHA256.json` 一致 |
| **V3-T1@40K** | `work_dirs/exp6_v3/task1_xattn/checkpoints/final.pt` | **`639c9d3ae3f3c069`** | 与 `runs/main/ema_040000.pt` 字节相同；键 `arm / ema / model_cfg / step`，394 个张量，`strict=True` 全部匹配 |
| V3-T0@40K | `work_dirs/exp6_v3/task0_vae/checkpoints/final.pt` | `7ed0ddd72bb91d1e` | 23,539,622 参数 |
| T1 父状态 | `runs/main/ckpt_last.pt` | `3d81978206c88068` | model + EMA + AdamW + RNG，step 40000 【报告】`Y/PROVENANCE.md` |
| Y50K | `work_dirs/exp6_v3/Y/runs/main/ema_050000.pt` | **`64cea1d62e7b2a30`** | T1 续训 10k 步的 EMA |
| H 配置 | `experiments/exp6_v3/H/FROZEN_CONFIG.yaml` | `ab8aff7077dd6038` | H0–H3 |
| D 配置 | `DP/configs/d_config.yaml` | `e53c230db866e821` | D1–D4 |
| Y 配置 | `experiments/exp6_v3/Y/configs/train_y.json` | `766244b7cdbf51f7` | 续训 |
| Table 1 数据表 | `TB/TABLE1_FULL.csv` | `340c08587bc0b750` | `aggregate.py` 自动生成 |
| 模型注册表 | `TB/MODEL_REGISTRY.yaml` | `2b37d55c7dfd6ad8` | Table 1 行映射 |

### 2.3 四个层级与版本对应表

协议要求区分 **神经网络架构 / 训练配方 / 推理采样 / 决策规划器**。推理层（D100 输入、S10 新颖性、R10、K = 4、Euler 10）在下表的 V3 系列中相同。**除非另注，评估域都是 Macarons++ All-14，官方覆盖，100 步**；室内和其他 horizon 见 §9.3。

| 名称 | Table 1 ID | 架构 | 权重 | 规划器 | 状态 |
|---|---|---|---|---|---|
| V3-T1 + H0 | `V3` | T1（xattn 开） | 40K `639c9d3a` | H0：DistP1 贪心 | 70/70 |
| V3-T1 + H1 | `V3-H1` | T1 | 40K | 覆盖对齐价值，depth 1 | 70/70 |
| V3-T1 + H2 | `V3-H2` | T1 | 40K | H1 + 风险 λ = 0.25 | 70/70 |
| V3-T1 + H3 | `V3-H3` | T1 | 40K | depth 2，λ = 0.25 | 70/70 |
| **V3-T1 + D1（主系统）** | **`V3-D1-H3-NORISK`** | T1 | 40K | **depth 2，λ = 0** | **70/70** |
| V3-T1 + D2 / D3 / D4 | `V3-D2…` `V3-D3…` `V3-D4…` | T1 | 40K | depth 3 或 4 + beam | **30/70**，partial |
| V3-T1 + D-v2 | `V3-DV2-KSV` | T1 | 40K | D1 + 已观测表面可见性 | 70/70 |
| Y45K + H0 | `V3-Y45K-H0` | T1 | 45K `37da75b2` | H0 | 25/70，partial |
| Y50K + H0 | `V3-Y50K-H0` | T1 | 50K `64cea1d6` | H0 | 70/70 |
| YBEST-H3 | `V3-YBEST-H3` | T1 | 50K | H3 | 70/70 |
| YD | `V3-YD-COMBINED-Y50K-D1` | T1 | 50K | D1 | 70/70 |
| **V3-T0** | **未登记** | T0（无 xattn） | `7ed0ddd7` | 只有 H0（EXP6 G3） | **不在 Table 1** |
| V3.1 | `V3.1` | T0 结构 | 只训室外 40K `13df0a45` | H0 | 70/70 |
| B0 / B2 / B1 | `B0` `B2` `B1` | V2 | V2-Mix@17.5K `343f41ab` | H0；输入 / 评分密度不同 | 70/70 |
| E2-D100 / E2-S10 | `E2D` `E2S` | V2 | 5K 微调 | H0 | 70/70 |
| V2O | `V2O` | V2 | 60K 室外 `a379c0fb` | H0 | 70/70 |
| V4 / V4C / V5 | `V4` `V4C` `V5` | V4 系 | 见注册表 | H0 | 70/70 |
| MAGICIAN | `MAG-B` `MAG-G` | 官方 | `34c5247f`（官方权重） | Beam 10 × 10 / Greedy | 70/70 |

**只差一个因素的说明（已由代码核实）：**
- **D1 与 H3、H0 的差别只在规划器。** 权重 sha 相同（`639c9d3a`，70 条规划日志全部匹配），启动链只差规划器脚本和 `--policy`（`TB/scripts/t1_queue.sh` 的 `run_sim`）。
- **Y50K 与 V3 的差别只在权重。** 启动命令只改 `--v3-ckpt`。
- **D1 与 YBEST-H3 差两个因素（权重 + λ）**，不是单因子比较。

**H3 λ = 0.25、D1 λ = 0 的可验证配置：**
- 【配置】`HP/FROZEN_CONFIG.yaml:39-47`（h3：`lambda_risk: 0.25`，`depth: 2`）
- 【配置】`DP/configs/d_config.yaml:10`（`d1: {depth: 2, beam: null, lambda_risk: 0.0}`）
- 【代码】`DP/scripts/d_policy.py:136,152,159`（λ 进入分数，分数写入 `out["distp1"]`）

### 2.4 主入口关系

| 阶段 | 真实入口 | 调用者 |
|---|---|---|
| 观测记录（室外） | `data/macaronspp_belief/v1/trajectories/*/records/`（EXP4 T0-3） | `experiments/exp4_multiworld_belief/task0/` |
| 观测记录（室内） | `T2S/t21_levels.py` → `T2S/t21_traj.py` | 手动 |
| 标签 t\* | `T1S/t11_labels.py`、`T2S/t21_labels.py` | magician 环境 |
| D100 分片（射线通道 + b, y） | `T3S/../e2_pilot/scripts/e2_build.py:40-49` → `T1S/t11_build.py:46`、`T2S/t21_build.py` | 手动 |
| 4× TSDF 缓存 | `SH/build_tsdf_cache.py:63,102`（`build_mp3d`、`build_outdoor`） | 手动 |
| 数据加载 | `V3/data.py:80`（`V3Views`）、`:175`（`build_cond`） | `V3/trainer.py:246` |
| 训练 | `V3/trainer.py:132`（`main`） | `experiments/exp6_v3/task1_xattn/scripts/train.py`、`SH/train_chain.sh` |
| 模型前向 | `V3/model.py:60,74,95` | `V3/data.py:183-184`、`V3/losses.py:24` |
| 选模 | `SH/select_final.py:18` | `SH/post_arm.sh` |
| 在线规划（室外） | `DP/scripts/sim_out_d.py` → `DP/scripts/d_out_planner.py` → `T2S/t24_v2_out_planner.py:39` → `T1S/v2_planner.py:54` | `TB/scripts/t1_queue.sh` |
| 打分 | `T1S/v2_plan_core.py:69` + `DP/scripts/d_policy.py:138` | `T1S/v2_planner.py:202` |
| 模拟器 | `X3B/m_t6_sim.py:40`（`EpisodeSim`）；循环在 `T1S/v2_sim.py:127-144` | `T2S/t24_out_sim.py` |
| 覆盖重放 | `T2S/t25_out_cov.py:33`（经 `TB/scripts/t1_out_cov.py`） | `t1_queue.sh` |
| 汇总 | `TB/scripts/aggregate.py:74` | 手动 |
| 室内 H3 / D1 入口 | **NOT_FOUND**：只有 `sim_out_h.py`、`sim_out_d.py`，没有 `sim_in_*` | 【实测】`grep -rl D_POLICY` |

### 2.5 与协议“已知上下文”的不一致

| 协议表述 | 代码 / 日志事实 | 处理 |
|---|---|---|
| “D-v2 … 因果闭环验证未完成” | 已有闭环：E3 All-14 70/70（`V3-DV2-KSV`），colosseum 低平台 5/15 → 0/15，All-14 低平台 3 → 1。但 D-v2 确实不是 D1 的组件 | 按代码事实记录 |
| “候选数需核实” | 合法候选每步均值 6.95，范围 1–10（V3-D1 70 条日志）；第二层额外预测视角每步均值 31.3，最大 49 | 【实测】 |
| “约 23.54M / 23.73M 参数” | 一致：23,539,622 / 23,730,986 | 【实测】 |
| D1、YBEST-H3、YD 的三个数字 | 从 70 条原始曲线独立复算，与 `TABLE1_FULL.csv` 最大差 < 5e-6 | 【实测】§14.2 |
| “室内外 / 训练条件” | 与协议一致 | §4 |

**历史文档中的不一致（都未改动）：**

| 文档 | 写法 | 事实 |
|---|---|---|
| `experiments/exp6_v3/README.md:29`、`reports/V3_COMBINED_REPORT.md:15` | “61 个 train 房屋” | 实际有轨迹的训练房屋是 **59 个**（114 层）；61 可能是官方 train 总数，差异来源 **UNKNOWN**【实测】`traj_jobs.json` |
| `reports/V3_COMBINED_REPORT.md` §2 | 训练视角 66,803 / 25,225 | 这是 rank 0 的分片；完整集 263,358 / 98,887【实测】 |
| `reports/V3_COMBINED_REPORT.md` §3 | VAE 编码器 “1,0xx k” | 占位符；实际 559,680【实测】 |
| `V3/predictor.py:7` | “the decoder is not instantiated here” | `V3/predictor.py:81` 经 `V3Model` 实例化了解码器，只是不调用 |
| `TB/SCENE_REGISTRY.yaml` 的 `S-c` 说明 | “44 / 180 trajectories” | 实际 42 / 180（`heldout = True` 计数；run manifest `out_sc: 42`）【实测】 |
| `configs/model_v3.json` | `flow.K`、`flow.euler_steps`、`input.*` | 运行时不读取（`grep` 无命中）：K 来自 `T2S/t24_v2_out_planner.py:25`，步数来自 `SH/planner_v3.py:35` 的默认值，因子来自 `V3/partial_tsdf.py:31,38` |
| `configs/train_v3.json` | `states_per_batch`、`precision` | `states_per_batch` 只是名义值，`sample_batch` 按视角数填充（`V3/data.py:117-128`）；autocast 写死为 bf16 |

---

## 3. End-to-End Pipeline

### 3.1 架构图草案（训练与在线并排）

```mermaid
flowchart TB
  subgraph TRAIN["训练（离线，40K 步，EMA 0.999）"]
    direction TB
    A1["观测记录 0..t<br/>depth, mask, R, T, 10% sample"] --> A2["D100 P1 融合<br/>sum, cnt, empty, domain"]
    A2 --> A3["4x 聚合 x4<br/>sdf, band, free + valid"]
    A2 --> A4["候选视角投影 pr<br/>cls, t_known, d_lo, d_hi, L_u, n_seg"]
    M0["GT mesh（只用于标签）"] --> A5["首次命中 t*"]
    A5 --> A6["encode_labels<br/>b, y, lmask"]
    A4 --> A6
    A3 -->|"陈旧 Δ≤9, p=0.5"| E1["VAE Encoder<br/>μ, logσ² (16 ch @8×)"]
    E1 -->|"z = μ + σε"| D1T["VAE Decoder<br/>只重建 x4"]
    D1T --> L2["L_recon: CE + L1(BAND)"]
    E1 --> L3["β·KL"]
    E1 -->|"μ"| R1["Ray Encoder<br/>32 点 → 64 ch"]
    A4 --> C1["cond 76 ch @64×128"]
    R1 --> C1
    E1 -->|"μ + band8, free8"| X1["Scene memory<br/>≤512 token / 视角"]
    A6 -->|"x1"| F1["x_τ = (1−τ)ε + τ x1"]
    C1 --> U1["Flow U-Net + 瓶颈 XAttn"]
    X1 --> U1
    F1 --> U1
    U1 --> L1["L_FM: ‖v − (x1 − ε)‖²<br/>只在 lmask"]
  end
  subgraph ONLINE["在线 NBV（每步，无 GT）"]
    direction TB
    B1["模拟器白名单记录 t"] --> B2["P1B2 融合<br/>D100 + S10 孪生"]
    B2 --> B3["合法候选 c1<br/>模拟器给出（含 GT 线段检测）"]
    B2 -->|"t%10==0"| B4["编码 μ + K=4 噪声<br/>R10 刷新"]
    B3 --> B5["投影 + cond"]
    B4 --> B5
    B5 --> B6["K=4 × Euler 10<br/>(b̂, ŷ)"]
    B6 --> B7["decode → t̂<br/>只落在 UNKNOWN 或 t_known"]
    B7 --> B8["value_cov<br/>S10 KD-tree ε=1.0, 1.0 单元, w(z)"]
    B3 --> B9["子节点 c2<br/>设置网格邻居, 已知带阻挡"]
    B9 --> B5
    B8 --> B10["D1: max_c2 mean_k |S_k(c1) ∪ S_k(c2)|_w"]
    B10 --> B11["argmax（并列取最小索引；全零回退）"]
    B11 --> B12["执行 c1, 模拟器渲染真实深度"]
    B12 --> B1
  end
```

### 3.2 从观测到决策的文字主线

- **网络的输入**：部分 TSDF 的 4× 聚合（只含历史观测）+ 候选相机的射线几何 + 确定性投影通道。
- **网络的输出**：每条射线 (b̂, ŷ)。b̂ > 0 且 ŷ < 1 表示“在未知弧长上有命中”，ŷ 给出位置。
- **规划器的输入**：解码后的首次命中距离 t̂、已观测 S10 点、位姿图。
- **规划器的输出**：下一步相机。
- **地图更新**：只来自实际执行后的真实深度；预测和想象的视角从不写回 P1（`DP/scripts/d_policy.py:1-6`，`HP/scripts/h_policy.py:24`）。

### 3.3 一条真实训练样本（pisa / `cg-A-0000` / t = 20）【实测】

该状态有 5 个候选视角，一步训练最多取 8 个（`V3/data.py:122`）。

| 张量 | 形状 | 类型 | 值域 / 统计 | 坐标与含义 |
|---|---|---|---|---|
| `x4` | [1, 3, 240, 92, 64] | float32 | sdf ∈ [−1, 1]，band ∈ [0, 1]（均值 0.011），free ∈ [0, 1]（均值 0.384） | 模型系，一格 = 4 VS |
| `valid4` | [1, 1, 240, 92, 64] | float32 | {0, 1}，均值 0.970 | 域内 |
| `o` | [5, 3] | float32 | 0.37–2.16 | 相机中心，模型单位 |
| `d` | [5, 7296, 3] | float32 | 单位向量 | 模型系（z-up） |
| `tcap` | [5, 7296] | float32 | 5.00–7.73 | 量程 70 换算到模型单位 |
| `ch` | [5, 11, 7296] | float32 | 见下 | 投影通道 |
| `m_unk` | [5, 64, 128] | bool | 7296 条射线中的 UNKNOWN 占 0.804 | M_unknown（含 padding 列） |
| `lmask` | [5, 64, 128] | bool | 占全部射线的 0.782 | 监督掩码 |
| `x1` | [5, 2, 64, 128] | float32 | [−1, 1] | (b, y) |
| `cat` | [5, 7296] | uint8 | 1–7 | 标签类别 |

**场景信息**：k_M = 13.9946；原点（z-up，运行单位）[−80.16, −25.21, −7.18]；潜变量网格范围 [10.56, 4.048, 2.816] 模型单位。

**位姿示例**：R = [[−1, 0, 0], [0, 1, 0], [0, 0, −1]]，T = [−75, −12, −5]，抖动 (−0.771, −0.122) 像素。

**11 个投影通道的真实统计：**

| # | 通道 | min | max | mean |
|---|---|---|---|---|
| 0–2 | cls_unknown / known / empty | 0 / 0 / 0 | 1 / 0 / 1 | 0.804 / 0.000 / 0.196 |
| 3 | t_known / tcap | 0.002 | 1.000 | 0.591 |
| 4 | d_lo / tcap | 0.000 | 1.000 | 0.196 |
| 5 | d_hi / tcap | 0.001 | 1.000 | 0.235 |
| 6 | L_u / tcap | 0.000 | 0.569 | 0.030 |
| 7 | n_seg / 3 | 0.000 | 1.000 | 0.356 |
| 8 | d_z（射线方向 z 分量） | −0.495 | 1.000 | 0.399 |
| 9 | cam_z / 2.816 | 0.487 | 0.690 | 0.527 |
| 10 | ln(tcap) | 1.610 | 2.046 | 1.789 |

**标签分布（M_unknown 共 29,345 条射线）**：NOHIT 12,346，KNOWN 11,520，HIT 4,653，INF_BAND 808，INF_EMPTY 18。其中 lmask 为 28,519（HIT + NOHIT + KNOWN）；b = +1 有 4,653 条，y ∈ [−0.981, 0.996]；b = −1 有 23,866 条，y 恒为 +1。

**一条具体射线（第 6037 条：行 52，列 109）：**
- o = [0.368, 2.159, 1.370]，d = [0.665, 0.700, −0.260]，t_cap = 7.14
- t\* = 1.0666 模型单位（= 14.93 运行单位），类别 HIT
- 投影：t_known / tcap = 1.000（无已知表面），d_lo / tcap = 0，d_hi / tcap = 0.200，L_u / tcap = 0.200
- 目标：b = +1，y = 0.4866，即命中位于未知弧长的 (0.4866 + 1) / 2 ≈ 74% 处

**这一状态在冻结 EMA 下的 loss（只作数量级示例；τ、ε 为 seed 0 随机抽取，不是训练日志）：**

| 项 | 值 |
|---|---|
| L_FM | 0.0184（Σ = 1048.8，除以 2 × 28,519） |
| L_recon | 0.0191（CE 0.0033 + L1 0.0158；三类准确率 0.998 / 0.998 / 1.000） |
| KL | 0.2903（β = 0.02 → 0.0058） |
| 总 L | 0.0433 |

**室内样本（`17DRP5sb8fy_L0` / `ogr_p42` / t = 20，7 个视角）**：x4 [1, 3, 184, 246, 64]；M_unknown 26,255（0.514）；lmask 21,834（0.428）；NOHIT 4,927，KNOWN 10,142，HIT 6,765，INF\* 4,421（占 M_unknown 的 17%）；L_FM 0.2582，L_recon 0.0369，KL 0.4738。

### 3.4 一次真实在线决策（barts / s0 / t = 15，V3-D1）【实测】

**回归**：这次重算的分数与归档规划日志逐位相同，选择也相同。

| 步骤 | 结果 |
|---|---|
| 1. 融合记录 15 | D100 BAND 体素 992,437；S10 BAND 体素 575,761；EMPTY 6,709,425；网格 [256, 256, 256]；S10 观测点 185,637 |
| 2. 编码器特征 | 来自 t_r = 10 的 P1（R10，陈旧 5 步）；噪声也在 t_r = 10 生成 |
| 3. 合法候选 | 8 个（模拟器给出） |
| 4. 投影 | 用**当前**（t = 15）P1；pick 视角 UNKNOWN 射线占 0.124，t_known 有限占 0.911，n_u ∈ [0, 260] |
| 5. 采样 | K = 4 × Euler 10：b̂、ŷ 各为 [4, 7296] float32（每候选） |
| 6. 解码 | t̂ [4, 7296]，有限 28,494 / 29,184，hit_u 占 0.081 |
| 7. 第二层 | 另外预测 37 个视角（同 h、同 K 个噪声）；已知带挡掉 5 条路径 |
| 8. 单步价值（每 c1） | [45.0, 10.3, 117.1, 165.9, 0.5, 8.6, **208.8**, 84.7] |
| 9. 两步分数（每 c1） | [256.2, 34.4, 404.9, 447.1, 178.0, 90.3, **468.0**, 282.3] |
| 10. 对照 H0 DistP1 | [141.3, 46.8, 372.6, **1245.5**, 124.6, 94.8, 688.3, 346.3]（H0 会选第 3 个） |
| 11. 选择 | 第 6 个，位姿 [4, 3, 1, 3, 0]；最优路径第二步 [4, 3, 1, 2, 0]；只执行第一步 |
| 12. pick 的逐样本集合 | (单元数, 价值) = (212, 192.5), (256, 236.1), (242, 221.3), (208, 185.5) |
| 耗时 / 显存 | 4.03 s（冻结预测 0.45 s + 策略 3.58 s）；峰值 2.73 GB |

---

## 4. Datasets & Preprocessing

**结论先行：** 训练只用 MP3D train 楼层和 Macarons++ Train-6；选模只用 VALSEL 和 S-c，没有用任何评估场景。输入 D100、评分 S10；这一点在主系统里是有意的。标签中的 GT 只作训练目标，轨迹生成时部分使用了 GT。

### 4.1 数据划分

| | MP3D（室内） | Macarons++（室外） |
|---|---|---|
| 原始文件 | Matterport mesh + 全景位置（`T2S/t21_levels.py:39`） | `MAGICIAN/data/Macarons++/<scene>/`：单个 `.obj`、`settings.json`、`occupied_pose.pt` |
| 训练 | **59 个房屋**、114 层、228 条轨迹、263,358 视角 | Train-6 去 S-c：**138 条**轨迹、98,887 视角 |
| 重复起点 | 每层 2 条，各有独立起点和朝向 | 每场景 15 个起点、30 条轨迹（同起点可有多种策略） |
| 选模 | VALSEL：6 房屋、9 层、9 条、10,473 视角 | S-c：42 条（每场景留出 3 个起点及其全部轨迹）、31,027 视角 |
| 闭环评估 | 5 个 val 楼层 × 2 起点 = 10 episode，150 步（只有 H0） | All-14 × 5 官方起点 = 70 episode，100 步 |
| 房屋 / 场景隔离 | **train / valsel / eval 房屋互不相交**【实测】 | Train-6、Dev-5、Test-3 **场景**互不相交；**S-c 不是场景级留出** |
| 从不使用 | MP3D 官方 test 18 房屋 | sofia_church（`reserved`，加载失败） |

**证据**：`work_dirs/exp5_future_view/task2/mp3d/manifests/traj_jobs.json`；`V3/data.py:43-58`；`experiments/exp4_multiworld_belief/task0/configs/dataset_manifest_v1.json`；`T1S/t11_split.py`；`TB/SCENE_REGISTRY.yaml`。

**轨迹策略与 GT 的影响：**

| 域 | 策略（条数） | 是否用 GT 选动作 |
|---|---|---|
| MP3D | `rnv` 随机优先未访问（114）、`ogr` GT 一步贪心（114） | **50% 的训练轨迹用 GT** |
| Macarons++ 训练部分 | `rw` 35、`rwm` 29、`fr` 26、`cg` 39（ε = 0.2 的 GT 一步贪心）、`mg` 9（MAGICIAN beam） | **`cg` 占 28%** |

证据：【代码】`T2S/t21_traj.py:7-11`；【报告】`experiments/exp4_multiworld_belief/task0/trajectory_generation.md` §3；【实测】计数。条件里只有实际观测，所以这不是目标泄漏，但会让训练状态的分布比部署时更“聪明”。

**训练样本定义**：`(scene, trajectory, t, candidate)`。状态 t 的输入只含记录 0..t（`SH/build_tsdf_cache.py:86,117` 把重放结果与分片粗网格逐位核对）。

**DDP 分片**：训练轨迹按 rank 固定分片（`V3/trainer.py:124`：`sorted(in_tr)[rank::world]`）。

**官方起点与训练的关系（Train-6）【实测】：**

| 场景 | s0 | s1 | s2 | s3 | s4 |
|---|---|---|---|---|---|
| bannerman | S-c | train | train | train | 不在训练集 |
| dunnottar | train | train | train | S-c | 不在训练集 |
| fushimi | S-c | train | train | train | 不在训练集 |
| liberty | train | train | S-c | train | 不在训练集 |
| pisa | train | train | train | S-c | 不在训练集 |
| redeemer | S-c | train | train | train | 不在训练集 |

这张表说明 All-14 的 Train-6 部分有 18 / 30 个 episode 的起点直接出现在训练轨迹中。

### 4.2 坐标系、单位与传感器

| 项 | 定义 | 证据 |
|---|---|---|
| 运行系 | y-up；OBJ 坐标 × 10（`SCALE = 10`）；Macarons++ 单位**不是米** | `X3B/m_common.py:33,119` |
| 模型系 | z-up；原点 = 场景盒最小角；单位 = 运行单位 / k_M；256 × 0.011 = 2.816 = 场景高度 | `X3B/m_common.py:130-155` |
| 坐标变换 | (x, y, z) → (x, −z, y) | `X3B/m_common.py:119`，`FV/rays.py:78` |
| 相机 | X_view = X_world · R + T（行向量）；456 × 256，FOV 60°；打分射线为 4 × 4 块中心，64 × 114 = 7,296 条 | `FV/rays.py:11-16,58-81` |
| 量程 | z 深度 < 70 运行单位；近裁剪 z = 0.5 | `X3B/m_common.py:26-27` |
| 训练抖动 | ±2 像素的亚像素平移（种子固定）；S-c、VALSEL 为 0；**推理为 0** | `FV/rays.py:17,28-32`；`T1S/v2_plan_core.py:70` |
| 室外地图 | 全局固定：整个场景盒（dunnottar 最大 278 × 398 × 64 @4×） | `SH/build_tsdf_cache.py:102` |
| 室内地图 | 局部：每 10 步以相机为中心重取 `n_win = 5` 的区域 | `T2S/t21_build.py:36`；`SH/build_tsdf_cache.py:77` |

### 4.3 P1：从深度到部分 TSDF

**Fine voxel VS = 0.011 模型单位；截断 3 voxel。**（`X3B/m_common.py:28-30`）

| 层 | 来源 | 处理 | 证据 |
|---|---|---|---|
| BAND | S10：MAGICIAN 的 10% 采样点。D100：这 10% + 同一帧其余所有有效像素的反投影 | 沿射线段 DDA 遍历；sdf = sign((v−o)·(p−v)) · ‖p−v‖；绝对值小于截断才写入；定点累加（`sum`、`cnt`）保证确定性 | `X3B/m_p1.py:61-118`；`T3S/p1_full.py:24-36,39-46` |
| EMPTY | **全深度（S10 与 D100 相同）** | 射线从 z = 0.5 雕刻到 min(t_hit − trunc, 70) | `X3B/m_p1.py:122-148` |
| 优先级 | BAND > EMPTY > UNKNOWN | 真实深度不产生想象内容 | `X3B/m_p1.py:9-19,161-167` |
| 三态编码 | EMPTY = 0，UNKNOWN = 1，BAND = 2 | abs(v) < 0.999 trunc → BAND；v ≥ 0.999 trunc → EMPTY；否则 UNKNOWN | `X3B/m_p1.py:169-176`；`V3/partial_tsdf.py:84-98` |
| 定义域 | 场景盒内且被官方窗口覆盖；padding 和盒外为 out-of-domain | `X3B/m_world.py:53-61` |

**VAE 输入（4× 聚合，`V3/partial_tsdf.py:51-81,123-130`）：**
- sdf：BAND 体素的平均截断 SDF / 截断值，∈ [−1, 1]（int8 × 127）
- band：BAND 体素数 / 域内体素数（uint8 × 255）
- free：EMPTY 体素数 / 域内体素数（uint8 × 255）
- valid：块内有域内体素（第 4 通道）；x 被 valid 掩码
- 高端补 0 到 8 个 fine voxel 的倍数，所以 4× 网格维度为偶数

一个细节：4× 聚合里 BAND 判定为 `cnt > 0`（`:61`），而 `structure()` 用 abs(v) < 0.999 trunc。截断边缘的体素在两处分类不同，这是冻结实现，不影响结论（OPTIONAL）。

### 4.4 D100 与 S10：三个“密度”不要混淆

| 用途 | V3-T1 训练 | V3-T1 + H0 在线 | V3-T1 + D1 在线 | 证据 |
|---|---|---|---|---|
| VAE 输入（x4） | D100 | D100 | D100 | `SH/build_tsdf_cache.py`；`SH/planner_v3.py:50-52` |
| 投影通道、t_known、解码用的 struct | D100 | D100 | D100 | `T3S/p1_full.py:62-65` |
| 新颖性判断 | —（训练无评分） | **S10 `band_dil`**（±1 voxel） | **S10 点的 KD-tree，ε = 1.0 运行单位** | `T3S/p1_full.py:76-78`；`HP/scripts/h_policy.py:51-65,90-91` |
| EMPTY 雕刻 | 全深度 | 全深度 | 全深度 | `X3B/m_p1.py:154` |
| 官方覆盖的观测点 | — | S10（10% 采样） | S10（10% 采样） | `X3B/m_t6_sim.py:89-100` |

**重点**：D1 **不使用** `band_dil`。“D100 输入 / S10 评分”在 H0 中指 `band_dil`，在 D1 中指 `sample_points` 的 KD-tree。

**同一状态的密度对比【实测】：**

| 样本（t = 20） | 粗网格 BAND 占比 S10 → D100 | UNKNOWN 射线占比 S10 → D100 | HIT 射线 S10 → D100 | t\* 是否相同 |
|---|---|---|---|---|
| pisa / cg-A-0000（5 视角） | 0.0054 → 0.0115 | 0.804 → 0.804 | 5,514 → 4,653 | 相同 |
| 17DRP5sb8fy_L0 / ogr_p42（7 视角） | 0.0046 → 0.0195 | 0.829 → 0.514 | 32,128 → 6,765 | 室内分片不存 t\*，**UNKNOWN** |

### 4.5 标签：t\* → b, y → lmask

**规则（`FV/geometry.py:101-166`，协议 `experiments/exp5_future_view/task1/protocol.md` §2.4）。** 只有 M_unknown（n_u > 0）的射线有训练目标。

| 类别 | 条件（顺序判定，容差 VS） | b | y | 进入 loss |
|---|---|---|---|---|
| BLOCKED | t\* < t_min − VS（框外物体先挡住） | 0 | +1 | 否 |
| NEAR | z < 0.5 | 0 | +1 | 否 |
| NOHIT | 无交点或 t\* > t_max | −1 | +1 | 是 |
| KNOWN | t\* ≥ t_known − VS | −1 | +1 | 是 |
| HIT | 最近的 UNKNOWN 采样点距 t\* ≤ VS | +1 | 2s − 1 | 是 |
| INF_\* | 其余（真实命中落在已观测 EMPTY、未投射到的 BAND、域外） | 0 | +1 | 否 |

- s = (rank + 0.5) / n_u，是“未知弧长上的分位”，**不是度量深度**。
- `lmask = (cls == UNKNOWN) & (b != 0)`（`V3/data.py:166-168`）。
- `x1 = (b 中 0 替换为 −1, y)`，补到 64 × 128（`V3/data.py:169,171`）。
- t\* 由 PyTorch3D 光栅化器算出，两面都算（`T1S/t11_labels.py:1-8,56-61`）。**D100 与 S10 共用 t\***，cls、投影、b、y 按 D100 重算。

**GT 的唯一合法用途**：训练标签、模拟器渲染、合法性检查、离线评估。

### 4.6 泄漏检查

| 检查项 | 结论 | 证据 |
|---|---|---|
| 训练 / 评估场景交叉 | Macarons++ 场景集不相交；但 **Table 1 把 Train-6 也纳入 All-14**，表内已分组 | `TB/PROTOCOL.md` §1 |
| 选模用了评估场景 | 否：VALSEL + S-c | `V3/trainer.py:81-87`；`SH/select_final.py` |
| 规划器选择用了 Dev | **是**：D1 按 Dev-5 AUC@100 选出；Y 也按 Dev-5 选 | `DP/FROZEN_PROTOCOL.md:29`；`Y/FROZEN_PROTOCOL.md` §4 |
| 测试集调参 | Test-3 未用于选择，但多次运行，**不是盲测** | `TB/PROTOCOL.md` §1 |
| 候选视角使用未来 GT 深度 | 否（§8.5） | 【代码】【实测】 |
| 融合真实不可见表面 | 否：P1 只来自已执行帧 | `T1S/v2_planner.py:186`；`X3B/m_common.py:166-192` |
| 缓存与标签同一历史 | 是：417 / 417 条轨迹、62,550 个状态的粗网格与分片逐位核对 | `SH/build_tsdf_cache.py:86,117`；【报告】`reports/V3_COMBINED_REPORT.md` §2 |

---

## 5. Model Architecture

**结论先行：** V3-T1 = 3D 卷积 VAE（编码器 + 仅训练用的解码器）+ 1D 射线编码器 + 2D Rectified Flow U-Net + 瓶颈处一个 Cross-Attention。没有 F0 / F1，没有预训练权重，没有 Seen2Scene 的 Sparse VAE。

### 5.1 模块表（真实参数量）【实测】

| 模块 | 类 | 代码 | 参数量 | 推理时使用 | 输入 → 输出（pisa 样本，V = 5） |
|---|---|---|---|---|---|
| VAE 编码器 | `VAEEncoder` | `V3/vae.py:20-45` | 559,680 | ✅（只用 μ） | [1, 4, 240, 92, 64] → μ, logσ² [1, 16, 120, 46, 32] |
| VAE 解码器 | `VAEDecoder` | `V3/vae.py:48-67` | 585,188 | ❌ 只在训练调用 | [1, 16, 120, 46, 32] → [1, 4, 240, 92, 64] |
| 射线编码器 | `LatentRayEncoder` | `V3/model.py:24-39` | 60,864 | ✅ | [36480, 17, 32] → [36480, 64] |
| 时间嵌入 | `UNet2D.temb` | `FV/model.py:220` | 82,432 | ✅ | τ → 256 维 |
| 输入卷积 | `unet.inp` | `FV/model.py:221` | 44,992 | ✅ | [5, 78, 64, 128] → [5, 64, 64, 128] |
| 下采样 | `unet.down` | `FV/model.py:224-234` | 5,883,456 | ✅ | → [5, 256, 8, 16] |
| 瓶颈 | `unet.mid`（Res + 自注意力 + Res） | `FV/model.py:235` | 2,889,216 | ✅ | [5, 256, 8, 16] 不变 |
| **Cross-Attention** | `CrossAttnBlock` | `V3/cross_attention.py:84-112` | **191,364** | ✅（**只有 T1**） | [5, 256, 8, 16] 不变 |
| 上采样 | `unet.up` | `FV/model.py:236-247` | 13,432,512 | ✅ | → [5, 64, 64, 128] |
| 输出 | `unet.out` | `FV/model.py:248-250` | 1,282 | ✅ | → [5, 2, 64, 128] |
| **合计** | `V3Model` | `V3/model.py:42-98` | **23,730,986** | 推理 23,145,798 | |

**T0 与 T1：** T0 总参数 23,539,622，只少 191,364（= xattn）。

**VAE 编码器内部：** stem 3×3×3 → 32 → Res3D → stride 2 → 64 → 2 × Res3D → GroupNorm + SiLU + 1×1 → 32（对半分为 μ 和 logσ²）。logσ² 裁剪到 [−10, 10]（`V3/vae.py:45`）。

**U-Net 内部（通道 64 / 128 / 192 / 256，每级 2 个 Res2D，只在第 3 级和瓶颈有自注意力，FiLM 时间调制）：**

| 层 | 形状 |
|---|---|
| 输入 | [V, 78, 64, 128] = x_τ (2) + cond (76) |
| Level 0 | [V, 64, 64, 128] |
| Level 1 | [V, 128, 32, 64] |
| Level 2 | [V, 192, 16, 32] |
| Level 3 / 瓶颈 | [V, 256, 8, 16] |
| 输出 | [V, 2, 64, 128]（零初始化，`FV/model.py:249-250`） |

**Cross-Attention 内部参数（共 191,364）：** ln_q 512；ln_k 132；q_pe 24,832（96 → 256）；W_q 65,792；W_k 17,152（66 → 256）；W_v 17,152；W_o 65,792（零初始化）。

**训练后的 W_o**：权重 RMS 0.0060（W_q 0.035，W_k、W_v 0.069）【实测】。

### 5.2 逐模块的数据流（`V3/model.py`）

```mermaid
flowchart LR
  X["x4 [1,3,X4,Y4,Z4]<br/>sdf, band, free"] --> ENC
  V["valid4 [1,1,...]"] --> ENC
  ENC["VAEEncoder"] --> MU["μ [1,16,X8,Y8,Z8]"]
  ENC --> LV["logσ²"]
  MU -. "训练：z=μ+σε" .-> DEC["VAEDecoder<br/>(仅训练)"]
  LV -.-> DEC
  DEC -.-> RECON["sdf_hat + 3 类 logits<br/>@ 4× 输入"]
  MU --> SM["SceneMemory<br/>观测支持的格子 token<br/>[μ, band8, free8] + 位置 PE"]
  MU --> RS["沿每条射线 32 点<br/>grid_sample(μ, valid8)"]
  RS --> RE["Conv1d 3 层 + fc<br/>→ 64 ch/射线"]
  P["投影通道 11 ch/射线"] --> COND
  RE --> COND["cond [V,76,64,128]<br/>11 + 64 + valid 列 1"]
  N["x_τ [V,2,64,128]"] --> UNET
  COND --> UNET["2D U-Net"]
  SM -->|"每视角 ≤512 token"| XA
  UNET -->|"Q: 瓶颈 8×16 token + 射线方向/相机位置 PE"| XA["CrossAttn<br/>H' = H + W_o Attn(Q,K,V)"]
  XA --> UNET
  UNET --> OUT["速度 v [V,2,64,128]"]
```

### 5.3 必答问题

| 问题 | 答案 | 证据 |
|---|---|---|
| VAE 重建什么？ | **当前状态的已观测内容**：3 类（EMPTY / UNKNOWN / BAND）的类别平衡 CE + BAND 上的 sdf L1。**不补全场景，目标不来自 GT** | `V3/vae.py:6`；`V3/partial_tsdf.py:133-141`；`V3/losses.py:5-7` |
| F0 / F1 是否存在？ | **V3 中不存在。** F0 / F1 属于 V2 的 `Encoder3D`。V3 只采样 μ | `FV/model.py:37-61`；`V3/model.py:32` |
| 哪些部分冻结？ | 全部从零训练，无冻结模块，无预训练权重 | `V3/trainer.py:169-175`，`:5-6` |
| KL 依赖什么分布？ | 后验 N(μ, σ²) 对先验 N(0, I)，按有效潜变量单元和通道平均 | `V3/vae.py:75-81` |
| 流程中 z 的作用？ | 只有 `z = μ + σε` 进解码器。**Flow 的条件是 μ，不是 z** | `V3/vae.py:7-8`；`V3/losses.py:35`；`V3/model.py:78` |
| L_FM 的梯度到哪里？ | 只经 μ 到编码器；logσ² 只由重建和 KL 训练 | `V3/vae.py:8`；G0 梯度测试【报告】 |
| Cross-Attention 的 Query 是什么？ | **U-Net 瓶颈的 8 × 16 = 128 个 2D token**（`H + W_pe(q_pe)`），不是单条射线，也不是体素。q_pe = 单元平均射线方向的 Fourier + 相机位置的 Fourier（96 维） | `V3/cross_attention.py:76-81,99` |
| Key / Value 是什么？ | 视锥内 ≤ 512 个潜变量格子 token：[μ (16), band8, free8] + 中心位置 Fourier（48 维）= 66 维。K 经 LayerNorm，V 不经 | `V3/cross_attention.py:34-38,61-73,100-101` |
| 只有一处吗？ | 是。每次 U-Net 前向调用一次，位置在瓶颈自注意力之后、最后一个 Res2D 之前；每个 Euler 步都会调用 | `V3/flow_unet.py:31-35` |
| 所有候选共用记忆吗？ | 记忆由 h 决定，同一状态（R10 内）共享；每个候选按视锥选 token | `V3/model.py:70-71,91` |
| Flow 预测什么？ | **速度**（x₁ − ε），不是噪声，也不是深度 | `V3/losses.py:25` |
| 最终深度怎么来？ | 由 (b̂, ŷ) 查未知弧长采样得到（§6.5），只落在 UNKNOWN 体素且在 t_known 之前 | `FV/geometry.py:50-64,194-217` |
| 随机性来源？ | **只有 Flow 初始噪声 ε**。μ 确定（map 决定）；候选共享同一组 K 个噪声 | `V3/predictor.py:7,54-59`；`T1S/v2_plan_core.py:71` |
| K = 4 是什么？ | **Monte Carlo 样本数**（每候选 4 次采样），不是候选数 | `T1S/v2_plan_core.py:77,102-108` |
| 同一 k 在不同相机间意味着什么？ | 同一噪声图，不是同一“世界”；Multi-View 研究显示跨相机并无配对结构 | 【报告】`multiview_coverage_study/FINAL_REPORT.md` |

### 5.4 T0 与 T1 的差别（准确到代码）

| 项 | T0 | T1 |
|---|---|---|
| 配置 | `xattn.enabled = false` | `true`（`V3/trainer.py:105-108`） |
| 公共模块初始化 | 同 seed，sha256 `6a9d6071a225…` 相同（xattn 最后创建） | 同左（`V3/flow_unet.py:3-4,16`） |
| 训练第 1 步 loss | 3.674514578（逐位相同）【报告】 | 同左 |
| 差异模块 | 无 | `CrossAttnBlock`：+191,364 参数，W_o 零初始化，所以 T1 从 T0 开始 |
| 数据、噪声、优化器、选模规则 | 相同 | 相同（`experiments/exp6_v3/protocol.md` §5） |
| 选中 | EMA@40K（score 1.380） | EMA@40K（score 1.395） |

**Scene memory 的实际规模【实测，一条轨迹的抽样】：**

| 状态 | 记忆 token | 单视角视锥内 token（截断前） | 保留 | token 中 band8 > 0 的比例（全部 / 选中） |
|---|---|---|---|---|
| pisa t = 20 | 77,550 | 3,178–27,916 | 512 | 0.10 / 0.04 |
| pisa t = 60 | 132,925 | 10,401–25,561 | 512 | 0.12 / 0.19 |
| 17DRP5sb8fy_L0 t = 20 | 202,336 | 36,745–85,499 | 512 | 0.15 / 0.15 |
| 17DRP5sb8fy_L0 t = 60 | 306,149 | 14,181–132,986 | 512 | 0.14 / 0.16 |

也就是说，一个视角实际只看到视锥 token 的约 **0.2%–16%**（按距离排序后等步长抽样，`V3/cross_attention.py:55-58`），其中大部分是自由空间 token。这一限制是否影响效果：**UNKNOWN**（没有 budget 消融）。

### 5.5 一次前向的显存与速度【实测，eval，bf16】

| 项 | 室外 pisa（V = 5） | 室内（V = 7） |
|---|---|---|
| 编码 + 条件 | 0.23 s | 0.06 s |
| K = 4、10 步采样 | 0.25 s（200 次 U-Net 评估） | 0.33 s（280 次） |
| 峰值显存 | 1.15 GB | 2.13 GB |
| μ | [1, 16, 120, 46, 32]，−7.06…6.19 | [1, 16, 92, 123, 32]，−6.22…6.44 |
| logσ² | −9.94…0.37，均值 −0.61 | −8.88…0.22，均值 −1.05 |
| cond | [5, 76, 64, 128]（bf16） | [7, 76, 64, 128] |
| tokens / mask / q_pe | [5, 512, 66] / [5, 512] / [5, 128, 96] | [7, 512, 66] / [7, 512] / [7, 128, 96] |
| b̂ / ŷ | [5, 4, 7296]，−1.04…1.03 / −1.02…1.06 | [7, 4, 7296]，−1.08…1.05 / −1.08…1.26 |

训练峰值：33 GB / 卡（2 个状态，含大场景）【日志】`log.jsonl` 的 `mem_gb`。

---

## 6. Mathematical Formulation & Losses

每条公式都对应实际代码。

**记号**：x = 4× 输入；v = valid；R = 7,296（每视角射线数）。

### 6.1 部分 TSDF（`X3B/m_p1.py:102-111`，`V3/partial_tsdf.py:70-79`）

对观测点 p（相机中心 o），射线段内的体素中心 c：

$$\mathrm{sdf}(c)=\mathrm{sign}\big((c-o)\cdot(p-c)\big)\,\lVert p-c\rVert,\quad \text{写入当且仅当 } |\mathrm{sdf}|<3\,\mathrm{VS}$$

体素值为多次写入的均值。4× 块 B 的三个通道：

$$x^{\mathrm{sdf}}_B=\frac{\sum_{c\in B\cap\mathrm{BAND}}\tfrac{\mathrm{sdf}(c)}{3\mathrm{VS}}}{|B\cap\mathrm{BAND}|},\quad x^{\mathrm{band}}_B=\frac{|B\cap\mathrm{BAND}|}{|B\cap\Omega|},\quad x^{\mathrm{free}}_B=\frac{|B\cap\mathrm{EMPTY}\setminus\mathrm{BAND}|}{|B\cap\Omega|}$$

### 6.2 VAE（`V3/vae.py:35-45,70-81`）

$$(\mu,\log\sigma^2)=E_\phi(x,v),\qquad z=\mu+\sigma\odot\epsilon_z,\ \epsilon_z\sim\mathcal N(0,I)$$

$$\mathrm{KL}=\frac{1}{C}\sum_{c}\frac{\sum_{u\in\mathcal V_8}\tfrac12\big(\mu_{c,u}^2+\sigma_{c,u}^2-\log\sigma_{c,u}^2-1\big)}{|\mathcal V_8|},\quad C=16$$

### 6.3 重建损失（`V3/losses.py:30-53`，`V3/partial_tsdf.py:133-141`）

类别目标：band > 0 → BAND；否则 free ≥ 0.5 → EMPTY；否则 UNKNOWN。

$$\mathcal L_{\mathrm{recon}}=\underbrace{\frac{1}{|\mathcal C|}\sum_{c\in\mathcal C}\frac{1}{|\mathcal V_c|}\sum_{i\in\mathcal V_c}\mathrm{CE}(\hat\ell_i,c)}_{\text{类别平衡，只在 valid 单元}}+\underbrace{\frac{1}{|\mathcal B|}\sum_{i\in\mathcal B}\big|\widehat{\mathrm{sdf}}_i-x^{\mathrm{sdf}}_i\big|}_{\text{只在 BAND 单元}}$$

### 6.4 Flow 与条件（`V3/losses.py:18-27`，`V3/trainer.py:248-257`）

目标 $x_1=(b,y)$，噪声 $\epsilon\sim\mathcal N(0,I)$，$\tau\sim\mathcal U(0,1)$（每视角一个）：

$$x_\tau=\big((1-\tau)\epsilon+\tau x_1\big)\odot M_{\mathrm{unk}},\qquad \mathcal L_{\mathrm{FM}}=\frac{\sum_{r\in\mathcal L}\lVert v_\theta(x_\tau,\tau,\mathrm{cond},\mathcal M)_r-(x_{1,r}-\epsilon_r)\rVert_2^2}{2\,|\mathcal L|}$$

其中 $\mathcal L$ = lmask（全局计数，DDP 下跨 rank 求和）。分母的 2 是通道数。

**条件（`V3/model.py:83-87`）**：cond = [11 通道投影, 64 通道射线上下文, 列有效标记]；射线上下文由

$$p_{r,j}=o+d_r\,t_{\mathrm{cap},r}\,\tfrac{j+0.5}{32},\quad j=0..31$$

上的 $[\mu(p_{r,j}),\ \mathbb 1[v_8(p_{r,j})>0]\cdot\mathrm{inside}]$ 经 3 层 Conv1d 和全连接得到（`V3/model.py:27-39`）。

**Cross-Attention（`V3/cross_attention.py:95-112`，只在 T1）：**

$$H'=H+W_o\,\mathrm{Attn}\big(W_q\mathrm{LN}(H+W_{\mathrm{pe}}\mathrm{PE}_q),\ W_k\mathrm{LN}(M),\ W_v M\big)$$

4 个头，每头 64 维；空视锥时输出 0。

### 6.5 采样与解码（`V3/model.py:103-115`，`FV/geometry.py:194-217`）

$$x^{(0)}=\epsilon\odot M_{\mathrm{unk}},\quad x^{(i+1)}=\big(x^{(i)}+\tfrac{1}{10}v_\theta(x^{(i)},\tfrac{i}{10},\ldots)\big)\odot M_{\mathrm{unk}},\quad i=0..9$$

令 $U_r$ 为射线 r 上 t_known 之前的 UNKNOWN 采样点（步长 VS / 2，共 $n_u$ 个）：

$$\hat t_r=\begin{cases}U_r\big[\lfloor \hat s\,n_u\rfloor\big],&\hat b>0\ \wedge\ \hat y<1\ \wedge\ n_u>0,\quad \hat s=\mathrm{clip}\big(\tfrac{\hat y+1}{2},0,1-10^{-6}\big)\\ t_{\mathrm{known},r}\ (\text{无已知表面时}=\infty),&\text{否则}\end{cases}$$

### 6.6 总损失与退火（`V3/trainer.py:257`，`V3/losses.py:67-71`）

$$\mathcal L=\mathcal L_{\mathrm{FM}}+\lambda_{\mathrm{rec}}\mathcal L_{\mathrm{recon}}+\beta(s)\,\mathrm{KL},\quad \lambda_{\mathrm{rec}}=1,\quad \beta(s)=0.02\cdot\min\big(1,\tfrac{s+1}{5000}\big)$$

### 6.7 规划分数（`HP/scripts/h_policy.py:74-102`，`DP/scripts/d_policy.py:26-42,45-109`）

对相机 c 的样本 k，把 $\hat t$ 的命中点转到运行系，取域内且距所有已执行帧 S10 点 $> 1.0$ 的点；按边长 1.0 的运行单元去重，每单元取最大权重：

$$w(z)=\min\big(1,(z/z_0)^2\big),\quad z_0=\tfrac12\cdot\tfrac13\sum_{a}\mathrm{extent}_a\quad(\text{运行单位})$$

记所得集合为 $S_k(c)$。$z_0$ 来自 `experiments/exp4_multiworld_belief/ablation_study/abl_1/common/abl_common.py:75-82`（`T2S/t24_v2_out_planner.py:46` 调用）。

**H1 / H2 / H3 / D1：**

$$V_{H1}(c)=\frac14\sum_k|S_k(c)|_w,\qquad V_{H2}(c)=V_{H1}(c)-\lambda\,\mathrm{std}_k|S_k(c)|_w$$

$$Q(c_1,c_2)=\mathrm{mean}_k\,|S_k(c_1)\cup S_k(c_2)|_w-\lambda\,\mathrm{std}_k\,|S_k(c_1)\cup S_k(c_2)|_w$$

$$\boxed{J_{D1}(c_1)=\max_{c_2\in\mathcal N(c_1)}\ \tfrac14\sum_{k=1}^4\big|S_k(c_1)\cup S_k(c_2)\big|_w\quad(\lambda=0)}$$

无子节点时 $J=V_{H1}(c_1)$。并集里同一单元取最大权重。

**H0（DistP1，`FV/scoring.py:14-41`）**：命中落在 P1 体素上，不在 S10 BAND 膨胀 ±1 voxel 内即为新，按 P1 体素（0.011 模型单位）去重，同样的 w(z)，再对 K 取平均。

### 6.8 指标（`TB/scripts/aggregate.py:57-62`）

$$\mathrm{AUC@}k=\frac{1}{k}\int_0^k C(t)\,dt\ \ (\text{梯形}),\qquad \mathrm{Cov@}k=C(k),\qquad \mathrm{Final}=C(100)$$

### 6.9 公式不适用的情形

- 没有 “VAE 采样场景后再打分” 的公式：推理不采样 z。
- 没有 “世界后验” 或 “期望覆盖” 的严格公式：D1 只是 K 个样本的平均。
- 没有 “新颖性是可微的” 这一项：规划不反传。

---

## 7. Training & Checkpoints

### 7.1 训练参数表

| 项 | 值 | 证据 |
|---|---|---|
| 训练步数 | 40,000（无早停，EXIT 0） | `train_v3.json`；`final.json` |
| 全局 batch | 64 视角 / 步（4 卡，每卡 8 室内 + 8 室外） | `V3/trainer.py:204`；`log.jsonl` `views = 16` |
| 每步状态数 | 每卡每域通常 1 个；视角不足 8 时会多抽状态（`states_per_batch` 名义值） | `V3/data.py:117-128` |
| 室内外比例 | 视角 1:1；**有标签射线中室内约 0.54**（rank 0 日志，50 步抽样）；L_FM 按射线数加权 | 【实测】 |
| 单位 | 状态采样 → 每状态 ≤ 8 候选 → 全部射线 | `V3/data.py:117-128` |
| 状态权重 | t ≤ 20 权重 × 2 | `V3/data.py:110-112` |
| 陈旧增强 | p = 0.5，Δ ∈ [1, 9]；MP3D 不跨 10 步刷新块 | `V3/data.py:114-125,155` |
| 射线抖动 | ±2 像素（分片内固定，非每步重抽） | `FV/rays.py:28-32`；`T1S/t11_build.py:4-8` |
| 优化器 | AdamW，β = (0.9, 0.99)，wd 0.01 | `V3/trainer.py:175` |
| 学习率 | 峰值 1e-4，预热 1000 步，余弦到 0 | `V3/trainer.py:61-65` |
| 梯度裁剪 | 1.0 | `V3/trainer.py:283` |
| EMA | 0.999，从初始模型开始，每步更新，缓冲直接复制 | `V3/trainer.py:172,285-289` |
| 精度 | bf16（autocast），KL / CE / grid_sample 用 float32 | `V3/losses.py:23,36`；`V3/model.py:31-33` |
| 种子 | seed 0；模型初始化同种子；每 rank：`[0, rank]` | `V3/trainer.py:169-176` |
| DDP | 手工 all_reduce 梯度（无 DDP wrapper），FM 用全局射线数归一化，rec、KL 除以 world | `V3/trainer.py:253-257,266-274` |
| 激活 checkpoint | VAE 全分辨率部分和 ray encoder | `V3/vae.py:38-41`；`V3/model.py:79-80` |
| 资源 | gpu115，Slurm 3435033，16.3 h，1.37 s / 步，≈ 65 GPU-h | 【日志】【报告】`reports/V3_RESOURCES.md` |

### 7.2 损失权重和 Mask

| 项 | 定义 | 监督范围 | 权重 |
|---|---|---|---|
| L_FM | 速度 MSE | `lmask`（M_unknown ∧ b ≠ 0） | 1 |
| L_recon CE | 类别平衡 | valid 单元 | λ_rec = 1 |
| L_recon L1 | sdf | BAND ∧ valid | λ_rec = 1 |
| KL | 每有效单元和通道 | valid8 | β：0 → 0.02（5,000 步线性） |

**训练曲线【日志】`work_dirs/exp6_v3/task1_xattn/runs/main/log.jsonl`（rank 0，50 步一次）：**

| step | loss | FM | rec | KL | β | lr | grad norm |
|---|---|---|---|---|---|---|---|
| 50 | 3.599 | 1.857 | 1.566 | 0.105 | 0.0002 | 5e-6 | 19.1 |
| 5,000 | 0.175 | 0.055 | 0.085 | 0.346 | 0.02 | 9.7e-5 | 3.1 |
| 20,000 | 0.114 | 0.075 | 0.036 | 0.424 | 0.02 | 5.2e-5 | 2.4 |
| 40,000 | 0.098 | 0.050 | 0.027 | 0.291 | 0.02 | 1.6e-13 | 0.41 |

**后验健康**：active units 16 / 16，μ 标准差 0.31–0.50，没有后验坍缩。

### 7.3 一条样本走到 `loss.backward()` 的路径

1. `V3Views.sample_batch` 抽 `(traj, t, Δ, rows)`（`V3/data.py:117`）。
2. `state_tensors`：由分片的 R、T、抖动算射线；`channels_from_stats` 得 11 通道；`cache.state(t − Δ)` 解压 x4（`V3/data.py:152-172`）。
3. `model.encode(x4, valid4)` 得 μ、logσ²（`V3/model.py:60`）。
4. `view_cond`：沿射线 32 点采样 μ，拼 cond；T1 按视锥选 token（`V3/model.py:74-93`）。
5. `fm_terms`：x_τ → `velocity` → 平方误差 × lmask（`V3/losses.py:18-27`）。
6. `recon_terms`：z = μ + σε → 解码 → CE + L1（`V3/losses.py:30-53`）。
7. `kl_terms`（`V3/losses.py:57-64`）。
8. `loss = esum / (2 nray_g) + (rec + β·kl) / world`（`V3/trainer.py:257`）；`backward`（`:260`）；all_reduce 梯度（`:266-274`）；裁剪（`:283`）；`opt.step`（`:284`）；EMA（`:285-289`）。

### 7.4 选模

**规则（冻结）**：score = ES_in / ES_in(5K) + ES_out / ES_out(5K)，取最小，并列取较晚；只用 VALSEL 和 S-c（`V3/trainer.py:81-87`；`SH/select_final.py:18`）。

**结果【日志】`checkpoints/final.json`：** 单调下降，最后一点最好。

| step | 5K | 10K | 15K | 20K | 25K | 30K | 35K | **40K** |
|---|---|---|---|---|---|---|---|---|
| score | 2.000 | 1.726 | 1.622 | 1.524 | 1.466 | 1.419 | 1.405 | **1.395** |
| ES in_val | 9.581 | 8.142 | 7.398 | 6.990 | 6.738 | 6.524 | 6.449 | 6.425 |
| ES out_sc | 8.952 | 7.847 | 7.607 | 7.110 | 6.830 | 6.605 | 6.555 | 6.482 |

因为选中的是预算的最后一步，所以选模规则实际上没有起到筛选作用；学习率在 40K 时已接近 0。

### 7.5 Checkpoint 完整性

| 项 | 结果 | 证据 |
|---|---|---|
| `ckpt_last.pt` | model、ema、opt、step、numpy / torch / cuda RNG | `V3/trainer.py:73-78` |
| `ema_*.pt` / `final.pt` | ema、step、model_cfg、arm | `V3/trainer.py:225`；【实测】 |
| **推理用的权重** | **EMA**（`ck["ema"]`） | `V3/predictor.py:82` |
| 加载 | 默认 `strict=True`，394 键全部匹配；`seen2scene/v3` 和 `SH/` 内没有 `strict=False` | 【实测】`grep strict` |
| 运行时默认覆盖 | K、Euler 步数、factor 不读配置（§2.5），当前值与配置一致 | 【实测】 |
| 恢复机制 | 恢复模型 / EMA / AdamW / step，RNG 按 (seed, rank, step0) 重新播种，样本流可复现但不同于不中断运行 | `V3/trainer.py:179-188` |
| V3-T1 是否中断过 | 没有：`resumed_at = 0` | 【日志】`run_none.json` |

### 7.6 40K 与 50K 的权重谱系

```
seed 0 → V3-T1 训练 40K（lr 1e-4 → 0）
          ├── ema_040000.pt = final.pt (639c9d3a)                 → V3, V3-H1/H2/H3, V3-D1, V3-DV2-KSV
          └── ckpt_last.pt (3d819782) 的 model + EMA + AdamW
                 ↓ Y-v1：只改 lr：40000–40499 预热到 2e-5，再余弦（计划 55K 归零）
                 ├── ema_045000.pt (37da75b2)                     → V3-Y45K-H0（Dev-5）
                 └── ema_050000.pt (64cea1d6)                     → V3-Y50K-H0, V3-YBEST-H3, V3-YD
```

- **Y 的关系**：同一条连续轨迹，恢复优化器状态，**新的学习率日程**；不是逐位续跑（RNG 重新播种）；停在 50K，所以余弦没有走完。证据：`experiments/exp6_v3/Y/scripts/train_y.py`，`Y/configs/train_y.json`，`Y/PROVENANCE.md`。
- **Y 的偏差**：启动时控制器误判，产生过一个并行副本，它在写 checkpoint 之前 OOM 退出，幸存的那一份从父状态开始（`Y/reports/DEVIATIONS.md`）。
- **Y50K 的选择**：按 Dev-5 H0 AUC@100 选（`Y/FROZEN_PROTOCOL.md` §4），用了 Dev，而不是 VALSEL / S-c。

---

## 8. Inference & Planning

### 8.1 真实执行顺序（每步）

| # | 操作 | 代码 | 备注 |
|---|---|---|---|
| 1 | 模拟器渲染当前位姿，算官方覆盖 | `X3B/m_t6_sim.py:79-102` | 规划器看不到 cov |
| 2 | 计算合法候选 | `X3B/m_magician_replay.py:84-102` | 邻居 → 优先未访问 → **GT 线段检测** |
| 3 | 写白名单记录并发路径给规划器 | `X3B/m_t6_sim.py:104-117`；`T1S/v2_sim.py:137-140` | |
| 4 | 规划器融合记录 | `T1S/v2_planner.py:184-187` | P1FusionB2：D100 + S10 孪生；记录 S10 点和历史位姿 |
| 5 | 构建几何 | `T1S/v2_planner.py:190` | `band_dil` 换成 S10（`T3S/p1_full.py:71-81`） |
| 6 | R10 刷新（t % 10 == 0） | `T1S/v2_planner.py:146-151,194` | 编码 μ，生成 K 个噪声 |
| 7 | 投影每个候选 | `T1S/v2_plan_core.py:74,55-60` | 用**当前** P1 |
| 8 | 条件化 | `T1S/v2_plan_core.py:91`；`V3/predictor.py:41-51` | 射线上下文 + 记忆 token |
| 9 | K 次 Euler 采样 | `T1S/v2_plan_core.py:94`；`V3/predictor.py:54-71` | 每批最多 64 个（视角 × 样本） |
| 10 | 解码 t̂ | `T1S/v2_plan_core.py:100` | |
| 11 | 单步价值 | `DP/scripts/d_policy.py:148-152` | `value_cov` |
| 12 | 第二层 | `DP/scripts/d_policy.py:54-78,83-84` | 同 h、同噪声；每 16 视角一批 |
| 13 | 两步分数 | `DP/scripts/d_policy.py:85-107` | 每样本并集，取 max |
| 14 | 选择 | `T1S/v2_planner.py:205-207`；`X3B/m_score.py:129-135` | argmax，并列取最小索引；全零回退 |
| 15 | 模拟器执行 c1，渲染真实深度 | `X3B/m_t6_sim.py:123-128` | 无合法动作时原地不动 |

### 8.2 规划器逐条对照

| 策略 | 权重 | 每样本价值 | 新颖性 | 去重 | 聚合 | 前瞻 | Table 1 All-14（AUC@20 / AUC@100 / Final） |
|---|---|---|---|---|---|---|---|
| **H0** | 40K | `new_set_from_depth` | S10 `band_dil`（±1 P1 体素） | P1 体素 0.011 | mean_k | 1 | 0.384 / 0.744 / 0.903 |
| **H1** | 40K | `value_cov` | S10 点 KD-tree，ε = 1.0 | 1.0 运行单元 | mean_k | 1 | 0.397 / 0.742 / 0.894 |
| **H2** | 40K | 同 H1 | 同 H1 | 同 H1 | mean − 0.25 std | 1 | 0.401 / 0.744 / 0.889 |
| **H3** | 40K | 同 H1 | 同 H1 | 每样本并集 | mean − 0.25 std | **2** | 0.424 / 0.762 / 0.901 |
| **D1** | 40K | 同 H1 | 同 H1 | 每样本并集 | **mean（λ = 0）** | **2** | **0.425 / 0.765 / 0.910** |

**D1 的细节（`DP/scripts/d_policy.py`）：**
- **第一层**：模拟器给出的全部合法候选，不剪枝。
- **第二层**：MAGICIAN `get_neighboring_poses` 的 6 平移 + 4 旋转（`HP/scripts/h_policy.py:121-133`）；优先未访问（把 c1 算作已访问）；排除 c1 本身；线段穿过当前 **D100 已知 BAND** 的被丢弃；**不做 GT 碰撞检测**；穷举，无 beam。
- **重复覆盖扣除**：同一样本的两个相机在同一 1.0 单元只算一次。
- **样本配对**：k 配 k，是 Monte Carlo 配对，不是世界后验（`HP/FROZEN_CONFIG.yaml` 的 `union`）。
- **开环**：第二层用同一 P1 和同一 h，不写回任何东西；每步重规划，只执行 c1。

### 8.3 随机数、缓存与并行

| 项 | 实现 | 证据 |
|---|---|---|
| 噪声 | `sha_seed` 作用于键 `exp5-V2\|{scene}\|s{start}\|rep{rep}\|t{t_r}\|k{k}`；同一 R10 窗口内不变；所有候选与第二层共用 | `T1S/v2_planner.py:151`；`experiments/exp5_future_view/task1/configs/closed_loop_v1.json:6` |
| 编码器缓存 | 只在 R10 刷新；投影每步用最新 P1 | `T1S/v2_planner.py:194` |
| 第二层预测缓存 | 每步每位姿只算一次 | `DP/scripts/d_policy.py:54-64` |
| 排序 / tie | `argmax_lowest`；并列路径按生成顺序；全零 → `fallback_choice`（种子固定） | `X3B/m_common.py:59-69`；`X3B/m_score.py:129-135` |
| 确定性 | `use_deterministic_algorithms(True, warn_only=True)`；定点 P1 | `T1S/v2_planner.py:83-85` |
| 回退频率 | D1：**126 / 7000 步**（全在 t ≥ 50；barts 92，redeemer 32，其他 2）；H0：73 / 7000 | 【实测】规划日志 |

### 8.4 算力

| 指标（All-14，规划日志，GPU 共用） | H0 | D1 |
|---|---|---|
| 每步决策中位数 | 1.44 s | 5.66 s（p95 8.66 s） |
| 每进程峰值显存中位数 | 3.65 GB | 3.96 GB |
| 最大峰值（dunnottar） | 30.5 GB | 30.5 GB |
| 每步第二层额外视角 | 0 | 均值 31.3，最大 49 |

**对照**：MAGICIAN Beam 每步约 15.5 s，每 episode 约 28 分钟（【报告】`TB/EVALUATION_AUDIT.md` §0）。这些都是共享负载下的记录，只作量级比较。

### 8.5 GT 隔离（结论：未来 GT 没有进入在线评分）

| 层面 | 结果 | 证据 |
|---|---|---|
| 服务记录白名单 | 只允许 zbuf、mask、R、T、cam_center、pose_idx、sample_pixel_flat、sample_points、历史位姿、legal_\*；多余字段或未来位姿抛错 | `X3B/m_common.py:166-192` |
| 文件访问 | `LeakGuard` 拦截 `.obj`、`occupied_pose`、`eval_*`、`gain_*`、`tstar*`、LMDB 等 | `X3B/t5_diagnostic.py:125-185`；`T1S/v2_planner.py:34-51` |
| 进程隔离 | 规划器是 seen2scene 环境的子进程，只收到 {t, 记录路径} | `X3B/m_t6_sim.py:15-17` |
| 静态搜索 | 规划路径的 21 个文件中，没有读取 GT 的代码（命中只有注释、守卫的禁止列表和不在规划路径上调用的 `encode_labels`） | 【实测】§14.5 |
| 运行时 | 70 条 V3-D1 规划日志：`guard.denied` 总数 = 0；sha 全部 = `639c9d3a` | 【实测】 |
| 第二层 | 只用已知 D100 带判阻挡，不用 GT | `HP/scripts/h_policy.py:145-160` |

**需要披露的两点（不是泄漏，但要说明）：**
1. **第一层合法候选来自模拟器，含 GT 线段碰撞检测。** 这是 MAGICIAN 官方协议，所有方法相同（`X3B/m_magician_replay.py:85` 注释指向 `magician_planning.py` 的 Beam layer 1）。
2. **场景盒和位姿网格来自 `settings.json`。** 这是所有方法都可以访问的先验。位姿表只由设置生成（`HP/FROZEN_CONFIG.yaml` 的 `pose_tables`），在 guard 安装之前读取。

---

## 9. Evaluation Protocol & Results Provenance

### 9.1 两类“覆盖”

| 类别 | 用途 | 定义 | 证据 |
|---|---|---|---|
| 训练用几何预测指标 | 选模（fair ES）、G1 | 未知弧长上的能量分数（体素）；FM loss | `V3/eval_dev.py:48-120` |
| **官方 MAGICIAN 覆盖** | **主指标** | 模拟器内：10% 采样点放入每格上限 1,000 的网格（随机替换）→ `scene_coverage(ε = 1.0)` / visibility_ratio | `X3B/m_t6_sim.py:89-100` |
| 单调覆盖 | 补充 | 同样的 GT 点、ε、分母，但保留全部采样点 | `T2S/t25_out_cov.py:6-9,63-65` |
| C_obs（只有 MP3D） | 室内主指标 | 单调 | `experiments/exp5_future_view/task2/protocol.md` §5 |

**性质【实测，V3-D1 70 条】：**
- **分母**：盒内 GT 采样点 + visibility_ratio 归一化（每场景固定）。
- **累积**：官方曲线**可能下降**：68 / 70 条有下降，最大 0.0098；最大值 0.9988。
- **step = 0**：C(0) 是起点观测后的覆盖，范围 0–0.283（比如 eiffel s0 为 0，barts s0 为 0.079）。
- **单调 − 官方**：Final 平均高 0.030。

### 9.2 指标精确公式（`TB/scripts/aggregate.py:57-62`）

| 指标 | 公式 |
|---|---|
| Cov@k | C(k) |
| AUC@k | `np.trapz(c[0..k], dx=1) / k` |
| Final | C(100) = Cov@100 |

- **与 MAGICIAN 官方脚本的差别**：`evaluation_lmdb.py` 用不归一化的 `trapz(c[0..99])`，换算后差约 0.002；本表不采用（`TB/PROTOCOL.md` §4）。
- **汇总层级**：episode → 场景（5 起点均值，缺一不计）→ 划分（场景等权）→ All-14。
- **统计**：场景级 bootstrap，10,000 次，seed 0；配对差先按同起点差取场景均值。**统计单位是场景**（All-14 为 14，Test-3 只有 3，CI 很粗）。

### 9.3 域与 horizon 的区别（不可混写）

| | Macarons++（Table 1） | Macarons++（EXP6 G3） | MP3D（EXP6 G3） |
|---|---|---|---|
| 场景 | All-14（Train-6、Dev-5、Test-3） | Dev-3 + Test-3 | 5 个 val 楼层 |
| episode | 70 | 30 | 10（2 起点） |
| 步数 | 100 | 100 | 150 |
| 地图 | 全局 | 全局 | n_win = 5 局部，每 10 步重取 |
| 覆盖 | **官方**（单调为辅） | **单调**为主 | C_obs |
| 规划器 | H0–D1 全有 | 只有 H0 | 只有 H0 |
| V3-T0 | **无** | 有 | 有 |

### 9.4 正式对照表

**All-14（官方覆盖，14 场景 / 70 episode，场景等权）。** CI 为场景级 bootstrap。

| 权重 | 规划器 | Table 1 ID | AUC@20 | AUC@50 | AUC@100 | Cov@20 | Final |
|---|---|---|---|---|---|---|---|
| MAGICIAN 官方 | Beam 10 × 10 | `MAG-B` | 0.307 [0.268, 0.345] | 0.544 | 0.711 [0.665, 0.753] | 0.537 | 0.906 [0.868, 0.940] |
| MAGICIAN 官方 | Greedy | `MAG-G` | 0.298 | 0.531 | 0.703 | 0.518 | 0.901 |
| V2-Mix（S10 / S10） | H0 | `B0` | 0.403 [0.359, 0.449] | 0.618 | 0.748 [0.706, 0.790] | 0.633 | 0.897 |
| V2-Mix（D100 / S10） | H0 | `B2` | 0.388 | 0.601 | 0.742 | 0.598 | 0.907 |
| E2-D100 | H0 | `E2D` | 0.383 | 0.602 | 0.739 | 0.605 | 0.890 |
| **V3-T1 40K** | H0 | `V3` | 0.384 [0.337, 0.431] | 0.604 | 0.744 [0.694, 0.791] | 0.603 | 0.903 [0.860, 0.941] |
| V3-T1 40K | H1 | `V3-H1` | 0.397 | 0.609 | 0.742 | 0.618 | 0.894 |
| V3-T1 40K | H2 | `V3-H2` | 0.401 | 0.616 | 0.744 | 0.629 | 0.889 |
| V3-T1 40K | H3 | `V3-H3` | 0.424 | 0.638 | 0.762 | 0.653 | 0.901 |
| **V3-T1 40K** | **D1** | `V3-D1-H3-NORISK` | **0.425 [0.377, 0.472]** | **0.638** | **0.765 [0.719, 0.810]** | **0.654** | **0.910 [0.873, 0.943]** |
| Y50K | H0 | `V3-Y50K-H0` | 0.384 | 0.600 | 0.738 | 0.595 | 0.894 |
| Y50K | H3 | `V3-YBEST-H3` | 0.427 | 0.642 | 0.770 | 0.658 | 0.911 |
| Y50K | D1 | `V3-YD-COMBINED-Y50K-D1` | 0.424 | 0.639 | 0.768 | 0.650 | 0.912 |
| V3-T1 40K | D-v2 | `V3-DV2-KSV` | 0.425 | 0.645 | 0.775 | 0.657 | 0.921 |
| V3.1 / V4 / V5 | H0 | 见 `TB/TABLE1.md` | 0.377 / 0.388 / 0.387 | | 0.731 / 0.736 / 0.737 | | 0.887 / 0.896 / 0.900 |

**分组（AUC@20 / AUC@100 / Final）：**

| 分组（场景 / episode） | V3-D1 | V3（H0） | B0 | B2 | MAG-B |
|---|---|---|---|---|---|
| Train-6（6 / 30，**见过的场景**） | 0.441 / 0.794 / 0.934 | 0.418 / 0.778 / 0.936 | 0.434 / 0.785 / 0.933 | 0.422 / 0.771 / 0.922 | 0.326 / 0.761 / 0.945 |
| Dev-5（5 / 25，**D1 用它选出**） | 0.447 / 0.765 / 0.896 | 0.384 / 0.748 / 0.897 | 0.398 / 0.733 / 0.880 | 0.384 / 0.732 / 0.898 | 0.317 / 0.695 / 0.883 |
| Test-3（3 / 15，**不是盲测**） | 0.359 / 0.707 / 0.885 | 0.314 / 0.667 / 0.848 | 0.348 / 0.700 / 0.854 | 0.324 / 0.701 / 0.894 | 0.252 / 0.638 / 0.867 |
| Unseen-8（Dev-5 + Test-3，派生分组） | 0.414 / 0.744 / 0.891 | 0.358 / 0.717 / 0.878 | 0.379 / 0.721 / 0.870 | 0.362 / 0.720 / 0.897 | 0.293 / 0.674 / 0.877 |

**EXP6 G3（H0；单调 / C_obs）**（【报告】`experiments/exp6_v3/reports/g3.md`）：

| 数据集 | T1 AUC / Final | T0 | B2 | E2-D100 | MAG-B |
|---|---|---|---|---|---|
| MP3D（10 ep，150 步） | 0.331 / 0.508 | 0.311 / 0.463 | 0.334 / 0.530 | 0.364 / 0.553 | 0.292 / 0.377 |
| Macarons++（30 ep，100 步） | 0.712 / 0.883 | 0.702 / 0.872 | 0.730 / 0.906 | 0.711 / 0.880 | 0.685 / 0.891 |

### 9.5 Table 1 溯源核对【实测】

| 项 | 结果 |
|---|---|
| 官方 70 / 70 | 主要模型都是 70 条记录（`work_dirs/cvpr_results/table1/episodes/<model>/<scene>_s<k>.json`） |
| 原始 episode | `episode_file` 指向只读的 `ep_*.json`，含每步 pose、legal、pick、coverage |
| 代码 / 权重 | V3-D1 的 70 条 `ckpt_sha256` 都是 `639c9d3a…` |
| 独立复算 | 从 70 条原始曲线算出的 15 个模型的 5 个指标，与 `TABLE1_FULL.csv` 最大差 < 5e-6 |
| CI | 按 `aggregate.py` 的场景顺序（sorted）复算，V3-D1 的 CI 与表中相同 |
| 单条 episode | `V3-D1 barts_s0`：C(0) = 0.0790，C(100) = 0.9966，曲线长 101 |
| 重放校验 | `t25_out_cov.py:69-71`：官方重放不等于存档就 STOP；记录 `official_equal_stored`（§14.3） |
| 手工改动 | 表格由 `aggregate.py` 生成，未发现手动替换 |

**MAGICIAN 自身的三类数值（不可混用，`TB/PROTOCOL.md` §3）：**
1. 论文公布值：15 场景 AUC 0.721 / Final 0.919（14 场景 0.721 / 0.921）；
2. LMDB 上游轨迹（14 场景）0.711 / 0.906；
3. 本地冻结协议下的 MAG-B：0.711 / 0.906。

**论文值与本地值相差 −0.010 / −0.015 的原因：UNRESOLVED。** 已知：起点与 LMDB 一致（70 / 70），评估函数与官方代码相同；论文附录称 GT 来自可达视角的深度渲染，而开源代码从 mesh 采样再除以 visibility_ratio（【报告】`experiments/cvpr_results/CVPR_RESULTS_AUDIT_AND_VISUALIZATION_REPORT.md`、`experiments/cvpr_results/fig/experiments/protocol/audit/`）。

### 9.6 公平性

| 对象 | 相同 | 不同（必须披露） |
|---|---|---|
| 我们 vs MAG-B | 模拟器、起点、合法候选第一层、传感器、覆盖口径、预算 | MAGICIAN 权重的训练场景覆盖 8 / 14 个评估场景（dunnottar、pisa、bannerman、redeemer、pantheon、fushimi、liberty、colosseum，`experiments/cvpr_results/fig/experiments/protocol/audit/AUDIT_CHECKLIST.md:47`）；alhambra、neuschwanstein 是其验证场景（`TB/PROTOCOL.md` §1）；MAG-B 更深层用官方占用点碰撞检测，我们用已知带；无合法动作时官方循环退出，我们原地不动（V3-D1 为 0 次） |
| V3 vs V2 系列 | 模拟器、起点、覆盖 | 初始化、步数、域比例、输入密度、标签集合、选模规则、输入表示都不同（`experiments/exp6_v2/model_diagnostics/TRAINING_COMPARISON.md` §4） |
| 规划器之间 | 权重、预测、噪声、起点 | 只有规划器 |

---

## 10. Contribution / Ablation Matrix

**所有配对差都在 All-14、官方覆盖、场景级配对 bootstrap 上**（除非另注）。“✱” 表示 CI 不含 0。胜 / 负按场景。

### 10.1 规划器（单因子，证据最强）

| Claim | 单变量对比 | ΔAUC@20 | ΔAUC@100 | ΔFinal | 胜 / 负（AUC@100） | 结论 |
|---|---|---|---|---|---|---|
| 两步前瞻提升覆盖效率 | **D1 − H1**（λ = 0，depth 2 vs 1） | **+0.029 ✱** [+0.012, +0.048] | **+0.023 ✱** [+0.012, +0.035] | **+0.016 ✱** [+0.008, +0.028] | 12 / 2 | **可写，最干净** |
| 同上（λ = 0.25） | H3 − H2 | **+0.023 ✱** | **+0.018 ✱** | **+0.012 ✱** | 12 / 2 | 可写 |
| 完整规划器替换 | D1 − H0 | **+0.042 ✱** [+0.023, +0.062] | **+0.022 ✱** [+0.008, +0.036] | +0.007 [−0.009, +0.025] | 11 / 3 | 可写；Final 不显著 |
| 覆盖对齐价值（1 步） | H1 − H0 | +0.013 | −0.001 | −0.009 | 7 / 7 | **单独没有证据** |
| 风险惩罚 | H2 − H1；D1 − H3 | +0.005 [0.000, +0.010]；+0.001 | +0.002；+0.003 | −0.005；+0.009 | 9 / 5；8 / 6 | **不是贡献**（CI 都含 0；D1 也不用） |
| 已观测表面可见性（D-v2） | D-v2 − D1 | −0.001 | +0.010 [−0.001, +0.025] | +0.011 [−0.001, +0.026] | 9 / 5 | 趋势；低平台 3 → 1；**不属于 D1** |
| 更深前瞻 | D2 / D3 / D4 − D1 | Dev-5 上无收益 | D4 Dev-5 AUC@100 最高但不显著 | | | 只有 30 / 70，不进主表 |

**Unseen-8（Dev-5 + Test-3）上 D1 − H0**：+0.056 ✱ / +0.026 ✱ / +0.013（AUC@20 / AUC@100 / Final）。Test-3 上 +0.045 ✱ / +0.041 ✱ / +0.037（3 个场景，CI 不可靠）。

### 10.2 网络（主要缺口）

| Claim | 对比 | 结果 | 单因子吗？ | 结论 |
|---|---|---|---|---|
| V3 网络优于 V2 | V3 − B2（H0） | −0.004 / +0.001 / −0.004（全部 CI 含 0） | **否**：初始化、步数、密度、标签都不同 | **不能写** |
| 同上 | V3 − B0（H0） | **−0.019 ✱** / −0.005 / +0.006 | 否 | **不能写** |
| 主系统优于 V2 系列 | D1 − B0 | +0.022 ✱ / +0.017 ✱ / +0.013 ✱（下界 +0.0003） | **否，网络 + 规划器同时不同** | **只能写系统级** |
| 同上 | D1 − B2 | +0.038 ✱ / +0.023 ✱ / +0.003 | 否 | 只能写系统级 |
| **V2 权重 + D1** | B0 + D1、B2 + D1 | **`NOT_RUN`** | 这才是隔离网络的实验 | **BLOCKER** |
| Cross-Attention | T1 − T0（G3，H0，单调） | MP3D ΔAUC +0.020 [−0.003, +0.042]，ΔFinal +0.044；Macarons++ ΔAUC +0.010 [−0.006, +0.034]，**ΔFinal +0.011 ✱** [+0.005, +0.017]（6 / 0） | **是**（训练时只差 xattn） | 小且方向一致；**不在 Table 1 协议下** |
| 同上（固定状态） | T1 − T0（G1 / G2） | G1 生成质量几乎相同；VALSEL Early regret −0.036 ✱ | 是 | 只作支持证据 |
| **T0 + D1 / T0 + H0（All-14）** | | **`NOT_RUN`** | | **BLOCKER（如果把 xattn 列为创新）** |
| VAE 优于 V2 编码器 | T0 − B2（G3） | MP3D ΔAUC −0.023 ✱，Macarons++ ΔFinal −0.035 ✱ | 否 | **反向；不能写** |
| KL / 重建是否必要 | AE-only、无重建 | **`NOT_RUN`**（README 明确不做） | | **不能写 “VAE 的贡献”** |
| Flow / K = 4 | 闭环 K 消融（V3 + D1） | `NOT_RUN`；固定状态（Experiment F）：K = 1 比 K = 4 差（确认层 +0.026 pp ✱） | 固定状态是单因子 | 只能写固定状态 |
| 混合域训练 | V3 vs V3.1 | 架构和域同时不同 | **否**；T0 ↔ V3.1 才受控，但 T0 未登记 | 不能写 |
| 继续训练 | Y50K − V3（H0） | 0.000 / −0.005 / **−0.009 ✱** | 是 | 负 |
| 继续训练 | YBEST-H3 − H3 | +0.002 / **+0.008 ✱** / **+0.010 ✱** | 是 | 只在 H3 下有效 |
| 继续训练 | YD − D1 | −0.001 / +0.003 / +0.002 | 是 | **在 D1 下无效** |
| 两者比较 | YBEST-H3 − D1 | +0.001 / +0.004 / +0.001 | **否，两个因素** | 不能归因 |

### 10.3 输入密度（只有 V2 权重的单因子）

| 对比 | ΔAUC@20 / ΔAUC@100 / ΔFinal（均值之差） | 说明 |
|---|---|---|
| B2 − B0（同权重，D100 vs S10 输入） | −0.015 / −0.006 / +0.010 | 权重是在 S10 上训练的 |
| B1 − B2（同权重，D100 评分 vs S10 评分） | +0.002 / −0.013 / −0.022 | 支持 “S10 评分” |
| V3 的 S10 输入对照 | `NOT_RUN` | V3 只有 D100 |

### 10.4 主系统与基线（系统级）

| 对比 | ΔAUC@20 | ΔAUC@100 | ΔFinal | 胜 / 负（AUC@100；Final） |
|---|---|---|---|---|
| D1 − MAG-B（All-14） | **+0.118 ✱** [+0.081, +0.157] | **+0.054 ✱** [+0.023, +0.092] | +0.004 [−0.020, +0.028] | 12 / 2；6 / 8 |
| D1 − MAG-B（Unseen-8） | **+0.121 ✱** [+0.087, +0.153] | **+0.070 ✱** [+0.019, +0.133] | +0.015 [−0.026, +0.055] | 7 / 1；5 / 3 |
| D1 − MAG-B（Test-3） | +0.107 [+0.040, +0.149] | +0.070 [+0.048, +0.082] | +0.017 [−0.007, +0.047] | 3 / 0；2 / 1（3 个场景） |
| D1 − MAG-B（Train-6） | **+0.115 ✱** | **+0.033 ✱** | **−0.011 ✱** [−0.020, −0.002] | 5 / 1；1 / 5 |
| V3（H0）− MAG-B（All-14） | **+0.077 ✱** | **+0.033 ✱** | −0.003 | 10 / 4；5 / 9 |

**结论**：早期效率（AUC）显著优于 MAGICIAN；最终覆盖（Final）不显著，在 Train-6 上甚至略低。

### 10.5 结论不成立或尚无证据的 claim

- ❌ “VAE 生成 / 补全场景” → VAE 只重建当前观测。
- ❌ “VAE 的潜变量采样带来多样性” → 推理不采样 z。
- ❌ “K = 4 是多世界 / 多假设” → 只是独立噪声的样本均值；Experiment F 的 Soft × K 交互 ≈ 0。
- ❌ “V3 比 V2 好” → 同规划器没有证据。
- ❌ “训练更久更好” → 只在 H3 下有小幅收益，H0 下 Final 显著下降。
- ❌ “风险项有效” → H2 − H1、D1 − H3 都不显著。
- ❌ “价值函数是瓶颈” → Experiment F 已更正；预测质量是主要瓶颈。

---

## 11. Failure Modes & Limitations

| 类别 | 内容 | 证据 | 影响 |
|---|---|---|---|
| 低覆盖平台 | colosseum（D1 5 / 15 次重复，H0 1 / 15）；93% 的幻影价值在已观测表面之后；D1 不使用 P1 域外的已观测几何 | `EP/FINAL_REPORT.md`，`EP/E2_observed_geometry/`；`EP/E3_dv2_closed_loop/` | D-v2 修复大部分（5 / 15 → 0 / 15），但 D-v2 **不是 D1** |
| 遮挡 | 相机常在 ROI 盒外（colosseum 只有 4% 在盒内）；95.7% 的遮挡物在盒外 | `experiments/cvpr_results/geometry_roi_audit/FINAL_REPORT.md` | 论文解释平台时要用这一口径 |
| 预测重叠错误 | 候选对的预测重叠 1–5%，真实 25–57% | `multiview_coverage_study/FINAL_REPORT.md` | 两步分数被第二步主导（Experiment F：ΔV2 / V1 中位数 1.59–1.98） |
| 预测质量 | 同一价值函数配上模型可表达的完美深度，一步 regret 0.06–0.10 pp，而实际预测 0.16–0.22 pp | `ablation_study/experiment_F_stochastic_coverage_decision/FINAL_REPORT.md` §2 | **主要瓶颈** |
| 决策层微调 | γ 折扣、软覆盖只有趋势；自适应 K 失败；Soft × K ≈ 0 | 同上 | 不作为贡献 |
| 全零回退 | D1 有 126 / 7000 步走到带种子的随机回退，全部在 t ≥ 50 | 【实测】 | 后期已无预测价值；barts 上最多 |
| 单一训练种子 | seed 0 | `train_v3.json` | **没有训练方差估计** |
| 单一规划噪声 | Table 1 全部 rep 0；重复只在 colosseum、pisa 上做过 | `EP/FINAL_REPORT.md` | colosseum 对噪声敏感（双峰） |
| All-14 ≠ 泛化 | 30 / 70 来自训练场景；Train-6 的 s0–s3 在训练或 S-c | §4.1 | 主表必须分组 |
| Test-3 不盲 | 多次运行 | `TB/PROTOCOL.md` §1 | 不能称 blind test |
| Dev-5 用于选择 | D1、Y50K 都按 Dev-5 选 | §4.6 | Dev-5 的规划器结果有乐观偏差 |
| 室内未评估主系统 | D1 / H3 在 MP3D `NOT_FOUND`；V3-T1 室内 H0 低于 E2-D100（ΔAUC −0.033 ✱） | §9.3 | 主系统**只能写室外** |
| 训练分布 | MP3D 50% + 室外 28% 的轨迹用 GT 贪心 | §4.1 | 披露 |
| Token 预算 | 512 个 token，约占视锥的 0.2–16%，多数是自由空间 | §5.4 | 影响 **UNKNOWN** |
| 标签不可行射线 | 室内样本中 INF\* 占 M_unknown 的 17%，不监督 | §3.3 | 披露 |
| 额外计算 | D1 每步决策约 H0 的 4 倍 | §8.4 | 仍比 MAG-B 便宜 |
| 官方覆盖性质 | 非单调，有容量上限，比几何覆盖低约 0.03 | §9.1 | 所有方法相同，附单调表 |
| 非度量单位 | Macarons++ 单位不是米 | §4.2 | 避免写 “米” |

**D-v2 的状态**：已有 All-14 闭环（`V3-DV2-KSV`），AUC@100 +0.010、Final +0.011，CI 刚好含 0，提升集中在 colosseum、neuschwanstein、pisa。**不应写成冻结 D1 的已实现组件。**

---

## 12. Paper-Ready Material

**只依据代码证据。** 主系统按 V3-T1@40K + D1 写；如果决定换成 D-v2，需要在 §12.2 的第 6 步加一句可见性过滤，并替换主表行。

### 12.1 中文方法摘要

> 给定第 t 步之前已执行视角的真实深度，我们融合得到部分 TSDF，并按 EMPTY / BAND / UNKNOWN 三态聚合成 4× 网格。一个从零训练的 3D 卷积 VAE 将其编码为 16 通道潜变量；解码器只在训练时用于重建当前已观测的状态，推理只使用后验均值 μ。对每个候选相机，我们沿其 64 × 114 条射线采样 μ 得到射线上下文，再与确定性的投影通道（类别、已知表面距离、未知区段统计）拼成条件图。一个 2D Rectified Flow U-Net 在这些条件下预测每条未知射线的命中标志和未知弧长分位；其瓶颈处的单个交叉注意力以 U-Net token（加射线方向和相机位置编码）为查询，以视锥内最多 512 个已观测支持的潜变量格子为键和值。训练目标由 GT 网格的首次命中编码，只在有有效标签的未知射线上监督，损失为流匹配、重建和 KL 之和。推理时用 4 个独立噪声和 10 步 Euler 积分得到 4 个样本，解码后的命中只能落在未知体素内且在已知表面之前。规划器把每个样本的命中与已执行帧的稀疏观测点比较，距离超过官方覆盖容差的命中按覆盖容差尺寸的单元去重并按距离加权，然后对每个候选及其邻接的第二步候选计算同一样本上的并集价值，取最大值后对样本平均。只执行第一步，真实深度融合后重新规划；预测和想象视角从不写回地图。

### 12.2 English Method Summary

> Given the real depth of the views executed up to step *t*, we fuse a partial TSDF and aggregate it into a 4× grid with signed-distance, surface-band and free-space fractions plus a validity mask. A 3D convolutional VAE, trained from scratch, encodes this grid into a 16-channel latent. Its decoder is used only during training, to reconstruct the currently observed state; inference uses the posterior mean μ alone. For each candidate camera, we sample μ along its 64 × 114 rays to obtain per-ray context and concatenate it with deterministic projection channels (class, known-surface distance and unknown-segment statistics) into a conditioning map. A 2D rectified-flow U-Net then predicts, for each ray with unknown segments, a hit flag and a normalized position along the unknown arc length. A single cross-attention block at its bottleneck queries with the U-Net tokens, augmented with ray-direction and camera-position encodings, and uses as keys and values up to 512 observation-supported latent cells inside the camera frustum. Targets are encoded from the first intersection with the ground-truth mesh and supervised only on unknown rays with a valid label; the loss sums flow matching, reconstruction and a KL term. At inference, four independent noise maps and 10 Euler steps give four samples, whose decoded hits can only lie in unknown voxels in front of the known surface. The planner compares the hits of each sample with the sparse points observed by the executed views, keeps those farther than the official coverage tolerance, deduplicates them over cells of that tolerance size with a distance weight, and evaluates for each candidate the same-sample union value with each neighboring second-step candidate, taking the maximum and averaging over samples. Only the first view is executed; real depth is fused and the plan is recomputed. Predictions and imagined views are never written into the map.

### 12.3 Figure 2（模型架构）绘图规格

**布局**：三栏，从左到右；只画下面列出的模块。

| 栏 | 内容 | 标注 |
|---|---|---|
| **(a) Partial Geometry** | 已执行帧的深度 → 部分 TSDF（三色：EMPTY / BAND / UNKNOWN）→ 4× 网格 [sdf, band, free, valid] | 形状 [4, X4, Y4, Z4]；“D100 input” |
| **(b) Scene Encoder** | 3D Conv VAE 编码器 → μ、logσ²（16 ch @8×）；**虚线框**：解码器 + “reconstructs observed state, training only”；KL | 虚线 = 只在训练；不要画 “sampled scene” |
| **(c) Future Observation Generator** | 候选相机 + 射线；上支：沿射线 32 点采样 μ → Ray Encoder（64 ch）；下支：确定性投影通道（11 ch）；合并为 cond（76 ch @64 × 128）→ 2D Flow U-Net，瓶颈 8 × 16 处标注 Cross-Attention：Q = U-Net token + 射线 / 相机 PE，K, V = 视锥内 ≤ 512 个 scene token；噪声 ε（K = 4），10 Euler；输出 (b̂, ŷ) → first-hit depth | 噪声画成输入；写 “K = 4 noise samples” |
| **底部条：Planner（不是网络，用不同颜色）** | 预测命中 → 与 S10 观测点比较（ε = 1.0）→ 覆盖单元去重 + w(z) → 两步并集 → argmax → 真实深度更新 P1 | 明确写 “No imagined data is fused” |

**不要画**：完整 3D 场景补全、世界（world）分支、z 采样进入 Flow、预训练 Sparse VAE、Gain Head、D-v2（除非主系统改变）。

**颜色**：观测几何一色，训练专用模块灰色虚线，生成模块一色，规划器单独一色。

### 12.4 Method 小节标题

1. Problem Setup and Notation（NBV 动作空间、官方覆盖）
2. Partial Geometry Representation（P1、三态、4× 聚合）
3. Scene Encoder（3D VAE；只重建观测）
4. Candidate-View Conditioning（射线上下文 + 投影通道）
5. Future Observation Generation（Rectified Flow，(b, y) 编码，解码约束）
6. Bottleneck Cross-Attention（Q / K / V 的准确定义）
7. Training（损失、mask、数据）
8. Coverage-Aligned Two-Step Planning（value_cov、并集、D1）
9. Implementation Details（R10、K、Euler、成本）

### 12.5 建议的表格

| 表 | 内容 | 单位与注意 |
|---|---|---|
| **主表** | All-14 + 分组（Train-6 / Dev-5 / Test-3）：MAG-B、MAG-G、B0、B2、V3（H0）、V3-D1；AUC@20 / AUC@50 / AUC@100 / Cov@20 / Final + CI | 官方覆盖；场景等权；注明 “Test-3 historically used, not blind”、“Train-6 seen” |
| **规划器消融表** | H0、H1、H2、H3、D1（同权重），含配对差和 CI | 单因子，最干净 |
| **网络消融表** | 需要 §13 的 B1、B2：V3-T0、V3-T1、B2（都配 H0 和 D1） | 现有数据不够 |
| **Supplementary** | 单调覆盖全表；逐场景表；Y50K 2 × 2；D-v2；MP3D G3（标明只有 H0）；固定状态（Experiment F）；失败模式（colosseum）；成本 | |

**建议的表述：**
- ✅ “Our system improves early coverage efficiency over MAGICIAN (AUC@20, AUC@100), while final coverage is statistically indistinguishable.”
- ✅ “The two-step planner accounts for a significant gain under identical network weights.”
- ✅ “Four noise samples reduce decision variance.”（只有固定状态证据）
- ❌ “The VAE completes the scene” / “multi-world belief” / “V3 outperforms V2 due to the VAE”

---

## 13. Open Questions / Next Actions

只有真正缺少的证据才建议新实验。下面的新实验都**不需要训练**，也不改任何历史结果；是否运行由你决定。

**成本参考**：`V3-DV2-KSV` 的 70 条 episode 合计 15.4 worker-h（每条约 13 分钟，含模拟和覆盖重放），8 个 worker 日志，71 分钟墙钟（【日志】`work_dirs/cvpr_results/table1/g3/logs/queue_*.log`；`TB/STATUS.md`）。D1 一行约 15 worker-h；H0 一行更便宜。

### BLOCKER（论文写作前必须决定）

| # | 问题 | 为什么是 BLOCKER | 需要做什么 | 代价 |
|---|---|---|---|---|
| **B1** | **V3 网络相对 V2 的贡献没有证据** | Method 的核心创新如果是网络，现有数据不能支持；V3 H0 ≈ B2，AUC@20 低于 B0 | **决策 + 实验**：跑 `B2 + D1`（同 b2 模式）和可选的 `B0 + D1`，All-14。或者改写主张，只写系统级和规划器贡献 | 每行 ≈ 15 worker-h；需要一个加载 V2 权重的启动器（`d_policy` 本身与模型无关） |
| **B2** | **Cross-Attention 不在 Table 1 协议下** | 如果 xattn 列为创新，只有 G3（H0、单调）一个小效应 | 跑 `V3-T0 + H0` 和 `V3-T0 + D1`，All-14；现有启动器 `sim_out_v3.py`、`sim_out_d.py` 直接支持 `--v3-ckpt` | 两行 ≈ 20 worker-h；无新模型代码，只需在 Table 1 注册新行 |
| **B3** | **主表用 D1 还是 D-v2** | Method 文字、Figure 2、主表都依赖这个决定；E3 建议待你确认 | **决策**（无实验）。D-v2 主要是消除平台失败，All-14 CI 含 0；若选 D-v2，要写成 “D1 + 可见性约束” | 0 |
| **B4** | **论文范围：室外 only 还是室内外都报** | 主系统 D1 没有室内结果和入口（`NOT_FOUND`）；MP3D 只有 H0、150 步、另一种口径 | **决策**。如果只写室外，MP3D 进 Supplementary 并标明 H0；若要报室内主系统，要实现室内位姿表和 D1 启动器 | 决策 0；实现需要新代码 + 闭环 |

### IMPORTANT（写作时必须处理，可放 Supplementary 或文字说明）

| # | 问题 | 处理 |
|---|---|---|
| I1 | 只有 seed 0，rep 0 | 明确说明；Supplementary 给 colosseum、pisa 的噪声重复（Experiment E）。多种子重训只在 reviewer 要求时考虑 |
| I2 | Train-6 占 30 / 70，且起点在训练或 S-c | 主表分组；正文同时报 Unseen-8 或 Test-3 |
| I3 | D1、Y50K 用 Dev-5 选择 | 文中写 “selected on Dev-5”；Test-3 的结果单列 |
| I4 | Test-3 不是盲测 | 不用 “blind test” 或 “held-out test” 字样 |
| I5 | MAGICIAN 论文值与本地值差 −0.010 / −0.015，原因 UNRESOLVED | 主表用本地重跑值，脚注注明论文值 |
| I6 | MAGICIAN 权重见过 8 / 14 个评估场景 | 公平性脚注 |
| I7 | GT 贪心生成部分训练轨迹；合法候选含 GT 线段检测 | Method 或 Supplementary 披露 |
| I8 | AE-only、无重建、K 闭环、token budget、输入 S10 的消融都没有 | 不写相关 claim；或作为未来工作 |
| I9 | 官方覆盖非单调，AUC 定义与 MAGICIAN 脚本略有不同 | 写明公式；附单调表 |
| I10 | Final 与 MAGICIAN 不显著，Train-6 上略低 | 如实写 “early efficiency”，不写 “higher final coverage” |
| I11 | V3-T1 训练时工作区 dirty，diff 内容 UNKNOWN | 代码未变，且推理回归逐位通过；训练侧不可证。若有 reproducibility 要求，声明即可 |
| I12 | Experiment F 更正了价值函数瓶颈的说法 | 不要引用旧结论 |

### OPTIONAL（只需要在 Supplementary 解释，或不用提）

| # | 问题 |
|---|---|
| O1 | `V3/predictor.py:7` 的注释与实现不符（解码器实例化但不调用） |
| O2 | `model_v3.json` 的 `flow.K`、`euler_steps`、`input.*` 和 `train_v3.json` 的 `states_per_batch`、`precision` 不被读取 |
| O3 | 历史文档的小错误：61 vs 59 房屋、rank 0 视角数、`1,0xx k` 占位符、S-c 44 vs 42 条 |
| O4 | 4× 聚合的 BAND（cnt > 0）与 `structure()`（abs(v) < 0.999 trunc）定义略不同 |
| O5 | sofia_church PENDING（All-15 不存在），只写 All-14 |
| O6 | D2 / D3 / D4 只有 30 / 70，不进主表 |
| O7 | Y 启动时的并行副本偏差（无结果影响） |
| O8 | D-v2 与 Y50K 组合 `NOT_RUN`（目前不需要） |

### 协议未涉及但值得确认的两件小事

1. “V3-T1” 的名称：Table 1 ID 是 `V3`（标签 `V3-T1 (V3-VAE-XAttn, mixed scratch 40k)`）。论文里建议统一成一个名字。
2. “D1” 的 Table 1 ID 是 `V3-D1-H3-NORISK`，论文里不需要暴露内部 ID。

---

## 14. Appendix: Evidence Index

### 14.1 Phase G 结果汇总

| # | 协议项 | 状态 | 结果 |
|---|---|---|---|
| G1 | 1 条训练样本：shape、mask、label、相机、密度 | ✅ | §3.3、§4.4（室内外各 1 条） |
| G2 | 1 个冻结 checkpoint 的候选 view：forward / sample / 评分 | ✅ | §3.4、§5.1、§5.5 |
| G3 | H0、D1 回归 | ✅ | 见 §14.3；8 / 8 状态逐位一致 |
| G4 | 官方聚合抽查 | ✅ | §14.2：15 个模型的 70 条曲线全部复算 |
| G5 | GT 入口搜索 | ✅ | §14.5；未发现未来 GT 进入规划路径 |

### 14.2 独立复算（从 70 条原始曲线）【实测】

**方法**：读 `work_dirs/cvpr_results/table1/episodes/<model>/*.json` 的 `coverage_official`，`np.trapz(c[:k+1], dx=1)/k`，5 起点平均，14 场景等权，bootstrap（10,000 次，seed 0）。

| 模型 | AUC@20 | AUC@50 | AUC@100 | Cov@20 | Final | 与 CSV 最大差 |
|---|---|---|---|---|---|---|
| MAG-B | 0.307 | 0.544 | 0.711 | 0.537 | 0.906 | 4.4e-6 |
| B0 | 0.403 | 0.618 | 0.748 | 0.633 | 0.897 | 4.6e-6 |
| B2 | 0.388 | 0.601 | 0.742 | 0.598 | 0.907 | 4.5e-6 |
| V3 | 0.384 | 0.604 | 0.744 | 0.603 | 0.903 | 3.6e-6 |
| V3-H3 | 0.424 | 0.638 | 0.762 | 0.653 | 0.901 | 4.0e-6 |
| V3-D1 | 0.425 | 0.638 | 0.765 | 0.654 | 0.910 | 4.9e-6 |
| V3-YBEST-H3 | 0.427 | 0.642 | 0.770 | 0.658 | 0.911 | 4.5e-6 |
| V3-YD | 0.424 | 0.639 | 0.768 | 0.650 | 0.912 | 4.5e-6 |
| V3-DV2-KSV | 0.425 | 0.645 | 0.775 | 0.657 | 0.921 | 4.1e-6 |

（差来自 CSV 的 5 位小数存储。）

**补充配对差【实测】：**

| 对比 | ΔAUC@20 | ΔAUC@100 | ΔFinal |
|---|---|---|---|
| D1 − H0 | +0.042 [+0.023, +0.062] 13/1 | +0.022 [+0.008, +0.036] 11/3 | +0.007 [−0.009, +0.025] 8/6 |
| D1 − H1 | +0.029 [+0.012, +0.048] 11/3 | +0.023 [+0.012, +0.035] 12/2 | +0.016 [+0.008, +0.028] 13/1 |
| H3 − H0 | +0.041 [+0.023, +0.059] 13/1 | +0.018 [−0.001, +0.036] 12/2 | −0.002 [−0.031, +0.023] 7/7 |
| H1 − H0 | +0.013 [−0.004, +0.029] 9/5 | −0.001 [−0.016, +0.012] 7/7 | −0.009 [−0.022, +0.003] 6/8 |
| H2 − H1 | +0.005 [+0.000, +0.010] 9/5 | +0.002 [−0.006, +0.009] 9/5 | −0.005 [−0.024, +0.008] 7/7 |
| H3 − H2 | +0.023 [+0.009, +0.038] 12/2 | +0.018 [+0.009, +0.026] 12/2 | +0.012 [+0.002, +0.023] 12/2 |
| D1 − H3 | +0.001 [−0.004, +0.005] 8/5 | +0.003 [−0.003, +0.011] 8/6 | +0.009 [−0.001, +0.024] 6/8 |
| YD − D1 | −0.001 [−0.005, +0.003] 5/9 | +0.003 [−0.002, +0.008] 7/7 | +0.002 [−0.004, +0.008] 10/4 |
| YBEST-H3 − H3 | +0.002 [−0.003, +0.007] 8/6 | +0.008 [+0.000, +0.016] 9/5 | +0.010 [+0.002, +0.019] 10/4 |
| Y50K − V3 | 0.000 [−0.011, +0.011] 6/8 | −0.005 [−0.015, +0.004] 5/9 | −0.009 [−0.020, −0.000] 4/10 |
| YBEST-H3 − D1 | +0.001 [−0.003, +0.006] 8/6 | +0.004 [−0.002, +0.012] 8/6 | +0.001 [−0.012, +0.010] 8/6 |
| D1 − MAG-B | +0.118 [+0.081, +0.157] 13/1 | +0.054 [+0.023, +0.092] 12/2 | +0.004 [−0.020, +0.028] 6/8 |
| V3 − MAG-B | +0.077 [+0.044, +0.112] 12/2 | +0.033 [+0.007, +0.064] 10/4 | −0.003 [−0.020, +0.018] 5/9 |
| D1 − B0 | +0.022 [+0.005, +0.040] 9/5 | +0.017 [+0.002, +0.037] 9/5 | +0.013 [+0.000, +0.028] 8/6 |
| D1 − B2 | +0.038 [+0.020, +0.057] 11/3 | +0.023 [+0.003, +0.044] 10/4 | +0.003 [−0.013, +0.017] 6/8 |
| V3 − B2 | −0.004 [−0.015, +0.008] 4/10 | +0.001 [−0.019, +0.018] 8/6 | −0.004 [−0.026, +0.011] 8/6 |
| V3 − B0 | −0.019 [−0.032, −0.005] 3/11 | −0.005 [−0.019, +0.011] 6/8 | +0.006 [−0.003, +0.016] 8/6 |
| D-v2 − D1 | −0.001 [−0.003, +0.002] 7/7 | +0.010 [−0.001, +0.025] 9/5 | +0.011 [−0.001, +0.026] 9/5 |

### 14.3 回归【实测】

**做法**（`CUDA_VISIBLE_DEVICES=0`，seen2scene 环境，57 s，含 §3.3 的所有打印）：重放归档服务记录，用 `T1S/v2_plan_core.py:69` 的冻结 `score_state`（H0）和 `DP/scripts/d_policy.py` 的 D1 打分，和 `planner_logs/pl_*.steps.jsonl` 的 `scores` 比较。

| 模型 | 场景 | t | 分数与日志 | 选择（重算 / 日志） | 耗时 |
|---|---|---|---|---|---|
| V3（H0） | barts s0 | 0 / 5 / 15 / 25 | 全部**逐位相同**（max abs 0.0） | 7/7、5/5、0/0、1/1 | 0.65 / 0.39 / 0.35 / 0.47 s |
| V3-D1 | barts s0 | 0 / 5 / 15 / 25 | 全部**逐位相同**（max abs 0.0） | 7/7、4/4、6/6、2/2 | 4.94 / 2.62 / 4.03 / 3.37 s |

**其他已存档的回归（未重跑）：**

| 回归 | 结果 | 来源 |
|---|---|---|
| H0、H1deg、H3d1 | 执行动作与官方覆盖逐位一致（barts s0） | `HP/reports/G0_REGRESSION.md` |
| 8 个主模型重放 | 逐位一致（barts s0） | `TB/reports/BASELINE_REPRODUCTION.md`、`TB/scripts/replay_check.sh` |
| D-v2 关闭 = D1 | 140 / 140 状态 + 闭环 | `EP/E3_dv2_closed_loop/FINAL_REPORT.md` |
| Experiment F | 755 / 755 状态与多视角存档或闭环日志逐位一致（D-v2） | `ablation_study/experiment_F_stochastic_coverage_decision/` |
| 官方覆盖重放 | 390 个历史 + 所有新跑 episode，`official_equal_stored` | `TB/EVALUATION_AUDIT.md` |

### 14.4 最小验证的可复现步骤

脚本放在作业临时目录，没有进入仓库（遵守“只新增一份报告”）。核心调用如下：

```python
# 环境：LD_PRELOAD=$S2E/lib/libtbb.so LD_LIBRARY_PATH=$S2E/lib PYTHONPATH=$PWD CUBLAS_WORKSPACE_CONFIG=:4096:8
# G1: 训练样本
data = seen2scene.v3.data.V3Views("outdoor", [("pisa", "cg-A-0000")])
st = data.state_tensors(0, 20, 0, data.state_rows[(0, 20)][:8], device)
# G2: 前向
ck = torch.load("work_dirs/exp6_v3/task1_xattn/checkpoints/final.pt"); model = V3Model(ck["model_cfg"]); model.load_state_dict(ck["ema"], strict=True)
h = model.encode(st["x4"], st["valid4"]); cond, mem = model.view_cond(h, st["o"], st["d"], st["tcap"], st["ch"])
b, y = V3Predictor(model, device, 10).sample((cond, mem), st["m_unk"], eps4)
# G3: 回归（multiview_coverage_study/scripts/mv_core.py 提供 install / set_scene；DV2.STATE["mode"]="off" 等于 D1）
out, tm, views = PC.score_state(core, geo, h, rec["legal_R"], rec["legal_T"], eps, z0, keep_hits=True)   # == pl_*.steps.jsonl scores
# G4: np.trapz(c[:k+1], dx=1.0) / k，5 起点均值，场景等权
```

如果你想保留这些脚本，告诉我放到哪里即可。

### 14.5 GT / Oracle 静态搜索【实测】

**搜索模式**：`gt_`、`.obj`、`occupied`、`oracle`、`intersector`、`trimesh`、`tstar`、`load_obj`、`cov_official`、`coverage`（不区分大小写）。

**搜索范围（21 个文件）**：`T1S/{v2_plan_core,v2_planner}.py`、`T2S/t24_v2_out_planner.py`、`SH/{planner_v3,v3_out_planner}.py`、`HP/scripts/h_policy.py`、`DP/scripts/{d_policy,d_out_planner}.py`、`V3/{predictor,model,partial_tsdf,vae,cross_attention,flow_unet}.py`、`FV/{scoring,predictor,geometry,model}.py`、`X3B/{m_p1,m_score}.py`、`T3S/p1_full.py`。

**命中（全部不是读取 GT）：**

| 位置 | 内容 |
|---|---|
| `SH/planner_v3.py:10`、`HP/scripts/h_policy.py:15` | 注释提到 coverage |
| `T1S/v2_planner.py:12,51` | 守卫的说明和禁止列表（禁止打开 `tstar*`） |
| `FV/geometry.py:101-144` | `encode_labels` 的 `tstar` 参数；只被标签构建器调用，规划路径（`T1S/v2_plan_core.py`）只调用 `project`、`channels`、`decode` |

**允许的 GT 入口（都在规划进程之外）：**

| 入口 | 用途 | 代码 |
|---|---|---|
| 模拟器 mesh + intersector | 渲染真实深度、合法性 | `X3B/m_t6_sim.py:51-56`；`X3B/m_magician_replay.py:96` |
| GT 点 | 官方覆盖 | `X3B/m_t6_sim.py:62-64,99` |
| 标签 t\* | 只有 magician 环境的标签进程，并检查场景属于 train | `T1S/t11_labels.py:49` |
| `ogr`、`cg` 策略 | 只影响训练轨迹 | `T2S/t21_traj.py:9-11` |
| 离线 oracle | Experiment E / F 的离线分析 | `EP/scripts/e_oracle.py` |

### 14.6 关键代码索引

| 功能 | 路径:行号 |
|---|---|
| 配置切换 T0 / T1 | `V3/trainer.py:105-108` |
| VAE 编码 | `V3/vae.py:35-45` |
| 重参数化 | `V3/vae.py:70-72` |
| KL | `V3/vae.py:75-81` |
| 射线编码 | `V3/model.py:27-39` |
| 条件拼接 | `V3/model.py:83-87` |
| Scene memory | `V3/cross_attention.py:29-73` |
| Query PE | `V3/cross_attention.py:76-81` |
| Cross-Attention | `V3/cross_attention.py:84-112` |
| U-Net 插入点 | `V3/flow_unet.py:31-35` |
| FM | `V3/losses.py:18-27` |
| 重建 | `V3/losses.py:30-53` |
| β | `V3/losses.py:67-71` |
| 总损失 | `V3/trainer.py:257` |
| EMA | `V3/trainer.py:285-289` |
| 选模 | `V3/trainer.py:81-87`；`SH/select_final.py:18` |
| 采样 | `V3/model.py:103-115`；`V3/predictor.py:54-71` |
| 加载 EMA | `V3/predictor.py:74-84` |
| P1 融合 | `X3B/m_p1.py:61-155` |
| D100 / B2 | `T3S/p1_full.py:24-96` |
| 4× 聚合 | `V3/partial_tsdf.py:51-81` |
| 投影 / 标签 / 解码 | `FV/geometry.py:85,101,194` |
| 射线 | `FV/rays.py:58-81` |
| H0 分数 | `FV/scoring.py:28-41` |
| value_cov | `HP/scripts/h_policy.py:74-102` |
| D1 lookahead | `DP/scripts/d_policy.py:45-109` |
| 规划循环 | `T1S/v2_planner.py:173-229` |
| 选择 | `X3B/m_score.py:129-135`；`X3B/m_common.py:59-69` |
| 白名单 | `X3B/m_common.py:166-192` |
| LeakGuard | `X3B/t5_diagnostic.py:125-185` |
| 官方覆盖 | `X3B/m_t6_sim.py:79-102` |
| 单调覆盖与重放校验 | `T2S/t25_out_cov.py:57-71` |
| AUC / 汇总 / bootstrap | `TB/scripts/aggregate.py:57-71,98-140` |

### 14.7 历史报告索引（只作线索，关键数字已核对）

| 文档 | 内容 |
|---|---|
| `experiments/exp6_v2/model_diagnostics/TRAINING_COMPARISON.md` | 各模型训练条件混杂 |
| `experiments/exp6_v3/reports/V3_COMBINED_REPORT.md`、`g3.md`、`V3_DEVIATIONS.md` | T0 / T1 的 G0–G3 |
| `TB/PROTOCOL.md`、`TB/EVALUATION_AUDIT.md`、`TB/CHECKPOINT_AUDIT.md`、`TB/DATASET_AUDIT.md` | Table 1 |
| `HP/SCORING_AUDIT.md`、`HP/FROZEN_PROTOCOL.md` | H 策略 |
| `DP/FROZEN_PROTOCOL.md` | D 策略 |
| `experiments/exp6_v3/Y/PROVENANCE.md`、`Y/reports/Y_FINAL_REPORT.md` | Y 谱系 |
| `EP/FINAL_REPORT.md`、`EP/STABILITY_COMPARISON.md` | 稳定性、平台 |
| `EP/E3_dv2_closed_loop/FINAL_REPORT.md` | D-v2 |
| `experiments/cvpr_results/geometry_roi_audit/FINAL_REPORT.md` | ROI |
| `experiments/exp6_v3/multiview_coverage_study/FINAL_REPORT.md` | 多视角（其价值函数归因已被 F 更正） |
| `experiments/exp6_v3/ablation_study/experiment_F_stochastic_coverage_decision/FINAL_REPORT.md` | 决策层 |
