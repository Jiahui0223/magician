# 论文用数据定义与路径（Table 2 / Fig. 3 / Fig. 4 / Fig. 6 / Table 3）

整理于 2026-11-12。每条定义都核对过生成脚本或报告原文。路径都相对仓库根目录 `/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/`。

## 1. Table 2（EXP8-R2，计算效率，Macarons++ 室外 All-14）

**文件**

| 内容 | 路径 |
|---|---|
| 测量协议（写于汇总结果之前） | `experiments/cvpr_results/fig/experiments/efficiency/exp8_r2/reports/BENCHMARK_PROTOCOL.md` |
| 历史计时审计 | `experiments/cvpr_results/fig/experiments/efficiency/exp8_r2/reports/HISTORICAL_RUNTIME_AUDIT.md` |
| MAGICIAN "25×" 说法审计 | `experiments/cvpr_results/fig/experiments/efficiency/exp8_r2/reports/MAGICIAN_25X_AUDIT.md` |
| 状态板 | `experiments/cvpr_results/fig/experiments/efficiency/exp8_r2/STATUS.md` |
| 全部分析表 | `experiments/cvpr_results/fig/experiments/efficiency/exp8_r2/tables/`（`D_latency_by_run.csv`、`D_paired_same_state.json`、`C_micro_*.csv`、`H_*_components.csv`、`E_cov_*.csv`、`F_time_to_target_*.csv`） |
| 表格本身 | `experiments/cvpr_results/fig/table2/`（`table2_v2.*` 为紧凑版，`table2.*` 为详细版，`README.md` 为口径与局限） |

**统计口径**

- **1,260 decisions**
  - 来源：14 个场景 × 起点 0 × t = 10..99（每条 90 步）。
  - 两种规划器在完全相同的 1,260 个状态上计时：
    - 集合 P：RAYSCOUT 重放自己的 14 条轨迹（K4D2）；
    - 集合 Q：MAGICIAN 重放同样 14 条 RAYSCOUT 轨迹。
  - t < 10 不计入：用于预热，与 EXP8 相同。
  - 每条轨迹的决策数相同，所以合并后的中位数 / P95 本身就是场景等权。
- **12 states**（只用于单视角两列）
  - 4 个场景（dunnottar、redeemer、alhambra、barts，按冻结场景顺序每隔 4 个取 1 个，起点 0）× 3 步（15 / 45 / 85，即早 / 中 / 晚）。
  - 两种方法用同一批状态：都在 RAYSCOUT 轨迹上，于该步真实决策之后再计时，不改变决策。
- **Views**（每步候选视角数，1,260 个决策的均值）
  - MAGICIAN 698：beam 10 × 10 搜索中实际扩展（渲染）的候选次数（规划器日志字段 `expanded`）。均值 698.1，中位数 771.5。
  - Ours 38（37.6）：第一层合法候选数 `n_legal`（均值 6.9）加上 CDGR 第二层预测视角数 `l2_predicted_views`。每个视角含 K = 4 个样本，所以生成的深度假设数约为 4 × 37.6。

**计时边界**

所有计时都在独占的 NVIDIA L40S 上进行，同一时刻只运行一个规划器进程。

| 指标 | RAYSCOUT | MAGICIAN |
|---|---|---|
| **Plan**（决策延迟） | `decision_s − p1_s`：从地图更新完成到选出动作。包括 GeoAnchor 编码（每 10 步一次，已摊销）、第一层候选与射线 / 显式几何、潜变量采样、RayForge 10 步 Euler（K = 4）、深度解码、`value_cov` 打分、CDGR 第二层预测与两视角并集、选择 | `occ_s + novelty_s + beam_s`：SCONE 占用场与 Imagined Gaussians（约 1.96 s）+ 历史视角 novelty（约 0.27 s）+ beam 10 × 10 搜索（约 3.60 s） |
| **Cycle**（在线计算周期） | `decision_s`：P1 地图更新 + 表示更新 + 预测 + 规划 + 选择；还包括读取服务记录 npz，对我们不利 | `decision_s`：observe + plan |

两项都不包括：仿真渲染、GT 覆盖评价、运动、日志与绘图、模型加载。表中取 1,260 个决策的中位数：Plan 为 5.98 s / 3.26 s，Cycle 为 6.21 s / 3.64 s。

**单视角两列**的测量方式：batch size 1，10 次预热 + 100 次计时，每次调用前后 `torch.cuda.synchronize()`；先取每个状态的中位数，再取 12 个状态的中位数。

| 指标 | RAYSCOUT | MAGICIAN |
|---|---|---|
| **Gain only** | 15.8 ms（K = 4；K = 1 为 4.0 ms）：已解码深度 → 点 → 规划域掩码 → KD-tree novelty 查询（eps 1.0）→ 体素去重（cell 1.0）→ 加权归约，即冻结的 `h_policy.value_cov` | 2.2 ms：gs 相机预先建好，只含 Gaussian 渲染 + 官方增益归约（`gain_only_prebuilt`，与论文的最窄口径对应） |
| **Prediction + gain** | 134.6 ms（K = 4；K = 1 为 119.5 ms）：单候选的射线与显式几何 + 潜变量采样 / Ray Encoder + Rectified Flow 10 步 + 深度解码 + 覆盖打分 | 5.0 ms：一次完整的 beam 候选扩展（相机构建 + 渲染 + 可见性测试 + novelty 更新，`candidate_full`） |

注意：两种方法的"增益算子"定义不同，只能各自报告单候选延迟，不能当成同一算子比较。

## 2. Fig. 3（覆盖率曲线与阴影）

| 文件 | 内容 |
|---|---|
| `experiments/cvpr_results/fig/fig3/fig3_v2_excel_data.csv` | 最新的室外版（V1 版式 + 置信带）：step 0..100，4 种方法（Ours、MAGICIAN、MACARONS、Random Walk）的 Coverage 和 AUC，每项给出均值与 CI95 上下限 |
| `experiments/cvpr_results/fig/fig3/fig3_dual_data.csv` | 双面板版：(a) 室外 Macarons++ 4 种方法，n_units = 14 个场景，step 0..100；(b) 室内 MP3D 3 种方法，n_units = 22 个楼层，step 0..150。长表格式，列为 panel, method, n_units, step, mean, ci95_lo, ci95_hi；只有 coverage |
| `experiments/cvpr_results/fig/fig3/fig3_data.csv` | 室外完整数据（method_id、mean_coverage、cov CI、AUC@step、AUC CI） |
| 脚本 | `experiments/cvpr_results/fig/scripts/make_fig3_v2.py`、`experiments/cvpr_results/fig/fig3/make_fig3_dual.py` |

**阴影 = 95% bootstrap 置信区间（百分位法），不是 SD，也不是 SE。**

- **重采样单位**：室外是场景（14 个，每个场景先对 5 个官方起点取平均）；室内是楼层（22 个，每层先对 2 个起点取平均）。
- **抽样方式**：有放回重采样 10,000 次，seed 0；在每一步取场景等权均值的 2.5% 和 97.5% 分位数。方法之间不配对。
- **指标定义**：
  - 室外覆盖率 = MAGICIAN 官方覆盖；室内 = C_obs。
  - AUC@T = trapz(C[0..T], dx = 1) / T，并约定 AUC@0 = C[0]。

## 3. Fig. 4（多假设）的 Disagreement

脚本：`experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/fig4/fig4_select.py`（统计量）、`fig4_v4_final3.py`（分歧面板）。

**统计量：命中计数**，即逐射线统计 K = 4 个样本中有几个命中表面。不是方差，也不是熵。

- `hit_k(r) = isfinite(t_dec[k, r])`：第 k 个样本解码出的第一个命中点落在传感器量程内（70 运行单位；室外为场景单位，室内 70 单位 = 10 m）。
- `flip(r) = any_k hit_k(r) and not all_k hit_k(r)`：4 个样本对"有没有表面"意见不一。
- 分歧比例 = 未知射线（`cls == 0`）中 flip 的比例，统计范围是执行视角的 64 × 114 打分射线。
- 分歧面板：未知射线上命中数为 1 / 2 / 3 的射线着色；0 或 4 个命中（4 个一致）为浅灰；已知射线为白色。着色比例恰好等于分歧比例。

**无效射线的处理**

- 假设没有命中（非有限值或超出量程）：记为"未命中"，参与统计，不剔除；面板上画灰色。
- 已知射线（地图已观测到）：不参与统计。在所有状态上，4 个样本在已知射线上逐位相同（`known_identical_share = 1.0`）。
- GT 深度不参与分歧统计。GT 只用于选例的合格条件：未知射线上的 GT 命中至少 50% 落在场景 ROI 盒内，且未知射线占比 ≥ 0.20。

**这个统计量的局限：只统计"有没有表面"，不统计"4 个都命中但深度不同"。** 后者在下面 3 个案例里并不为 0。下表是 4 个样本都命中的未知射线上，max − min 深度的分布（运行单位；室内 1 单位 = 1/7 m）：

| 案例 | 4 个都命中的未知射线占比 | 深度极差中位数 | 深度极差 P90 |
|---|---|---|---|
| Bannerman s3 t0 | 67% | 0 | 7.3 |
| Colosseum s3 t0 | 39% | 8.9 | 22.5 |
| QUCT L1 S34 t40 | 67% | 5.1（≈ 0.73 m） | 13.2（≈ 1.9 m） |

全池中位数：户外 69 个合格状态，flip 中位数为未知射线的 4.4%（整幅视图的 2.3%）；室内 41 个合格状态，为 7.0%（整幅的 4.8%）。

**候选 RGB 只作视觉参考**

- 它是用带纹理网格从执行视角的位姿渲染的，相机与传感器相同（fov 60，256 × 456），与 GT 深度逐像素对齐（同一渲染的深度与服务记录逐位相等）。
- 它不是模型输入：模型只用深度观测构建的地图。它也不参与任何统计或选例。
- 当前视角 RGB 同理。
- 橙色着色只标出未知射线，是从 `cls` 掩码放大 4 倍得到的。

## 4. Fig. 6（第 20 步观测到的表面）

**几何来源**：GT 带纹理网格（Macarons++ OBJ × 10 / MP3D 网格）。既不是观测点云，也不是重建或预测结果。

**怎样决定画出哪些面**

1. 对每个 GT 表面点，用评价器的同一规则计算"0–20 步是否被观测到"（逐点掩码）。依据是服务记录中的真实深度观测点，即每步 10% 采样射线的 `sample_points`。
   - 室外：未封顶的 mono 规则。GT 点 1.0 运行单位内有任一观测点即算观测到，覆盖率 = |observed| / n_gt / visibility_ratio，与存储的 `coverage_mono[20]` 逐位相等。
   - 室内：`mp3d_sim.Coverage` 的 C_obs 规则（30 万个 GT 点），与存储的 Cov@20 逐位相等。
2. 再把掩码迁移到渲染出的网格表面：一个表面点画出，当且仅当它最近的 GT 点被观测到，且两者距离 ≤ τ = 2·eps（室外 2.0 单位，室内 1.09 单位）。两种方法用同一规则。
3. 第 1 行画完整 GT 网格；第 2、3 行只画各方法观测到的部分，用真实纹理着色。

**配对方式**：同一场景、同一起点（同一初始位姿、同一 C[0]）、同一步数（t = 0..20），每列三行用同一个正交相机。MAGICIAN 为 MAG-B 闭环记录，Ours 为 V3-T0 + D1 闭环记录。

| 列 | 场景 / 起点 | 划分 | Cov@20（MAGICIAN / Ours） |
|---|---|---|---|
| 户外 | pisa、colosseum、redeemer，均为起点 0；候选 bridge、neuschwanstein 也是起点 0 | Macarons++ | 0.61 / 0.68、0.60 / 0.63、0.56 / 0.75；bridge 0.67 / 0.77、neuschwanstein 0.39 / 0.49 |
| 室内 | oLBMNvg9in8_L2 起点 50、TbHJrupSAjP_L2 起点 2 | HO（完全留出） | 0.26 / 0.29、0.16 / 0.19 |
| 室内候选 | 8194nk5LbLH_L0 起点 19 / 0、pLe4wQe7qrG_L0 起点 19 / 21 等 | VALSEL（训练时用于验证监控） | `fig6/fig6_v3_sources/indoor_candidates/indoor_candidates.csv` |

**口径差异（户外）**：图下的 Cov@20 数字是官方覆盖（每格封顶，例如 redeemer 为 0.559 / 0.748）。画面用的是逐点 mono 掩码，例如 redeemer 为 0.567 / 0.762。二者略有差别，因为官方覆盖的逐点封顶掩码需要 GPU 重放才能得到。室内画面掩码与数字完全一致（C_obs）。

**文件**：
- 每个面板的来源与校验：`experiments/cvpr_results/fig/fig6/fig6_v3_sources/composite_draft/case_manifest.csv`，包括 `mask_source`、`mask_equality_check`、`transfer_rule`、`camera`、网格 sha。
- 掩码数组：`work_dirs/cvpr_results/exp9_ablation_qualitative/fig6_v3/*.npz`。

## 5. Table 3（K × 规划方式）的配对置信区间

| 文件（`experiments/cvpr_results/fig/table3/`） | 内容 |
|---|---|
| `CDGR_effect_by_K.csv` | 每个 K 的 CDGR − One-Step，指标为 AUC@20 / 50 / 100、Cov@20、Final。含均值差、95% CI、是否排除 0、场景胜负数（共 14）和 episode 胜负数（共 70） |
| `K_effect_by_planner.csv` | 每种规划方式内 K − 4（K = 1 / 2 / 8），列与上同 |
| `table3_per_scene.csv` | 8 个配置 × 14 个场景的逐场景均值 |
| `table3_k1_noise_replicates.csv`、`k1_noise_pairing.csv` | K = 1 的 4 张噪声图重复，用作噪声敏感度参照 |
| `table3_hypothesis_planning.{csv,tex,pdf,png}` | 主表 |
| `table3_checks.csv`、`table3_manifest.csv` | 完整性核对与 episode 清单 |

**CI 计算方式**：先按场景配对（同一场景、同样 5 个起点，先在场景内取平均再相减），然后对 14 个场景做 bootstrap（10,000 次，seed 0，百分位 95%）。

报告：`experiments/cvpr_results/fig/experiments/ablation_qualitative/reports/03_TABLE3_RESULTS.md`。
