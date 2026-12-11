# Table 4 v5：预测列改为全部 6 个未见场景（2026-11-16 补跑）

主表：`table4_v5.tex`（label `tab:conditioning_ablation`）。汇总脚本：`fig/experiments/ablation_qualitative/scripts/table4/make_table4_v5.py`。

## 1. 新表

| 射线几何 | 隐式上下文 | Hit F1 (%) ↑ | 深度误差 (%) ↓ | AUC@20 ↑ | AUC@100 ↑ | Final ↑ |
|---|---|---|---|---|---|---|
| – | ✓ | 51.5 | 19.0 | 0.408 | 0.763 | 0.907 |
| ✓ | – | 68.6 | 12.7 | 0.430 | 0.780 | 0.913 |
| **✓** | **✓** | **72.0** | **12.2** | **0.440** | **0.786** | **0.927** |

- **预测两列**：6 个未见场景的 363 个固定状态，覆盖 27 条轨迹。
- **探索三列**：与 v4 相同，即 6 个未见场景，每行 30 条 episode。

## 2. 结论

- **"两者都用"（Seen2Map）在 5 列全部最好**，预测列在 6 个场景里每个场景都最好。
- **只用 latent 依然最差。** Hit F1 比只用几何低 17.1 个点（95% CI [−22.0, −12.2]，6 个场景全部更低），深度误差高 6.3 个点。
  - 差距比 v4 的 3 场景版本小：当时 F1 差 −24 个点，现在是 −17 个点。
  - 逐场景看，差距最小的是 Bridge（42.7 对 49.7），最大的是 Sestino（52.4 对 79.5）。
- **在几何上再加 latent，预测显著更好**，而且比 v4 更明显：
  - F1 +3.4 个点（CI [+2.0, +5.0]，6 个场景全部提高，27 条轨迹中 26 条提高）；
  - 准确率 +1.2 个点、Brier −0.009，均显著，6 个场景全部改善；
  - 深度误差 −0.4 个点，不显著。

逐场景 Hit F1（只用 latent / 只用几何 / 两者都用）：

| 场景 | 只用 latent | 只用几何 | 两者都用 |
|---|---|---|---|
| alhambra | 61.0 | 78.5 | 81.0 |
| barts | 65.2 | 87.3 | 90.1 |
| bridge | 42.7 | 49.7 | 56.4 |
| eiffel | 43.5 | 62.5 | 63.9 |
| neuschwanstein | 46.6 | 65.0 | 67.8 |
| sestino | 52.4 | 79.5 | 82.2 |

## 3. 补跑做了什么（配置 `fig/experiments/ablation_qualitative/configs/table4_u6_fixed_set.json`，开跑前冻结，sha c584213b…）

- **状态**：D-v2 在 Table 1 中的闭环轨迹（V3-DV2-KSV），覆盖 6 个未见场景 × 5 个官方起点，每条取 t = 0, 5, …, 95，共 600 个状态。
  - 这和 Experiment F 确认层的规则相同，只是起点从 0/2/4 扩到全部 5 个。
  - eiffel、sestino 的起点 0/2/4 直接复用 F 的 oracle 和 F 行（sha 已核对）。
- **流程**（只加了路径包装，原脚本一行未改；包装脚本在 `scripts/table4/u6/`）：
  1. oracle 24 条，用 Experiment E 的 e_oracle.py；
  2. F 行 24 条，用 Experiment F 的 f_run.py；
  3. 3 个变体的预测评估 30 条，用 Table 4 的 t4r1_fixed.py（LR1，与主表同一协议）。
- **回归测试**：conf_eiffel_s0 前 3 个状态经新包装脚本重跑。只排除墙钟计时字段后，F 行与 Experiment F 原数据、预测行与 v4 的 lr1 数据都逐位一致。新生成的 480 个状态回放后，规划器打分与闭环日志全部逐位一致（ref True）。
- **资源**：8 张 L40S（gpu114 + gpu115），16:04–17:03，所有阶段退出码均为 0。

## 4. 排除"相机在模型内部"的状态（开跑前定好的规则）

规则：

- 起点本身在模型内部的整条轨迹排除，包括 alhambra s2、neuschwanstein s2、neuschwanstein s4；
- 第 0..t+1 步任一视角的背面占比 ≥ 0.05，就排除状态 t。

| 场景 | 有效状态 / 全部 |
|---|---|
| alhambra | 80/100 |
| barts | 59/100 |
| bridge | 82/100 |
| eiffel | 75/100 |
| neuschwanstein | 60/100 |
| sestino | 35/100 |

- 合计 391/600 个有效。其中三个变体的 F1 和深度误差都有定义的是 363 个，表中用的就是这 363 个。
- D-v2 的轨迹在 barts（s0 第 6 步、s1 第 12 步）和 sestino 上会穿进模型内部，所以这两个场景排除得多。
- **敏感性分析（不排除，549 个状态）**：结论相同。

  | 变体 | Hit F1 (%) | 深度误差 (%) |
  |---|---|---|
  | 只用 latent | 52.9 | 26.6 |
  | 只用几何 | 71.5 | 18.4 |
  | 两者都用 | 74.4 | 17.5 |

  两者都用相对只用几何：F1 +2.9，显著。

## 5. 与 v4 的差别

- 预测列从 3 个场景（192 个状态，状态来源混合）改为 6 个场景（363 个状态，同一规则）。
- 探索列不变。
- v4 的 Unseen-Dev-3 数字仍保留在 `table4_v4*` 中。
- 只补跑了 aligned 协议。`table4_v4_r10.tex`（deployed 协议）的预测列仍是 3 个场景，没有更新。

## 6. 文件

| 文件 | 内容 |
|---|---|
| `table4_v5.tex`、`table4_v5.{png,pdf}`、`table4_v5.csv` | 主表 |
| `table4_v5_metric_panel.csv` | 全部 23 个预测指标，分 valid 与 all 两种口径 |
| `table4_v5_effects.csv` | 配对差值；预测按场景（主）和按轨迹（次）做 bootstrap，探索按场景 |
| `table4_v5_states.csv` | 每个状态的背面占比和是否有效 |
| `table4_v5_checks.csv` | 4 项校验，全部 PASS |

原始数据：`work_dirs/cvpr_results/exp9_ablation_qualitative/table4/fixed_u6/`（oracle、F 行、背面检查、日志、回归结果），以及 `.../table4/fixed/states/u6_lr1/`。
