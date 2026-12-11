# B3：St. Sofia（Macarons++ 第 15 个场景，协议 v1.1）：最终报告（2026-11-19）

## 1. 做了什么
- **场景：** St. Sofia（`sofia_church`）是 MAGICIAN 论文 15 个场景平均里有、而冻结的 M 协议跑不起来的那个。它是教堂内部场景，和 barts、sestino 同属室内；没有任何方法用它训练过。
- **方法：** 在 St. Sofia 的 5 个官方起点上跑 Table 1 的 6 种方法：Random、SCONE、MACARONS、FisherRF-full（f1c4）、MAGICIAN（MAG-B）、Seen2Map（V3-T0 + D1）。另外补跑 A1 的 rep 1 / 2 和 A3 的 D-v2，共 45 条。
- **结果用途：** 只进补充材料（All-15、Unseen-7）。主文仍是 Unseen-6 / All-14，不论 St. Sofia 的结果如何（预先定好）。

## 2. 协议 v1.1：冻结文件一个都不改
所有进程都通过 `scripts/b3_launch.py` 启动，用进程内钩子实现补丁。

| 项 | 内容 | 校验 |
|---|---|---|
| 1 模拟器 | MAGICIAN `load_scene` 的多纹理分支跳过多出来的 `torch.tensor()`；≤ 1 张纹理时直接调用原函数 | 14 个场景经启动器加载，网格 / 纹理哈希与直接加载**逐位相同**；St. Sofia 只有经启动器才能加载（108,572 面） |
| 2 规划几何 | 新增 `em2_windows_v1_1.json`，只放 St. Sofia：k_M 6.4304、网格 [656, 443, 256]、6 个窗口 | 按冻结规则重算的 14 项与冻结表**完全相等** |
| 3 Z0 | 规则推出 15.984，规划器启动时自动算出 | – |
| 4 MAGICIAN | 在同一模拟器里重跑 MAG-B | – |
| 5 位姿表（19:52 发现，第 5 项） | H / D 规划器需要 `pose_tables/<scene>.npz`。用 `exp6_v3/H/scripts/build_pose_tables.py` 的 `main()` 原样生成，只把输出改到 `protocol_v1_1/pose_tables/`；启动器只在冻结目录里没有该场景时改读 v1.1 目录 | 重建 barts / pantheon / sestino 三张表，与冻结表**逐位相同**；St. Sofia 的表 8640 个位姿，与 384 条 MAG-B 服务记录（2938 行）比对 **0 处不一致** |

**整条回归：** barts s0 的 D1 episode 经启动器重跑，与 Table 1 **逐位一致**（`V3-T0-D1-B3REG`）。

## 3. 结果

**St. Sofia（5 个起点的平均）：**

| 方法 | AUC@20 | AUC@100 | Final |
|---|---|---|---|
| Random Walk | 0.312 | 0.615 | 0.774 |
| SCONE | **0.549** | 0.814 | 0.947 |
| MACARONS | 0.466 | 0.790 | 0.936 |
| FisherRF (Full) | 0.273 | 0.614 | 0.858 |
| MAGICIAN | 0.433 | 0.742 | 0.888 |
| **Seen2Map (Ours)** | 0.513 | **0.854** | **0.995** |
| Ours rep 1 / rep 2 | 0.529 / 0.548 | 0.861 / 0.837 | 0.993 / 0.938 |
| Ours + D-v2 | 0.512 | 0.854 | 0.998 |

- **Ours vs MAGICIAN 逐起点：** AUC@100 5 / 5 胜，Final 5 / 5 胜，AUC@20 4 / 5 胜。唯一输的是 s2：0.618 vs 0.623。
- **SCONE：** 在 St. Sofia 上 AUC@20 最高（0.549，Ours 是 0.513），AUC@100 和 Final 低于 Ours。这个结果要如实写进补充材料。

**分组（Ours − MAGICIAN，场景配对 bootstrap 95% CI；场景胜 / 负）：**

| 组 | AUC@20 | AUC@100 | Final |
|---|---|---|---|
| Unseen-6（主文） | +0.132 [+0.093, +0.166] 6/0 | +0.097 [+0.056, +0.160] 6/0 | +0.029 [−0.001, +0.068] 4/2 |
| **Unseen-7**（+ St. Sofia） | +0.125 [+0.089, +0.158] 7/0 | +0.099 [+0.061, +0.153] 7/0 | +0.041 [+0.008, +0.079] 5/2 |
| All-14 | +0.113 [+0.073, +0.154] 13/1 | +0.053 [+0.019, +0.091] 12/2 | +0.004 [−0.027, +0.032] 6/8 |
| **All-15** | +0.111 [+0.074, +0.151] 14/1 | +0.057 [+0.023, +0.093] 13/2 | +0.011 [−0.020, +0.040] 7/8 |

- **组均值（Ours）：** All-15 为 0.427 / 0.770 / 0.916，Unseen-7 为 0.444 / 0.793 / 0.940。
- **Final：** 加入 St. Sofia 后，Unseen-7 的 Final 差异变得显著。但按预先规定，主文仍是 Unseen-6，Final 仍写"不显著"。Unseen-7 只放补充材料。

**与 MAGICIAN 论文的 15 场景平均对照（论文报告值 → 我们在 All-15 上的重新评测）：**

| 方法 | AUC | Final |
|---|---|---|
| MAGICIAN | 0.721 → 0.713 | 0.919 → 0.905 |
| SCONE | 0.534 → 0.539 | 0.670 → 0.650 |
| MACARONS | 0.647 → 0.669 | 0.819 → 0.818 |
| Random Walk | 0.241 → 0.370 | 0.324 → 0.534 |
| FisherRF | 0.546 → 0.384 | 0.786 → 0.564 |

- **MAGICIAN：** 差 −0.008 / −0.014，与 14 场景上已知的 −0.010 / −0.015 一致，原因仍未解决（论文用渲染的 GT）。
- **Random Walk、FisherRF：** 差距在 14 场景上已经知道。我们的 Random 是在合法动作上随机走；FisherRF 未能复现。

## 4. 起点检查（背面比例，同 `fig/scripts/audit_start_backface.py`，阈值 0.05）
- **s0：** t = 0 时背面占比 0.314，相机部分在网格内，类似 bannerman s1 的 0.34。第 10 步已离开（0.000）。按规则数字照常计入，**不用于画图**。
- **s3：** 第 20 步出现 0.199，是途中贴墙，第 50 步为 0，不是起点问题。
- 其余起点都 < 0.001。
- 结果在 `results/sofia_start_backface.csv`。

## 5. 运行过程中的问题
- **19:52：** St. Sofia 上 Ours 的 20 条在规划器启动时因为缺位姿表全部退出。补上第 5 项（见 §2）后，20:00 起重跑。这 20 次失败已归档到 `cl/failed_posetable_20261119/`，不计入重试。
- **20:28：** 45 / 45 完成，没有放弃的任务。线程、显存方面的处理见 `../STATUS.md`。

## 6. 文件
- **规范记录：** `work_dirs/cvpr_results/supplementary/episodes/<MODEL>/sofia_church_s<k>.json`（9 个模型 × 5）。
- **回归记录：** `episodes/V3-T0-D1-B3REG/barts_s0.json`。
- **协议 v1.1 资产：** `work_dirs/cvpr_results/supplementary/b3_sofia/protocol_v1_1/`（em2、位姿表及其核对）、`b3_sofia/regression/`（加载哈希）。
- **结果表：** `results/b3_sofia_per_start.csv`、`b3_sofia_scene.csv`、`b3_groups.csv`、`b3_vs_paper15.csv`、`sofia_start_backface.csv`（脚本 `scripts/analyze_b3.py`）。

## 7. 下一步
- 补充材料：Fig. S1 雷达图出 15 个场景的终稿；Table S1 / S2 / S5 / S6 加 All-15、Unseen-7 和 St. Sofia。
- A1 / A3 的 St. Sofia 结果并入对应的表。
