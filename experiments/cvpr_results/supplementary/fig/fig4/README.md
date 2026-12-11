# 补充材料 Fig. 4：假设数 K 与规划器（2026-11-21）

`make_fig4_k.py`（seen2scene env，CPU）→ `fig4_v1.{png,pdf}`（AUC@100）、`fig4_v1_auc20.{png,pdf}`（AUC@20）、`fig4_values.csv`。格式同 Fig. S3：逐 episode 散点，对角线以上表示纵轴方法更好。

- **数据：** 主文 Table 3 v4 / Fig. 5 的闭环记录（`work_dirs/cvpr_results/table1/episodes/V3-T0-K{1,2,4,8}D{1,2}`，CDGR K = 4 = V3-T0-D1 = Seen2Map），使用官方覆盖率。没有任何重跑。
- **范围：** Unseen-6 × 5 个官方起点，共 30 个 episode，与 Table 3 v4 一致。K = 1 / 2 的其他噪声图重复只在这 6 个场景上完整。
- **噪声图：** K = 1 跑了 4 张噪声图，K = 2 跑了 2 组；一个 episode 的值取这些重复的平均（Table 3 的约定）。
- **第一行：** 每个 K（1 / 2 / 4 / 8）下，CDGR（纵轴）对 One-Step（横轴）。
- **第二行：** CDGR 下 K = 1 / 2 / 8（纵轴）对 K = 4（横轴）。最后一格是均值随 K 的变化：橙色实线为 CDGR，虚线为 One-Step；细线为 6 个场景各自的 CDGR 曲线。
- **样式：** 点按场景着色，空心表示起点在网格内部。
- **核对：** 两种规划器、4 个 K 的 AUC@20 / AUC@100 / Final 均值与 Table 3 v4 一致到 4 位小数（断言）。

## 结论（AUC@100）

- **CDGR 在每个 K 下都优于 One-Step：**

  | K | 均值提升 | CDGR 更好的 episode |
  |---|---|---|
  | 1 | +0.030 | 23 / 30 |
  | 2 | +0.025 | 23 / 30 |
  | 4 | +0.027 | 22 / 30 |
  | 8 | +0.022 | 18 / 30 |

- **K 几乎不影响结果：** CDGR 下 K = 1 / 2 / 8 相对 K = 4 的均值差为 −0.005 / −0.001 / −0.003，点基本落在对角线上。

## v2（用户 2026-11-21：改用主文结果目录中 Fig. 5 的样式，当前版本）

`make_fig4_v2.py` → `fig4_v2.{png,pdf}`、`fig4_v2.csv`、`fig4_v2_caption.txt`。

**来源**：`cvpr_results/fig/fig5`（精度–延迟图）**没有进最终正文**，这里换到正文的消融范围（Unseen-6，对应正文 Table 4）。

### 坐标

- **纵轴**：三格分别是 AUC@20、AUC@100、Final，即 Table 4 的三列。
  - 数值取自 `fig/table3/table3_hypothesis_planning_v4.csv`，每格 30 条 episode，K = 1 / 2 按噪声图取平均，95 % 场景 bootstrap CI。
  - MAGICIAN 取 Table 1 的 Unseen-6 行（0.300 / 0.686 / 0.901，断言）。
- **横轴**：每步决策延迟的中位数，横条为 IQR。
  - 数据是主文 Fig. 5 的同一批独占 L40S 重放（EXP9；MAGICIAN = EXP8-R2 set Q），只取 6 个未见场景：起点 0，t = 10..99，每个配置 540 个决策。
  - 加载器和定义直接 import `make_fig5.py`。

### 线型

- **实线**：Joint-Coverage Replanning (CDGR)；
- **虚线**：One-Step；
- **黑圈**：完整模型（K = 4）。

### 结论

**每个 K 下 CDGR 都在 One-Step 上方**；K = 1 的 CDGR 已经优于 K = 8 的 One-Step。

**加大 K 主要增加延迟**：

| 规划器 | K = 1 | K = 2 | K = 4 | K = 8 |
|---|---|---|---|---|
| CDGR | 1.31 s | 1.86 s | 3.34 s | 6.14 s |
| One-Step | 0.51 s | 0.56 s | 0.81 s | 1.39 s |

MAGICIAN 为 5.64 s，与正文 Table 2 的 Plan 列一致。

v1（逐 episode 散点）保留作备用。

## v3（用户 2026-11-21，当前版本）

`make_fig4_v3.py` → `fig4_v3.{png,pdf}`，数据和数字与 v2 完全相同，只改了样式：
- **图例**：往上挪，紧贴三格图；
- **MAGICIAN**：去掉 "(beam)"；
- **完整模型（K = 4，两步规划）**：改用大的纯橙色五角星（无边框），替代原来的黑圈，图例写作 "Seen2Map (full model, K = 4)"。

## v4（用户 2026-11-23，一致性审计，当前版本）

**问题**：v2 / v3 里完整模型（K = 4 + Joint-Coverage Replanning）的延迟是 3.34 s，正文 Table 2 的 Plan 是 3.37 s。

**原因**：两边定义完全相同，都是同样 6 条起点 0 轨迹、t = 10..99、decision_s − p1_s、中位数、独占 L40S。区别只在于用的是两次不同的计时：
- 正文 Table 2 用 EXP8-R2 set P（3.371 s）；
- v2 / v3 沿用 EXP9 的复测（3.343 s，另一场次 / 节点，逐场景都快约 0.8 %）。

**数据核对**：
- 精度（y 轴）没有问题：与 Table 3 v4 csv、论文 PDF 的 Table 4 逐位一致，MAGICIAN / Seen2Map 与正文 Table 1 一致。
- MAGICIAN 延迟一直是 R2 set Q（5.64 s），与 Table 2 一致。

**修正**：`make_fig4_v4.py` → `fig4_v4.*`。
- 完整模型改用 R2 set P，脚本断言它和 MAGICIAN 的延迟都等于 `fig/table2/table2_v3.csv`。
- 其余 7 个配置只有 EXP9 计时，保留不变。
- 图注写明："Seen2Map (K = 4) and MAGICIAN use the timing of Table 2"。

**全面排查**：补充材料其他用到计时的地方（Table S8 的 All-14 3.26 / 5.98 s、Fig. S5 / S9、A2）都来自 R2 / A2，没有用 EXP9；只有 Fig. 4 用了。
