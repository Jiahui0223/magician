# Table 4 v4：射线条件消融，只用未见场景，换成易读指标（2026-11-16）

脚本：`fig/experiments/ablation_qualitative/scripts/table4/make_table4_v4.py`（seen2scene env，CPU）。

- **没有新跑任何实验**，全部来自 Table 4 V3 已有的闭环 episode 和固定状态记录。
- V1–V3 的文件都没有改动。

## 1. 结论

在 6 个从未训练过的场景上，"两者都用"（= Seen2Map）在全部 5 列都是最好的。

| 射线几何 | 隐式上下文 | Hit F1 (%) ↑ | 深度误差 (%) ↓ | AUC@20 ↑ | AUC@100 ↑ | Final ↑ |
|---|---|---|---|---|---|---|
| – | ✓ | 51.2 | 25.0 | 0.408 | 0.763 | 0.907 |
| ✓ | – | 75.4 | 15.9 | 0.430 | 0.780 | 0.913 |
| **✓** | **✓** | **77.5** | **15.4** | **0.440** | **0.786** | **0.927** |

- **去掉射线几何，影响很大。**
  - 预测：Hit F1 从 77.5 降到 51.2，深度误差从 15.4% 升到 25.0%。16 条轨迹全部变差。
  - 闭环：AUC@100 −0.023，Final −0.020。6 个场景全部变差，95% CI 不含 0。
- **去掉隐式上下文，影响较小但一致。**
  - Final −0.013（6 个场景中 5 个变差，CI 不含 0）。
  - Hit F1 −2.1 个点（CI 不含 0）。
  - AUC@20 −0.010、AUC@100 −0.006，CI 含 0，不能算显著差异。
  - 深度误差 +0.5 个点，CI 含 0。

## 2. 你贴的表是旧版（V2），数字需要更新

| 你贴的行 | 来源 |
|---|---|
| Latent：12.61 / 0.327 / 0.737 | V2 "Latent only"，隐式特征每 10 步才重新编码一次 |
| Explicit：6.14 / 0.228 / 0.757 | V2 "Explicit only" |
| Full：5.95 / 0.225 / 0.763 | V2 Full = Table 1 主模型（隐式每 10 步重编码） |

11-14 的 V3 发现：在 V2 里，Latent only 看到的地图最多比 Explicit 旧 9 步，"隐式 −0.027"的差距有很大一部分来自这种信息新鲜度不对等。

V3 把两类特征都改成每步重算（aligned）。这时 All-14 上 Latent only ≈ Explicit only。v4 沿用 V3 的 aligned 定义作为主表，也就是你说的"以这个定义为基准"。

## 3. 改了什么

### 3.1 场景

| 部分 | 场景 | 样本 |
|---|---|---|
| 闭环（AUC、Final） | **Unseen-6**：alhambra、neuschwanstein、eiffel、bridge、barts、sestino，与 Table 1 v4 相同 | 每行 30 条 episode |
| 预测（固定状态） | eiffel、barts、sestino，即 Unseen-6 中有固定状态记录的 3 个 | 192 个状态，16 条轨迹，每行用同一批状态 |

固定状态只在 Dev-5 上录过，Test-3（alhambra、neuschwanstein、bridge）没有。

- 如果预测列也想覆盖全部 6 个场景，需要在 Test-3 上补录固定状态，这需要用 GPU 新跑。没有你批准不会做。
- 211 个状态中有 19 个，某个变体的 F1 或深度误差无定义（例如某个变体在未知射线上没有任何命中）。表里只用三行都有定义的 192 个状态。

### 3.2 指标

| 新指标 | 定义 | 替换掉的旧指标 |
|---|---|---|
| **Hit F1 (%)** | 4 个生成样本在未知射线上"有没有表面"的 F1：每个状态把候选视角和样本合并计算，再对状态取平均 | fair-ES（单位是弧长体素，难解释） |
| **Depth err. (%)** | 样本和 GT 都命中时的相对深度误差 \|ẑ − z\| / z | fair-ES |
| AUC@20 / AUC@100 / **Final** | 闭环覆盖率，Final = Cov@100，与 Table 1 一致 | Regret（百分点的 one-step 遗憾，难解释） |

去掉 Regret / Top-1 的原因：它们难解释。在固定状态的一步决策上，"两者都用"和"只用几何"之间也没有可分辨的差异，二者的统计都列在 `table4_v4_long.csv` 里：

| 指标 | 只用几何 | 两者都用 | 差（几何 − 两者） |
|---|---|---|---|
| Regret（pp） | 0.227 | 0.218 | +0.009 [−0.039, +0.054]，不显著 |
| Top-1 | 0.578 | 0.564 | +0.014 [−0.030, +0.056]，不显著 |

决策质量以闭环结果为准。

### 3.3 名称

| 旧名 | 新名 | 含义 |
|---|---|---|
| Explicit | **Ray geometry** | 从部分地图沿射线解析算出的 11 个通道，例如已观测表面的深度、射线上未知段的起止和段数 |
| Latent | **Latent context** | 从场景隐式体（VAE μ）沿射线采样得到的特征 |

## 4. 两个版本

| 文件 | 协议 | 说明 |
|---|---|---|
| `table4_v4.tex`（**推荐**） | aligned：两类特征每步都重算 | 公平比较两类特征本身。缺点是"两者都用"一行与 Table 1 的 Seen2Map 略有差别：0.440 / 0.786 / 0.927 对 0.432 / 0.783 / 0.930 |
| `table4_v4_r10.tex` | deployed：隐式每 10 步重编码 | 最后一行与 Table 1 v4 完全相同（脚本已断言）。缺点有两个：Latent only 受信息陈旧影响（V3 的结论）；深度误差一列"两者都用"（17.2）不如"只用几何"（15.9） |

## 5. 如实说明

- **只看 Unseen-6 时，差距比 All-14 大。** 在 All-14 上（aligned），差距都很小，除一项外 CI 都含 0：

  | 对比 | AUC@100 | Final |
  |---|---|---|
  | 只用隐式 − 两者都用 | −0.008 | −0.004 |
  | 只用几何 − 两者都用 | −0.008（CI 刚好不含 0） | −0.006 |

  Table 1 主表已改为 Unseen-6，这张表跟着改是一致的。但 All-14 的数字应放进补充材料，完整数字见 `table4_v4_long.csv` 和 `table4_v4_effects.csv`。
- 每个变体只训练了 1 个种子（40K 步，seed 0），场景只有 6 个，CI 较宽。
- Unseen-6 中的 eiffel、barts、sestino 属于 Dev-5，用于开发规划器 D1，不参与生成器训练。这一点与 Table 1 v4 的披露相同。

## 6. 建议的正文段落（英文）

> **Ray conditioning.** Table~\ref{tab:conditioning_ablation} ablates the two inputs that condition the generator on each candidate ray. *Ray geometry* consists of analytic statistics of the partial map along the ray: where the observed surface lies and which part of the ray is still unknown. *Latent context* consists of features of the learned scene latent sampled along the ray. Ray geometry is the more important input. Without it, the surface-hit F1 of the generated first hits drops from 77.5\% to 51.2\%, the relative depth error rises from 15.4\% to 25.0\%, and closed-loop coverage on the six unseen scenes decreases (AUC@100 0.763 vs.\ 0.786, final coverage 0.907 vs.\ 0.927, lower in all six scenes). Latent context adds a smaller but consistent gain on top of ray geometry. It raises hit F1 by 2.1 points and gives the highest final coverage (0.927 vs.\ 0.913, higher in five of six scenes). Its AUC gains (+0.010 at 20 steps, +0.006 at 100 steps) are within the scene-to-scene variation. Combining both inputs is best in every column.

## 7. 文件（都在 `fig/table4/` 下）

| 文件 | 内容 |
|---|---|
| `table4_v4.tex` | 主表（aligned），label 为 `tab:conditioning_ablation` |
| `table4_v4_r10.tex` | 备选（deployed） |
| `table4_v4.{png,pdf}` | 主表预览 |
| `table4_v4.csv` | 两种协议共 6 行的表中数值 |
| `table4_v4_long.csv` | 所有行 × 场景组（Unseen-6 / All-14 / Dev+Test-8；固定状态 Unseen-Dev-3 / Dev-5）× 全部指标（含 Brier、fair-ES、Regret、Top-1、AUC@50、Cov@20、Cov@50） |
| `table4_v4_effects.csv` | 配对差值和 95% bootstrap CI：闭环按场景，固定状态按轨迹聚类，10,000 次 |
| `table4_v4_checks.csv` | 4 项校验，全部 PASS：V3 数值复现、deployed 行 = Table 1 v4、Geometry only 两种协议相同、状态数 |

排版：

- 7 列，`\footnotesize`、`\tabcolsep` 3pt。按字体宽度估算约 3.22 in，能放进 CVPR 单栏（3.25 in），但比较紧。
- 集群上没有 LaTeX，没能实际编译。如果溢出，可以删掉 AUC@20 列。

## 8. 补充：为什么 All-14 / Dev+Test-8 上"只用 latent"的 Final 看起来更好（2026-11-16）

原因几乎全部来自一个场景：**Colosseum**。

| 场景 | 只用 latent 的 Final | 只用几何的 Final | 两者都用的 Final |
|---|---|---|---|
| Colosseum | 0.794 | 0.648 | 0.664 |

- Colosseum 上，latent 比几何高 0.147。
- Colosseum 是已知的"平台期"场景：走完局部后，带显式几何的变体容易被透视造成的虚假价值卡住，而且不同起点的结果呈双峰。见 EXP6 V3 Experiment E / E3。
- Colosseum 不在 Unseen-6 里，因为 MAGICIAN 在它上面训练过。

Unseen-6 中各场景（latent − 几何）：

| 场景 | Final | AUC@100 |
|---|---|---|
| alhambra | −0.029 | −0.027 |
| neuschwanstein | −0.017 | −0.001 |
| eiffel | 0.000 | −0.003 |
| bridge | +0.014 | −0.006 |
| barts | +0.001 | −0.016 |
| sestino | −0.009 | −0.051 |
| **平均** | **−0.007**（CI 含 0） | **−0.018**（6/6 更差） |

数据来源：`table4_v4_long.csv`、`cvpr_lib.scene_table`。闭环 episode 在 Unseen-6 上已经全部跑完，不需要补跑。

## 9. 全部可用指标一览（2026-11-16，用户要求）

`table4_v4_metric_panel.csv` 列出了已有记录能算出的**全部** 45 个指标，没有做筛选。脚本：`fig/experiments/ablation_qualitative/scripts/table4/table4_v4_metric_panel.py`，重跑结果逐字节一致。

- **预测**：Unseen-6 中有固定状态的 3 个场景，16 条轨迹。
- **探索**：Unseen-6，每行 30 条 episode。

### 预测（只用 latent − 只用几何）

- **质量类指标全部显著更差，16 条轨迹中 15–16 条更差。** 括号里是相对差距：
  - precision（−18%）、recall（−39%）、F1（−32%）、accuracy（−19%）；
  - Brier（+119%）、深度 MAE（+24%）、相对深度误差（+57%）；
  - 新表面 F1（−33%）、best-of-4 误差（+69%）、fair-ES（+98%）。
- **差异不显著的只有不确定性类指标：**
  - 区间覆盖 iv_cov（GT 落在 4 个样本范围内的比例）：0.621 对 0.645；
  - 离散度–误差相关 rho_spread_err：0.391 对 0.364，latent 略高。
  - 但在 iv_cov 上，"两者都用"反而显著低于"只用几何"（−0.023）。
  - 这类指标衡量的是不确定性是否校准，不是预测好坏，不宜拿来替代质量指标。
- **"两者都用"相对"只用几何"，在 9 个质量指标上显著更好**：precision、F1、accuracy、Brier、深度 MAE、新表面 precision、新表面 F1、best-of-4 误差、均值误差。这是 latent 有用的最直接证据。

### 探索（Unseen-6，只用 latent − 只用几何）

| 差异不显著 | 差异显著（latent 更差） |
|---|---|
| Final −0.007（−0.7%） | AUC@50 −0.024 |
| Cov@75 −0.005 | AUC@75 −0.022 |
| mono Final −0.003 | AUC@100 −0.018（6 个场景都更差） |
| AUC@10 / 20 / 30 | Cov@50 −0.028 |
| Cov@10 / 20 / 30 | 到达 90% 覆盖所需步数 +6.6 |
| 到达 50 / 70 / 80% 所需步数 | mono AUC@100 −0.016 |

注意：一次扫描 45 个指标，总会有一些碰巧"不显著"。论文选用哪些指标应按原则定，并把本表完整放进补充材料。
