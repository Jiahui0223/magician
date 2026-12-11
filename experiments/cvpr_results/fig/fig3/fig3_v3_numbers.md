# Fig. 3 v3 数据说明（6 个未见场景）

图：`fig3_v3.{png,pdf}`；曲线数据：`fig3_v3_excel_data.csv`；脚本：`experiments/cvpr_results/fig/scripts/make_fig3_v3.py --group unseen6`。本文数字由同一批记录计算（2026-11-14）。

## 口径

- **场景**：alhambra、neuschwanstein、eiffel、bridge、barts、sestino_museum。这 6 个场景不在我们（Train-6）和 MAGICIAN / MACARONS（8 个场景）的训练集中。
- **样本**：每个场景 5 个官方起点，每种方法 30 条 episode，每条 100 步。
- **曲线**：先对每个场景的 5 个起点取平均，再对 6 个场景等权平均。
- **AUC@T**：trapz(C[0..T]) / T。
- **置信区间**：按场景 bootstrap（10,000 次，seed 0）。只有 6 个场景，区间较宽。
- **差值**：按场景配对计算。"6/0" 表示 6 个场景里我们更高 6 个、更低 0 个。
- **需要披露**：
  - eiffel、barts、sestino_museum 属于我们的 Dev-5（D1 和 checkpoint 在 Dev-5 上选定，但这些场景没有训练数据）。
  - alhambra、neuschwanstein 是 MACARONS 的验证场景（用途未知）。
  - neuschwanstein 有官方起点位于网格内部，所有方法同样受影响。

## 1. 各方法的覆盖率与 AUC（场景等权平均）

| 方法 | C@5 | C@10 | C@20 | C@30 | C@50 | C@100（Final） | AUC@10 | AUC@20 | AUC@50 | AUC@100 [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|
| **Ours** | **0.303** | **0.469** | **0.676** | **0.779** | **0.872** | **0.930** [0.883, 0.974] | **0.278** | **0.432** | **0.652** | **0.783** [0.705, 0.859] |
| MAGICIAN | 0.177 | 0.314 | 0.518 | 0.633 | 0.758 | 0.901 [0.846, 0.954] | 0.176 | 0.300 | 0.516 | 0.686 [0.614, 0.765] |
| MACARONS | 0.246 | 0.361 | 0.489 | 0.590 | 0.669 | 0.752 [0.639, 0.863] | 0.227 | 0.331 | 0.495 | 0.604 [0.502, 0.708] |
| Random Walk | 0.110 | 0.157 | 0.252 | 0.347 | 0.430 | 0.562 [0.445, 0.713] | 0.106 | 0.157 | 0.279 | 0.391 [0.303, 0.494] |

C@t = 第 t 步的官方覆盖率。

## 2. 配对差值（Ours − 基线）

| 指标 | Ours − MAGICIAN | 胜/负 | 相对提升 | Ours − MACARONS | 胜/负 | 相对提升 |
|---|---|---|---|---|---|---|
| AUC@10 | +0.102 [+0.072, +0.126] | 6/0 | +58.1% | +0.051 [+0.029, +0.078] | 6/0 | +22.3% |
| AUC@20 | **+0.132 [+0.094, +0.166]** | 6/0 | **+44.1%** | +0.102 [+0.068, +0.137] | 6/0 | +30.7% |
| AUC@50 | +0.137 [+0.086, +0.197] | 6/0 | +26.5% | +0.157 [+0.083, +0.245] | 6/0 | +31.8% |
| AUC@100 | **+0.097 [+0.056, +0.160]** | 6/0 | **+14.1%** | +0.179 [+0.093, +0.283] | 6/0 | +29.6% |
| Cov@20 | +0.158 [+0.115, +0.201] | 6/0 | +30.5% | +0.187 [+0.120, +0.257] | 6/0 | +38.3% |
| Cov@50 | +0.115 [+0.039, +0.227] | 6/0 | +15.1% | +0.203 [+0.089, +0.350] | 6/0 | +30.4% |
| Final | +0.029 [−0.001, +0.068] | 4/2 | +3.3% | +0.179 [+0.075, +0.286] | 6/0 | +23.8% |

- 相对 MAGICIAN，**Final 的置信区间刚好包含 0**（下限 −0.001），不能写成显著提升，只能写"相当或略高"。
- 按单条 episode 比较 MAGICIAN（30 条）：AUC@20 赢 27 条，AUC@100 赢 26 条，Final 赢 19 条。

## 3. 曲线形态（读图时容易看不准的地方）

- **全程领先**：
  - 第 1–100 步的每一步，Ours 的平均覆盖率都高于 MAGICIAN 和 MACARONS，没有交叉。
  - 差距最小在第 1 步：比 MAGICIAN 高 0.013，比 MACARONS 高 0.003。
- **与 MAGICIAN 的差距**：
  - 第 10 步 +0.155，第 20 步 +0.158，第 30 步 +0.147，第 50 步 +0.115，第 100 步 +0.029。
  - **最大差距 +0.169 出现在第 18 步**。
  - 也就是说，优势集中在前半程，后期逐渐收敛。
- **与 MACARONS 的差距**：第 10 步 +0.108，第 20 步 +0.187，第 50 步 +0.203，第 100 步 +0.179。
  - MACARONS 只在最初几步接近 Ours（图中局部放大框里的前 3 步），之后增长明显变慢，最终只到 0.752。

### 达到某一覆盖率所需的步数（场景平均曲线第一次达到该值）

| 覆盖率 | Ours | MAGICIAN | MACARONS | Random Walk |
|---|---|---|---|---|
| 50% | **12** | 19 | 22 | 74 |
| 60% | **16** | 27 | 32 | 100 步内未达到 |
| 70% | **23** | 40 | 67 | 未达到 |
| 80% | **34** | 57 | 未达到 | 未达到 |
| 85% | **44** | 66 | 未达到 | 未达到 |
| 90% | **61** | 100 | 未达到 | 未达到 |

- 达到 80% 覆盖率，Ours 用 34 步，MAGICIAN 用 57 步，**少 40%**。
- **Ours 在第 62 步就达到 MAGICIAN 第 100 步的最终覆盖率（0.901）**，同样效果约省 38% 的步数。
- Ours 在第 27 步就达到 MACARONS 第 100 步的最终覆盖率（0.752）。

## 4. 逐场景（AUC@20 / AUC@100 / Final）

| 场景 | Ours | MAGICIAN | MACARONS |
|---|---|---|---|
| alhambra | 0.287 / 0.662 / 0.853 | 0.243 / 0.616 / 0.849 | 0.239 / 0.531 / 0.673 |
| neuschwanstein | 0.323 / 0.641 / 0.860 | 0.219 / 0.565 / 0.797 | 0.250 / 0.450 / 0.575 |
| eiffel | 0.474 / 0.811 / **0.930** | 0.340 / 0.766 / **0.931** | 0.361 / 0.729 / 0.896 |
| bridge | 0.457 / 0.819 / **0.952** | 0.295 / 0.732 / **0.957** | 0.391 / 0.779 / 0.931 |
| barts | 0.604 / 0.908 / 0.998 | 0.415 / 0.828 / 0.996 | 0.432 / 0.682 / 0.837 |
| sestino_museum | 0.451 / 0.859 / 0.990 | 0.289 / 0.611 / 0.878 | 0.312 / 0.455 / 0.598 |

- AUC@20 和 AUC@100 在 6 个场景上全部最高。
- Final 有 2 个场景 MAGICIAN 略高（eiffel 0.931 vs 0.930，bridge 0.957 vs 0.952），差距都 ≤ 0.005。
- sestino_museum 上差距最大（AUC@100 +0.248，Final +0.112）。

## 5. 与 All-14（v2）的对照

| 场景范围 | AUC@20 差 | AUC@100 差 | Final 差 |
|---|---|---|---|
| All-14（v2） | +0.113（13/1） | +0.053（12/2） | +0.004（不显著） |
| 6 个未见场景（v3） | +0.132（6/0） | +0.097（6/0） | +0.029（CI 含 0） |
| 双方都训练过的 Train-6 | +0.111（5/1） | +0.034（5/1） | −0.005（MAGICIAN 略高） |

## 6. 可直接使用的英文表述（建议）

**图注**
> Figure 3. Exploration efficiency on the six Macarons++ scenes that no method saw during training (Alhambra, Neuschwanstein, Eiffel Tower, Bridge, Barts, Sestino Museum; five official start poses each, 30 episodes per method). (a) Mean surface coverage vs. exploration step (inset: steps 0–20). (b) Cumulative AUC@T. Shaded regions: 95% confidence intervals from a scene-level bootstrap (6 scenes).

**正文**
> On scenes unseen by every method, our approach covers the scene markedly faster than MAGICIAN: AUC@20 rises from 0.300 to 0.432 (+0.132, +44%) and AUC@100 from 0.686 to 0.783 (+0.097, +14%), with gains on all six scenes for both metrics. Our mean coverage curve lies above MAGICIAN's and MACARONS' at every step; it reaches 80% coverage after 34 steps (MAGICIAN: 57) and attains MAGICIAN's final coverage (0.90) after only 62 steps. Final coverage after 100 steps is comparable (0.930 vs. 0.901; +0.029, 95% CI [−0.001, 0.068]).

措辞注意：
- Final 不要写"significantly higher"。
- "faster / more efficient"有 AUC 的显著差异支撑。
- 如果正文给出场景名单，需要同时说明其中 3 个属于我们的开发集（用于选择，没有训练数据）。
