# Table 1.1 报告：只在训练中没见过的场景上评估

自动生成（`experiments/cvpr_results/fig/scripts/make_table1_1.py`，2026-11-16，CPU）。所有数字都由 episode 记录现算，没有手抄；重新运行脚本即可复现。**没有跑任何新实验**：Table 1.1 用的是 Table 1 的同一批 episode，只改参与平均的场景 / 楼层。

## 1. 结论

1. **Table 1 校验通过**：用户给出的论文版 Table 1（`fig/table1/table1_paper_20261116.tex`）的 72 个单元格，数值、加粗、下划线全部与记录一致（72/72，`table1_check.csv`）。
2. **只看没见过的场景，Seen2Map 仍然在全部 12 列都是第一。** 室外 Unseen-6 AUC@100 0.783 vs MAGICIAN 0.686；室内 HO-12 Final@150 0.568 vs MAGICIAN 0.363。
3. **在没见过的场景上，相对 MAGICIAN 的优势没有缩小，反而更大**：
   - 室外 AUC@100：Train-6（我们训练过）+0.034 → All-14 +0.053 → Unseen-6 +0.097；
   - 室内 Final@150：VALSEL-10 +0.103 → ALL-22 +0.159 → HO-12 +0.205。
   - 所以主结果不是靠“在训练场景上评估”得来的。
4. **不显著的地方要如实写**（95% CI 含 0，第 6 节）：室外 Final 相对 MAGICIAN 只能写“相当或略高”。
5. **建议**：Table 1（All-14，与 MAGICIAN 协议一致）保留为主表；Table 1.1 放在正文紧随其后或补充材料，作为“无训练重叠”的结果，正文用一句话引用（第 8 节）。

## 2. 为什么要做 Table 1.1

Table 1 的室外部分按 MAGICIAN 协议评估 14 个 Macarons++ 场景，其中包含两种学习方法各自的训练场景：

- **我们**：只在 6 个场景（Train-6：dunnottar、pisa、bannerman、redeemer、fushimi、liberty）上训练。
- **MAGICIAN**：没有自己的权重，直接加载 MACARONS 发布的 `trained_macarons.pth`。这份权重先在 ShapeNet 上预训练，再在 8 个 Macarons++ 场景上自监督训练：我们的 6 个 + pantheon + colosseum（MAGICIAN 官方仓库 `configs/macarons/macarons_default_training_config.json:18-27`；MACARONS 论文 p8 也写明这 8 个场景训练时见过）。Table 1 的 MACARONS 一行用的是同一份权重。
- 室内：我们在 MP3D 官方 train 房屋上训练过；22 个评估楼层来自官方 val 的 11 个房屋，其中 6 个房屋在训练时被用来监控验证损失。

审稿人自然会问：在见过的场景上评估，结果可信吗？Table 1.1 只保留**所有对比方法都没训练过**的场景 / 楼层，回答这个问题。

## 3. 子集定义

### 3.1 室外 Unseen-6：为什么是 6 个

**6 = 14 − 8**：从 14 个评估场景中去掉 MAGICIAN / MACARONS 的 8 个训练场景。因为我们的 6 个训练场景包含在这 8 个里面，剩下的 6 个对**所有方法**都是没见过的：

| 方法 | 是否在这 6 个场景上训练过 |
|---|---|
| Seen2Map（Ours） | 否（只用 Train-6） |
| MAGICIAN、MACARONS | 否（8 个训练场景之外） |
| SCONE | 否（只在 ShapeNet 物体上训练，官方权重零样本使用） |
| FisherRF (Full) | 否（在线 3DGS，没有离线学习的先验） |
| Random Walk | 不需要训练 |

这是唯一满足“没有任何对比方法见过”的室外子集，由 MAGICIAN 的训练集决定，不是事后挑选。它和论文 Fig. 3 用的场景完全相同。

| 场景 | 我们的划分 | MACARONS 权重中的角色 |
|---|---|---|
| alhambra | Test-3 | val（发布的训练代码不读） |
| neuschwanstein | Test-3 | val（发布的训练代码不读） |
| eiffel | Dev-5（开发 D1 规划器，无训练数据） | test |
| bridge | Test-3 | test |
| barts | Dev-5（开发 D1 规划器，无训练数据） | 不在 MACARONS 数据中 |
| sestino_museum | Dev-5（开发 D1 规划器，无训练数据） | 不在 MACARONS 数据中 |

敏感性子集 **Strict-3** = Unseen-6 再去掉我们的 Dev-5（eiffel、barts、sestino 用于开发 D1 规划器）= alhambra, neuschwanstein, bridge。

### 3.2 室内 HO-12

| 子集 | 房屋 | 楼层 | 用途 | 进入 Table 1.1 |
|---|---|---|---|---|
| **HO-12** | 5 个（2azQ1b91cZZ, QUCTc6BB5sX, TbHJrupSAjP, Z6MFQCViBuw, oLBMNvg9in8） | 12 | 从未用于训练或 checkpoint 选择 | ✓ |
| VALSEL-10 | 6 个（8194nk5LbLH, EU6Fwq7SyZv, X7HyMhZNoso, pLe4wQe7qrG, x8F5xyUWy9e, zsNo4HB9uLZ） | 10 | 训练时监控验证损失（checkpoint 固定取 40K 步，实际没有用来挑选），不算完全没见过 | ✗ |

没有任何基线在 MP3D 上训练过（MAGICIAN 用同一份 MACARONS 权重零样本运行，与 MAGICIAN 论文自己的 MP3D 实验做法相同）。

### 3.3 其余设置与 Table 1 完全相同

- 室外：5 个官方起点，100 步，官方覆盖率评价器；室内：每层 2 个按种子选定的起点，150 步，楼层尺度覆盖率 C_obs。
- 先对同一场景 / 楼层的起点取平均，再在场景 / 楼层之间等权平均。
- 每种方法：室外 6 × 5 = 30 条 episode，室内 12 × 2 = 24 条。

## 4. Table 1.1

加粗 = 最好，下划线 = 第二（按三位小数比较，并列共享标记）。– = MACARONS 没有在 MP3D 上运行。

**室外 Unseen-6 · 100 步**

| 方法 | AUC@20 | AUC@50 | AUC@100 | Cov@20 | Cov@50 | Final@100 |
|---|---|---|---|---|---|---|
| Random Walk† | 0.157 | 0.279 | 0.391 | 0.252 | 0.430 | 0.562 |
| SCONE | 0.318 | 0.458 | 0.546 | 0.479 | 0.597 | 0.647 |
| MACARONS† | <u>0.331</u> | 0.495 | 0.604 | 0.489 | 0.669 | 0.752 |
| FisherRF (Full) | 0.158 | 0.274 | 0.402 | 0.246 | 0.446 | 0.591 |
| MAGICIAN | 0.300 | <u>0.516</u> | <u>0.686</u> | <u>0.518</u> | <u>0.758</u> | <u>0.901</u> |
| **Seen2Map (Ours)** | **0.432** | **0.652** | **0.783** | **0.676** | **0.872** | **0.930** |

**室内 HO-12 · 150 步**

| 方法 | AUC@20 | AUC@50 | AUC@150 | Cov@20 | Cov@50 | Final@150 |
|---|---|---|---|---|---|---|
| Random Walk† | 0.079 | 0.119 | 0.204 | 0.118 | 0.177 | 0.294 |
| SCONE | <u>0.131</u> | <u>0.201</u> | <u>0.302</u> | <u>0.197</u> | 0.281 | <u>0.410</u> |
| MACARONS† | – | – | – | – | – | – |
| FisherRF (Full) | 0.074 | 0.132 | 0.237 | 0.120 | 0.211 | 0.353 |
| MAGICIAN | 0.117 | 0.194 | 0.289 | 0.184 | <u>0.287</u> | 0.363 |
| **Seen2Map (Ours)** | **0.137** | **0.227** | **0.396** | **0.213** | **0.342** | **0.568** |

论文版式（LaTeX，与 Table 1 同列同格式）见 `table1_1.tex`，预览图 `table1_1.png`。

### 表格说明（各列含义）

- **AUC@T**：覆盖率曲线 C(t) 在第 0 到 T 步下的面积除以 T（梯形积分），即前 T 步的平均覆盖率，反映“覆盖得有多快”。
- **Cov@T**：第 T 步的覆盖率 C(T)。**Final@100 / Final@150** 就是最后一步的覆盖率，反映“最后覆盖了多少”。
- 室外覆盖率 = MAGICIAN 官方评价器的表面覆盖率；室内 = 楼层尺度的表面覆盖率 C_obs（固定 30 万个 GT 点）。两者协议不同，室内外数值不能互相比较。
- **†**（Random Walk、MACARONS）：在同一冻结模拟器、起点、合法动作和评价器下，由我们的运行器运行，不是原作者的测试脚本（与 Table 1 v3 的定义相同）。
- **不同子集之间的绝对值不能比较**：子集换了场景，难度就变了。例如室外 MAGICIAN 的 AUC@100 在 All-14 是 0.711、在 Unseen-6 是 0.686；室内 HO-12 的楼层整体更难（Ours AUC@150 0.396，ALL-22 为 0.539，所有方法都下降）。**只比较同一子集内的方法差距。**

## 5. Table 1 与 Table 1.1 的对比：Ours − MAGICIAN

方括号为 95% CI（按场景 / 楼层配对 bootstrap，10,000 次，seed 0）；括号内为场景 / 楼层胜负数；⚠ = CI 含 0（不显著）。

**室外**

| 子集 | 单元数 | Ours − MAGICIAN AUC@20 | Ours − MAGICIAN AUC@100 | Ours − MAGICIAN Final@100 |
|---|---|---|---|---|
| All-14（= Table 1） | 14 | +0.113 [+0.073, +0.154]（13 胜 1 负） | +0.053 [+0.019, +0.091]（12 胜 2 负） | +0.004 [-0.027, +0.032] ⚠（6 胜 8 负） |
| **Unseen-6**（Table 1.1） | 6 | +0.132 [+0.093, +0.166]（6 胜 0 负） | +0.097 [+0.056, +0.160]（6 胜 0 负） | +0.029 [-0.001, +0.068] ⚠（4 胜 2 负） |
| Strict-3（Unseen-6 去掉 Dev） | 3 | +0.103 [+0.044, +0.162]（3 胜 0 负） | +0.070 [+0.045, +0.087]（3 胜 0 负） | +0.021 [-0.005, +0.064] ⚠（2 胜 1 负） |
| Train-6（我们训练过） | 6 | +0.112 [+0.028, +0.195]（5 胜 1 负） | +0.034 [+0.004, +0.064]（5 胜 1 负） | -0.005 [-0.009, -0.001]（1 胜 5 负） |
| MAG-seen-8（MAGICIAN 训练过） | 8 | +0.099 [+0.039, +0.167]（7 胜 1 负） | +0.019 [-0.014, +0.050] ⚠（6 胜 2 负） | -0.014 [-0.059, +0.021] ⚠（2 胜 6 负） |

**室内**

| 子集 | 单元数 | Ours − MAGICIAN AUC@20 | Ours − MAGICIAN AUC@150 | Ours − MAGICIAN Final@150 |
|---|---|---|---|---|
| ALL-22（= Table 1） | 22 | +0.061 [+0.034, +0.092]（21 胜 1 负） | +0.105 [+0.080, +0.132]（22 胜 0 负） | +0.159 [+0.114, +0.208]（22 胜 0 负） |
| **HO-12**（Table 1.1） | 12 | +0.020 [+0.011, +0.029]（11 胜 1 负） | +0.107 [+0.070, +0.144]（12 胜 0 负） | +0.205 [+0.138, +0.270]（12 胜 0 负） |
| VALSEL-10（训练时监控过验证损失） | 10 | +0.109 [+0.062, +0.163]（10 胜 0 负） | +0.104 [+0.069, +0.142]（10 胜 0 负） | +0.103 [+0.061, +0.157]（10 胜 0 负） |

各子集的绝对值（只用于同一行内比较）：

| 子集 | Ours AUC@100 | MAGICIAN AUC@100 | SCONE AUC@100 | Random AUC@100 |
|---|---|---|---|---|
| All-14（= Table 1） | 0.763 | 0.711 | 0.520 | 0.353 |
| **Unseen-6**（Table 1.1） | 0.783 | 0.686 | 0.546 | 0.391 |
| Strict-3（Unseen-6 去掉 Dev） | 0.707 | 0.638 | 0.445 | 0.297 |
| Train-6（我们训练过） | 0.795 | 0.761 | 0.548 | 0.351 |
| MAG-seen-8（MAGICIAN 训练过） | 0.749 | 0.729 | 0.500 | 0.324 |

| 子集 | Ours AUC@150 | MAGICIAN AUC@150 | SCONE AUC@150 | Random AUC@150 |
|---|---|---|---|---|
| ALL-22（= Table 1） | 0.539 | 0.434 | 0.442 | 0.309 |
| **HO-12**（Table 1.1） | 0.396 | 0.289 | 0.302 | 0.204 |
| VALSEL-10（训练时监控过验证损失） | 0.712 | 0.607 | 0.610 | 0.434 |

读法：
- 室外从“我们训练过的 Train-6”到“谁都没见过的 Unseen-6”，AUC@100 的优势从 +0.034 增大到 +0.097；在 Train-6 上 MAGICIAN 的 Final 反而略高（-0.005，显著），这一点必须在补充材料里报告，否则容易被看成挑场景。
- 在 MAGICIAN 训练过的 8 个场景（MAG-seen-8）上，我们的 AUC@100 优势只剩 +0.019（不显著），Final -0.014。这与“Table 1 的场景重叠对 MAGICIAN 更有利”一致；但不同子集的场景难度也不同，这只能作为旁证，不能当成因果结论来写。
- 室内 HO-12 的早期优势（AUC@20 +0.020）比 ALL-22（+0.061）小，但后期优势更大（Final +0.205）：MAGICIAN 在这些楼层 100 步以后基本停止增长。

## 6. 相对每个基线的配对差值（Table 1.1 的两个子集）

**室外 Unseen-6**

| Ours − 基线 | AUC@20 | AUC@100 | Final@100 |
|---|---|---|---|
| Random Walk† | +0.276 [+0.232, +0.319]（6/6） | +0.392 [+0.340, +0.443]（6/6） | +0.368 [+0.252, +0.458]（6/6） |
| SCONE | +0.115 [+0.083, +0.148]（6/6） | +0.238 [+0.138, +0.349]（6/6） | +0.283 [+0.143, +0.429]（6/6） |
| MACARONS† | +0.102 [+0.068, +0.138]（6/6） | +0.179 [+0.093, +0.283]（6/6） | +0.179 [+0.075, +0.286]（6/6） |
| FisherRF (Full) | +0.275 [+0.237, +0.314]（6/6） | +0.381 [+0.318, +0.431]（6/6） | +0.339 [+0.219, +0.452]（6/6） |
| MAGICIAN | +0.132 [+0.093, +0.166]（6/6） | +0.097 [+0.056, +0.160]（6/6） | +0.029 [-0.001, +0.068] ⚠（4/6） |

**室内 HO-12**

| Ours − 基线 | AUC@20 | AUC@150 | Final@150 |
|---|---|---|---|
| Random Walk† | +0.058 [+0.037, +0.083]（12/12） | +0.192 [+0.145, +0.244]（12/12） | +0.275 [+0.194, +0.359]（12/12） |
| SCONE | +0.006 [-0.003, +0.017] ⚠（8/12） | +0.094 [+0.049, +0.145]（11/12） | +0.158 [+0.088, +0.231]（11/12） |
| FisherRF (Full) | +0.063 [+0.046, +0.080]（12/12） | +0.159 [+0.101, +0.220]（12/12） | +0.216 [+0.125, +0.309]（11/12） |
| MAGICIAN | +0.020 [+0.011, +0.029]（11/12） | +0.107 [+0.070, +0.144]（12/12） | +0.205 [+0.138, +0.270]（12/12） |

**CI 含 0 的单元（不显著，写论文时不能说“显著优于”）：**

- outdoor Unseen-6：Ours - MAGICIAN 的 Final@100 = +0.029 [-0.001, +0.068]，4 胜 2 负 / 6
- indoor HO-12：Ours - SCONE 的 AUC@20 = +0.006 [-0.003, +0.017]，8 胜 4 负 / 12

Strict-3 只有 3 个场景，结果见 `table1_1_paired.csv`（Ours − MAGICIAN AUC@100 +0.070 [+0.045, +0.087]（3 胜 0 负）；Final +0.021 [-0.005, +0.064] ⚠（2 胜 1 负））。

## 7. 逐场景 / 逐楼层

**室外 Unseen-6**

| 场景 | 我们的划分 | MACARONS 权重中的角色 | Ours AUC@100 | MAGICIAN AUC@100 | MACARONS AUC@100 | Ours Final | MAGICIAN Final |
|---|---|---|---|---|---|---|---|
| alhambra | Test-3 | val（发布的训练代码不读） | 0.662 | 0.616 | 0.531 | 0.853 | 0.849 |
| neuschwanstein | Test-3 | val（发布的训练代码不读） | 0.641 | 0.565 | 0.450 | 0.860 | 0.797 |
| eiffel | Dev-5（开发 D1 规划器，无训练数据） | test | 0.811 | 0.766 | 0.729 | 0.930 | 0.931 |
| bridge | Test-3 | test | 0.819 | 0.732 | 0.779 | 0.952 | 0.957 |
| barts | Dev-5（开发 D1 规划器，无训练数据） | 不在 MACARONS 数据中 | 0.908 | 0.828 | 0.682 | 0.998 | 0.996 |
| sestino_museum | Dev-5（开发 D1 规划器，无训练数据） | 不在 MACARONS 数据中 | 0.859 | 0.611 | 0.455 | 0.990 | 0.878 |

**室内 HO-12**

| 楼层 | Ours AUC@150 | MAGICIAN AUC@150 | SCONE AUC@150 | Ours Final@150 | MAGICIAN Final@150 | SCONE Final@150 |
|---|---|---|---|---|---|---|
| 2azQ1b91cZZ_L0 | 0.227 | 0.167 | 0.202 | 0.398 | 0.226 | 0.293 |
| 2azQ1b91cZZ_L1 | 0.348 | 0.243 | 0.306 | 0.568 | 0.301 | 0.415 |
| QUCTc6BB5sX_L0 | 0.485 | 0.425 | 0.333 | 0.771 | 0.503 | 0.510 |
| QUCTc6BB5sX_L1 | 0.160 | 0.128 | 0.143 | 0.247 | 0.167 | 0.219 |
| TbHJrupSAjP_L0 | 0.289 | 0.284 | 0.304 | 0.350 | 0.341 | 0.393 |
| TbHJrupSAjP_L1 | 0.573 | 0.526 | 0.301 | 0.795 | 0.708 | 0.514 |
| TbHJrupSAjP_L2 | 0.298 | 0.224 | 0.276 | 0.389 | 0.332 | 0.332 |
| Z6MFQCViBuw_L0 | 0.341 | 0.180 | 0.119 | 0.557 | 0.239 | 0.163 |
| oLBMNvg9in8_L0 | 0.444 | 0.241 | 0.351 | 0.519 | 0.271 | 0.413 |
| oLBMNvg9in8_L1 | 0.648 | 0.460 | 0.520 | 0.951 | 0.544 | 0.656 |
| oLBMNvg9in8_L2 | 0.540 | 0.374 | 0.397 | 0.780 | 0.486 | 0.550 |
| oLBMNvg9in8_L3 | 0.399 | 0.217 | 0.367 | 0.496 | 0.239 | 0.464 |

全部方法、全部 14 个场景和 22 个楼层的逐单元数值见 `table1_1_per_unit.csv`。

## 8. 论文中怎么写

### 8.1 中文说明（可用于组会 / 给导师）

Table 1 按 MAGICIAN 的协议评估全部 14 个场景，其中包含我们的 6 个训练场景和 MAGICIAN 所用权重的 8 个训练场景（包含我们的 6 个）。为排除训练场景重叠的影响，Table 1.1 用同一批 episode，只保留所有对比方法都没有训练过的场景：室外 6 个场景（14 个去掉 MAGICIAN 的 8 个训练场景），室内 12 个从未用于训练和选模的 MP3D 验证楼层。在这些场景上 Seen2Map 仍在所有指标上最好，而且相对 MAGICIAN 的优势比全集更大；唯一需要保守表述的是室外最终覆盖率（与 MAGICIAN 相当或略高，差异不显著）。

### 8.2 英文正文（建议放在 Table 1 的讨论之后）

> To rule out training-scene overlap, \cref{tab:main_unseen} restricts the same episodes to scenes and floors that no compared method was trained on: the six Macarons++ scenes outside both our training scenes and the eight used to train the MACARONS occupancy model adopted by MAGICIAN, and the 12 MP3D validation floors never used for training or checkpoint selection. Seen2Map remains the best method on every metric, and its margin over MAGICIAN grows (AUC@100 +0.097 outdoors vs. +0.053 on all 14 scenes; Final@150 +0.205 indoors vs. +0.159). Its final outdoor coverage is comparable to MAGICIAN's (+0.029, not significant).

### 8.3 Caption

已写在 `table1_1.tex` 中（label `tab:main_unseen`），列出了 6 个场景的名字和室内楼层的定义。

## 9. 需要披露（caption 脚注或补充材料）

- Unseen-6 只有 6 个场景，Strict-3 只有 3 个，bootstrap 区间较宽。
- eiffel、barts、sestino_museum 属于我们的 Dev-5：D1 规划器在 Dev-5 上开发和选定，但这些场景没有训练数据。V3-T0 的 checkpoint 固定取 40K 步，选模规则只用 MP3D VALSEL 和 Train-6 内留出的起点（S-c），没有用 Dev。Strict-3 去掉这 3 个场景后，AUC 的优势仍然显著（第 6 节）。
- alhambra、neuschwanstein 在 MACARONS 的配置里标为 val；发布的训练代码不读 val（`fig/experiments/protocol/audit/MAGICIAN_TRAINING_AUDIT.md` A2）。
- neuschwanstein 有官方起点位于网格内部，对所有方法的影响相同。
- HO-12 的房屋在早期实验（EXP5 Task 2、T0.12）中多次作为评估集，但从未用于训练或选模。
- 室内我们在 MP3D train 房屋上训练过，基线都没有（MAGICIAN 论文 Table 5：在 MP3D 上微调没有明显帮助）。
- 用户版 Table 1 的 caption 还没有解释 † 的含义（建议补一句 “$^\dagger$Adapted under the same frozen protocol.”）。

## 10. 文件与复现

| 文件 | 内容 |
|---|---|
| `fig/table1/table1_paper_20261116.tex` | 用户给出的论文版 Table 1（原样保存） |
| `table1_check.csv` | Table 1 的 72 个单元格逐一校验 |
| `table1_1.tex` | Table 1.1 论文版式（table*，与 Table 1 同列，加粗 / 下划线自动生成） |
| `table1_1_main.tex` | 同一张表，作为**主表**直接替换 Table 1 的版本（label `tab:main`，caption 自洽、写明场景并解释 †、指向补充材料里的 All-14 / ALL-22） |
| `table1_1.{pdf,png}` | 预览 |
| `table1_1.csv` | Table 1.1 的四位小数数值 |
| `table1_1_long.csv` | 所有子集（All-14 / Unseen-6 / Strict-3 / Train-6 / MAG-seen-8 / ALL-22 / HO-12 / VALSEL-10）× 所有方法 |
| `table1_1_paired.csv` | Ours − 每个基线，所有子集、所有指标，含 CI 和胜负数 |
| `table1_1_per_unit.csv` | 逐场景 / 逐楼层数值 |
| `units.json` | 各子集包含的场景 / 楼层 |

复现：`cd experiments/cvpr_results/fig/scripts && /bsuscratch/jiahuizhang/envs/seen2scene/bin/python make_table1_1.py`（约 1 分钟，CPU）。数据来源与 Table 1、`supplementary/table1_full_comparison/` 相同，每条 episode 在载入时都做了官方覆盖率回放或 EXP7 校验。
