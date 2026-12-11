# 网站定量数据导出报告（2026-12-05）

只做了导出：没有重跑任何评估、训练、推理或规划，也没有修改任何已有文件。全程只用 CPU，不需要 GPU；没有 push，也没有部署。

## 文件

| 文件 | 内容 |
|---|---|
| `coverage_curves.json` | 覆盖率曲线：Macarons++ 101 个点（step 0–100），MP3D 151 个点（step 0–150）。含均值、95% CI、AUC@T 及其 CI、逐场景曲线 |
| `latency_tradeoff.json` | Supplementary Figure S3 的 9 个点：Joint-Coverage 与 One-Step 各 4 个 K（1 / 2 / 4 / 8），加 MAGICIAN |
| `REPORT.md` | 本文件 |

- **生成脚本**：`../scripts/export_quantitative.py`（seen2scene env，约 26 s）。
- **逐项核对明细**：`work_dirs/cvpr_results/supplementary/website_assets/quantitative/checks.json`。不随网站部署。
- **数值格式**：全部为 4 位小数的普通数字。没有 null、NaN 或 Infinity，也没有路径或用户名。
- **可重复**：重跑后两个 JSON 的 sha256 不变。
- **没有缺失值**：每个起点的原始曲线都在，所以 `*_ci` 字段全部有值。

## 数据来源

| 论文中的位置 | 仓库中的对应文件 | 底层记录 |
|---|---|---|
| 主文 Table 1 | `fig/table1/table1_v4.csv`，与论文 PDF 逐格一致 | 见下方两行 |
| 主文 Figure 4（Macarons++ 曲线与 CI） | `fig/scripts/make_fig3_v3.py --group unseen6` 生成的 `fig/fig3/fig3_v3*`；脚本里的编号是旧的 "Fig. 3" | `cvpr_lib.load`：每条 episode 的 `coverage_official` |
| Supplementary Figure S1（逐场景曲线） | `supplementary/fig/fig2/fig2_v3`；数据 `values.csv` 由 `make_fig2.py` 写出，v3 只改了标题 | `supplementary/scripts/supp_data.py` 的 `outdoor()` / `indoor()`：已校验的记录 |
| Supplementary Figure S3（性能对延迟） | `supplementary/fig/fig4/make_fig4_v4.py` 生成的 `fig4_v4.csv` | 精度来自 Table 4 的 csv；延迟来自 EXP8-R2 / EXP9 的独占 L40S 计时 |

**图号对应的确认方式**
- 仓库里只有主文 PDF，没有补充材料 PDF。
- S1 和 S3 是按内容对上的（场景列表、方法、K、星标默认点、三格指标），**没有和补充材料 PDF 核对过图号**。
- 主文 PDF 已核对：Table 1、Figure 4 图注、Table 2、Table 4。

**两个数据集的口径**
- **Macarons++**：6 个任何方法都没训练过的场景，每个场景 5 个官方起点，使用 MAGICIAN 官方覆盖率。
- **MP3D**：HO-12（5 个从未用于训练或选模型的房屋，共 12 层），每层 2 个起点，使用 C_obs。

## 聚合方式（Figure 4 的流程，6 种方法和 MP3D 都原样使用）

1. **逐场景曲线**：先对每个场景（或楼层）的起点取平均，得到 `per_scene`。
2. **总体曲线**：对场景等权平均，得到 `coverage`。
3. **AUC@T**：AUC@T = trapz(C[0..T]) / T，步长为 1；AUC@0 定义为 C[0]。得到 `auc_at_t`。
4. **CI**：按场景（或楼层）有放回重采样 10,000 次，numpy `default_rng(seed=0)`，同一数据集内所有方法共用同一组下标。
   - 每次重采样先算等权平均曲线。
   - `coverage_ci` 取每一步的 2.5 / 97.5 百分位。
   - `auc_at_t_ci` 先对每条重采样曲线算 AUC@T，再取百分位。
   - Macarons++ 的重采样单位是 6 个场景，MP3D 是 12 层。

**哪些 CI 在论文里出现过**
- Figure 4 只有 4 种方法：Seen2Map、MAGICIAN、MACARONS、Random Walk。
- 下面这些 CI 是用同一流程补算的，论文里没有对应的图，因此**无法和论文核对**：
  - SCONE 和 FisherRF (Full) 的 CI；
  - 全部 MP3D 的 CI。

## 核对结果

### 1. Table 1：66 / 66 一致

**比较方式**：在完整精度下，比较第 20、50 步和最后一步的覆盖率，以及 AUC@20、AUC@50 和最后一步的 AUC。三位小数全部与论文相同（室外 36 格，室内 30 格）。

**需要注意的 6 个边界格**：导出成 4 位小数后，这 6 格的末位正好是 5。如果网站再把 4 位小数四舍五入成 3 位，有 5 格会和论文差 0.001：

| 数据集 | 方法 | 指标 | 论文 | 完整精度 | JSON（4 位） | 再取 3 位 |
|---|---|---|---|---|---|---|
| Macarons++ | Seen2Map | AUC@20 | 0.432 | 0.432484 | 0.4325 | 0.432（碰巧正确） |
| Macarons++ | MAGICIAN | Cov@50 | 0.758 | 0.757512 | 0.7575 | 0.757 ✗ |
| Macarons++ | SCONE | Cov@50 | 0.597 | 0.597477 | 0.5975 | 0.598 ✗ |
| Macarons++ | Random Walk | AUC@100 | 0.391 | 0.391499 | 0.3915 | 0.392 ✗ |
| MP3D | SCONE | AUC@150 | 0.302 | 0.301512 | 0.3015 | 0.301 ✗ |
| MP3D | Random Walk | AUC@50 | 0.119 | 0.118547 | 0.1185 | 0.118 ✗ |

**建议**：网站如果要显示 Table 1 的三位小数，应直接用论文表格里的数字，不要从 JSON 再取整。曲线本身不受影响。

### 2. Figure 4：完全一致

- **与绘图脚本比较**：调用绘图脚本的 `compute("unseen6")`，与导出前的数组比较。均值、AUC 和四条 CI 边界的最大差都是 **0**，4 种方法都一样。
- **与绘图数据文件比较**：和 `fig3_v3_excel_data.csv`（6 位小数）比较，最大差 5.0e-7，只是 6 位小数的舍入误差。
- **Figure S1 的逐场景曲线**：和 `values.csv`（5 位小数）比较，96 行（36 行室外，60 行室内）最大差 5.0e-6，同样只是舍入误差。

### 3. Supplementary Figure S3：一致

**两个指定点**
- 默认点（Joint-Coverage，K = 4）：AUC@20 = 0.4325，即 0.432 ✓。完整精度 0.432484，与 Table 1 中 Seen2Map 是同一批 episode。
- One-Step，K = 4：AUC@20 = 0.4011，即 0.401 ✓。

**与论文表格比较**
- 与论文 Table 4 比较：24 格三位小数全部一致。
- 与论文 Table 2 的 Plan 列比较：默认点 3.371 s 即 3.37 s ✓，MAGICIAN 5.642 s 即 5.64 s ✓。

**与原始计时记录比较**：用 S3 脚本自己的加载函数，从原始计时记录和 Table 4 的 csv 重算全部 9 个点。延迟最大差 4.9e-5，精度最大差 4.6e-5，都只是 4 位小数的舍入。每个配置都是 540 个决策。

**两个边界值**：Joint-Coverage K = 2 的 AUC@20 是 0.4315（论文 0.431），K = 4 的是 0.4325（论文 0.432）。按二进制浮点取 3 位时两者都和论文相同，但它们正好处在舍入边界上。

**计时来源与图保持一致**：默认点和 MAGICIAN 用 Table 2 的计时（EXP8-R2）；另外 7 个配置只有 EXP9 的计时。

### 4. 数组长度：通过

- Macarons++：每个数组 101 个点。
- MP3D：每个数组 151 个点。
- 每个数组都包含 step 0。逐场景曲线的长度也相同。

## 字段说明

**schema 之外多加的描述字段**：`auc_definition`、`rounding`、`split`、`figure_4_methods`、每种方法的 `label`、MP3D 场景的 `mp3d_level`（MP3D 公开扫描编号）、S3 每个点的 `config_id` 和 `n_decisions`、`scope`、`latency_timing_runs`。网站可以忽略这些字段。

**场景 id**
- Macarons++：用场景名，如 `alhambra`。
- MP3D：用补充材料图中的缩写，如 `oLBMN_L2`。

**`latency_tradeoff.json`**
- `latency_err` 和各 `*_err` 都是误差条两端的绝对值，不是 ± 的差值。
- 横向误差条是延迟的四分位距（IQR），纵向误差条是 95% 场景 bootstrap CI。

**与论文相同的披露**
- Neuschwanstein 有官方起点位于网格内部，所有方法同样受影响。
- Eiffel、Barts、Sestino Museum 属于我们的 Dev-5：没有训练数据，但规划器和 checkpoint 是在 Dev-5 上选定的。
