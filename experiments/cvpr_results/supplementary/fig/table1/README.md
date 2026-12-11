# 补充材料 Table 1：逐个未见场景、逐个 AUC 时间点的结果（2026-11-20）

生成脚本：`make_table1.py`（CPU，数据来自已校验的运行记录）。输出：
- `table1_v1.tex`：booktabs，`table*`，上下两个 tabular；
- `table1_v1.csv`：全精度；
- `table1_v1.{png,pdf}`：预览渲染。

- **(a) Macarons++，6 个未见场景（Unseen-6，100 步，5 个起点平均）：** 行是场景 + 平均；列分 AUC@20 | AUC@50 | AUC@100 三组，每组 6 种方法（Rnd / SCO / MAC / FRF / MAG / Ours）。
- **(b) MP3D HO-12（12 层，150 步，每层 2 个起点平均）：** 行是楼层 + 平均；列分 AUC@20 | AUC@50 | AUC@100 | AUC@150 四组，每组 5 种方法（MACARONS 没有室内版本）。
- **数值：** AUC × 100，保留一位小数；粗体 = 该行该组里最好的方法。
- **一致性：** 平均行与主文 Table 1 v4 逐位一致，脚本内有断言。室内 AUC@100 主文没有，这里新增。
- **方法：** 同主文 Table 1，共 6 种。如果只要 5 种，把 `OUT_M` / `IN_M` 里的 `RANDOM` 去掉即可。

**表里能看到的情况：**
- 室外：18 个"场景 × 时间点"格子里，Ours 全部最好。
- 室内：大多数楼层 Ours 最好。例外有：
  - TbHJr L0：SCONE 四个时间点都最好；
  - QUCTc L0：AUC@20 是 SCONE 最好，AUC@50 / AUC@100 是 MAGICIAN 最好；
  - QUCTc L1：AUC@20 是 SCONE 最好，AUC@50 是 MAGICIAN 最好；
  - oLBMN L1、L2、L3：各有一个时间点 SCONE 最好。

## v2（用户 2026-11-20，当前版本）
`make_table1_v2.py` → `table1_v2.{tex,csv,png,pdf}`。LaTeX 需要 `\usepackage{booktabs}` 和 `\usepackage[table]{xcolor}`。
- **方法：** 去掉 Random Walk，5 种方法写全称，顺序为 Seen2Map (Ours)、MAGICIAN、FisherRF、MACARONS、SCONE。
- **列的组织：** 按方法分组，每个方法下面是 3 个时间点，这样全称能横排放下。室外 @20 / @50 / @100，室内 @20 / @50 / @150（室内去掉 AUC@100），两块对齐成一张表。
- **高亮：** Ours 整列浅橙底；每行每个时间点最好的加粗、第二好的加下划线；平均行灰底；(a)、(b) 小标题用灰色色带。
- **密度：** 行距收紧，上下两块合在一个 tabular 里。
- **一致性：** 平均行仍与主文 Table 1 v4 逐位一致（断言）。

## v3（用户 2026-11-20，当前版本）
`make_table1_v3.py` → `table1_v3.{tex,csv,png,pdf}`。LaTeX 需要 `booktabs`、`xcolor[table]`、`graphicx`。
- **列的组织：** 按 AUC 时间点分大组（用户要求）：AUC@20 | AUC@50 | AUC@100（室内 AUC@150）。每组 5 个方法，顺序为 Seen2Map (Ours)、MAGICIAN、FisherRF、MACARONS、SCONE。
- **表头：** 方法写全称，斜排 60°，这样 15 列能放进整页宽度。
- **其余：** 高亮、密度、平均行核对都同 v2。

## v4（用户 2026-11-20，方案 A：带数字的热力图，当前候选）
`make_table1_v4.py` → `table1_v4.{png,pdf,csv}`。这是一张图，用 `\includegraphics` 放进补充材料，宽 7.0 in。
- **三个变量的排法：** 每个时间点一张热力图；行是 5 个方法（全称，Ours 用橙色加粗），列是场景 / 楼层加 Mean。
  - 室外：AUC@20 | AUC@50 | AUC@100 三张并排。
  - 室内：AUC@20 / AUC@50 / AUC@150 三张上下排，共用最上面一行楼层名，左侧竖排标时间点。
- **格子：** 数字为 AUC × 100。颜色是单色蓝，在每一列（一个场景 / 楼层、一个时间点）内部归一，最深 = 该列最好的方法；最好的格子加粗加框。
- **MACARONS：** 室内为灰色 "–"（没有室内运行器）。
- **一致性：** Mean 列与主文 Table 1 v4 一致（断言）。

## v5（用户 2026-11-20：在 v2 基础上按时间点上色，当前候选）
`make_table1_v5.py` → `table1_v5.{tex,csv,png,pdf}`。LaTeX 需要 `booktabs` 和 `xcolor[table]`。
- **版式：** 同 v2，按方法分组，全称横排；每个方法下面是 @20 / @50 / @100（室内 @150）。
- **按时间点上色：** 所有方法的 @20 列都是浅蓝，@50 都是浅绿，满预算列（@100 / @150）都是浅琥珀；表头的 @T 用对应的深色字。
- **最好的值：** 每行每个时间点最好的格子用该颜色的深色版填底并加粗（颜色最深 = 最好）；第二好加下划线。
- **Ours 的标记：** 名字橙色加粗，三列外加细橙色框（PNG 预览里有，LaTeX 版只有橙色表头）。
- **平均行：** 标签加粗，上方加线；数字只有最好的加粗。
- **一致性：** 平均行与主文 Table 1 v4 一致（断言）。

## v6（用户 2026-11-21：只保留 AUC@20，当前版本）
`make_table1_v6.py` → `table1_v6.{tex,csv,png,pdf}`。这是单栏表格（`table`，不是 `table*`），LaTeX 需要 `booktabs` 和 `xcolor[table]`。
- **结构：** 行是场景 / 楼层（(a) Unseen-6、(b) HO-12，各带 Mean 行）；列是 5 个方法（全称）和 "Ours − best other"（单位为百分点，负数标红）。
- **前三名：** 每行按显示的一位小数排名，并列同名次。第一用红底并加粗，第二用橙底，第三用黄底。MACARONS 在室内为 "–"，不参与排名。
- **行距：** arraystretch 0.92，比 v5 更紧。
- **一致性：** Mean 行与主文 Table 1 v4 一致（断言）。
- **AUC@20 的结论：** 室外 6/6 场景 Ours 第一，Mean +10.1。室内 12 层中 Ours 8 层第一，其余 4 层（QUCTc L0/L1、TbHJr L0、oLBMN L2）为 SCONE 第一，差距 −0.1 到 −2.5；Mean +0.6。

## v7 / v8（用户 2026-11-21）
`make_table1_v7.py` → `table1_v7.{tex,csv,png,pdf}` 和 `table1_v8.{tex,png,pdf}`。
- **结构：** 只有 AUC@20。列顺序为 SCONE、MACARONS、FisherRF、MAGICIAN、Seen2Map（Ours 放最后，"(Ours)" 作右上角上标）。去掉了 "Ours − best other" 一列。
- **标注：** 只标前两名，并列同名次。
  - **v7：** 最好加粗并填深一档的浅蓝，第二填更浅的蓝；
  - **v8：** 不用颜色，最好加粗，第二加下划线。
- **其余：** 行距同 v6；Mean 行与主文 Table 1 v4 一致（断言）。
- **2026-11-21 细节修改（v8 为当前推荐版）：**
  - **宽度：** 改为整页宽，用 `table*` 和 `tabular*{\textwidth}` 加 `\extracolsep{\fill}`，各列均匀铺开。行高不变，依然密集。
  - **Seen2Map 表头居中：** 按单词本身居中，"(Ours)" 用 `\rlap` 做成零宽度上标，不再把单词挤偏。
  - **下划线：** 预览图里的下划线按数字实际宽度画。

## v9（用户 2026-11-21：v8 定稿后的细节，当前版本）
`make_table1_v9.py` → `table1_v9.{tex,csv,png,pdf}`。LaTeX 需要 `booktabs` 和 `xcolor`。
- **表头：** 第一格改为 "Scene"，去掉 "AUC@20 × 100"，这一信息改在 caption 里说明。
- **分区标题简化：** "(a) Macarons++ (100 steps)"、"(b) MP3D (150 steps)"。
- **表下不再有文字：** 图例（粗体 / 下划线）和 "MACARONS 无室内版本" 都移到 caption。
- **所有行等高：** 表头、分区、数据、Mean 行一样高。LaTeX 中把 `\aboverulesep` 和 `\belowrulesep` 设为 0，横线不再给相邻行额外加高。行比 v8 更紧，表宽改为 0.9 \textwidth。
- **不变：** 列顺序、Seen2Map 居中和 (Ours) 上标、粗体 = 第一、下划线 = 第二。Mean 行与主文 Table 1 v4 一致（断言）。

## v10（用户 2026-11-23，当前版本）

- **改动**：MP3D 行名从扫描编码（如 `2azQ1b91cZZ L0`）改成 "House k, floor j"，数值与 v9 完全相同。
- **为什么不用真实名称**：MP3D 没有可读的房屋名称，所有 `.house` 文件里的名称和标签字段都是 "-"。
- **编号规则**：`supp_data.mp3d_names`。
  - House 1–5 是 HO-12 的 5 栋房子，按编码排序；House 6–11 是 VALSEL。
  - floor j 就是 MP3D level j−1。
- **编码出现位置**：只在图注里出现一次，作为对照。完整对照表见 `../../mp3d_house_names.csv`。

## v11（用户 2026-11-23，当前版本；v10 的 "House k" 命名作废）

`make_table1_v11.py` → `table1_v11.{tex,csv}`。
- **版式**：用户贴来的 LaTeX 版式（`\small`、tabcolsep 7pt、0.95\textwidth、`\addlinespace`、灰色破折号）。
- **行名**：MP3D 行名与 Fig. 2 v3 相同（`supp_data.mp3d_label`），Scene 1 那一层写作 `oLBMN L2 (Scene 1)`。
- **图注**：
  - 写明两部分的范围：(a) 5 个官方起点的平均，(b) 5 栋从未用于训练或选模的房屋、2 个起点的平均；
  - 写明命名规则，以及 Scene 1 对应正文 Fig. 3；
  - 写明 MACARONS 没有室内实现；
  - 写明 Mean 行等于 Table 1。
- **断言**：每一格等于 v9 的 csv，Mean 行等于正文 Table 1 v4。
