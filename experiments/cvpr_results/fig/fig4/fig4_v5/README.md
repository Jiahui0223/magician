# Fig. 4 v5：改配色 + 放大分歧区域（2026-11-16）

基础是用户排好的 `fig/fig4/fig4_multi_hypothesis_depth_prediction.pdf`，3 行不变：Bannerman s3 t0 | Colosseum s3 t0 | MP3D QUCTc6BB5sX L1 S34 t40（图中写作 "MP3D – Scene3"）。

- 所有面板都由 v4 的 `setA/setB/data/*.npz` 重画，没有重新计算任何深度或样本。
- 脚本：`experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/fig4/fig4_v5.py`，seen2scene env，CPU，运行时设 `CUDA_VISIBLE_DEVICES=""`。
- v4 及其他旧文件都没有改动。

## 1. 改动一：配色

问题有两个。

- 深度图里"无表面 / 未预测到命中"是浅灰 `#D9D9D9`，图例里"已知射线"是白色，两者太接近。
- 原 variation 列里"未知且 4 个一致"用的也是浅灰 `#E3E3E3`，看上去和"无表面"完全一样，但含义不同。另外 variation 列用的紫色正好是旁边深度色尺（viridis_r）远端的颜色。

| 元素 | v4 | v5 |
|---|---|---|
| 深度图（GT、Generated 1–4）中的无表面 / 未命中 | `#D9D9D9` | **`#BFBFBF`**（加深） |
| 深度色尺 | viridis_r | 不变 |
| 候选视角中的未知射线着色 | `#D55E00`，α 0.45 | 不变 |
| Variation 列：已知射线 | 白色 | 白色，与候选 RGB 上"未着色 = 已知"一致 |
| Variation 列：未知射线，4 个生成一致 | 浅灰 `#E3E3E3` | **浅橙 `#F4D7BF`**（未知色调，α 0.25） |
| Variation 列：未知射线，生成不一致（1 / 2 / 3 个命中） | 紫 `#B2ABD2` / `#8073AC` / `#542788` | **品红 `#E78AC3` / `#C2187D` / `#6B0848`** |

改完后的规则：

- 整张图里**只有"无表面"是灰色**，**只有"已知射线"是白色**。
- 橙色系始终表示"未知射线"。
- 品红只表示"生成之间不一致"，与 viridis 色尺不混淆。

## 2. 改动二：放大 Surface-hit variation 区域

每行取一个窗口，在候选 RGB、GT、Generated 1–4 和 variation 图上画框（黑框白内衬），并把框内区域放大 3 倍单独输出。

### 窗口规则

窗口按固定规则选，不靠肉眼挑：

- **大小**：21 × 38 个打分射线单元，即每边 1/3，与面板同比例（宽高比 1.81 对 1.78，显示时有约 1.6% 的横向拉伸）；步长 1，共 3,388 个候选窗口。
- **有效条件**：窗口内未知射线上的 GT 命中点**全部**在场景 ROI 盒内。
  - 户外 ROI 是 settings.json 的场景盒；室内 ROI 是楼层盒。
  - 这是选行规则 max_p90_inbox 的同一思路：真实表面必须在建模区域内，否则模型按设计就预测不到。
- **得分**：窗口内"4 个生成命中 / 不命中不一致"的未知射线数，也就是 variation 图上品红格子的数量。
- **选取**：得分最高者；并列时取行号小的，再取列号小的。

### 各行结果

完整数字见 `zoom_windows.csv`。

| 行 | 窗口（行, 列）起点 | 像素范围（256 × 456） | 窗口内未知射线占比 | 不一致射线（占未知） | GT 命中占比 | Generated 1/2/3/4 命中占比 |
|---|---|---|---|---|---|---|
| Bannerman | (23, 0) | 行 92–176，列 0–152 | 100% | 643（80.6%） | **0%**（天空） | 32% / 85% / 37% / 5% |
| Colosseum | (21, 5) | 行 84–168，列 20–172 | 100% | 492（61.7%） | 48.8%（全在 ROI 内） | 76% / 34% / 44% / 19% |
| MP3D Scene3 | (34, 69) | 行 136–220，列 276–428 | 85.3% | 225（33.0%） | 99.9%（全在 ROI 内） | 77% / 95% / 76% / 90% |

### 如实说明

- **ROI 有效条件是看过初版窗口后才加的。**
  - 不加条件时，室内的最优窗口在右下角 (43, 69)，有 315 条不一致射线。
  - 但该窗口里有 150 条 GT 命中落在楼层盒之外，盒内比例只有 79.1%。这些点是略低于楼层盒底面的地面，模型按设计预测不到，所以那里的"分歧"有一部分是建模区域边界造成的。
  - 加条件后改选 (34, 69)，窗口下移的部分没有越界的地面。
  - 两个户外行加不加条件选出的窗口相同。
- **Bannerman 窗口里的 GT 全是天空**，没有表面。
  - 这里展示的是：在未观测的左侧，4 个生成对"墙是否继续延伸"给出了不同答案，从几乎没有（Generated 4，5%）到大片墙面（Generated 2，85%）。
  - 真实情况是没有墙。这是真实的不确定性，但读者也会看出 3 个生成在那里给出了不存在的表面。
  - 如果更希望放大区域里有真实表面，可以改规则，例如要求窗口内 GT 命中占比 ≥ 30%。需要的话再做。
- 行本身的选取规则不变（v4：分歧大的状态，不是典型状态）。图注仍须写明这一点。

## 3. 文件

| 路径 | 内容 |
|---|---|
| `fig4_v5_zoom.{pdf,png}` | **推荐草图**，6.875 × 3.32 in。每行下面一条放大条：候选 RGB、GT、Generated 1–4、variation 的 ×3 放大；第一列写 "Zoom-in (×3) of the boxed region"。 |
| `fig4_v5_nozoom.{pdf,png}` | 只改配色、不放大的版本，6.875 × 1.94 in，与原版式相同，供对比或空间不够时用。 |
| `panels/<row>/` | 单面板（png + pdf，341 × 192 px，与 v4 相同）：`1_current_view_rgb`、`2_candidate_view_rgb`、`3_gt_surface_depth`、`4_generated1` … `7_generated4`、`8_surface_hit_variation`（不带框）。 |
| `panels/<row>/box/` | 第 2–8 列带放大框的版本（`*_box`）。 |
| `panels/<row>/zoom/` | 放大面板 `2z_…_zoom` … `8z_…_zoom`，同为 341 × 192 px，带黑色边框。 |
| `panels/<row>/hires_912x512/` | 上述三类的 912 × 512 px 版本（含 `box/`、`zoom/`）。 |
| `panels/<row>/colorbar_depth*` | 从 v4 `final3_by_row` 原样复制的色尺（含 paste 1.3 × 0.46 版和 svg）。色图和范围都没有变，灰色不在色尺上，所以可以直接沿用。 |
| `legend/legend_two_lines{,_nozoom}.{pdf,png,svg}` | 两行图例：第一行为未知 / 已知 / 无表面；第二行为 Surface-hit variation 的 4 档，以及放大框（nozoom 版不含放大框）。 |
| `legend/item*.{pdf,png,svg}` | 每个图例项单独一个文件，方便手工排版。 |
| `zoom_windows.csv` | 每行的窗口、规则统计、不加 ROI 条件时的最优窗口（用于对照）。 |
| `style.json` | 全部颜色值和窗口参数。 |
| `SHA256SUMS` | 本目录全部文件的校验和。 |

线宽：单面板里的框线和边框已经按"缩放到草图面板宽 0.735 in"换算过，所以手工拼版时把面板缩到草图大小，线宽就与草图一致。

## 4. 手工拼版注意

- **GT 和 Generated 1–4 面板要整体替换**，因为灰色变了。旧面板和新面板混用会出现两种灰。
- Variation 列也要整体替换。
- 两列 RGB 内容与 v4 相同，换不换都可以。
- 原图例有两处笔误："Unknow rays" 应为 "Unknown rays"，"Know rays" 应为 "Known rays"。另外 "Candidate view(RGB)" 少一个空格。

## 5. 建议图注（英文，放大版）

> **Figure 4. Multi-hypothesis future observations.** Each row is one planner state of Seen2Map. *Current view:* the real image at the agent's pose at step *t*. *Candidate view:* the real image of the view the planner executed next. Tinted pixels are rays still unknown in the partial map; untinted pixels are rays the map already determines. *GT surface depth:* the depth actually observed from the candidate view. *Generated 1–4:* the first-hit depth decoded from each of the *K* = 4 belief samples the planner scored for this candidate. On known rays all four coincide with the partial map. *Surface-hit variation:* on unknown rays, the number of generations that predict a surface (magenta: they disagree; light orange: all four agree). The second line of each row enlarges (×3) the boxed window, which is the 1/3 × 1/3 window with the most disagreeing unknown rays among windows whose real surfaces lie inside the modelled region. Grey: no surface within the sensor range or no predicted hit. Rows are chosen to show large disagreement and are not typical. Outdoor depth is in Macarons++ scene units, indoor depth in metres.

---

## v5-1 与 v5-2：版面修改（2026-11-16）

只改版面，数据、配色和放大窗口都与 v5 相同；脚本会检查窗口与 `zoom_windows.csv` 一致。

- 脚本：`fig/experiments/ablation_qualitative/scripts/fig4/fig4_v5_layouts.py`，直接调用 `fig4_v5.py` 的画图函数，v5 本身没有改。
- 上面列出的 v5 文件都没有改动。`SHA256SUMS` 和 `../fig4_v5_bundle.zip` 已重新生成，加入了新文件。

| 项目 | v5（`fig4_v5_zoom`） | v5-1 | v5-2（**当前推荐**） |
|---|---|---|---|
| 框与放大图的连接 | 无 | 两个黑色箭头（白描边），从框底两角指向放大图上两角 | **两条黑色细线**（白描边），不带箭头，类似放大镜 / 相机视锥 |
| 第一列放大行 | "Zoom-in (×3) of the boxed region →" | 留空 | 留空 |
| 列标题 | "Current view (RGB)" / "Candidate view (RGB)" | "Current view" / "Candidate view" | 同 v5-1 |
| 深度色条 | 3 个，只覆盖主行 | 3 个，各跨主行和放大行 | 同 v5-1 |
| 图例 | 2 行 | 2 行 | **1 行**：Unknown rays / Known rays / No surface |
| 尺寸 | 6.875 × 3.32 in | 6.875 × 3.20 in | **6.875 × 3.07 in** |

新增文件：

- `fig4_v5-1.{pdf,png,svg}`、`fig4_v5-2.{pdf,png,svg}`
- `legend/legend_one_line.{pdf,png,svg}`
- `style_v5-1_v5-2.json`

v5-2 去掉了第二行图例，所以 Surface-hit variation 的颜色和放大框要在 caption 里说明。建议写法：

> Surface-hit variation: white = known rays; light orange = unknown rays on which all four generations agree; pink to dark magenta = 1, 2 or 3 of the 4 generations predict a hit. Boxes mark the regions enlarged ×3 in the row below.

## v5-3：连线角对角精确对齐（2026-11-16）

用户反馈：v5-2 的连线和框之间有"剥离感"，角与角没有严格对上。

在 1200 dpi 下放大检查，原因有三处：

1. 连线自带的白色描边盖住了框的黑色外沿，框角上鼓出一个白色小包。
2. 连线末端的白色描边和圆头凸出在放大图黑框的角外面。
3. 框画在面板内部（还被面板边缘裁掉一半线宽），连线画在面板之上，层次是反的。

v5-3 的做法：

- 框、连线、放大图黑框都改为整图层面的对象，按固定层次绘制：
  1. 连线的白色描边；
  2. 连线（黑）；
  3. 框的黑色外沿；
  4. 框的白色内芯；
  5. 放大图黑框。
- 连线精确地从框的角（线宽中心）连到放大图黑框的角（线宽中心），两端都被框线和黑框盖住，所以看到的是连线从框角直接"长出来"，落在放大图的角上。
- 连线用平头，所有矩形用尖角连接，关闭像素对齐，PNG 和 PDF 的几何完全一致。

| 文件 | 内容 |
|---|---|
| `fig4_v5-3.{pdf,png,svg}` | **当前推荐**：细黑线（0.5 pt，带白边），其余同 v5-2 |
| `fig4_v5-3b.{pdf,png,svg}` | 备选：连线与白框同样式（黑边白芯），像框直接拉伸到放大图，整图上偏重 |

尺寸都是 6.875 × 3.07 in。
