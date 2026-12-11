# Supplementary Fig. 3：Seen2Map 比 MAGICIAN 更快覆盖物体（v1，2026-11-20）

Macarons++ 上 10 个场景，每个场景一个起点。每个场景用同一个相机画两格：Seen2Map（V3-T0-D1）和 MAGICIAN（MAG-B）。只画评测区域内的物体，表面按首次观测步数着色，相机路径做了平滑。视觉语言与主文 teaser（Fig. 1 v6-1）相同。

## 文件

| 文件 | 内容 |
|---|---|
| `fig3_v1.{pdf,png}` | 合图：一页，6.875 × 8.95 in，4 列 × 5 行，300 dpi；面板 1.654 × 1.356 in，内嵌图 400 dpi |
| `panels/fig3_<scene>_s<k>.{pdf,png}` | 单场景大图（两格加图例），6.875 in 宽 |
| `fig3_v1_stats.json` | 每个场景：视角、相机（eye / target / 渲染视场）、裁剪框、Cov@20 / Final、本视角可见 ROI 在第 5/10/20/50/100 步被看到的比例、路径偏差、守卫 |
| `fig3_curve_dev.json` | 平滑路径与实际相机位置的偏差（网格步长为单位），含与不含"往返尖刺"两种统计 |
| `selection.csv`、`select_fig3.py` | 预先定好的选例，**本次未改动** |
| `fig3_render.py` | 渲染（magician env，GPU，只读）。import `fig_s4_trajectories/render_compare.py` 和 Fig. 1 脚本，不改它们 |
| `fig3_compose.py` | 拼图（seen2scene env，CPU）。import `fig_s4_trajectories/make_figs.py` 和 `f1_compose_v48.draw_band_occ` |
| `fig3_curve_dev.py` | 路径偏差统计（magician env，CPU） |

渲染结果在 `work_dirs/cvpr_results/supplementary/renders/fig3/`：
- `f3_<scene>_s<k>.npz` 和 `_preview.jpg`；
- `search/`：视角搜索的 csv 和总览图；
- 脚本：`r3.sh`（包装）、`render_all.sh`（10 个渲染）、`search_all.sh`（全网格搜索）。

## 选例（`selection.csv`，预先定好，未改）

**场景**：Table 1 的 14 个场景里，主文 teaser 没有用到的 9 个，加上 St. Sofia，共 10 个。

**起点**：每个场景中，Ours − MAGICIAN 的 Cov@20 差值最接近该场景中位数的那个起点。
- 挑的是典型起点，不是最好的起点。
- 起点在网格内部的不参加：alhambra s2、bannerman s1、neuschwanstein s2 / s4、sofia_church s0。

**Bannerman s0 和 Liberty s0 是 MAGICIAN 同样快或更快的例子**，按规则保留：
- Bannerman s0：Cov@20 为 0.535 vs 0.621；
- Liberty s0：Cov@20 为 0.669 vs 0.673。

**顺序**：按 `selection.csv` 的顺序，每行 2 个场景。

## 画法

### 只画物体（ROI-only）

- 图像相机只渲染与评测框（settings.json 的 scene box × 10，即覆盖率的计算区域）相交的面。
- 表面点落在框外的像素为透明，页面上显示为白色。
- 因此框外的地形、树木、水面既不显示，也不遮挡物体。
- teaser 的城堡用的是"全网格渲染 + ROI 掩码"。这里改为先裁网格，原因是框外的东西有时挡在物体前面。
- 保留的面所占比例（`roi_mesh_face_share`）：Bridge 0.06、Redeemer 0.006，三个室内场景为 1.0。
- 室内场景剔除背面，与 Fig. 6 v5 / Fig. S4 相同：Barts、Sestino Museum、St. Sofia（教堂内部）。

### 首次观测步数

规则与 Fig. 1 / Fig. S4 相同（`f1_skin.seen`）：
- 每个可见的 ROI 表面点，对执行视角做阴影图测试；
- 第 0–99 步用 svc 记录里存储的深度；
- 第 100 步在位姿表的执行位姿处，用传感器相机对**完整网格**渲染；
- 只计深度 < 70 的观测。

着色用 skin4（PAL4）：
- 蓝 = 第 0–20 步首次看到，绿 = 21–50 步，黄 = 51–70 步，红 = 71–100 步；
- 浅灰 = ROI 内从未看到。

### 相机路径

- **数据**：101 个执行位姿的相机中心，取自位姿表字段 C；St. Sofia 用 protocol v1.1 的位姿表。
- **平滑**：显示曲线用 teaser 的 `f1_render_left.sweep_path`（`--smooth_mode sweep`），参数同 teaser：frac 0.5、rmax 2 个网格步长。
  - 连续的相同位置合并；
  - 单步往返 A → B → A 不画，曲线停在 A；
  - 每个拐角用三次 Bezier 圆角。
- **着色**：按步数着色（`f1_palette.traj_cmap`，与 Fig. S4 / teaser 相同）。
- **画法**：teaser 的带状线，即深色阴影 + 白边 + 彩色线（`f1_compose_v48.draw_band_occ`，线宽 0.8 pt）。
  - 位于 ROI 表面后面的部分画淡（不透明度 0.32），不加白边；
  - 短于 20 显示像素的可见 / 遮挡切换视为闪烁，予以合并。
- **标记**：白圈 = 起点，红点 = 第 100 步。两者都精确落在曲线上。

### 裁剪

- 每个场景一个裁剪框，两种方法共用。
- 裁剪框 = 可见 ROI 与两条平滑路径的外包框，加 2.5 % 边距，再补到面板比例 0.82。
- 渲染视场按"同一眼点、同一朝向"自动收放，使 ROI 和两条路径刚好放下，留 4 % 边距，与 Fig. S4 相同。

### 数字

- Cov@20 = C[20]，Final = C[100]，取自 canonical 记录的官方覆盖率：
  - 14 个场景：`work_dirs/cvpr_results/table1/episodes/`；
  - St. Sofia：`work_dirs/cvpr_results/supplementary/episodes/`。
- 已断言与 `selection.csv` 一致（误差 < 5e-5）。
- 每对中较大的值加粗。

## 视角（f1 方位角约定；Fig. 6 方位角 A → f1 方位角 = 90 − A）

| 场景 | 来源 | f1 方位 / 仰角 | 剔除背面 | 渲染视场 |
|---|---|---|---|---|
| Manhattan Bridge s3 | Fig. 6 v5（90/20） | 0 / 20 | 否 | 33.6° |
| Barts s2 | Fig. 6 v5（135/35） | 315 / 35 | 是 | 48.2° |
| Sestino Museum s1 | Fig. S4 | 45 / 35 | 是 | 40.6° |
| St. Sofia s1 | 3/4 规则 | 120 / 55 | 是 | 42.5° |
| Dunnottar s4 | 3/4 规则 | 240 / 35 | 否 | 33.6° |
| Bannerman s0 | 3/4 规则 | 150 / 35 | 否 | 46.8° |
| Christ the Redeemer s0 | Fig. 6 v3/v5 第 2 列（180/35） | 270 / 35 | 否 | 47.5° |
| Statue of Liberty s0 | 3/4 规则 | 150 / 55 | 否 | 38.1° |
| Pisa s0 | Fig. 6 v3/v5 第 1 列（90/35） | 0 / 35 | 否 | 41.8° |
| Fushimi s0 | 3/4 规则 | 120 / 35 | 否 | 37.2° |

**共同设置**：所有视角都是 focus union，margin 0.8，名义视场 35°。目标点和距离的定义与 Fig. S4 相同（两种方法的相机中心 + 评测框内半部分）。

**Pisa s0 / Redeemer s0 / Bridge s3 的视角是论文里的视角。** 这三个 episode 与 Fig. 6 相同。Fig. 6 用正交投影，这里用透视投影。

### 3/4 规则

其余 5 个场景用 3/4 规则选视角。打分只看几何，**不看首次观测颜色，也不看覆盖率**，对两种方法对称。

- **网格**：方位 {30, 60, 120, 150, 210, 240, 300, 330}，即离评测框的轴至少 30°，正对立面的视角不参加；仰角 {35, 45, 55}。
- **fill**：小图渲染下，可见 ROI 像素数 ÷ 面板裁剪框面积。裁剪框 = ROI + 两条平滑路径，补到面板比例。
- **vis**：两条平滑路径未被 ROI 表面挡住的比例的均值。
- **选择**：取 fill × vis 最大的视角。
- **记录**：`search/<scene>_s<k>_rule34.{csv,jpg}`。全网格（方位每 30°，仰角 25–55°）的结果见 `search/*_full.*`，只作参考。
- 用全网格时，最优视角多半是正对立面的（如 St. Sofia 0/25、Bannerman 180/35），立体感差，所以加了 3/4 限制。

### 冻结视角的检查

- 冻结视角在全网格上的得分：Pisa 0/35 为 0.271（全网格最高 0.326），Redeemer 270/35 为 0.132（最高 0.179）。
- 看过结果后，两者都保留论文视角。
- Redeemer 的物体偏小，原因是 Seen2Map 第 60–100 步飞到塑像上方很高的位置。换视角也只能把 fill 提到 0.18。

## 路径平滑偏差（单位：网格步长；中位数 / p90 / 最大值）

"不含尖刺"一列去掉了单步往返的远端位置（曲线不经过这些位置）。

| 场景 | Seen2Map 全部 101 步 | Seen2Map 不含尖刺 | 尖刺数 / 涉及步数 | MAGICIAN 全部 | MAGICIAN 不含尖刺 | 尖刺数 / 涉及步数 |
|---|---|---|---|---|---|---|
| bridge s3 | 0.12 / 0.38 / 0.88 | 0.11 / 0.30 / 0.60 | 1 / 2 | 0.20 / 0.83 / 2.00 | 0.09 / 0.56 / 0.83 | 4 / 8 |
| barts s2 | 0.23 / 0.38 / 1.20 | 0.23 / 0.34 / 0.73 | 3 / 9 | 0.21 / 0.32 / 1.38 | 0.21 / 0.32 / 0.40 | 3 / 11 |
| sestino_museum s1 | 0.29 / 0.49 / 3.12 | 0.27 / 0.44 / 0.56 | 4 / 9 | 0.26 / 1.06 / 3.06 | 0.19 / 0.34 / 0.56 | 3 / 15 |
| sofia_church s1 | 0.27 / 0.58 / 1.71 | 0.27 / 0.45 / 0.58 | 3 / 10 | 0.23 / 1.32 / 1.32 | 0.23 / 0.32 / 0.53 | 4 / 14 |
| dunnottar s4 | 0.14 / 0.49 / 0.83 | 同左 | 0 / 0 | 0.07 / 0.33 / 0.83 | 同左 | 0 / 0 |
| bannerman s0 | 0.12 / 0.43 / 0.54 | 同左 | 0 / 0 | 0.20 / 0.37 / 0.83 | 同左 | 0 / 0 |
| redeemer s0 | 0.19 / 1.06 / 2.28 | 0.19 / 0.29 / 0.71 | 6 / 14 | 0.22 / 0.35 / 0.90 | 0.22 / 0.35 / 0.57 | 1 / 3 |
| liberty s0 | 0.20 / 1.06 / 2.55 | 0.20 / 0.47 / 0.83 | 4 / 14 | 0.20 / 0.60 / 0.86 | 0.20 / 0.60 / 0.83 | 1 / 2 |
| pisa s0 | 0.19 / 1.06 / 1.53 | 0.15 / 0.29 / 0.50 | 4 / 13 | 0.11 / 0.42 / 0.83 | 同左 | 0 / 0 |
| fushimi s0 | 0.19 / 0.45 / 0.83 | 0.19 / 0.46 / 0.83 | 1 / 3 | 0.19 / 0.28 / 0.83 | 同左 | 0 / 0 |

- **不含尖刺时**：所有位置离曲线 ≤ 0.83 个网格步长，中位数 0.07–0.27。
- **大于 1.2 步的偏差全部来自尖刺远端**，已逐个核对。
- teaser 的 curve_dev_grid_steps 为中位数 0.06–0.21、最大 0.83–1.12，数量级相同。

## 第 20 步的蓝色面积（只记录，不上图）

"可见 ROI 蓝色比例" = 本视角可见 ROI 像素中，第 20 步之前首次看到的比例。

| 场景 | 可见 ROI 蓝色比例 Ours | 可见 ROI 蓝色比例 MAGICIAN | 官方 Cov@20 Ours | 官方 Cov@20 MAGICIAN | 路径被遮挡（画淡）比例 Ours / MAG |
|---|---|---|---|---|---|
| bridge s3 | 0.782 | 0.216 | 0.639 | 0.461 | 0.044 / 0.000 |
| barts s2 | 0.909 | 0.748 | 0.887 | 0.627 | 0.022 / 0.000 |
| sestino_museum s1 | 0.824 | 0.594 | 0.830 | 0.534 | 0.156 / 0.134 |
| sofia_church s1 | 0.725 | 0.570 | 0.819 | 0.542 | 0.209 / 0.017 |
| dunnottar s4 | 0.663 | 0.471 | 0.674 | 0.497 | 0 / 0 |
| bannerman s0 | 0.573 | **0.670** | 0.534 | **0.621** | 0 / 0 |
| redeemer s0 | 0.610 | 0.529 | 0.749 | 0.559 | 0 / 0.028 |
| liberty s0 | 0.477 | **0.694** | 0.669 | **0.673** | 0.023 / 0.051 |
| pisa s0 | 0.712 | **0.753** | 0.677 | 0.614 | 0 / 0 |
| fushimi s0 | 0.837 | 0.762 | 0.653 | 0.633 | 0.052 / 0.007 |

**结论：10 个场景中有 7 个，Seen2Map 的蓝色面积更大。**

另外 3 个场景 MAGICIAN 的蓝色面积更大：
- **Bannerman s0、Liberty s0**：预先就知道 MAGICIAN 同样快或更快。
- **Pisa s0**：官方 Cov@20 是 Ours 高（0.677 vs 0.614），但在这个视角下，MAGICIAN 早期看到的斜塔和教堂正面更多。Ours 的斜塔大部分要到后期才看到，甚至从未看到（浅灰），Final 也是 MAGICIAN 高（0.935 vs 0.903）。

没有为了让蓝色更多而换视角或改颜色。

## 守卫（全部通过）

- 记录与 episode 文件的 executed_keys 相同；svc 的 pose_idx 等于 executed key。
- svc 的 cam_center 与位姿表 C 的差 ≤ 1.5e-5。
- t = 0 的存储深度与重渲染逐位相同：mask 一致率 1.0，最大深度差 0.0，两种方法、10 个场景都满足，St. Sofia 也一样。
- 合图里的 Cov@20 / Final 与 `selection.csv` 一致。

## 已知问题与注意

**1. 着色规则比官方覆盖率严格。** 这里与 Fig. 1 / Fig. S4 相同，用逐表面的阴影图测试。官方覆盖率和 Fig. 6 的掩码则不同：一个 GT 点只要离某个观测采样点 1 个单位以内，就算覆盖。

后果是，细的结构只看到一侧时，在官方指标里两侧都算覆盖，但在本图里只有看到的那一侧算。

例子：Christ the Redeemer s0。
- Ours 在第 16–20 步从 x = −16 一侧看到了塑像（svc 采样点核对），按官方规则第 20 步时 y > 45 的 GT 点有 66 % 已覆盖（Fig. 6 v3 掩码），Fig. 6 v5 中 Ours 一行显示的就是这块区域。
- 本图从 −z 方向看塑像正 / 背面，按阴影图测试，这一面在第 21–50 步才被直接看到，所以 Ours 的塑像是绿色。
- 读者对照 Fig. 6 时可能会疑惑。图注里写明了"surface directly observed"。

**2. 单步往返没有画出来。** 所有 sweep 显示曲线都如此（teaser 也一样）。Seen2Map 在 Redeemer、Liberty、Pisa 上各有 13–14 步落在这类尖刺上。

**3. 路径被遮挡。** St. Sofia 的 Ours 路径有 21 % 在 ROI 表面后面，画淡了，主要是画面上方被墙挡住的一段。

**4. 内嵌栅格较大。** pdf 3.5 MB，与 Fig. S4 相当。

## 图注（英文草稿）

> **Figure S3. Seen2Map observes the object faster than MAGICIAN.** Ten Macarons++ scenes that are not shown in Fig. 1 (nine Table 1 scenes and St. Sofia), one official start each. Per scene, we take the start whose Cov@20 difference (Seen2Map − MAGICIAN) is closest to that scene's median over its starts; starts that begin inside the mesh are excluded. This is a typical start, not the best one, and the cases where MAGICIAN is as fast or faster (Bannerman Castle, Statue of Liberty) are kept. Both panels of a scene use the same camera, and only the evaluation region (the coverage domain) is drawn. Surface colour: the step at which the surface is first directly observed by the executed views (blue 0–20, green 21–50, yellow 51–70, red 71–100; light grey: never observed). Lines: the executed camera path, coloured by step (white circle = start, red dot = step 100), drawn faded where it passes behind the surface. Paths are smoothed for display: corners of the pose-grid path are rounded and one-step back-and-forth moves are not drawn. Excluding those moves, every executed position lies within 0.83 grid steps of the drawn curve (median 0.07–0.27). Numbers: official coverage after 20 steps and after 100 steps; the higher value of the pair is in bold. Barts, Sestino Museum and St. Sofia are interiors, rendered with back faces culled. Views of Manhattan Bridge, Barts, Christ the Redeemer and Pisa follow Fig. 6, and Sestino Museum follows Fig. S4. The other five use a fixed geometric rule that does not look at the colours. \*St. Sofia is run under protocol v1.1 (supplementary only) and is not part of Table 1.

## 重现

```bash
bash work_dirs/cvpr_results/supplementary/renders/fig3/render_all.sh     # GPU 0，逐个串行，约 10 分钟；St. Sofia 自动经 b3_launch.py
cd experiments/cvpr_results/supplementary/fig/fig3
CUDA_VISIBLE_DEVICES= env -u LD_PRELOAD -u PYTHONPATH /bsuscratch/jiahuizhang/envs/magician/bin/python fig3_curve_dev.py
/bsuscratch/jiahuizhang/envs/seen2scene/bin/python fig3_compose.py            # -> fig3_v1.{pdf,png}, panels/, fig3_v1_stats.json
```

## v2（用户 2026-11-21：更宽、更紧凑，两行 × 三个例子）

`fig3_compose_v2.py` → `fig3_v2.{png,pdf}`。只重新拼图，渲染不变。

- **版式**：整页宽 figure*，6.875 in，高约 2.9 in。
  - 每行 3 个例子，每个例子占两列（Seen2Map | MAGICIAN），共 6 列 × 2 行。
  - 列间距和行间距都收紧，数字字号 6 pt。
- **场景**：只保留正文所有图都没用过的 6 个场景，起点仍按 `selection.csv`（按结果中位数选，未改）。
  - 去掉的 4 个及其在正文中的位置：
    - Christ the Redeemer、Pisa、Manhattan Bridge、Barts 出现在正文 Fig. 3；
    - 正文 teaser 用的是 Alhambra / Colosseum / Pantheon / Eiffel / Neuschwanstein；
    - 正文 Fig. 5 用的是 Colosseum。
  - 留下的 6 个按 `selection.csv` 顺序排列：
    - 第一行：Sestino Museum s1、St. Sofia s1\*、Dunnottar Castle s4；
    - 第二行：Bannerman Castle s0、Statue of Liberty s0、Fushimi Inari s0。
  - 其中 Bannerman、Liberty 是 MAGICIAN 的 Cov@20 同样快或更快的例子，按规则保留。

## v3（用户 2026-11-21，当前版本）

`fig3_compose_v3.py` → `fig3_v3.{png,pdf}`，相对 v2 改了三处：
- **标题**：只写场景名，去掉 ", start k" 和 St. Sofia 的星号。
- **脚注**：图例下面的 St. Sofia 协议说明删掉，这类说明放进 caption 或正文。
- **Statue of Liberty 视角**：
  - 从规则选出的方位角 150° / 仰角 55° 转到 120° / 45°（用户要求"再转一点"），渲染为 `f3_liberty_s0_v3`。
  - 先试过 120° 和 180° 两个方向：120° 能看到雕像正面和举火炬的手臂；180° 是背面。

## v4（用户 2026-11-21：两个例子一行 × 三行，占大半页）

`fig3_compose_v4.py` → `fig3_v4.{png,pdf}`。

- **尺寸**：6.875 × 6.48 in（figure*），加上图注约占一整页。
- **版式**：每行 2 个例子，共 4 列（Seen2Map | MAGICIAN | Seen2Map | MAGICIAN），3 行。
- **面板**：1.66 in 正方形（宽高比 1.0，v3 为 0.82）。
- **字号**：标题、表头 8 pt，数字 7 pt。
- **数据与顺序**：场景、起点、渲染（含 Liberty 120° / 45°）与 v3 相同。按 `selection.csv` 顺序排列：
  - Sestino Museum | St. Sofia；
  - Dunnottar Castle | Bannerman Castle；
  - Statue of Liberty | Fushimi Inari。

## v5（用户 2026-11-21：只用所有方法都没训练过的 6 个场景，当前版本）

`select_fig3_v5.py` → `selection_v5.csv`；`fig3_compose_v5.py` → `fig3_v5.{png,pdf}`。版式同 v4（三行 × 两个例子，6.875 × 6.48 in）。

### 为什么换场景

v4 的 6 个场景中，Dunnottar、Bannerman、Liberty、Fushimi 是两种方法共同的训练场景：我们的 Train-6 ⊂ MAGICIAN 的 8 个训练场景。只有 Sestino 和 St. Sofia 是未见的。用户要求只放没见过的场景。

### 场景与起点

- **场景**：正文的 Unseen-6，即 Alhambra、Neuschwanstein、Eiffel、Bridge、Barts、Sestino。St. Sofia 也未见，但属于补充协议、不在 Table 1，所以不用。
- **起点规则**：沿用 v1 规则（Ours − MAGICIAN 的 Cov@20 差最接近场景中位数的起点；排除网格内部的起点）。另外**先声明再选**，再排除一类起点：正文图里已经展示过的。
  - teaser：Alhambra s1、Eiffel s2、Neuschwanstein s3；
  - 正文 Fig. 3：Eiffel s2、Bridge s3、Barts s0。
- **入选**：

  | 场景 | 起点 | 来源 |
  |---|---|---|
  | Alhambra | s0 | 新渲染 |
  | Neuschwanstein | s0 | 新渲染 |
  | Eiffel | s1 | 新渲染 |
  | Bridge | s0 | 新渲染 |
  | Barts | s2 | 复用 v1 渲染 |
  | Sestino | s1 | 复用 v1 渲染 |

### 视角

| 场景 | 视角 | 来源 |
|---|---|---|
| Bridge | 0 / 20 | 正文 Fig. 3（fig6_v5） |
| Eiffel | 180 / 45 | 正文 Fig. 3（fig6_v5） |
| Barts | 315 / 35，剔除背面 | v1 |
| Sestino | 45 / 35，剔除背面 | v1 |
| Alhambra | 240 / 35 | 3/4 规则搜索 |
| Neuschwanstein | 60 / 45 | 3/4 规则搜索 |

- **渲染方式**：gpu113，每卡 1 个进程。

### 数字

| 场景 | Cov@20（Ours / MAG） | Final（Ours / MAG） |
|---|---|---|
| Alhambra | 0.571 / 0.557 | 0.867 / 0.872 |
| Neuschwanstein | 0.493 / 0.388 | 0.941 / 0.944 |
| Eiffel | 0.774 / 0.709 | 0.914 / 0.931 |
| Bridge | 0.770 / 0.670 | 0.944 / 0.963 |
| Barts | 0.887 / 0.627 | 0.999 / 0.998 |
| Sestino | 0.830 / 0.534 | 0.992 / 0.922 |

- **Cov@20**：6 个场景都是 Ours 高。
- **Final**：4 个场景 MAGICIAN 略高，与正文"Final 差异不显著"一致。图注不要写成"全面更好"。

## v6：成功例（`fig3_v6`）+ 失败例（`fig3_v6_failure`）（用户 2026-11-23）

这次是**按结果挑选**的例子，与 v1–v5 不同。图注必须写明这一点，并引用 `all_starts_all14.csv`（全部 70 个起点）。在 66 个有效起点中，Seen2Map 的 Cov@20 更高的有 48 个，Final 更高的有 36 个。

### 选例规则

`select_fig3_v6.py` 在渲染之前就已固定：
- **候选范围**：14 个场景 × 5 个起点，排除网格内部的起点。
- **成功例（6 个）**：
  - 另排除正文图里展示过的"场景 + 起点"，以及 Christ the Redeemer 整个场景（用户 11-21 的要求）；
  - 要求 Ours 的 Final ≥ MAGICIAN；
  - 每个场景取 Cov@20 领先最多的起点，按领先幅度取前 6。
  - 结果：Dunnottar s2、Sestino s3、Pantheon s2、Liberty s1、Barts s3、Pisa s2。
- **失败例（2 个）**：Cov@20 落后最多的 2 个场景，即 Pantheon s0（−0.249）和 Alhambra s3（−0.247）。

### 视角

`fig3_render_v6.py` 做对比搜索：
- 网格为 12 个方位 × 4 个仰角。
- 打分 = 前 20 步 Ours 看到的可见比例 − MAGICIAN 看到的比例；失败例取相反数。
- 只在填充度 ≥ 0.6 × 最大填充度的视角里选。
- 选定视角后，由 `fig3_render.py` 原样渲染。
- 每个场景的搜索表在 `renders/fig3/search/<scene>_s<k>_contrast.csv`。

### 版式

- 成功例：同 v5，3 行 × 2 个例子。
- 失败例：单行 2 个例子，6.875 in 宽。

### 失败原因诊断

数据见 `failure_diagnose.py` → `failure_diagnostics.jsonl`。下表为前 20 步：

| 例子 | 初始覆盖 | Ours 最远离起点 | Ours 停滞步 | MAG 最远离起点 | MAG 停滞步 |
|---|---|---|---|---|---|
| Pantheon s0（失败） | 0.043 | 29 | 3 | 84 | 0 |
| Alhambra s3（失败） | 0.011 | 23 | 7 | 85 | 0 |
| 6 个成功例 | 0.000–0.032 | 16–71 | 0–5 | 17–121 | 0–16 |

停滞步 = 单步新覆盖 < 0.002。

**结论**：

1. **起点本身不是主因。**
   - 同一起点 MAGICIAN 表现正常。
   - 成功例里也有很多"在评测框内、初始覆盖只有 0–3 %"的起点。
2. **共同模式是"开局局部打转"。**
   - 起点位于密集结构中间、几乎没有已观测上下文时，两步前瞻只在网格邻居里搜索。它反复选择附近"预测有新表面、实际增益很小"的视角：
     - Alhambra s3 前 20 步里有 7 步停滞；
     - 它选的视角射线全部进入未知区域（7296 / 7296）；
     - 有 2 步预测值高于中位数但几乎没有新覆盖。
   - MAGICIAN 的 beam 搜索走更长的路径，很早就绕到建筑另一侧（离起点 84–85）。
3. **Pantheon 是 MAGICIAN 的训练场景**（我们没有训练过），这对 MAGICIAN 有利。
4. **两例都在中后期追回**：Pantheon 的 Final 是 Ours 更高（0.872 vs 0.848）；Alhambra 的 Final 略低（0.824 vs 0.855）。
5. **预测与实际收益的秩相关不能区分成败**：失败例 0.50 / 0.61；成功例 0.16–0.88，Liberty 只有 0.16 却是成功例。所以不能把失败直接归因于预测错误，更准确的说法是"短视野 + 缺乏上下文时的局部陷阱"。

## v7（用户 2026-11-23，当前版本）

- **成功例**：`fig3_compose_v7.py` → `fig3_v7`。
  - 规则在 v6 基础上加一条 "Seen2Map Final ≥ 0.85"：Pantheon s2 两种方法覆盖都很低，用户不要。
  - 按原规则顺延为 **Neuschwanstein s1**（ΔCov@20 +0.172，Final 0.935 / 0.930），对比视角 210 / 45。
  - 其余 5 个与 v6 相同。
- **失败例**：`select_fig3_v7.py` + `fig3_render_v6.py --mode failure --horizon 100 --with_dv2`（`fig3_render_3m.py`）+ `fig3_compose_v7_failure.py` → `fig3_v7_failure`（6.875 in 单行）。
  - **规则**：最终覆盖相对 MAGICIAN 落后最多的一条，即 **Colosseum s4**，Final 0.623 vs 0.876。前三名都是 Colosseum（s4、s1、s2）。
  - **画面**：三格轨迹，依次为 Seen2Map | Seen2Map + 可见性约束（补充 A3 的 V3-T0-DV2）| MAGICIAN；第四格是覆盖率曲线。
  - **视角**：对比搜索按第 100 步算（MAGICIAN 96 % vs Ours 37 % 的可见区域）。
- **为什么换掉 v6 的失败例**：v6 的失败例（Pantheon s0、Alhambra s3）是前期落后、后期追回，图上看不出明显问题。
- **Colosseum s4 的机制**：覆盖平台期。
  - 从第 28 步起覆盖率停在 0.60，之后 72 步中 69 步新增 < 0.002。
  - 规划器对所选视角的预测收益没有下降（中位 525，开局 589）。
  - 之前的分析（Experiment E / E3、几何审计）表明：这些"新表面"大部分在已观测表面之后，遮挡物多在评测框 / 规划地图之外，规划器"看穿"了它们。
  - 可见性约束（D-v2）用真实观测的射线足迹排除这类视角，同一起点 Final 0.871。

## v8 失败例（用户 2026-11-23，当前版本；更正 v7）

- **`fig3_compose_v8_failure.py` → `fig3_v8_failure`**：去掉 "Seen2Map + visibility constraint" 一格和对应曲线。只剩 Seen2Map | MAGICIAN 两格，加上两条覆盖曲线。
- **为什么删**：论文系统（V3-T0 + D1）不使用可见性约束（D-v2）。D-v2 只在补充 A3 里作为消融出现。v7 把它画进失败图、并称"同时说明了解决办法"，这种说法不对。
- **失败原因的正确表述**：
  - Colosseum 的网格是整片城市（362 × 144），评测框（104 × 82 × 34）只包含竞技场。相机 96 % 的位置在框外。
  - 框外的建筑、树和拱门挡住了 25–85 % 射向框内的射线。
  - Seen2Map 的地图和训练标签只覆盖评测框内部：射线在进入网格前被挡住时标为 BLOCKED，不计损失。所以规划器不知道这些遮挡物，以为视线能穿过去，把这些视角估值过高，导致平台期。
  - 来源：几何审计（`cvpr_results/geometry_roi_audit/`）、Experiment E / E3。
  - 这属于论文的局限：只建模目标区域内部。不是数据集错误，而是这类"场景远大于目标区域、框外有遮挡"的设定触发了这个局限。
- **另一个因素**：Colosseum 是 MAGICIAN 的训练场景。

## v9 失败例（用户 2026-11-23，当前版本）

**图**：`fig3_compose_v9_failure.py` → `fig3_v9_failure`。去掉覆盖曲线格，只保留 Seen2Map | MAGICIAN 两格；宽裁剪（ASP 0.62），6.875 in 单行。

**s4 的轨迹核对**（官方记录 + 位姿表；方位按 45° 分成 8 个扇区）：
- **Seen2Map**：
  - 101 个位置中有 98 个落在相邻 2 个扇区，只在竞技场的一侧（远侧）；
  - 第 28 步后高度中位数 12，MAGICIAN 是 28；
  - 94 % 的位置在评测框外；
  - 平台期实际增益的中位数为 0，但所选视角的预测收益中位数仍有 525（前 28 步是 603）。
- **MAGICIAN**：8 个扇区都到过，绕到了近侧。
- **结果**：近侧外立面 Seen2Map 一直没看到（图中灰色）。

### v9 失败例：为什么"往回走"（2026-11-23；数据来自规划器日志 + 位姿表，只读）

**动作空间**：位姿网格是 14 × 5 × 14 个位置（水平格距 10，高度 4 / 12 / 20 / 28 / 36）× 5 个俯仰 × 10 个朝向。每一步只能平移到相邻一格，或原地改一次俯仰 / 朝向，所以每步只有 2–9 个候选。

**Seen2Map 的路径**：
- 整个 episode 的 k（z 方向）一直在 9–13，也就是沿竞技场 +z 一侧的边走。
- 约第 35 步走到角上 (13, ·, 13)，然后沿同一条边往回走（i 从 13 回到 4）。
- 高度降到 j = 0–1（4–12）。
- **MAGICIAN 对比**：k 从 12 一路走到 0 再回到 11，i 从 0 走到 13，高度保持 j = 2–4，绕了一整圈。

**往前绕的候选一直存在，只是排名低**：
- 平台期 72 步中，有 54 步存在"离开 +z 边、往另一侧绕"的候选，只被选中过 1 次。
- 它的两步价值通常只有所选候选的 0.69 倍（IQR 0.54–0.78）。
- 角上的例子：
  - 第 36 步：往前 1137，所选 1226；
  - 第 44 步：往前 803，所选 1138。

**所选视角的价值是虚高的**：平台期所选视角的预测值中位数是 525，实际增益中位数是 0。

**两个原因叠加**：
1. 已走过那一侧的低空视角估值虚高。这些视角在评测区域外，区域外的遮挡物不在地图里。
2. 两步前瞻只看 1–2 格（10–20），而要绕到近侧需要约 10 步，近侧外立面的价值在视野内看不到。

**普遍性**：全部 70 条里，"早期卡住并且最终明显落后"的只有 Colosseum s1 / s2 / s4（s3 较轻，0.811 vs 0.874）；其他 13 个场景没有。

**说明**：Neuschwanstein s2 在网格内部，已排除；Pantheon s4 后期追平，0.839 vs 0.843。

## v10 失败例：一行小图，室外 + 室内（用户 2026-11-23，当前版本）

**图**：`fig3_compose_v10_failure.py` → `fig3_v10_failure.{png,pdf}`。6.875 × 1.92 in，四格等高：[Colosseum：Seen2Map | MAGICIAN] [MP3D：Seen2Map | MAGICIAN]。格下标注 Cov@50 · Final，每对中较高者加粗。

**室内选例规则**：在 HO-12（正文室内范围，24 条 episode）中，取前期落后 MAGICIAN 最多的一条。按 Cov@20 和 Cov@50 排都是第 1：**QUCTc6BB5sX 第 0 层、起点 31**，Cov@20 −0.083，Cov@50 −0.301。这一条也是 Fig. 6 v1 当时的"最不利室内例子"。

**数据**：`indoor_failure_analysis.py`。
- 两种方法 150 步内每个 GT 点的首次观测步；C_obs 曲线逐步复算，与记录一致（≤ 1e-9）。
- 房间分区：MP3D .house 的区域框。这一层共 5 个区域：走廊 ×2、楼梯、车库、餐厅。车库最大，可见 GT 点 108k，约占已分区点的 46 %。
- 结果写在 `indoor_failure_QUCTc6BB5sX_L0_S31.json`。

**渲染**：`indoor_failure_render.py`（magician 环境，gpu113，1 个进程）。
- 网格：Fig. 6 v4 的室内显示网格（真实纹理，去掉 2 m 以上的天花板），剔除背面，正交相机。
- 视角：对比搜索，取第 50 步差异最大的视角，结果为方位 270 / 仰角 75。
- 首次观测分档（室内）：0–20 | 21–50 | 51–100 | 101–150。路径颜色按"步数 / 150"。
- 输出：`work_dirs/.../renders/fig3/f3v10_indoor_QUCTc6BB5sX_L0_S31.npz`。

**机制**（数据见 json）：
- **起点**：在一条小走廊里。第一帧看到的车库表面是 0 %（走廊 14 %，楼梯 9 %）。
- **MAGICIAN**：
  - 第 20 步前后进入车库，第 50 步看到车库的 94 %；
  - 之后 100 步一直留在车库，餐厅只看到 2 %，另一条走廊 25 %；
  - Cov@50 0.653，Final 0.676。
- **Seen2Map**：
  - 先沿看得见的走廊去了餐厅：第 50 步餐厅看到 98 %，车库只有 1.6 %；
  - 约第 75 步才进入车库，第 100 步看到车库的 87 %；
  - Cov@50 0.352，Final 0.899。
- **结论**：失败集中在前期，表现为房间之间的转移被推迟。这一层最大的房间藏在隔墙后面，开局一帧里完全没有它的线索；生成先验只能依据看得见的局部（走廊、餐厅）。

## v11 失败例（用户 2026-11-23，当前版本）

`fig3_compose_v11_failure.py` → `fig3_v11_failure.{png,pdf}`。

与 v10 只差右半边标题：楼层名改由 `supp_data.mp3d_label` 生成，与逐场景表 v11 / Fig. 2 v3 用的是同一个函数，结果为 "MP3D QUCTc L0 (indoor, 150 steps)"。左半边 Colosseum、渲染和数值都没有变。
