# Video 2：网站 "Exploration" 一节（2026-12-05）

**用途**：网页分左右两栏，左边室内（Matterport3D，MP3D），右边室外（Macarons++），每栏一个视频，展示 Seen2Map 的探索过程。只有我们的方法，不做对比（对比在 Video 1 / 首页 teaser）。

## 输出

| 栏 | 文件夹 | 视频 |
|---|---|---|
| 左：室内 | `indoor/` | `video2_indoor_v1.mp4`（母版）、**`video2_indoor_v1_web.mp4`**（网页用）、`_poster.jpg`、`_sheet.jpg`、`_episodes.json` |
| 右：室外 | `outdoor/` | `video2_outdoor_v1.mp4`（母版）、**`video2_outdoor_v1_web.mp4`**（网页用）、`_poster.jpg`、`_sheet.jpg`、`_episodes.json` |

- 母版：1440 × 1080（4:3，适合半栏宽度），30 fps，H.264 crf 18。
- 网页版：960 × 720，crf 25，文件头在前（边下边播）。
- 视频以白色开始、以白色结束，可以无缝循环。
- poster 是第一个 episode 的最后一帧。

网页用法（每栏）：
```html
<video src="indoor/video2_indoor_v1_web.mp4" poster="indoor/video2_indoor_v1_poster.jpg" autoplay muted loop playsinline></video>
```

## 选哪些 episode（`select_video2.py` → `selection.csv`，先定规则再看渲染）

只用没有任何方法训练过的场景。

### 室外：Macarons++

- **场景池**：Unseen-6 中的外景，即 Alhambra、Neuschwanstein、Eiffel、Bridge。
  - Barts 和 Sestino Museum 是室内大厅（作图时要剔除背面），不放进"室外"一栏。
- **排除的起点**：位于网格内部的起点，即 alhambra s2、neuschwanstein s2 / s4。
- **规则**：每个场景取 Seen2Map AUC@100 最高的起点（官方覆盖率），共 4 段。

### 室内：Matterport3D

- **场景池**：HO-12，即 5 栋 val 房屋的 12 层，从未用于训练或选择，每层 2 个起点。
- **规则**：
  - 每栋房屋取 Seen2Map 最终覆盖率（C_obs，第 150 步）最高的一条；
  - 再取这个值最高的 3 栋，得到 3 栋不同的建筑。

| 栏 | episode | 步数 | AUC | Cov@20 | Final |
|---|---|---|---|---|---|
| 室外 | Neuschwanstein Castle s1 | 100 | 0.796 | 0.610 | 0.935 |
| 室外 | Eiffel Tower s4 | 100 | 0.827 | 0.778 | 0.946 |
| 室外 | Alhambra s4 | 100 | 0.725 | 0.596 | 0.864 |
| 室外 | Manhattan Bridge s1 | 100 | 0.834 | 0.786 | 0.960 |
| 室内 | oLBMN L1, 起点 36 | 150 | 0.684 | 0.377 | 0.964 |
| 室内 | QUCTc L0, 起点 31 | 150 | 0.573 | 0.241 | 0.899 |
| 室内 | TbHJr L1, 起点 114 | 150 | 0.596 | 0.285 | 0.802 |

- 这是**按结果挑的展示片段**（每栋 / 每个场景里最好的一条）。网页文字如果提到，应写"selected episodes"。
- HO-12 的 24 条里，Seen2Map 的最终覆盖率范围是 0.20–0.96。
- QUCTc L0 起点 31 就是补充材料失败案例图里的那一条：前 50 步慢于 MAGICIAN，但最终 0.899 高于 MAGICIAN 的 0.676。

## 画面

每个 episode 一个固定总览视角：
- **室外**：Fig. 3 v5 / Video 1 的 "3/4 规则"取视角，即方位角 {30, 60, 120, 150, 210, 240, 300, 330} × 仰角 {35, 45, 55}，取 fill × vis 最大者，按视频面板的宽高比渲染。
- **室内**：Fig. 6 v4 的室内显示网格，即真实纹理、去掉天花板以上的面、剔除背面、正交相机。
  - 视角在方位角 0–315（步长 45）× 仰角 {60, 75} 里选；
  - 得分 = ROI 像素 ÷（ROI + 路径的外框按面板宽高比放大后的面积）× 路径可见比例，只看 Seen2Map。

动画：
- **着色**：被评估的表面先是浅灰轮廓，每个表面在 Seen2Map **第一次观测到它的那一步**刷上颜色（Fig. 1 skin4 的 4 档颜色，保留纹理明暗），每步之间线性淡入。
  - 首次观测规则：室外与 Fig. 3 相同（存储深度的阴影图测试）；室内与 Fig. 3 失败案例 / Fig. 6 相同（mp3d_sim C_obs，重算的覆盖曲线与记录逐位相等）。
- **路径**：平滑路径（Fig. 3 的带状线）画到当前步，起点是白色圆点。
- **相机视锥**：智能体的相机视锥沿路径移动，每 1/4 步一个采样；朝向取执行位姿的 R[:, 2]，视场与传感器相同（256 × 456，短边 60°）；被表面挡住的边画成虚线。
  - 室外检查：用存储的相机参数重建总览相机，把位姿表的相机中心投影回去，与 Fig. 3 渲染里存储的 traj_xy 一致（误差 0.0 px）。
- **颜色分档**：
  - 室外（100 步）：0–20 / 21–50 / 51–70 / 71–100，与论文相同；
  - 室内（150 步）：取 episode 的相同比例，即 0–30 / 31–75 / 76–105 / 106–150。
  - 底部进度条随步数填色，同时就是图例。
- **文字**：
  - 左上角 "Seen2Map"；
  - 顶部场景名（室内写 "Matterport3D · oLBMN L1"，与论文表格的缩写一致）；
  - 下一行 "Step n / T · Coverage c %"：室外是官方覆盖率，室内是 C_obs，与 Table 1 同源。
- **室内背景层**：渲染到但不在评估集合里的表面（主要是地板）画成更浅的灰色，房间轮廓才完整；不参与着色。
- **时间轴**（30 fps）：
  - 每段先停在第 0 步 0.7 s；
  - 室外 8 s 走完 100 步，室内 10 s 走完 150 步；
  - 停 1.6 s；
  - 段与段之间经白色淡出淡入。

## 脚本（都是只读：不跑模型、不重新模拟）

| 步骤 | 脚本 | 环境 |
|---|---|---|
| 1 | `select_video2.py` → `selection.csv` | seen2scene，CPU |
| 2 | `video2_indoor_firstseen.py <case> ...`：室内 Seen2Map 每个 GT 点的首次观测步数、相机中心、旋转，复用 `fig3/indoor_failure_analysis.run`，含逐位检查 | seen2scene，CPU，3 条约 40 s |
| 3 | `run_video2_render.sh` → `video2_render.py outdoor <scene> <k>` / `indoor <case>`：总览渲染 + 视锥 | magician，每卡 1 进程、2 线程 |
| 4 | `video2_compose.py indoor` / `outdoor`：合成、网页版、poster、缩略图 | seen2scene，CPU |

- **渲染中间文件**：`work_dirs/cvpr_results/supplementary/video2/`。
- **室外总览原图**：`renders/fig3/v2vid_<scene>_s<k>.npz`，由 `fig3_render.py` 生成，脚本本身未改动。

## v1 结果（2026-12-05）

| 栏 | 时长 | 母版 1440 × 1080 | 网页版 960 × 720 |
|---|---|---|---|
| 室内 | 38.0 s（3 段，1140 帧） | 3.6 MB | 1.3 MB |
| 室外 | 42.7 s（4 段，1280 帧） | 4.0 MB | 1.4 MB |

固定视角的画面变化少，所以母版本身就很小，直接放网页也可以。

**检查**：
- 室外：重建的总览相机把位姿表的相机中心投影回去，与 Fig. 3 渲染里存储的 traj_xy 完全一致（误差 0.0 px）。
- 室内：重算的 C_obs 曲线与 EXP7 记录逐位相等，svc 相机中心 = −R T（误差 < 3e-5）。
- 每段片尾的覆盖率等于 selection.csv 里的 Final。

**看画面时注意**：QUCTc L0（室内第 2 段）左上角的车库很大，在第 76–105 步才进去，所以片尾大面积是黄色，中间夹着零星绿点（早期透过门洞看到的少数 GT 点）。数据是真实的，但不如另外两段干净。

**可选替换**（需要用户决定）：oLBMN L2 起点 50，Final 0.911。它是论文 Fig. 3 里的 "MP3D Scene 1"，换上后网页与论文一致，但和第 1 段是同一栋房子，违反"每栋取一条"的规则。

## v2（用户 2026-12-05：每栏 3 个独立视频，网页上用选择按钮切换；室外视角要选好）

v1 的文件保留不动。v2 每个 episode 单独一个视频，以白色淡入、以白色淡出，可以循环；第 100 / 150 步后在最终地图上停 2.5 s。

| 栏 | 文件（在 `indoor/`、`outdoor/` 下） | episode | 视角 | 时长 | 母版 / 网页版 | Final（我们 / MAGICIAN） |
|---|---|---|---|---|---|---|
| 室外 1 | `video2_v2_outdoor1_neuschwanstein` | Neuschwanstein s1 | az 270 el 25 | 11.6 s | 1.26 / 0.44 MB | 93.5 / 93.0 % |
| 室外 2 | `video2_v2_outdoor2_eiffel` | Eiffel s3 | az 240 el 15 | 11.6 s | 0.60 / 0.22 MB | 94.5 / 93.0 % |
| 室外 3 | `video2_v2_outdoor3_bridge` | Bridge s1 | az 60 el 25 | 11.6 s | 1.12 / 0.37 MB | 96.0 / 96.1 % |
| 室内 1 | `video2_v2_indoor1_oLBMN_L1` | oLBMN L1, 起点 36 | v1 规则 | 13.6 s | 1.33 / 0.47 MB | 96.4 / 50.4 % |
| 室内 2 | `video2_v2_indoor2_oLBMN_L2` | oLBMN L2, 起点 50（论文 Fig. 3 "MP3D Scene 1"） | v1 规则 | 13.6 s | 1.38 / 0.49 MB | 91.1 / 40.8 % |
| 室内 3 | `video2_v2_indoor3_TbHJr_L1` | TbHJr L1, 起点 114 | v1 规则 | 13.6 s | 1.21 / 0.45 MB | 80.2 / 70.5 % |

每个视频有 `.mp4`（1440 × 1080 母版）、`_web.mp4`（960 × 720）和 `_poster.jpg`（最终地图）。清单在 `<栏>/video2_v2_<栏>_episodes.json`。

### 怎么选的（`select_video2_v2.py` → `selection_v2.csv`，脚本开头写了全部理由）

**室外 episode**：
- 场景池：Unseen-6 外景，去掉网格内部起点，再去掉首页 teaser 已经用过的起点（bridge s3、eiffel s4），避免网页重复。
- 每个场景取 AUC@100 最好的起点，按这个 AUC 取前 3 个场景：Bridge s1 0.834、Eiffel s3 0.820、Neuschwanstein s1 0.796。
- Alhambra s4（0.725，Final 0.864）落选。

**室外视角**：不再用 v1 的自动 3/4 规则，改为人工从候选里挑。
- 新渲染器 `video2_render_outdoor_v2.py`：构图只用 Seen2Map 路径加评估框。v1 的构图还包含 MAGICIAN 的路径，画面会偏大。
- 每个 episode 先渲染 48 个候选视角：方位角 0–330（步长 30）× 仰角 15 / 25 / 35 / 50，画最终地图和路径（`work_dirs/.../video2/views/<scene>_s<k>_{a,b}.jpg`）。
- 再把几个候选放大对比（`_preview.jpg`）。挑选标准：
  - 低仰角下轮廓好认；
  - 物体在画面里占得大；
  - 路径大部分可见（≥ 0.9）；
  - 选能看到后期才观测到的那一面，这样视频里颜色有变化。

结果：
- **Neuschwanstein**：塔楼所在的立面，先蓝后绿。对面一侧几乎全是蓝色，视频里看不出变化。
- **Eiffel**：低角度 3/4 视角，塔身完整，上段绿色，塔脚拱门黄色。
- **Bridge**：近处的桥塔在前，桥面和吊索向远处延伸，远塔附近有绿色和红色。

**室内**：视角沿用 v1（用户认为没问题）。
- 候选：Seen2Map Final ≥ 0.75 的 6 条，并排看第 30 / 75 / 150 步（`views/indoor_candidates.jpg`）。
- 选中：
  - oLBMN L1 起点 36：Final 最高（0.964），画面干净；
  - TbHJr L1 起点 114：蓝 → 绿 → 红的过程清楚；
  - oLBMN L2 起点 50：论文 Fig. 3 的 MP3D Scene 1，候选里比 MAGICIAN 领先最多（0.911 vs 0.408），和论文一致。
- 落选：
  - QUCTc L0：车库后期才进，满屏散点；
  - oLBMN L1 起点 78：和起点 36 是同一层；
  - TbHJr L1 起点 112：画面杂乱。
- oLBMN 选了两层（两层平面不同），放宽了 v1 "每栋一条"的规则。

### 检查

- 室外三个视角下，最终地图里被观测到的 ROI 像素占 86–99.6 %（Neuschwanstein 有一些从未观测到的崖面，显示为浅灰）。
- 路径可见比例：Neuschwanstein 0.996、Eiffel 0.909、Bridge 1.0。
- 首次观测规则、覆盖率数字与 v1 / Table 1 同源；片尾覆盖率等于 selection_v2.csv 的 Final。

### 生成

1. `python select_video2_v2.py`
2. `video2_render_outdoor_v2.py views|preview|final <scene> <k> ...`（magician，每卡 1 进程）。室内渲染 / 首次观测沿用 v1 的脚本。
3. `python video2_compose.py indoor --v2`、`outdoor --v2`
