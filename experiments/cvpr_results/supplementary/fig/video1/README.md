# Supplementary Video 1：试做（2026-11-20）

左边是 Seen2Map (Ours)，右边是 MAGICIAN。两边用同一场景、同一起点、同一时间轴，逐步播放 100 步探索。
着色规则与 Fig. 1 / Fig. 3 相同：
- 表面按首次被观测的步数上色：蓝 0–20、绿 21–50、黄 51–70、红 71–100；
- 保留纹理亮度作为明暗。

## 两个版本

| 版本 | 文件 | 画面 |
|---|---|---|
| **v1**：地图逐步长出 | `video1_v1_<scene>_s<k>.mp4`（39 s） | 只画已经观测到的表面，没看到的表面不存在（被它挡住的已观测表面照样可见：K = 4 层光栅化，只合成已观测的层）。虚拟相机跟在智能体后上方，看向智能体正在看的表面；距离随智能体的观测距离（当前观测深度的中位数，下限为评测框对角线的 12 %）缩放。轨迹只画最近 8 步。第 100 步之后相机飞到 Fig. 3 的总览方向，绕最终地图转一圈，这时显示完整轨迹。 |
| **v2**：固定俯视 | `video1_v2_<scene>_s<k>.mp4`（30 s） | Fig. 3 的固定视角方向（冻结的方位角和仰角），评测框内的整个物体先画成浅灰，表面在首次被观测的那一步刷上对应颜色；智能体的相机视锥沿 Fig. 3 的平滑路径移动，已走过的路径按步数着色。 |

## 共同点

- **画面**：1920 × 1080，30 fps，H.264（crf 18）。
- **时间轴**：
  - 开头 0.8 s 停在第 0 步；
  - 每步 8 帧：相机在这 8 帧内从位姿 n 移到 n + 1；
  - 第 n 步首次观测到的表面，在相机到达位姿 n 后的半步内淡入；
  - 第 100 步之后停 0.8 s。
- **表头**：
  - 方法名；
  - "Step n / 100"；
  - Coverage：该步的官方覆盖率，即记录里的 `coverage_official`，与 Table 1 同一个数。
- **首次观测规则**：与 Fig. 1 / Fig. 3 完全相同（`f1_skin.seen`）。
  - 第 0–99 步：表面点对执行视角存储的深度做阴影图测试，只计深度 < 70；
  - 第 100 步：用位姿表的执行位姿渲染传感器深度。
- **只画评测框内的物体**：评测框 = settings.json 的 scene box × 10，与 Fig. 3 相同；室内场景剔除背面。

## 场景（试做）

Fig. 3 预定顺序（`../fig3/selection.csv`）的前两个场景，起点用 Fig. 3 已选好的（Cov@20 差值取场景中位数的起点），没有按结果另挑：
- **Manhattan Bridge s3**（室外）；
- **Barts s2**（室内）。

## 脚本

- **`video1_render.py`**（magician env，GPU，只读：不跑模型、不重新模拟）
  - 每个（场景，方法，版本）渲染一组面板帧：`f_<i>.png` 和叠加几何 `f_<i>.npz`（路径和视锥的屏幕坐标、遮挡标记），外加 `timeline.json`；
  - 输出在 `work_dirs/cvpr_results/supplementary/video1/<scene>_s<k>/<version>/<method>/`；
  - 复用 `fig3_render.py`、`render_compare.py`、`f1_skin.py`，不改它们。
- **`video1_compose.py`**（seen2scene env，CPU）
  - 左右拼接，画路径（Fig. 3 同款带状线）、视锥、表头和图例，用同一 env 的 ffmpeg 编码；
  - 另存一张 12 帧缩略图 `*_sheet.jpg`。
- **`run_all.sh`、`run_v1.sh`**：每张 GPU 1 个进程、每进程 2 线程（低线程规则）。

### 渲染时间（gpu118，L40S）

| 场景 | 每帧 | v1 共 1168 帧 |
|---|---|---|
| Bridge | 约 0.3 s | 约 6 分钟 |
| Barts | 约 1.7 s | 约 35 分钟 |

v2 只渲染一次底图，每帧只做着色，2 分钟内完成。

## v1.1（用户 2026-11-21：以后只用 v1；修正"出到房间外"；加真实时间）

输出：`video1_v1.1_<scene>_s<k>.mp4`，渲染帧在 `work_dirs/.../video1/<scene>_s<k>/v1_rt/`。

### 1. 跟随相机不再出墙

**诊断**（Barts s2，全网格不剔除，统计画面中墙背面的像素比例）：
- **智能体本身在房间内：** 两种方法的 101 个位姿全部在评测框内，执行视角的背面比例中位数为 0。
- **一个例外：** Ours 第 77–80 步的网格位姿距墙仅 0.04 单位，背面比例 0.19–0.42。这是基准位姿网格允许的位置，当时覆盖率已经 99.93 %。
- **出到房间外的是试做版的跟随相机：** 背面比例 > 0.3 的帧，Ours 占 72–75 %，MAGICIAN 占 51–53 %。

**修正**：只对室内场景（Fig. 3 中剔除背面的场景）生效。
- 从智能体位置向期望的相机位置做射线检测（9 × 9 窄视场深度图，不剔除背面），相机停在第一个表面前 0.3 个网格步长处。
- 缩放比例先做 ±12 帧的最小值滤波，再做 σ = 3 帧的高斯平滑，所以相机会在撞墙之前提前收近，不会穿墙。
- **修正后：** 背面比例 > 0.3 的帧为 0 %（最大 0.0003）。数字记在 `timeline.json` 的 `follow_camera_check` 里。
- **其他：** 视锥图标的大小随相机实际距离缩放；v1 的视锥不再填充半透明色。

### 2. 真实时间

- **时钟来源：** A2 计时重放，即同一条轨迹在独占的 L40S 上重放（EXP8-R2 协议，picks_equal 100 / 100，与主文 Table 2 v4 同源）。
- **规则：** 到达位姿 n 的时间 T_n = 前 n 步 `decision_s` 之和。两种方法共用一个时钟，各自按自己的实测规划时间推进；相机在规划第 n 步的时间内从位姿 n 移到 n + 1。
- **回放速度：** 每个场景单独取倍速，使视频约 40 s（用户 2026-11-21：完全按实时太长）。倍速 = 能让较慢一方的 100 步放进约 27.7 s 的最小整数；两种方法用同一倍速，相对快慢不变。底部一行显示该倍速。
- **结束后：** 先完成的一方停 0.8 s，然后飞到总览视角，一直环绕自己的最终地图，直到另一方也完成并转完一圈。
- **表头：**
  - 中间是共同时钟 "Planning time"；
  - 每一边显示 Step、Time、Coverage；
  - 完成后显示 "Finished 100 steps in … s"；
  - 底部一行注明计时口径。

| 场景 | Ours | MAGICIAN | 倍速 | 视频长度 |
|---|---|---|---|---|
| Barts s2 | 344 s | 717 s | 26 × | 约 40 s |
| Bridge s3 | 448 s | 533 s | 20 × | 约 39 s |

先试过 15 × 固定倍速：Barts 60 s、Bridge 48 s，用户认为太长，没有采用。

### 3. 渲染

- **复用相同帧：** 停顿帧和环绕的重复圈用硬链接复用，不重复渲染。
- **资源：** 每卡 1 个进程、2 线程（`run_v11.sh`）。

## v3（用户 2026-11-22：一个视频里依次放三个场景，当前版本）

`video1_compose_v3.py` → `video1_v3.mp4`（约 2 分钟，1920 × 1080，30 fps）和 `video1_v3_sheet.jpg`。

### 场景

依次为：

| 场景 | 类型 | 倍速 | Ours 完成 | MAGICIAN 完成 | 说明 |
|---|---|---|---|---|---|
| Barts s2 | 室内 | 26× | 344 s | 717 s | |
| Manhattan Bridge s3 | 室外 | 20× | 448 s | 533 s | |
| Neuschwanstein Castle s0 | 室外 | 25× | 331 s | 666 s | 新渲染，Fig. 3 v5 按中位数规则选的起点 |

- **全部是未见场景**，即 Unseen-6。
- **一段的结束**：每个场景放到两种方法都完成，先完成的一方环绕自己的最终地图等待。
- **转场**：段与段之间用 10 帧淡出到白色，再 10 帧淡入。

### 文字

- **顶部**：只有居中的场景名。去掉了起点编号、全局 "Planning time" 时钟和右上角小字。
- **每边表头**：方法名；"Step n / 100 · Time t s · Coverage c %"；完成后为 "Finished 100 steps in T s · Coverage c %"。
- **底部**：首次观测颜色图例，加一行三段说明，不出现协议名：
  - "Time: planning time per step, measured on one NVIDIA L40S GPU"；
  - "Playback: N× real time"，N 为当前场景的倍速；
  - "The camera moves to the next view while the step is being planned"。

### 渲染

- **帧**：仍是 v1.1 的面板帧（`video1_render.py --version v1`，真实时钟）。
- **Neuschwanstein s0**：在 gpu113 上新渲染，室外场景，不需要碰墙检测。

## v4（用户 2026-11-23：保留 v3；第三段换成 Ours 早期和最终都更好、而且更快的场景）

### 为什么换掉 Neuschwanstein s0

v3 第三段 Neuschwanstein s0 的 Final：Ours 94.1 %，MAGICIAN 94.4 %，Ours 低 0.3 个点。早期 Ours 领先（AUC@20 0.370 vs 0.195），但片尾的数字是 MAGICIAN 更高，观众会注意到。

### 选片规则（`select_v4_segment.py`，先写规则再看排名 → `selection_v4.csv`）

- **候选**：Unseen-6 的起点；去掉视频里已有的场景（Barts、Bridge）、标记为 "inside mesh" 的起点、被替换的 Neuschwanstein s0。共 16 条。
- **硬条件**：同时满足以下三条，16 条里有 11 条合格。
  - Ours AUC@20 > MAGICIAN；
  - Ours Final > MAGICIAN；
  - Ours 100 步规划时间 < MAGICIAN（A2 计时，即视频的时钟）。
- **排序**：在合格条目内对三项分别排名，取平均名次最小者；平局时取 AUC@20 领先更多的一条。三项为：Ours AUC@20 高、Ours Final 高、Ours 规划时间短。
- **这是按结果挑的展示片段**，说明里要写明。

| 名次 | 场景 | AUC@20 Ours / MAG | Final Ours / MAG | 100 步时间 Ours / MAG |
|---|---|---|---|---|
| **1** | **Eiffel Tower s4** | **0.510** / 0.398 | **0.946** / 0.918 | **297 s** / 548 s |
| 2 | Sestino Museum s1 | 0.629 / 0.309 | 0.992 / 0.922 | 433 s / 616 s |
| 3 | Eiffel Tower s3 | 0.488 / 0.392 | 0.946 / 0.930 | 308 s / 513 s |

### 渲染（`run_v4.sh eiffel 4`，gpu113，每卡 1 进程、2 线程）

- **总览 / 环绕视角**：`fig3_render.py --search`，参数与 v3 的 Neuschwanstein s0 相同，即 Fig. 3 v5 的 3/4 规则：
  - 方位角 {30, 60, 120, 150, 210, 240, 300, 330}；
  - 仰角 {35, 45, 55}；
  - 取 fill × vis 的最大者，与方法无关。
  - 结果：方位角 330°、仰角 55° → `renders/fig3/f3_eiffel_s4.npz`。
- **面板帧**：`video1_render.py --version v1`（真实时钟），两种方法各 1190 帧，倍速 20×。
  - 用时：Ours 412 s，MAGICIAN 516 s。
  - 检查：时间轴里的 Cov@20、Final 与记录一致；guard 中相机中心偏差 < 1e-5，t = 0 掩码一致。

### 输出

- **`video1_v4_part1.mp4`**（+ `_sheet.jpg`）：只有新的第三段 Eiffel Tower s4，供用户先看效果。由 `video1_compose_v3.py --segments eiffel:4 --tag video1_v4_part1` 生成，版式与 v3 完全相同。
- 用户 2026-11-23 认可 Eiffel 这一段，三段合成命名为 **v5**（见下节）。v3 保留不动。

## v5（用户 2026-11-23：当前版本）

**`video1_v5.mp4`** + `video1_v5_sheet.jpg` = v3 把最后一段 Neuschwanstein Castle s0 换成 Eiffel Tower s4（v4 选出、v4_part1 已看过）。其余不变：

| 场景 | 类型 | 倍速 | Ours 完成 | MAGICIAN 完成 | Final Ours / MAG |
|---|---|---|---|---|---|
| Barts s2 | 室内 | 26× | 344 s | 717 s | 99.9 / 99.8 % |
| Manhattan Bridge s3 | 室外 | 20× | 448 s | 533 s | 96.1 / 93.9 % |
| Eiffel Tower s4 | 室外 | 20× | 297 s | 548 s | 94.6 / 91.8 % |

- **版式、文字、转场**：与 v3 相同。
- **生成命令**：`video1_compose_v3.py --segments barts:2 bridge:3 eiffel:4 --tag video1_v5`，没有改代码。
- **三段都是 Unseen-6 场景。** Barts s2 和 Bridge s3 是 Fig. 3 预定顺序的前两个，Eiffel s4 是按 v4 规则挑出的展示片段，说明里写明"按结果挑选的展示片段"。

## v6（用户 2026-12-05：网站 teaser 用，在 v5 前面加片头动画）

**问题**：v5 一打开第一帧就是对比界面（两个空面板 + 两个相机框），作为网站 teaser 不好看。

**`video1_v6.mp4`** = 片头（约 9.2 s）+ v5 的三段对比（内容、版式、文字都不变）。另存：
- `video1_v6_poster.jpg`：片头最后的完整画面（标题 + 三个场景的最终地图），给网页 `<video poster=...>` 用；
- `video1_v6_sheet.jpg`：缩略图；
- `video1_v6_intro.mp4`：只有片头 + 对比开头 2 s，快速预览用（`--intro_only`）。

### 片头内容（`video1_compose_v6.py`，seen2scene env，CPU，只读）

1. **标题页 + 地图逐步长出**（0.6 s 停在第 0 步 → 4.2 s 从第 0 步长到第 100 步 → 停 2.2 s）：
   - 顶部：**Seen2Map**，下面一行论文副标题 "Generative 3D Scene Priors for Active Mapping"；第一帧就有标题，所以缩略图不是空白。
   - 中间：视频里的三个场景（Barts、Manhattan Bridge、Eiffel Tower），用 Fig. 3 的总览视角（`renders/fig3/f3_<scene>_s<k>.npz`，method 0 = Seen2Map）。
   - 评测框内的物体先是浅灰轮廓，每个表面在 Seen2Map **首次观测到它的那一步**刷上颜色（Fig. 1 skin4、PAL4 四档，与正片相同的首次观测规则）；轨迹（Fig. 3 带状线）画到当前步，智能体是一个按当前步着色的圆点。
   - 每个面板下：场景名 + 官方覆盖率（= 时间轴的 `cov`，与 Table 1 同一个数；脚本里断言与 f3 渲染一致）。
   - 底部：四段进度条随步数填色，同时充当颜色图例，下面一行说明 "Surfaces are coloured by the step at which Seen2Map first observes them"。
2. **淡出到白色**（0.4 s）。
3. **对比标题卡**（1.8 s，淡入淡出）："**Seen2Map (Ours)** *vs.* MAGICIAN"，下一行 "Same start · 100 views · scenes not used to train either method"（三段都是 Unseen-6）。
4. **v5 正片**：第一段 Barts 从白色淡入；段间转场与 v5 相同。

### 生成

`video1_compose_v6.py`（默认段落 = v5：barts:2 bridge:3 eiffel:4），不改 v3 / v5 的代码，直接 import `video1_compose_v3.draw`。片头 101 张逐步图像在内存里预计算（约 1 分钟），整片合成约 15–20 分钟（gpu114，CPU，2 线程）。

### 网页压缩版（用户 2026-12-05：原版太大，下载不完；v6 作为网站首页）

`make_web_v6.sh`（seen2scene env 的 ffmpeg，2 线程）从 `video1_v6.mp4` 转码，H.264 High、yuv420p、无音轨、`+faststart`（文件头在前，边下边播），限峰值码率：

| 文件 | 分辨率 | 参数 | 大小 | 用途 |
|---|---|---|---|---|
| `video1_v6.mp4` | 1920 × 1080 | crf 18（母版） | 130 MB | 存档 / 再转码 |
| `video1_v6_web.mp4` | 1920 × 1080 | crf 26，maxrate 4M | 49 MB | 高清版（单独的视频区或下载链接） |
| **`video1_v6_web720.mp4`** | 1280 × 720 | crf 25，maxrate 2.5M | **28 MB** | **首页 teaser（推荐）** |
| `video1_v6_poster_web.jpg` | 1280 × 720 | JPEG q85 | 91 KB | `<video poster=...>` |

- 三个视频都是 3848 帧、128.3 s，文件头在前。
- **画质检查**（同一帧对比，Barts 室内纹理加快速运动是最难压的段落）：
  - 1080p crf 26 与母版肉眼几乎无差别；
  - 720p crf 25 稍软，但网页里按约 1000 px 宽显示时看不出；
  - 另试过 1080p crf 30（31 MB）和 720p crf 28（20 MB），纹理明显糊，没有采用。
- 白底仍是纯白（255）。
- **网页用法**：`<video src="video1_v6_web720.mp4" poster="video1_v6_poster_web.jpg" autoplay muted loop playsinline></video>`
