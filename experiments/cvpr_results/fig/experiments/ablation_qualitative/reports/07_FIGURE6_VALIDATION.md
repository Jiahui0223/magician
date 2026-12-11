# EXP9 Figure 6 验证：Step-20 观测表面覆盖（DRAFT）

- 日期：2026-11-11。纯 CPU（gpu114，`taskset -c 56-63`，避开 F5 计时进程绑定的 0–47 核）；未用 GPU，未提交 Slurm。
- 选例：冻结的 `manifests/fig6_case_selection.csv`（sha256 `029aad1e…`），**未改动**。
- 没有修改任何已有文件。新增的文件只有：
  - 脚本：`scripts/fig6/fig6_masks.py`、`scripts/fig6/fig6_render.py`（seen2scene env，`$PY -I <script>`）
  - 掩码：`work_dirs/cvpr_results/exp9_ablation_qualitative/fig6/<case>.npz` ×5、`fig6_masks_manifest.csv`、`fig6_masks_summary.json`
  - 草图：`raw/fig6_draft/fig6_step20_surface_coverage.{pdf,png}`、`panels/<case>__{gt,mag,ours}.{pdf,png}`（15 × 2）、`case_manifest.csv`、`render_params.json`
  - 本报告
- 草图**没有**放进 `fig/fig6`，等用户审阅后再提升。

---

## 1. 计算了什么

对每个案例、每种方法，用存储的 svc 记录（t = 0..20 的 `sample_points`，即评估器使用的 10 % 观测像素点）重算 step 20 之后每个 GT 点的"已观测"掩码，对应 C[20]。两种方法：

- MAGICIAN = MAG-B 记录
- Ours = V3-T0-D1（户外 Table 1）/ EXP7 OURS（室内）

记录路径都取自选例 CSV。

| 域 | GT 点 | 规则（与评估器逐字相同） | 比对的存储值 |
|---|---|---|---|
| 户外 | `geometry_roi_audit/a1/<scene>.npz:gt_points`（start 0 的冻结模拟器 GT 样本） | `t25_out_cov` 的 cov_mono：`query_ball_point(r = eps·(1−1e-12))`，eps = 1.0；Cov = 覆盖点数 / n / visibility_ratio | `coverage_mono[0..20]` |
| 室内 | `exp5_future_view/task0/preprocessing/coverage/<level>.npz:pts, visible`（30 万点） | `mp3d_sim.Coverage`：`cKDTree(obs).query(pts, distance_upper_bound = eps_rt)`；C_obs = \|covered & visible\| / \|visible\| | `coverage[0..20]` 和 `metrics["Cov@20"]` |

npz 中保存的内容：
- `gt_points`
- `mask_mag`、`mask_ours`
- 首次覆盖步 `first_*`
- 相机轨迹 `traj_*`（svc `cam_center`，t = 0..20）
- `pose_idx_*`
- 官方 Cov@20 与重算的 Cov@20
- 户外另存 ROI 盒 / vis / eps；室内另存 floor / ceiling / height / k_I / eps

## 2. 等式检查（不通过就 SystemExit，全部通过）

| 案例 | 方法 | 角标 Cov@20（官方） | 掩码 Cov@20（重算） | 存储值 | C[0..20] 最大 \|d\| |
|---|---|---|---|---|---|
| pantheon s0 | MAGICIAN | 0.5260 | 0.536713568340 | 0.536713568340（mono） | 0（逐位） |
| pantheon s0 | Ours | 0.2769 | 0.289319975590 | 0.289319975590（mono） | 0（逐位） |
| colosseum s0 | MAGICIAN | 0.6010 | 0.618333465… | 同（mono） | 0（逐位） |
| colosseum s0 | Ours | 0.6284 | 0.648615963… | 同（mono） | 0（逐位） |
| redeemer s0 | MAGICIAN | 0.5593 | 0.567455325… | 同（mono） | 0（逐位） |
| redeemer s0 | Ours | 0.7485 | 0.762006447… | 同（mono） | 0（逐位） |
| QUCTc6BB5sX_L0 S31 | MAGICIAN | 0.3240 | 0.324000586909 | 同（C_obs） | 0（逐位） |
| QUCTc6BB5sX_L0 S31 | Ours | 0.2410 | 0.241036295002 | 同（C_obs） | 0（逐位） |
| TbHJrupSAjP_L2 S2 | MAGICIAN | 0.1627 | 0.162701562761 | 同（C_obs） | 0（逐位） |
| TbHJrupSAjP_L2 S2 | Ours | 0.1903 | 0.190256848790 | 同（C_obs） | 0（逐位） |

要求的容差是 1e-9。实际 10/10 条整段曲线 C[0..20] **逐位相等**，比要求更严。

其他守卫，全部通过：
- 每步 svc `pose_idx` == 记录里的 executed key（t = 0..20）。
- 两种方法的起点 key 相同，C[0] 也相同。
- 选例 CSV 中的 Cov@20 == 记录值（CSV 存 6 位小数）。
- Ours 的 checkpoint sha256 = `7ed0ddd7…`（V3-T0 final.pt）。

完整数值见 `raw/fig6_draft/case_manifest.csv` 和 `work_dirs/.../fig6/fig6_masks_manifest.csv`。

## 3. 渲染选择（`fig6_render.py`）

### 布局
- 7.0 × 3.74 in（figure*），5 列 × 3 行，户外与室内两组之间多留 0.07 in。
- 行标签：GT reference / MAGICIAN @ step 20 / Ours @ step 20。
- 列标题：场景名 + (outdoor) / (indoor)。
- 字体：STIXGeneral 6.5–7.5 pt，pdf.fonttype 42（字体已嵌入）。
- 底部图例一行。

### 点渲染器
确定性的 numpy 实现：
1. 正交投影。
2. 圆形点 splat 的逐像素 z-buffer，3× 超采样。
3. 每个像素取最近点的颜色。
4. 无法线的 eye-dome lighting 阴影（从 z-buffer 计算，最暗系数 0.5），加轻度深度雾（户外 0.30，室内 0.15）。
5. 3×3 平均降采样到 300 dpi。

z-buffer、裁剪、splat 半径、阴影和雾**每列只用 GT 点算一次**，三行共用。所以同一列的三个面板除了"已观测点的颜色"和细轨迹之外，像素完全相同。

### 颜色
- 已观测点：#0072B2，两种方法同一颜色、同一规则。
- GT 点：#C4C4C4。
- 轨迹：Ours #D55E00、MAGICIAN #555555，线宽 0.55 pt。空心圆 = step 0（两种方法共用的起点），实心点 = step 20。

### splat 半径
splat 半径 = clip(1.4 × GT 三维最近邻中位间距 / 像素尺寸, 1, 3) px。

### 视角（每列自动确定，与方法无关）

| 列 | 视角 | 参数 | splat | 绘制的 GT 点 |
|---|---|---|---|---|
| pantheon | 斜视，仰角 35° | 方位 225° | 1.59 px | 54,170（全部） |
| colosseum | 斜视，仰角 35° | 方位 0° | 1.97 px | 49,067（全部） |
| redeemer | 斜视，仰角 35° | 方位 315° | 1.16 px | 23,942（全部） |
| QUCTc6BB5sX_L0 | 顶视（z-up 米） | 去掉离地 ≥ 2.0 m 的点 | 1.0 px | 194,586 / 300,000 |
| TbHJrupSAjP_L2 | 顶视（z-up 米） | 去掉离地 ≥ 2.0 m 的点 | 1.0 px | 209,389 / 300,000 |

- **户外方位规则**：在 0°, 45°, …, 315° 中，选 z-buffer 中可见的"任一方法已观测"GT 点（两种方法掩码的并集）最多的方位。这个规则对两种方法对称；如有并列，取较小的角度。
- **室内去天花板的理由**：C_obs 的 GT 点包含天花板，顶视时天花板会挡住所有内容。截断高度用 `t11_viz.py` 的规则 min(2.0 m, 0.8 × 层高)，两层都是 2.0 m。
- **裁剪**：取 GT 点和两条轨迹的包围盒，加 3 % 边距，保持面板宽高比 0.80。

### 角标
- 内容为真实 Cov@20：户外是官方 `coverage_official[20]`，室内是 C_obs。保留两位小数。
- 位置：选与 GT 像素和两条轨迹重叠最少的角。如果四个角都被占（两个室内列），就在该列三行统一留出一条空白标签带。

### 可复现性
两次运行的全部输出逐字节相同（PDF 不写 CreationDate）。

### PDF
- 文字、轨迹、图例是矢量。
- 点云层是嵌入的 300 dpi 位图。上百万个矢量点会让 PDF 过大，也不实用。

## 4. 需要如实说明的事项

1. **选例本身就含不利案例**（规则冻结，按 Δ = Ours − MAGICIAN 排序）：
   - pantheon：户外 Δ 最小，−0.249（MAGICIAN 0.526 vs Ours 0.277）。
   - QUCTc6BB5sX_L0：室内 Δ 最小，−0.083（0.324 vs 0.241）。
   - 两者在 step 20 都是 **MAGICIAN 覆盖更多**。
   - colosseum（+0.027）和 TbHJrupSAjP_L2（+0.028）是中位案例；redeemer（+0.189）是第 75 百分位，不是最大值。
   - 图注应写明选例规则。
2. **蓝色掩码用 mono 定义，角标用 official 定义**（仅户外）：
   - mono 不设容量上限、单调。official 每个粗格有 1000 点上限，点可能被随机替换，所以不单调。
   - 在这 6 个户外 episode 上，mono 比 official 高 0.008–0.020；两种定义下 Δ 的符号都相同。
   - 室内的掩码与角标是同一个 C_obs。
3. **指标含义是"Observed Surface Coverage"，不是重建**：
   - 只要观测深度的 10 % 采样点中有一个落在容差内，该 GT 点就算已观测。户外容差 1.0 runtime 单位；室内 eps_rt ≈ 0.55 runtime 单位 ≈ 8 cm。
   - 计算不涉及任何模型预测或重建几何。
4. **蓝色面积不等于 Cov**：
   - 户外 Cov 要除以 visibility_ratio（例如 pantheon 0.727），任何位姿都看不到的点也一样画成灰色。
   - 户外 GT 点密度不均匀（每粗格最多 1000 点），所以像素面积不等于表面积。
   - 各面板中蓝色像素占绘制表面的比例：

     | 案例 | MAGICIAN（蓝色像素 / Cov@20） | Ours（蓝色像素 / Cov@20） |
     |---|---|---|
     | pantheon | 0.80 / 0.53 | 0.45 / 0.28 |
     | colosseum | 0.85 / 0.60 | 0.86 / 0.63 |
     | redeemer | 0.80 / 0.56 | 0.90 / 0.75 |
     | QUCT | **0.42 / 0.32** | **0.11 / 0.24** |
     | TbHJ | 0.25 / 0.16 | 0.27 / 0.19 |

   - 户外三列的方向与差距大致保真；redeemer 的差距在图上略有低估。
5. **室内顶视会隐藏大量已观测表面，QUCT 的视觉差距被放大，不利于 Ours**：
   - 离地 2 m 以上的点没有画出，占已观测点的比例：
     - QUCT：MAGICIAN 31 %、Ours 33 %
     - TbHJ：MAGICIAN 24 %、Ours 28 %
   - 墙面在顶视中只剩一条边，看不出覆盖情况。
   - 已观测点在顶视中可见的比例：
     - QUCT：MAGICIAN 29.8 %、Ours 10.8 %
     - TbHJ：MAGICIAN 25.4 %、Ours 23.0 %
   - 在 QUCT 中，Ours 观测到的主要是走廊的墙面和天花板，MAGICIAN 主要是大厅地面。所以图上的差距（蓝色像素 0.42 vs 0.11）远大于真实差距（C_obs 0.32 vs 0.24）。
   - 我用 1× 分辨率快速试了室内斜视（仰角 45° / 60°，8 个方位），没有一个视角能消除这个不对称。
   - 图注必须写明"室内为 2 m 以下的顶视，墙面和天花板的覆盖不可见"。也可以由用户决定换一种室内表示。
6. **户外视角的选择用到了两种方法掩码的并集**：
   - 规则对两种方法对称，但它依赖数据。斜视下已观测点的可见比例为 58–79 %（见 `case_manifest.csv`）。
   - 如果更希望只依赖 GT 的规则（例如可见 GT 点最多），只需改一个常量。
7. **轨迹画在最上层，不做遮挡**：
   - 户外相机有一部分在 ROI 盒外。裁剪包含了轨迹，所以 redeemer 的 MAGICIAN 轨迹延伸较远，使雕像变小。
   - colosseum 中 Ours 有一条横穿画面的长直线，这是真实的大位移。
8. **背面检查未做全**：
   - 这 3 个户外场景的 start 0 都不在网格内。V3-T0-D1 轨迹没有背面 ≥ 5 % 的标记。
   - MAG-B 的 step-20 轨迹没有做过背面检查（审计 C §3.1 已注明），需要轻量 GPU 才能补。
9. **数据来源**：pantheon 和 colosseum 的 MAG-B 记录是从 EXP5 Task 2 导入的历史运行，M 协议相同，起点逐一核对一致。
10. **坐标系假设**：投影按右手系处理，与 PyTorch3D / runtime 一致。没有用纹理渲染核对图像是否左右镜像。

## 5. 建议图注（英文，供参考）

> **Figure 6. Observed surface coverage after 20 steps.** Each column is one episode; both methods start from the same pose. Row 1 shows the evaluator's GT surface points; rows 2–3 colour in blue the GT points observed by MAGICIAN and by Ours within steps 0–20 (a point counts as observed when an observed depth sample lies within the evaluator's tolerance; no reconstruction is involved). Corner values are the evaluated Cov@20 (outdoor: official Macarons++ protocol; indoor: C_obs). Outdoor: oblique view; indoor: top view of the level below 2 m (ceiling removed; wall and ceiling coverage are not visible). Cases follow a pre-registered rule: least favourable, median and 75th-percentile Cov@20 difference (outdoor, start 0 of 14 scenes) and least favourable and median (indoor, 12 held-out levels).

## 6. 需要用户决定

1. 审阅后是否把草图提升到 `fig/fig6`。
2. QUCT 的顶视放大了 MAGICIAN 的优势（§4.5）：是接受并在图注中说明，还是改用其他室内表示？
3. 户外方位规则：保留"并集可见最多"，还是改为只依赖 GT 的规则？

---

# v2 (coloured)

- 日期：2026-11-11。GPU 只用 gpu115 物理 GPU 1（`CUDA_VISIBLE_DEVICES=1`，magician env），峰值显存 ≤ 2.1 GB；CPU 部分在 gpu115 上运行。未用 gpu114，未提交 Slurm。
- 选例：冻结的 `manifests/fig6_v2_selection.csv`（sha256 `bc218d7c…`），**未改动**：pisa s0、colosseum s0、redeemer s0、oLBMNvg9in8_L2 S50、TbHJrupSAjP_L2 S2。
- 除在本报告末尾追加本节外，没有修改任何已有文件。新增文件：
  - 脚本 `scripts/fig6_v2/`：`f6v2_masks.py`（seen2scene env）、`f6v2_prep.py`（magician env，CPU）、`f6v2_render.py`（magician env，1 GPU）
  - 数据 `work_dirs/cvpr_results/exp9_ablation_qualitative/fig6_v2/`：`<case>.npz` ×5、`f6v2_masks_manifest.csv`、`f6v2_masks_summary.json`、`mesh/<case>.npz` + `<case>_prep.json`、`logs/`
  - 草图 `raw/fig6_v2_draft/`：`fig6_step20_surface_coverage.{pdf,png}`、`panels/<case>__{gt,mag,ours}.png`（15 张）、`checks/`（GT 点叠加图、逐列统计）、`case_manifest.csv`、`render_params.json`
- 草图**没有**放进 `fig/fig6`，等用户审阅。

## v2.1 掩码：沿用已验证的 v1 代码

- `f6v2_masks.py` 直接 import `scripts/fig6/fig6_masks.py` 的 `outdoor_run` / `indoor_run`，**不改一行**（sha256 `cf740a65…`）。硬检查与 v1 的 `main()` 相同：
  - 曲线 C[0..20] 与存储值相差 ≤ 1e-9；
  - 每步 svc `pose_idx` 等于执行的 key；
  - 两种方法起点相同，C[0] 相同；
  - CSV 中的 Cov@20 等于记录值（v2 CSV 存 3 位小数，容差 5e-4）；
  - Ours 的 checkpoint sha256 为 `7ed0ddd7…`。
- 记录路径按 v1 CSV 的同一模式推出。对保留的 3 个案例，断言推出的路径与 v1 CSV 一致，并断言新 npz 与 v1 npz **逐数组逐位相同**。三者都通过。

| 案例 | 方法 | Cov@20（官方，不进图） | 掩码重算 | 存储值 | C[0..20] 最大 \|d\| | 与 v1 npz |
|---|---|---|---|---|---|---|
| pisa s0 | MAGICIAN | 0.6139 | 0.631659369020 | 0.631659369020（mono） | 0（逐位） | 新案例 |
| pisa s0 | Ours | 0.6772 | 0.694075584958 | 0.694075584958（mono） | 0（逐位） | 新案例 |
| colosseum s0 | MAGICIAN / Ours | 0.6010 / 0.6284 | 0.618333465524 / 0.648615963691 | 同（mono） | 0 / 0 | 逐位相同 |
| redeemer s0 | MAGICIAN / Ours | 0.5593 / 0.7485 | 0.567455325289 / 0.762006447047 | 同（mono） | 0 / 0 | 逐位相同 |
| oLBMNvg9in8_L2 S50 | MAGICIAN | 0.2561 | 0.256097934826 | 0.256097934826（C_obs） | 0（逐位） | 新案例 |
| oLBMNvg9in8_L2 S50 | Ours | 0.2916 | 0.291610890276 | 0.291610890276（C_obs） | 0（逐位） | 新案例 |
| TbHJrupSAjP_L2 S2 | MAGICIAN / Ours | 0.1627 / 0.1903 | 0.162701562761 / 0.190256848790 | 同（C_obs） | 0 / 0 | 逐位相同 |

10/10 条曲线逐位相等。

## v2.2 网格、GT 域与对齐检查（`f6v2_prep.py`）

### GT 表面域 D
D 就是评估器 GT 点的采样来源，两个域分别定义：

- **户外**：Macarons++ OBJ，用 PyTorch3D `load_obj` 读取（即 MAGICIAN `load_scene` 的读取方式），float32 ×10，y-up runtime 坐标。D = 三个顶点都在 ROI 盒内的面（`get_scene_gt_surface` 的规则）。
  - |D| 断言等于 `a1_gt_target.json` 的 `n_all3_inside`：pisa 184,097、colosseum 402,021、redeemer 7,387。
- **室内**：传感器使用的 matterport_mesh 几何（`mp3d_sim.mesh_zup`），经 `zup_m_to_rt` 转到 runtime 坐标。D = 质心落在层盒内的面（`Coverage` 规则）。
  - D 的面数：oLBMN 128,082、TbHJ 121,208。

### GT 点与网格的对齐
- **户外**：计算每个 GT 点到 D 中最近三角形的精确距离（先查 32 个最近质心；> 1e-4 的点暴力查全部 D）。最大距离：pisa 9.9e-5、colosseum 1.0e-4、redeemer 3.5e-6 runtime 单位（断言 < 1e-3）。
- **室内**：用冻结的 `Coverage` 代码路径和同一种子从 D 重新采样 30 万个 GT 点，结果与存储点**逐位相等**（两层都是）。
- **目视**：`checks/<case>__gt_points_overlay.png` 把约 2,000 个 GT 点投影到 GT 渲染上，红点都落在纹理表面上。深度匹配比例 0.33–0.53，其余点被遮挡。

### 纹理
- **户外**：OBJ 自带的单张纹理，用 TexturesUV 采样，与模拟器相同。
- **室内**：OBJ 面按质心与传感器面匹配，三个角点都核对（最大误差 ≤ 4.8e-7 m）。再用 PyTorch3D `make_material_atlas` 为每个面生成 6×6 atlas。材质数：oLBMN 89、TbHJ 96；没有缺材质的面。

### 室内去天花板
质心高于地面 ≥ min(2.0 m, 0.8 × 层高) = 2.0 m 的面，三行都不画（与 v1 / `t11_viz.py` 规则相同）。画出的面数：oLBMN 101,719、TbHJ 90,940。

## v2.3 迁移规则：逐表面点，等价于"面的最近 GT 点已被观测"取极限

### 规则
- 对行 2、3 的每个像素，沿视线取 D 的前 K = 48 个深度层（K 层光栅化）。
- 第 k 层的表面点 x 由重心坐标得到。设 g(x) 为最近的 GT 点（cKDTree）。当 `mask_m[g(x)]` 成立且 |x − g(x)| ≤ τ 时，x 视为"已被方法 m 观测"。
- 像素显示最近一个已观测层的纹理色；没有已观测层就显示白色。
- 未观测的表面被整个删除：既不显示，也不遮挡后面的表面。这等价于只保留已观测面片后重新渲染的三维模型，相当于把 v1 的面规则无限细分。
- 两种方法使用同一规则、同一相机。GT 行显示第 0 层。

### τ 的取值：2 × eps
- eps 是评估器容差：户外 1.0 runtime 单位；室内 eps_rt = 0.541 / 0.545。
- 户外 GT 点每个粗格最多 1000 个，密集格中点间距会超过 eps。D 中离任何 GT 点都超过 eps 的面积：pisa 2.5 %、colosseum 3.3 %。若取 τ = eps，这些地方会变成假空洞。
- 取 τ = 2 eps 后，剩余面积 ≤ 0.007 %；室内为 0。

### 迁移统计（2M 面积加权采样点，seed 0）
被保留的面积占画出 D 的比例，括号内为按面质心规则算的面数比例：

| 案例 | MAGICIAN | Ours |
|---|---|---|
| pisa | 0.395（0.487） | 0.411（0.525） |
| colosseum | 0.475（0.510） | 0.507（0.541） |
| redeemer | 0.652（0.654） | 0.716（0.721） |
| oLBMN | 0.265（0.246） | 0.300（0.278） |
| TbHJ | 0.173（0.160） | 0.194（0.169） |

5/5 个案例中两种方法的高低顺序与 Cov@20 一致。

### 为什么没有用"细分面片 + 每面判定"
- 试过 1→4 中点细分（UV 线性插值，经过核对没有误差），渲染结果却在约 28 % 的像素上与模拟器网格不同。
- 定位到的原因：在大画幅下，PyTorch3D 的 CUDA 光栅器会丢掉亚像素的小三角形，表现与其零面积判定（NDC 中 \|edge function\| ≤ 1e-8）一致，于是后面的表面透了出来。
- 未细分的网格也受这个问题影响：colosseum 整幅 2444×1620 渲染中，2.8 % 的像素丢了更近的面。
- 因此最终做法是：原网格不做任何改动；每列相机按 128×128 渲染像素切成精确的正交子窗口逐块光栅化。

### 检查（`checks/<case>__render_stats.json`）
- 分块相机与整幅投影的偏差 ≤ 0.004 px。
- 128 与 64 分块之间，命中不同面的像素 ≤ 0.08 %。
- K 层的第 0 层与 1 层渲染的差异 ≤ 1.1e-4（深度相同的并列面）。
- 48 层全满、但没有已观测层的像素：0。

## v2.4 渲染选择（`f6v2_render.py`）

### 颜色
- 直接用真实网格的纹理色（PyTorch3D texel），不加光照，不做对比度调整，背景白色。
- 没有用模拟器的 contrast：torchvision 的 `adjust_contrast` 会与整幅图的平均灰度混合，而三行的白底比例不同，会导致同一表面在不同行颜色不一样。

### 相机（每列一个，三行共用）
- 正交投影（FoVOrthographicCameras）。三行的相机、内参、裁剪、尺寸、颜色规则完全一致。
- 仰角：户外 35°；室内 60°，并开启背面剔除（dollhouse 视图：背向相机的墙不画），三行相同。
- 方位：沿用 v1 规则。在 {0, 45, …, 315}° 中，选 GT 渲染里"任一方法已观测"像素最多的方位。每个候选在其自然宽高比下用相同像素预算探测；并列时取较小角度。
  - 结果：pisa 90°、colosseum 0°、redeemer 180°、两个室内都是 180°。

### 裁剪与版式
- 每列的裁剪 = 所有画出面的投影包围盒，加 2 % 边距。
- 每列的宽高比取其自然值（限制在 [0.5, 1.4] 内；pisa 1.86 → 1.4）。
- 所有面板等高，为 1.35 in；列宽按宽高比分配，正好铺满 7.0 in：
  - pisa 0.96 in、colosseum 2.04 in、redeemer 1.04 in、oLBMN 1.23 in、TbHJ 1.38 in
  - 整图 7.0 × 4.29 in
- 这样每个场景都铺满自己的面板。

### 分辨率与字体
- 以 3× 超采样渲染，再盒式降采样。PDF 内嵌 15 张 400 ppi 位图（`pdfimages -list` 已核对），文字为矢量（STIXGeneral，Type 42 嵌入）。
- PDF 4.7 MB。

### 文字内容
- 只有列标题（Pisa Cathedral、Colosseum、Christ the Redeemer、MP3D oLBMNvg9in8 (L2)、MP3D TbHJrupSAjP (L2)）和左侧行标签（GT、MAGICIAN @ step 20、Ours @ step 20）。
- 不含数字、图例和轨迹。已目视检查 PNG：没有空面板，标签不重叠。

## v2.5 需要如实说明的事项

1. **室内 GT 行的地面有白色空洞，这是评估器 GT 域本身的性质，不是渲染错误。**
   - 层地面高度 `floor_m` 取各全景点向下射线命中高度的中位数。
   - 有一部分朝上的地面面片，其质心比 `floor_m` 低 0–5 cm：oLBMN 28 m²、TbHJ 41 m²，约占地面的一半。这些面不在 `Coverage` 的 GT 域里，所以 C_obs 从来不计这部分地面。
   - 本图如实画出了 GT 域。如果希望 GT 行画出完整地面，需要另行决定；但这样行 2、3 中这部分地面永远显示为空，会误导读者。
2. **户外 GT 行只画 ROI 盒内的面（D）**，盒外的地形和建筑不画。这与评估器一致。
3. **图中彩色面积 ≠ Cov@20。**
   - 像素比例取决于视角。例如 colosseum 两种方法的像素比例为 0.95 / 0.96，对应的 Cov@20 是 0.60 / 0.63，因为选中的视角恰好朝向已观测的一侧。
   - TbHJ 中两种方法观测到的区域几乎相同（Cov 0.163 / 0.190），图上差别很小。
   - 图注不应暗示可以从图上读出数值。
4. **方位规则用到了两种方法掩码的并集**：对两种方法对称，但依赖数据（与 v1 相同，§4.6）。
5. **户外面板显示 runtime 坐标下的真实几何。** MAG-B 的 step-20 轨迹没有做过背面检查（v1 §4.8）。由于渲染只用到 GT 掩码，这一点不影响本图的几何。

## v2.6 建议图注（英文）

> **Figure 6. Surface observed after 20 steps.** Each column is one episode (outdoor: Macarons++, start 0; indoor: one Matterport3D level); both methods start from the same pose, and all three panels of a column share the same camera. Row 1 shows the real textured scene (the ground-truth surface on which coverage is evaluated). Rows 2–3 show only the part of this real surface that MAGICIAN and Ours actually observed in steps 0–20, textured with its true colours; unobserved surface is removed. A surface point counts as observed when the evaluator marks its nearest ground-truth point as observed by an executed depth view. No reconstruction or prediction network is involved. Indoor: view from 60° elevation with the ceiling (surfaces above 2 m) removed. Cases were chosen with a pre-registered rule: Cov@20 differences closest to the per-domain median.

（最后一句对应偏差日志 2026-11-11 21:10 的 v2 选例规则：colosseum、redeemer、TbHJ 是保留的旧案例，pisa、oLBMN 是"最接近中位数"的替换。如果正文需要严格表述，可改为 "cases are representative episodes (see supplementary for the selection rule)"。）

## v2.7 需要用户决定

1. 审阅后是否把草图提升到 `fig/fig6`。
2. 室内 GT 地面空洞（§v2.5-1）：是保持 GT 域（推荐，并在图注或补充材料中说明），还是改画完整地面？
3. 方位规则：保留"并集已观测像素最多"，还是改为只依赖 GT 的规则（例如 GT 像素最多）？

---

# v3

- 日期：2026-11-11（用户反馈 22:40，记录在 `01_GAP_ANALYSIS.md` 的 "Fig. 6 v3"）。GPU 只用 gpu115 物理 GPU 1，单次运行约 5 分钟，峰值 ≤ 2.0 GB，运行结束即退出。
- 除在本报告末尾追加本节、修正 `scripts/fig6_v2/` 中两处注释（我自己写的 v2 脚本，只改注释，见 v3.4）外，没有改动其他已有文件。新增文件：
  - 脚本 `scripts/fig6_v3/`：`f6v3_masks.py`、`f6v3_prep.py`、`f6v3_render.py`
  - 数据 `work_dirs/cvpr_results/exp9_ablation_qualitative/fig6_v3/`：7 个掩码 npz、`v3_cases.csv`、manifest/summary、`mesh/`（5 个保留案例为指向 v2 的符号链接）
  - 草图 `raw/fig6_v3_draft/`：
    - 主图 `fig6_step20_surface_coverage.{pdf,png}`（第 1 列暂用 pisa）
    - `panels/`、`checks/`、`case_manifest.csv`、`render_params.json`
    - `candidates/`：`fig6_v3_candidates_sheet.{pdf,png}`，以及 3 个候选列的 `panels/`

## v3.1 掩码

沿用 v1 的 `outdoor_run` / `indoor_run`，代码未改，硬检查与 v1、v2 相同。

- 7 个案例的 14/14 条曲线 C[0..20] 都与存储值逐位相等。
- 5 个 v2 案例与 v2 npz 逐位相同。
- 两个候选案例与 `manifests/fig6_cov20_candidates.csv`（6 位小数）一致：

| 候选 | MAGICIAN | Ours | 掩码重算（mono） | 网格对齐最大距离 |
|---|---|---|---|---|
| bridge s0 | 0.6704 | 0.7701 | 0.68528 / 0.79013 | 2.0e-5 |
| neuschwanstein s0 | 0.3882 | 0.4926 | 0.39787 / 0.50368 | 7.6e-5 |

- 两个候选的 D 面数：bridge 82,819、neuschwanstein 68,692。
- 离任何 GT 点都超过 τ = 2 eps 的面积：bridge 0.22 %（水面采样稀疏）、neuschwanstein 0.002 %。
- neuschwanstein 的 s0 不在网格内；在网格内的是 s2 / s4。

## v3.2 新规则与新内容

### 户外方位（规则 3）
- 仰角 35°、正交投影，其余与 v2 相同。
- 在 8 个方位中，选探测像素里"可见表面点（GT 第 0 层）只被一种方法观测到"的数量最多的方位，即对称差。
- 探测用分块 K 层渲染器，每个候选在其自然宽高比下用相同像素预算（约 2 万像素）；并列时取较小角度。
- `render_params.json` 记录每个方位的得分，还记录两种渲染轮廓的对称差，以及"仅 MAGICIAN / 仅 Ours"的像素数。

各方位得分（对称差，括号内为仅 MAGICIAN / 仅 Ours；`*` 为选中方位）：

| 案例 | 0 | 45 | 90 | 135 | 180 | 225 | 270 | 315 |
|---|---|---|---|---|---|---|---|---|
| pisa | 1884 (294/1590) | 1706 (459/1247) | **2995 (1305/1690)\*** | 1602 (856/746) | 1604 (903/701) | 1147 (569/578) | 2299 (765/1534) | 1499 (253/1246) |
| colosseum | 704 (301/403) | 367 (198/169) | 1068 (372/696) | 855 (269/586) | 1357 (372/985) | 853 (254/599) | **1438 (484/954)\*** | 726 (302/424) |
| redeemer | 1250 (388/862) | 1276 (465/811) | 865 (416/449) | 898 (293/605) | **1784 (245/1539)\*** | 890 (42/848) | 489 (95/394) | 740 (172/568) |
| bridge | 1868 (510/1358) | 1653 (272/1381) | **2638 (696/1942)\*** | 2029 (627/1402) | 2095 (628/1467) | 1395 (494/901) | 2572 (384/2188) | 1841 (480/1361) |
| neuschwanstein | 3816 (2289/1527) | 2775 (1652/1123) | **4407 (1585/2822)\*** | 2609 (450/2159) | 3071 (399/2672) | 1958 (282/1676) | 2903 (863/2040) | 2440 (1258/1182) |

结果：
- pisa 仍是 90°，与 v2 相同。所以候选 (i) 的画面与 v2 一致；在这个视角下"仅 MAGICIAN"的像素也很多（1305 对 1690）。
- colosseum 从 0° 改为 270°。
- redeemer 保持 180°：MAGICIAN 缺失双臂和头部，一眼可见。

### 室内列
规则（并集）、相机和内容都与 v2 相同。只是公共面板高度变了，所以尺寸按比例变化。

### Cov@20 小字
- 位于行 2、3 每个面板下方，6.5 pt，两位小数。
- 户外取规范记录的 official `coverage_official[20]`，室内取 C_obs Cov@20，值来自已验证的掩码 manifest。
- 图中没有其他数字，也没有图例。

### 版式
- 公共面板高 1.51 in；列宽：pisa 1.08、colosseum 1.49、redeemer 1.17、oLBMN 1.38、TbHJ 1.54 in。
- 主图 7.0 × 5.0 in。比 v2 的 4.29 in 高，因为 colosseum 新视角接近方形。如需更矮，可以给面板高度设上限。
- 400 ppi，文字矢量，PDF 4.5 MB。

### 候选表
三个候选并排，面板高与主图相同，大小 3.46 × 5.0 in。pisa 候选与主图第 1 列逐像素相同。

## v3.3 候选的观察（中性描述，供用户选择）

- **(i) Pisa（Δ +0.063，最接近中位数）**：两种方法各有大块"只有自己观测到"的区域。
  - Ours 缺大教堂南侧的一块；MAGICIAN 缺洗礼堂和斜塔的一部分。
  - 在这个视角下图面不占优，与用户的印象一致。
- **(ii) Manhattan Bridge（Δ +0.100）**：
  - 画面大部分是水面（深灰）。
  - Ours 多出近端桥塔和桥面；MAGICIAN 多出远端的一些桥面，左下的水面也比 Ours 多。
  - 差异看得出，但不醒目。
- **(iii) Neuschwanstein（Δ +0.104）**：
  - Ours 的主楼和塔楼基本完整；MAGICIAN 主楼有大块空缺，但多出了上方庭院的建筑。
  - 差异最清楚，Ours 的优势一眼可见。
  - 需要注意：Δ 在 14 个场景中排第 10，属于中位数以上，不是"最接近中位数"。
  - MAG-B 的 step-20 轨迹没有做过背面检查（V3-T0-D1 在抽查的 t = 0、4、10、18、19 时背面比例均为 0 %，见 Fig. 2 的 `s8_backface_check`）。

## v3.4 更正：v2 中分块渲染的原因（v2.3 的解释有误）

**v2.3 的说法**：PyTorch3D 的零面积判定把小三角形丢掉了。这个解释在数量上说不通：colosseum 只有 40 万个面，不可能有 2.8 % 的像素被 NDC 面积 < 1e-8 的面覆盖。

**v3 的诊断**（colosseum，611×405）：
- 整幅渲染（分箱和朴素两种方式结果相同）与 64 px 分块相比，约 2 % 的像素命中了不同的面。
- 在这些像素上，整幅渲染命中的面都很小（中位面积 0.64 px²），深度偏近（中位 −0.05）。用其重心坐标重建的点与像素中心偏差 0.05 px（另一组 strip 测试为 0.17 px）。
- 分块渲染命中的面重建偏差只有 1e-4 px，几何上是正确的。

**机制**：
- PyTorch3D 计算重心坐标的方式是 edge / (area + 1e-8)，面积在 NDC 中计算。
- 对在 NDC 中很小的面，重心坐标之和小于 1。插值得到的深度因此偏向相机，小面错误地赢得深度测试。
- 插值得到的 UV 也会偏移，这也解释了 v2 中细分面片的纹理错乱。
- 分块渲染把 NDC 放大，使这一偏差可以忽略。

**影响**：结论不变，v2 / v3 的输出不受影响（分块 128 与 64 的差异 ≤ 0.1 %）。只更正了解释，并已同步修正 v2 两个脚本中的注释。

**v3 额外做了**：选中层的重心坐标先归一化，再做纹理采样。

## v3.5 建议图注（英文）

> **Figure 6. Surface observed after 20 steps.** Each column is one episode (outdoor: Macarons++, start 0; indoor: one Matterport3D level); both methods start from the same pose, and the three panels of a column share one camera. Row 1 shows the real textured scene restricted to the ground-truth surface on which coverage is evaluated. Rows 2–3 show only the part of this real surface that MAGICIAN and Ours actually observed in steps 0–20, textured with its true colours; unobserved surface is removed. A surface point counts as observed when the evaluator marks its nearest ground-truth point as observed by an executed depth view. No reconstruction or prediction network is involved. The value under each panel is the evaluated coverage after 20 steps (outdoor: official Macarons++ protocol; indoor: fraction of visible ground-truth surface points observed). Outdoor views are chosen where the two methods differ most; indoor: view from 60° elevation with surfaces above 2 m (ceiling) removed. White gaps in the indoor floors are surface lying just below the estimated floor height, which is outside the evaluator's ground-truth domain and therefore never counted.

## v3.6 需要用户决定

1. 第 1 列选哪个：(i) pisa、(ii) bridge、(iii) neuschwanstein。
   - (iii) 的差异最清楚，但 Δ 在中位数以上（第 10 名）。
   - (i) 最接近中位数。
2. 主图高 5.0 in 是否可以接受；如需更矮，可以给面板高度设上限。
3. 审阅后是否提升到 `fig/fig6`。
