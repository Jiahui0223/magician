# Fig. S4：轨迹对比（Seen2Map vs MAGICIAN，2026-11-20）

## 文件

| 文件 | 内容 |
|---|---|
| `fig_s4_trajectories.{pdf,png}` | 合图，3 行 × 4 列（每行 2 个场景，每个场景 Ours | MAGICIAN），6.875 × 5.48 in，300 dpi |
| `panels/s4_<scene>_s<k>.{pdf,png}` | 单场景大图（两列），6.875 × 3.32 in |
| `fig_s4_stats.json` | 每个场景的相机（eye / target / 渲染视场）、裁剪框、AUC@100 / Final、本视角可见 ROI 在第 5/10/20/50/100 步被看到的比例、轨迹被遮挡比例、守卫检查 |
| `selection.csv` | 预先定好的选例（未改动） |
| `render_compare.py` | 渲染（magician env，GPU，只读）：同一相机下的带纹理场景、每种方法的首次观测步数、相机路径投影 |
| `make_figs.py` | 拼图（seen2scene env，CPU）：S4、S5、S7 a / c 共用 |

渲染结果在 `work_dirs/cvpr_results/supplementary/renders/`（`s4_*.npz`、`s5_*.npz`、`s7a_*.npz`、`s7c_*.npz`，每个附 `_preview.jpg`）；命令见同目录 `render_all.sh`、`rerender_frozen.sh`。

## 选例

`selection.csv` 中 S4 / macaronspp 的 6 行：每个 Unseen-6 场景取 Ours − MAGICIAN 的 AUC@100 为中位数的那个起点（Neuschwanstein 去掉网格内部的起点 2 / 4）。
Alhambra s0 是我们输的一条（−0.019），按规则保留。

**MP3D 两行（2azQ1b91cZZ_L1 S53、oLBMNvg9in8_L2 S95）没有做。** 现有的室内俯视点渲染（`fig6_render.py` + `fig6_masks.py`）只读固定的 Fig. 6 清单，且只算第 20 步的掩码。要画首次观测步数，需要为新 case 另写掩码代码，不属于"很快能出"，所以跳过。

## 视角（f1 方位角约定；Fig. 6 方位角 A = 90 − f1 方位角）

| 场景 | 视角来源 | 参数 | 说明 |
|---|---|---|---|
| Alhambra s0 | Fig. 1 v4.8a / v6-1 | `--frozen alhambra_s1_v48a_az060`（方位 60 / 仰角 25 / margin 0.9） | 与论文相机完全相同 |
| Neuschwanstein s3 | Fig. 1 v6-1 城堡 | 方位 75 / 仰角 45 / margin 0.72，目标偏移 (0, −9, 0)，`--focus scene` | 与 Fig. 1 V6 城堡相机逐位相同 |
| Eiffel s4 | Fig. 1 v4.2 / v6-1 | `--frozen eiffel_s2_v42_az045`（方位 45 / 仰角 30 / margin 0.75） | 与论文相机完全相同 |
| Bridge s3 | Fig. 6 v5 | Fig. 6 方位 90 / 仰角 20 → f1 方位 0，margin 0.8，`--focus union` | Fig. 6 是正交投影，这里是透视（视场 35°） |
| Barts s3 | Fig. 6 v5 | Fig. 6 方位 135 / 仰角 35 → f1 方位 315，margin 0.8，`--focus union`，**剔除背面** | 与 Fig. 6 v5 一样按室内处理；方位换算已用 Fig. 6 相机的 R 核对 |
| Sestino Museum s1 | 规则（论文中没有这个场景） | 方位 45 / 仰角 35 / margin 0.8，`--focus union`，**剔除背面** | 室内展厅，不剔除背面就只能看到外墙 |

- `--focus union`：目标点和半径取两种方法的相机中心与评测框内半部分的外包框，即 f1_render_left 的 union 规则推广到两条轨迹。
- **渲染视场自动放宽**：眼点和朝向都按上表；只把渲染视场放宽（或收窄）到 ROI 与两条轨迹刚好放下，留 4% 边距。这只改变画框，不改变透视。拼图时再裁到内容外包框，并补到 3 : 4。
  - 原因：按原视场渲染时，城堡和 Eiffel 的轨迹会出画（城堡视角本来是为只画 ROI 的 Fig. 1 设定的）。
  - 实际渲染视场：Alhambra 30.8°、城堡 36.6°、Eiffel 61.6°、Bridge 33.6°、Barts 53.0°、Sestino 39.6°。

## 画法与数据

- **表面**：Fig. 1 skin4（f1_compose_v34.skin4），PAL4 四色对应首次观测在第 0–20 / 21–50 / 51–70 / 71–100 步；评测 ROI 内从未观测的表面为浅灰；ROI 外为淡化纹理。
  - 首次观测步数与 f1_skin 相同：第 t 步存储深度的阴影图测试（`f1_skin.seen`，量程 70）。t = 0..99 用 svc 记录，t = 100 在位姿表的执行位姿处用传感器相机渲染。
- **轨迹**：101 个执行位姿的相机中心（位姿表字段 C，按 executed key 查），相邻位姿之间画直线，按步数着色（f1_palette.traj_cmap）。白圈 = 起点，实心点 = 第 100 步。在场景表面后面的线段画淡，不带白边。
- **数字**：AUC@100 = trapz(C[0..100]) / 100，Final = C[100]，用 canonical 记录的官方覆盖率（`work_dirs/cvpr_results/table1/episodes/{V3-T0-D1,MAG-B}`），已与记录逐值核对（误差 < 1e-12）。每对中较大的值加粗。

## 守卫（全部通过）

- 记录与 episode 文件的 executed_keys 相同；每个 svc 记录的 pose_idx 等于 executed key。
- svc 的 cam_center 与位姿表 C 的差 ≤ 1.5e-5。
- t = 0 的存储深度与重渲染逐位相同：mask 一致率 1.0，最大深度差 0.0。

## 图注（英文，可删减）

> **Figure S4. Trajectories of Seen2Map and MAGICIAN from the same official start.** For each of the six scenes unseen by both methods, the start whose AUC@100 difference (Ours − MAGICIAN) is the median over the scene's starts (pre-declared; Neuschwanstein starts 2 / 4 begin inside the mesh and are excluded). Both panels of a pair are rendered from one camera. Lines: executed camera path, coloured by step (white circle = start, filled dot = step 100; faded where behind the surface). Surface colour: step at which the surface is first observed (blue 0–20, green 21–50, yellow 51–70, red 71–100); light grey: surface in the evaluation region never observed; faded texture: outside the evaluation region. Numbers: AUC@100 and Final coverage of the episode (official protocol, whole scene), the higher one in bold. Barts and Sestino Museum are interiors and are rendered with back faces culled. Views: Alhambra, Neuschwanstein and Eiffel Tower as in Fig. 1; Manhattan Bridge and Barts as in Fig. 6 (perspective instead of orthographic).

## 重现

```bash
bash work_dirs/cvpr_results/supplementary/renders/render_all.sh       # GPU 0，逐个串行，约 15 分钟（S4 / S5 / S7）
cd experiments/cvpr_results/supplementary/fig_s4_trajectories && /bsuscratch/jiahuizhang/envs/seen2scene/bin/python make_figs.py all
```
