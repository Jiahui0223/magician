# Fig. S7：失败案例（2026-11-20）

本目录有三部分：(a) 和 (c) 是本次新做的；(b) 是已有的曲线 `fig_s7b_colosseum_dv2.*` / `fig_s7b_values.csv`，未改动。

## 文件

| 文件 | 内容 |
|---|---|
| `fig_s7a_colosseum_paths.{pdf,png}` | (a) Colosseum s4：Seen2Map (D1)、Seen2Map + D-v2、MAGICIAN 三条轨迹与首次观测表面，同一相机，6.875 × 2.17 in |
| `fig_s7c_inside_mesh.{pdf,png}` | (c) 起点在网格内部：Neuschwanstein 起点 3 和起点 2 在 t = 0 的相机图像，背面为纯红，6.875 × 1.98 in |
| `fig_s7ac_stats.json` | 相机、裁剪框、数值、守卫检查 |

脚本：渲染 `../fig_s4_trajectories/render_compare.py`（`s7a_colosseum_s4`；`--mode sensor` 渲染 `s7c_*`）；拼图 `../fig_s4_trajectories/make_figs.py s7`。

## (a) Colosseum 起点 4（平台期 episode）

- **视角**：与 Fig. 1 v6 的 Colosseum 块是同一相机（`--frozen colosseum_s0_v53b_az000`：方位 0 / 仰角 25 / margin 0.6）。渲染视场放宽到 54.4°，使三条轨迹都在画内（眼点和朝向不变）。
- **记录**：
  - D1 = Table 1 的 `V3-T0-D1`；
  - D-v2 = `work_dirs/cvpr_results/supplementary/episodes/V3-T0-DV2/colosseum_s4.json`（svc 在 `supplementary/cl/closed_loop/V3-T0-DV2/V2M/svc/`）；
  - MAGICIAN = Table 1 `MAG-B`。

| 方法 | Final | AUC@100 | 本视角可见 ROI 在第 50 / 100 步被看到的比例 |
|---|---|---|---|
| Seen2Map (D1) | 0.623 | 0.581 | 0.746 / 0.755 |
| Seen2Map + D-v2 | 0.871 | 0.733 | 0.961 / 0.998 |
| MAGICIAN | 0.876 | 0.741 | 0.919 / 0.997 |

- **D1 的问题**：轨迹一直在场馆一侧（画面左边）的外面来回移动，画面右边那半个场馆的外墙和地面始终没看到（浅灰）。
- **D-v2 的作用**：加上可见性约束后，D-v2 的轨迹越过场馆，到了另一侧（画面右边），Final 与 MAGICIAN 持平。

## (c) 起点在网格内部（Neuschwanstein 起点 2）

- **相机**：模拟器传感器相机（fov 60，256 × 456 画幅，按 3 倍分辨率 768 × 1368 渲染），位姿为 t = 0 的执行位姿。不剔除背面，与模拟器相同。
- **背面判定**：面法向 · (面中心 − 相机中心) > 0，与 `fig/scripts/audit_start_backface.py` 相同。背面像素涂纯红 #FF0000，不加描边。
- **守卫**：两张图在 256 × 456 下的重渲染深度与存储的 svc 深度逐位相同（mask 一致率 1.0，最大深度差 0.0）。

| 面板 | 背面像素占比 | 天空占比 | Final（Seen2Map / MAGICIAN） |
|---|---|---|---|
| 起点 3，t = 0（正常） | 0.05 %（零星几处树叶 / 地面） | 73 % | 0.964 / 0.954 |
| 起点 2，t = 0 | 99.95 % | 0 % | 0.723 / 0.665 |

- 这是论文中唯一使用 Neuschwanstein 起点 2 的地方，只用来说明问题。
- 起点 2 / 4 是官方起点，所有方法都从这里出发。

## 图注（英文，可删减）

> **Figure S7. Failure cases.** (a) Colosseum, start 4: our default planner (D1) plateaus at 0.62 coverage. Its path stays outside one side of the arena (left), and the far half of the evaluation region (light grey, right) is never observed. With the visibility constraint (D-v2) the path crosses to the other side and reaches MAGICIAN's final coverage. Same camera for all three panels; path and surface colours as in Fig. S4. (b) Coverage curves of the same episode. (c) Two official Neuschwanstein start poses (shared by all methods) place the camera inside the photogrammetry mesh. The first camera image of start 2 (middle) shows only the backs of triangles: 99.95 % of its pixels are back faces (red, right), versus 0.05 % for the normal start 3 (left). The simulator does not cull back faces, so such episodes observe the scene from inside; their final coverage stays low for every method (Seen2Map 0.723, MAGICIAN 0.665, versus 0.964 / 0.954 from start 3).
