# Fig. S5：观测到的表面随时间变化（2026-11-20）

## 文件

| 文件 | 内容 |
|---|---|
| `fig_s5_time.{pdf,png}` | 2 个场景 × 2 行（Seen2Map、MAGICIAN）× 5 列（第 5 / 10 / 20 / 50 / 100 步），6.875 × 7.52 in，300 dpi |
| `fig_s5_stats.json` | 相机、裁剪框、每格的官方 Cov@t、本视角可见 ROI 在第 t 步被看到的比例、守卫检查 |

脚本：渲染 `../fig_s4_trajectories/render_compare.py`（`s5_eiffel_s2`、`s5_bridge_s3`，见 `work_dirs/cvpr_results/supplementary/renders/render_all.sh`）；拼图 `../fig_s4_trajectories/make_figs.py s5`。

## 选例与视角

`selection.csv` 的 S5 两行，即 Fig. 6 v5 的两个未见场景例子，各用 Fig. 6 v5 的视角：

| 场景 | Fig. 6 视角 | f1 参数 | 渲染视场 |
|---|---|---|---|
| Eiffel Tower s2 | 270 / 45 | 方位 180 / 仰角 45，`--focus scene`，margin 0.8 | 24.9° |
| Manhattan Bridge s3 | 90 / 20 | 方位 0 / 仰角 20，`--focus scene`，margin 0.8 | 29.0° |

- 同一场景的 10 格用同一相机、同一裁剪。
- 与 Fig. 6 的区别：Fig. 6 是正交投影 + GT 点；这里是透视网格渲染。渲染视场按评测 ROI 自动放宽或收窄（`--fit roi`），只画 ROI 内表面。
- 格子长宽比 = ROI 外包框的长宽比，上限 1.15，这是为了让全图高度留出图注位置。

## 画法

- **第 t 步前看到的 ROI 表面**：真实纹理。
- **还没看到的 ROI 表面**：浅灰。
- **ROI 外**：不画。
- 规则与 Fig. 6 v5 / Fig. 1 v6-1 城堡相同。"看到"的判定与 Fig. S4 相同：`f1_skin.seen`，即第 0..t 步的存储深度阴影图测试。
- **格下数字**：canonical 记录的官方 Cov@t（整个场景，不只这个视角），同一步两种方法中较大的加粗。

## 需要在图注里说明的事实

- **Eiffel s2，本视角下第 20 步的可见 ROI 比例**：MAGICIAN 0.712，Ours 0.499；但官方 Cov@20 是 Ours 更高（0.681 对 0.589）。
  - 这与 Fig. 6 v5 README 的记录一致：这个视角下 MAGICIAN 看到更多塔的正面。
  - Ours 第 10 步已经覆盖了塔身的另一侧（Cov@10 0.501 对 0.282），第 50 步看到塔的上半截，MAGICIAN 第 100 步才看到。
  - 第 100 步时 MAGICIAN 的 Final 更高（0.930 对 0.915）。
- **Bridge s3**：本视角可见 ROI 比例，第 20 步 Ours 0.766、MAGICIAN 0.239；官方 Cov@20 为 0.639 对 0.461。河面在 ROI 内，所以已观测的部分大面积是深色水面。

## 图注（英文，可删减）

> **Figure S5. Observed surface over time.** Surface of the evaluation region observed by step t (true texture; light grey = not yet observed) for Seen2Map (top row of each scene) and MAGICIAN (bottom row), t = 5, 10, 20, 50, 100, from the Fig. 6 viewpoints (Eiffel Tower start 2, Manhattan Bridge start 3; both scenes unseen by both methods). Numbers are the official coverage Cov@t of the whole scene, not of the shown view; the higher value of the two methods is in bold. From the Eiffel viewpoint MAGICIAN shows more of the tower's front at step 20 although our Cov@20 is higher (0.681 vs 0.589); our method observes the upper tower by step 50, MAGICIAN only by step 100, and MAGICIAN ends slightly higher (Final 0.930 vs 0.915).
