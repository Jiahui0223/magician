# Figure 1（teaser）

当前版本：`layout/fig1_teaser_v1.{png,pdf}`（6.875 × 2.62 in，按 CVPR 双栏 `\textwidth` 的打印尺寸绘制，600 ppi），绘图参数见 `layout/fig1_teaser_v1.json`。

左右宽度比为 4 : 2。

## 左图：真实场景 + 我们的 100 步轨迹

- **场景和轨迹**：Redeemer，起点 s3，取自 Table 1 的 V3-T0-D1 episode。
  - 101 个位姿读自 svc 记录：t = 0..99 直接读；t = 100 取 t = 99 记录里合法集合中被执行的那个，有断言校验。没有重新仿真。
- **渲染**：真实带纹理网格，用 magician env 的 PyTorch3D 渲染，渲染器与仿真器相同（环境光 0.85，场景对比度 1.1）。
  - 视角：方位 128°，仰角 16°，fov 35°，2× 超采样后降到 1572 × 2726。
- **显示处理（只影响显示）**：这个场景的贴图图集是每个三角形各占一小块，块之间有深色分隔线，高分辨率下会沿网格边画出黑线。
  - 处理办法：每个三角形的 UV 向中心内缩 0.75 个纹素。
  - 贴图图像和几何都没有改动。见 `f1_render_left.py:pad_texture`。
- **轨迹画法**：按步数着色（蓝 → 紫 → 粉 → 橙 → 金）。
  - 相邻位姿之间画直线，因为智能体在离散位姿网格上移动。
  - 每 10 步画一个视锥，空心圆表示起点。
  - 遮挡检查：轨迹采样点与 zbuf 比较，本视角下 100% 可见。
- **覆盖率**：official 覆盖率从 8% 到 98%（t = 0 / t = 100）。
  - 同一起点 MAG-B 的对比：AUC@100 0.937 vs 0.807，Cov@10 0.877 vs 0.421。
  - 这条轨迹是我们相对 MAGICIAN 增益较大的一条，图注不能暗示所有场景都这样。

## 右图：多场景"想象"的未来深度

- **来源**：4 个 Fig. 4 v4 已有案例（`../fig4/fig4_v4_sources`）。模型输出没有重新计算。
- **每行两列**：
  - 左：候选视角的真实彩色图。用同一个传感器相机（fov 60），按 3 倍传感器分辨率（768 × 1368）重新渲染。
  - 右：模型在移动前对该视角预测的深度，固定展示**假设 1**，没有在 4 个假设里挑。
- **校验**：重渲图降采样到 256 × 456，与 Fig. 4 已存的同一视角彩色图相比，平均差为 1.4 / 5.7（共 255 级，两个室内例有存图）。

| 行 | 案例 | 未知射线占比 | 假设 1 与 GT 的命中一致率（未知射线上） | 色尺（Spectral） |
|---|---|---|---|---|
| 1 | outdoor_colosseum_s1_t0 | 100% | 0.89 | 0–70 场景单位 |
| 2 | outdoor_alhambra_s4_t0 | 100% | 0.98 | 0–70 场景单位 |
| 3 | indoor_TbHJrupSAjP_L2_S2_t10 | 100% | 0.75 | 0–7.6 m |
| 4 | indoor_oLBMNvg9in8_L2_S50_t10 | 100% | 0.77 | 0.1–9.9 m |

- 4 个视角的射线全部是未知射线，所以右列整幅都是模型想象出来的，不是把已观测部分抄过来。
- 选例方式：从 Fig. 4 的 17 个案例里按观感挑选，偏向预测与真实结构一致的。图注应说明"示例"。
- 浅灰色 = 预测"该射线在建模区域内不命中表面"（天空、窗外或建模区域外）。

## 脚本（`scripts/`）

| 脚本 | 环境 | 作用 |
|---|---|---|
| `f1_render_left.py` | magician，GPU 轻量光栅化 | 左图渲染、轨迹投影、遮挡检查。输出到 `work_dirs/cvpr_results/figs/fig1/left/*.npz`，预览图在 `assets/left_preview/` |
| `f1_render_tiles.py` | magician，GPU 轻量光栅化 | 右图候选视角的高分辨率彩色图，复用 Fig. 4 的相机和渲染器。输出到 `work_dirs/cvpr_results/figs/fig1/tiles/*.npz` |
| `f1_compose.py` | seen2scene，CPU | 按打印尺寸排版，输出 `layout/fig1_teaser_<tag>.{png,pdf,json}` |

重现 v1：

```bash
cd /bsuscratch/jiahuizhang/projects/occupancy/seen2scene
CUDA_VISIBLE_DEVICES=0 /bsuscratch/jiahuizhang/envs/magician/bin/python experiments/cvpr_results/fig/fig1/scripts/f1_render_left.py \
    --scene redeemer --start 3 --az 128 --elev 16 --margin 0.82 --shift 0 -7 0 --size 1572 2726 --ss 2 --frustum 0.04 --tag final
CUDA_VISIBLE_DEVICES=0 /bsuscratch/jiahuizhang/envs/magician/bin/python experiments/cvpr_results/fig/fig1/scripts/f1_render_tiles.py
/bsuscratch/jiahuizhang/envs/seen2scene/bin/python experiments/cvpr_results/fig/fig1/scripts/f1_compose.py --left redeemer_s3_final_az128
```

- `f1_compose.py --stack 1`：把假设 2–4 画成叠在后面的卡片。v1 没用，因为在打印尺寸下显得乱。
- `--cases`：更换右图案例。可用的还有 bannerman_s0_t10、alhambra_s0_t10、bannerman_s3_t0、QUCTc6BB5sX_L1_S34_t40、neuschwanstein_s1_t0、redeemer_s3_t0、colosseum_s3_t0，都已渲染好。
- 备选场景的轨迹预览在 `assets/left_preview/`：neuschwanstein s1、pisa s4、eiffel s4、liberty s1、colosseum s0、dunnottar s4。

---

# v2（2026-11-14）：轨迹平滑 + 左右联动

当前版本：`layout/fig1_teaser_v2.{png,pdf,json}`。v1 文件保留不动。

## 改了什么

- **轨迹平滑**：改成"圆角折线"（`f1_render_left.py:fillet_path`）。
  - 直线段保持不变，每个拐角用二次贝塞尔曲线磨圆，切点位于较短相邻段的 38% 处，控制点就是相机位置。曲线与每个相机位置的距离约在 0.15 个网格步以内。
  - 来回折返（转角 > 155°）保留为原路往返。
  - 试过的另外两种：Catmull-Rom 会在折返处绕小圈；Chaikin 切角太多，视锥会悬空。都没用。
- **左右联动**：右图不再放多场景，改为展示左图同一条轨迹第 3 步的决策。
  - 左图：第 3 步的相机用金色圆圈标出；4 个候选视锥中，被选中的为金色实线，其余为灰色虚线。一条金色引线连到右图。
  - 右图上半部分：4 个候选视角"移动前想象"的深度。固定展示 K = 4 个假设中的第 1 个；灰色 = 地图已观测的射线，彩色 = 模型想象的射线。下方条形表示规划器的 D1 两步得分（预测覆盖增益）。编号按得分排序，1 号为金色，即被选中的视角。
  - 右图下半部分：移动到 1 号视角后的真实彩色图和真实深度。

## 数据和校验

- **规划器精确回放**（`fig/fig2/scripts/m3_planner_replay.py`，输出 `work_dirs/cvpr_results/figs/fig2/model/redeemer_s3_t{0,1,2,3,5,8}_replay.npz`）：
  - D1 得分与闭环日志逐位相等（max diff 0.0）；
  - 第 0 步编码网格的哈希与日志一致；
  - 被选中的视角 = 实际执行的视角。
- **第 3 步的 6 个候选**：

| 候选 | 动作 | D1 得分 | 未知射线占比 | 图中编号 |
|---|---|---|---|---|
| c2 | 原地旋转 | 647 | 41% | 1（被选中） |
| c0 | 平移 | 554 | 50% | 2 |
| c1 | 平移 | 334 | 19% | 未展示 |
| c5 | 平移 | 297 | 21% | 3 |
| c4 | 原地旋转 | 194 | 16% | 未展示 |
| c3 | 原地旋转 | 109 | 11% | 4 |

- **这一步的实际效果**：official 覆盖率从 56% 升到 67%（+11.3%）。
- **被选视角的想象 vs 真实**：假设 1 与真实深度的命中一致率，全部射线上为 0.89，未知射线上为 0.81。
- **真实视图**：由 `f1_step_views.py` 渲染。被选视角的重渲深度与存储记录 t+1 逐像素一致（mask 1.0，max rel dz 0.0）。
- **选这一步的原因**：在 t = 0、1、2、3、5、8 中，第 3 步的视角最能看清雕像，想象与真实最吻合，候选之间的得分差距也明显。
  - t = 0 的视角大多是天空；t = 2 的 c3 想象过度；t = 5、8 时被选视角里没有雕像。

## 重现 v2

```bash
cd /bsuscratch/jiahuizhang/projects/occupancy/seen2scene
for t in 0 1 2 3 5 8; do bash work_dirs/exp6_v3/run_py.sh 0 experiments/cvpr_results/fig/fig2/scripts/m3_planner_replay.py --scene redeemer --start 3 --t $t; done
CUDA_VISIBLE_DEVICES=0 /bsuscratch/jiahuizhang/envs/magician/bin/python experiments/cvpr_results/fig/fig1/scripts/f1_step_views.py redeemer 3 0 1 2 3 5 8
CUDA_VISIBLE_DEVICES=0 /bsuscratch/jiahuizhang/envs/magician/bin/python experiments/cvpr_results/fig/fig1/scripts/f1_render_left.py \
    --scene redeemer --start 3 --az 128 --elev 16 --margin 0.82 --shift 0 -7 0 --size 1572 2726 --ss 2 --frustum 0.04 --cand_step 3 --cand_scale 2.0 --tag v2b
/bsuscratch/jiahuizhang/envs/seen2scene/bin/python experiments/cvpr_results/fig/fig1/scripts/f1_compose_v2.py
```

- `f1_render_left.py --reuse <npz>`：沿用已有的渲染图，只重算叠加层，不加载网格，约 10 秒。
- `--smooth_mode fillet|chaikin|catmull`：切换平滑方式。

---

# v2.1 / v2.2 / v3（2026-11-14）

文件都在 `layout/`：

| 版本 | 文件 | 右图 |
|---|---|---|
| v2.1 | `fig1_teaser_v21.{png,pdf,json}` | 只放想象：得分前 6 名的候选，每个画出 K = 4 张想象深度图 + 得分条，不放真实视图 |
| v2.2 | `fig1_teaser_v22.{png,pdf,json}` | 前 4 名候选（每个 4 张）+ 移动到 1 号后的真实 RGB 和深度 |
| v3 | `fig1_teaser_v3.{png,pdf,json}` | 与 v2.2 完全相同的布局（前 4 名候选 + 真实视图），只把左图和放大镜里的场景换成"首次观测时间上色"（2026-11-14 按用户要求改，旧版 v3 用的是 v2.1 布局） |

参考图（不是论文面板，用户不采用三联图形式）：`fig1_v3_skin_compare.{png,pdf}`，同一机位下我们和 MAGICIAN（同一官方起点 s3）的上色对比。

## 共同改动（相对 v2）

- **轨迹线是一整条渐变带**：阴影和白色描边各作为一整条路径绘制，渐变色段不透明，接头处不再出现深浅点。
- **原路折返不画**：轨迹中"走一步再原路返回"（A → B → A）共 4 处。原来它们会在末端鼓出小半圆。除第 2→3→2 外都不画（第 3 步的位置是第 2 步选中的视角，要保留），实际隐藏 2 处。
- **拐角**：仍用圆角（`fillet_path`，切点在较短相邻段的 38% 处）。
  - v2 里有一个符号错误：直行的相机位置也被当成拐角处理。修正后，101 个位置中有 41 个严格落在曲线上。
- **视锥**：每 10 步附近取一个严格落在曲线上的执行位置（实际用的步：19、31、43、49、60、74、79、86、100）。
  - 只有第 60 步附近没有这样的位置，视锥平移到曲线上最近点，偏移 13.5 px（600 ppi 下约 0.57 mm）。
- **决策步改为 t = 2**：对 t = 0–20 共 21 步做了规划器精确回放，全部与闭环日志逐位一致。
  - 只有 t ≤ 2 时，选中视角几乎全是想象（已观测 ≤ 1%）；从 t = 4 起，想象占比降到 30% 以下，得分也小一个数量级。
  - t = 2 的选中视角：想象出的表面占 29% 的射线，已观测占 1%；与真实的命中一致率 0.89（未知射线上），中位相对深度误差 5.6%；覆盖率 41% → 56%（+14.9%）。
  - 排序见 `work_dirs/cvpr_results/figs/fig1/step_ranking.csv`（`scripts/f1_select_step.py`）。
- **放大镜插图**：第 2 步的位置在画面顶部，候选视锥太小看不清。插图（`scripts/f1_render_inset.py`）用同一机位、视场缩小 7 倍渲染，打印尺寸约放大 2.7 倍。
  - 插图里画出候选视锥，编号与右图一致，被选中的为金色。主图上用虚线框标出放大范围。
- **右图**：
  - 每个候选画 K = 4 个想象样本（规划器实际打分用的就是这 4 个）。灰色 = 地图已观测，彩色 = 想象。
  - 按 D1 得分排序，取前 k 名，没有挑选。得分为 1062 / 1019 / 870 / 478 / 323 / 273；第 7 名得分 131，未展示。
  - 4 个样本彼此很像：这一步被选视角的样本两两差异最小为 5%。这与 Table 3 的结论（K 不显著）一致，不宜在图注里强调"多样性"。

## v3：首次观测时间上色

- **计算方法**（`scripts/f1_skin.py`）：
  - 对左图每个可见表面像素，用每一步真实存储的深度做可见性检测，只计传感器量程 70 以内的观测（与覆盖率口径一致），记录第一次被看到的步数。
  - 第 100 步没有存储记录，用传感器相机在执行位姿处渲染。校验：在 t = 0、50 处，同样的渲染与存储记录逐像素一致。
- **上色范围**：只给评测框（settings.json 的 scene box，也就是覆盖率的计算域）内的表面上色，框外表面做淡化处理。
- **时间轴改为对数**（τ = 3）：98% 的表面在前 20 步内被看到，线性色轴会把整片都染成同一种蓝紫色。v3 的轨迹线也用同一色轴。
- **本视角下的统计**（像素占比，是示意，不是官方覆盖率）：

| 方法 | 看到 50% 的步数 | 看到 90% 的步数 |
|---|---|---|
| 我们 | 4 | 13 |
| MAGICIAN | 11 | 32 |

## 重现

```bash
cd /bsuscratch/jiahuizhang/projects/occupancy/seen2scene
B=work_dirs/cvpr_results/figs/fig1/replay_batch.sh; $B 0 0 1 2 3 4 5 6 7 8 9 10    # 规划器回放，其余步同理
MG=/bsuscratch/jiahuizhang/envs/magician/bin/python; F=experiments/cvpr_results/fig/fig1/scripts
CUDA_VISIBLE_DEVICES=0 $MG $F/f1_step_views.py redeemer 3 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20
/bsuscratch/jiahuizhang/envs/seen2scene/bin/python $F/f1_select_step.py
CUDA_VISIBLE_DEVICES=0 $MG $F/f1_render_left.py --scene redeemer --start 3 --az 128 --elev 16 --margin 0.82 --shift 0 -7 0 --size 1572 2726 --frustum 0.04 \
    --cand_step 2 --cand_scale 1.0 --sharp_steps 2 3 --reuse redeemer_s3_v2_az128 --tag v21
CUDA_VISIBLE_DEVICES=0 $MG $F/f1_render_inset.py --left redeemer_s3_v21_az128 --step 2 --zoom 7 --aim 0 -4.3 0 --tag v21
CUDA_VISIBLE_DEVICES=0 $MG $F/f1_render_inset.py --left redeemer_s3_v21_az128 --step 2 --zoom 7 --aim 0 -4.3 0 --skin V3-T0-D1 --tag v3
CUDA_VISIBLE_DEVICES=0 $MG $F/f1_skin.py --left redeemer_s3_v2_az128 --method V3-T0-D1
CUDA_VISIBLE_DEVICES=0 $MG $F/f1_skin.py --left redeemer_s3_v2_az128 --method MAG-B
cd $F; for v in v2.1 v2.2 v3; do /bsuscratch/jiahuizhang/envs/seen2scene/bin/python f1_compose_v21.py --variant $v; done
/bsuscratch/jiahuizhang/envs/seen2scene/bin/python f1_skin_compare.py
```

---

# v3.3（2026-11-14）

文件：`layout/fig1_teaser_v33.{png,pdf,json}`，脚本 `scripts/f1_compose_v33.py`。布局与 v2.2 / v3 相同，右图不变。

- **场景上色**：用户反馈 v3 的颜色"融到一起"，改为 8 段离散色块。
  - 分段：0 / 1 / 2 / 3–4 / 5–7 / 8–12 / 13–20 / 21–100。
  - 配色：turbo 等距取 8 色（蓝 → 青 → 绿 → 黄 → 橙 → 红），着色强度从 0.55 提到 0.78，并保留纹理明暗。
  - 各段在本视角评测框内的面积占比：14% / 27% / 3.5% / 7.5% / 15% / 22% / 10% / 1.6%。
- **轨迹线**：恢复 v2.2 的线性渐变（蓝紫 → 粉 → 橙金）。
  - 如果轨迹线也用分段色，第 21–100 步会全是同一种暗红。
  - 因此图上有两个图例："Path, step 0 … 100"（轨迹）和 "Surface first seen at step"（表面）。
- **立体相机模型**：用户觉得线框金字塔"太虚、太简陋"，改为三维相机模型。
  - 结构：机身、取景器、外扩的镜头筒、镜片。在三维里建模后投影，背面剔除，Lambert 明暗，按深度从远到近绘制（`f1_render_left.py:camera_glyph / glyph_data`）。
  - 主图上只放 5 台，取第 30、45、60、80、100 步附近严格落在轨迹线上的执行位置（实际是第 31、44、53、79、100 步），颜色与轨迹线一致。
- **放大镜改为特写**（`f1_render_inset.py --view_dist 32 --view_az 45 --view_el 32 --view_fov 30 --aim_cands 2 3 0 1`）：
  - 原因：在主图视角下，1 号（沿 −z 平移）和 3 号（沿 −x 平移）几乎前后重叠。特写换成从 +x+z 方向斜上方看，3 号在左、1 号在右、4 号（向下平移）在下、2 号（原地转向）在中间。
  - 内容：只画右图对应的 4 个候选（1 号为金色），以及到第 2 步为止走过的路。
  - 主图上的虚线框根据候选位置计算。

---

# v3.4 / v3.4b（2026-11-14）

文件：`layout/fig1_teaser_v34.{png,pdf,json}`（推荐）和 `layout/fig1_teaser_v34b.{png,pdf,json}`（对照）。脚本 `scripts/f1_compose_v34.py`。轨迹线、右图和整体布局都与 v3.3 相同。

- **场景上色改为 4 色**：蓝 #3B6FE0、绿 #22B573、黄 #F5B700、橙红 #E4572E。图例为 4 个等宽色块，每块下方标步数范围。
  - **v3.4**：分为 0–2 / 3–7 / 8–12 / 13–100 步，面积占比 44% / 22% / 22% / 12%。
  - **v3.4b**：按用户举例分为 0–20 / 21–50 / 51–70 / 71–100 步，面积占比 98.4% / 0.9% / 0.6% / 0%。因为这条轨迹在第 20 步就已看到 98.4% 的表面，整个场景几乎全是蓝色。
- **相机模型**：换成单反造型（`scripts/f1_camera_mesh.py`），由 PyTorch3D 渲染成单独的 RGBA 图层（`scripts/f1_render_cams.py`，Phong 光照带高光，3 倍超采样）。
  - 结构：圆角机身、棱镜顶、手柄、快门键、卡口环、镜筒、对焦环、外扩前环、镜片。
  - 主图上的 5 台位于第 31、44、53、79、100 步，机身颜色与轨迹线一致。特写里的 4 个候选中，1 号为金色，其余为浅灰。
- **特写里的视锥**：每个候选都加上虚线视锥，带浅色半透明填充，视野重叠处颜色更深。1 号为金色。
  - 视锥深度 = 2.6 × 3.58 × 0.62 ≈ 5.8 个场景单位，`--frus` 可调。

重现：

```bash
F=experiments/cvpr_results/fig/fig1/scripts; MG=/bsuscratch/jiahuizhang/envs/magician/bin/python
CUDA_VISIBLE_DEVICES=0 $MG $F/f1_render_inset.py --left redeemer_s3_v33_az128 --step 2 --skin V3-T0-D1 --glyph 3.0 --cand_scale 2.6 \
    --view_dist 32 --view_az 45 --view_el 32 --view_fov 30 --aim_cands 2 3 0 1 --aim 0 -2 0 --tag v34
CUDA_VISIBLE_DEVICES=0 $MG $F/f1_render_cams.py --mode main --left redeemer_s3_v33_az128 --size 4.2 --tag v34
CUDA_VISIBLE_DEVICES=0 $MG $F/f1_render_cams.py --mode inset --left redeemer_s3_v33_az128 --inset redeemer_s3_v33_az128_t2_v34 --size 3.0 --tag v34
cd $F; /bsuscratch/jiahuizhang/envs/seen2scene/bin/python f1_compose_v34.py; /bsuscratch/jiahuizhang/envs/seen2scene/bin/python f1_compose_v34.py --bins 0 21 51 71 101 --tag v34b
```

---

# v3.5：换场景（2026-11-14）

用户要求：以 v3.4b 为基础（分段 0–20 / 21–50 / 51–70 / 71–100），换成前 20 步只看到 40–50% 表面、其余几段较均匀的场景。Redeemer s3 太"好"了，98.4% 在前 20 步。

文件：`layout/fig1_teaser_v35_{pantheon,dunnottar,alhambra}.{png,pdf,json}`。布局、轨迹带、相机模型、右图与 v3.4b 相同。

## 筛选（`scripts/f1_screen_skin.py`）

- 对 Table 1 V3-T0-D1 的 65 个起点（13 个场景 × 5，不含起点在网格内部的 Neuschwanstein），每个起点 8 个方位角 × 2–3 个仰角，按左图的取景方式渲染预览，用与 `f1_skin.py` 相同的可见性检测算出每个像素首次被看到的步数，统计四段的面积占比。
- 输出：`work_dirs/cvpr_results/figs/fig1/screen/<scene>_s<k>.json`（每个视角的占比和逐步直方图）和预览图 `<scene>_s<k>_el<el>_az<az>.jpg`。
- 规律：我们赢 MAGICIAN 的 episode 一般在第 70 步前就看完了评测框内的可见表面，71–100 段几乎为 0。四段都较大的只有 Pantheon s3 / s0、Alhambra s3 这类我们输给 MAGICIAN 的 episode（AUC 0.565 vs 0.621 等），不用于 teaser。

## 三个场景

| 场景 | 左图视角 | 四段面积占比 | 起点 AUC：我们 / MAGICIAN | 决策步 | 被选视角 |
|---|---|---|---|---|---|
| Pantheon s1 | az 0, el 35 | 36 / 30 / 33 / 0.5% | 0.658 / 0.574 | t = 7 | 已观测 0%，想象命中 68% 射线，与真实一致率 0.84，覆盖 +5.6% |
| Dunnottar s2 | az 225, el 15 | 45 / 10 / 35 / 8% | 0.787 / 0.623 | t = 4 | 已观测 5%，想象 67%，一致率 0.95，覆盖 +6.7% |
| Alhambra s1 | az 135, el 25 | 43 / 36 / 17 / 0.1% | 0.675 / 0.348 | t = 6 | 已观测 0%，想象 70%，一致率 0.85，覆盖 +3.7% |

- 面积占比是本视角下评测框内可见表面的像素占比，是示意，不是官方覆盖率。
- 决策步按 `f1_select_step.py <case>` 的排序选（`work_dirs/cvpr_results/figs/fig1/step_ranking_<case>.csv`）。t = 0–20 的规划器回放与闭环日志逐位一致（Dunnottar s2 的 t = 0、1 没有任何量程内观测点，回放脚本无法保存，也不适合作图）。
- 排版改动（`f1_compose_v34.py` 新参数，默认值保持 v3.4 不变）：`--case`、`--legend_box`（图例白底卡片）、`--legend_w 1.05`、`--halo`（放大框白描边）、`--inset_xy / --inset_w`、`--link_side above` 与 `--link_route right`（Pantheon 的放大框在画面右侧，特写放到右上角，金色引导线从相机水平向右）。

## 重现

```bash
cd /bsuscratch/jiahuizhang/projects/occupancy/seen2scene
MG=/bsuscratch/jiahuizhang/envs/magician/bin/python; PY=/bsuscratch/jiahuizhang/envs/seen2scene/bin/python; F=experiments/cvpr_results/fig/fig1/scripts
CUDA_VISIBLE_DEVICES=0 $MG $F/f1_screen_skin.py --cases pantheon:1 dunnottar:2 alhambra:1 --elev 15 25 35
work_dirs/cvpr_results/figs/fig1/replay_case.sh 0 pantheon 1 $(seq 0 20)       # dunnottar 2 / alhambra 1 同理
CUDA_VISIBLE_DEVICES=0 $MG $F/f1_step_views.py pantheon 1 $(seq 0 20)
$PY $F/f1_select_step.py pantheon_s1
CUDA_VISIBLE_DEVICES=0 $MG $F/f1_render_left.py --scene pantheon --start 1 --az 0 --elev 35 --margin 0.85 --size 1572 2726 --ss 2 --frustum 0.04 --tag v35
CUDA_VISIBLE_DEVICES=0 $MG $F/f1_render_left.py --scene pantheon --start 1 --elev 35 --margin 0.85 --size 1572 2726 --frustum 0.04 --reuse pantheon_s1_v35_az000 --cand_step 7 --sharp_steps 7 8 --glyph 7.0 --tag v35c
CUDA_VISIBLE_DEVICES=0 $MG $F/f1_skin.py --left pantheon_s1_v35_az000 --method V3-T0-D1
CUDA_VISIBLE_DEVICES=0 $MG $F/f1_render_inset.py --left pantheon_s1_v35c_az000 --step 7 --skin V3-T0-D1 --glyph 3.2 --cand_scale 1.75 --view_dist 44 --view_az 240 --view_el 32 --view_fov 30 --aim_cands 0 6 7 1 --aim 0 -1 0 --tag v35b240
CUDA_VISIBLE_DEVICES=0 $MG $F/f1_render_cams.py --mode inset --left pantheon_s1_v35c_az000 --inset pantheon_s1_v35c_az000_t7_v35b240 --step 7 --cands 0 6 7 1 --pick 0 --size 3.2 --tag v35b240
CUDA_VISIBLE_DEVICES=0 $MG $F/f1_render_cams.py --mode main --left pantheon_s1_v35c_az000 --steps 30 45 60 80 100 --size 6.0 --tag v35s
cd $F; L="--bins 0 21 51 71 101 --legend_box 1 --halo 1 --legend_w 1.05 --legend_xy 3.413 2.42"
$PY f1_compose_v34.py --case pantheon_s1 --left pantheon_s1_v35c_az000 --inset pantheon_s1_v35c_az000_t7_v35b240 --cams_main pantheon_s1_v35c_az000_main_v35s \
    --cams_inset pantheon_s1_v35c_az000_inset_t7_v35b240 --step 7 ${=L} --inset_w 1.25 --inset_xy 3.253 0.03 --link_side above --link_route right --tag v35_pantheon
# Dunnottar s2：az 225 el 15，t = 4，候选 5 6 0 2（选 5），特写 --glyph 3.6 --cand_scale 1.55 --view_dist 42 --view_az 135 --view_el 36（tag v35a135），主图相机 --steps 30 45 60 86 100 --size 7.0
# Alhambra s1：az 135 el 25，t = 6，候选 4 2 0 6（选 4），特写 --glyph 3.0 --cand_scale 1.8 --view_dist 44 --view_az 330 --view_el 36（tag v35b330），主图相机 --steps 30 45 60 78 100 --size 4.8
```

---

# v3.6：Alhambra，颜色与轨迹统一 + 读图步骤（2026-11-14）

用户选定 v3.5 的 Alhambra s1。文件：`layout/fig1_teaser_v36.{png,pdf,json}`（推荐，累积面积图）和 `layout/fig1_teaser_v36_bars.{png,pdf,json}`（柱状图对照）。脚本 `scripts/f1_compose_v36.py`（新文件，旧脚本未改）。

- **蒙皮颜色取自轨迹渐变**：每段的颜色就是轨迹在该段内某一步的颜色，粉色相机首次看到的表面也是粉色调。
  - 取色步：0–20 → 第 0 步，21–50 → 第 42 步，51–70 → 第 63 步，71–100 → 第 92 步；再混 10% 白色提亮。颜色为 #505ddc / #c652b7 / #e86678 / #f3a02a。
  - 取段中点（第 10 / 35 / 60 / 85 步）也试过：前两段色相只差约 45°，建筑上蓝紫难分，因此改为段内拉开取色（`--bin_at` 可调）。
- **图例卡片**：三行共用一条步数轴（0–100，线性）。
  - 上：累积面积图。横轴为步数，纵轴为已看到的可见表面；每段一层颜色，并向右延续，所以最右端的竖条就是各段的面积占比。图上不写百分比。
  - 中：轨迹渐变条（Path）。
  - 下：四个色块（First seen），宽度按步数范围成比例，刻度为 0 / 20 / 50 / 70 / 100。
  - `--chart bars` 改为每段一根柱子。
- **读图步骤**：用深色胶囊标签，与候选的圆形编号区分。
  - Step 1 Candidate views（左上特写，替代原来的 "Step 6: candidate views"）
  - Step 2 Imagine 4 samples per candidate（右图标题；observed / imagined 图例移到第二行右侧）
  - Step 3 Pick the best (bar = predicted gain)（替代 "bar: predicted coverage gain"）
  - Step 4 Move to ① and observe（替代 "Real view after moving to ①"）
- 数据不变：面积占比 42.6 / 36.3 / 16.9 / 0.1%，到第 100 步共看到 95.8%。

```bash
cd experiments/cvpr_results/fig/fig1/scripts; PY=/bsuscratch/jiahuizhang/envs/seen2scene/bin/python
$PY f1_compose_v36.py --tag v36; $PY f1_compose_v36.py --chart bars --tag v36_bars
```

---

# v3.7：回到 v3.5 风格，改轨迹配色（2026-11-14）

用户反馈：v3.6 不如 v3.5 好看，包括配色对比度差、图例卡片不透明且字多、深色 Step 胶囊和整体不协调。要求保留 v3.5 的高对比四色和半透明框，改用轨迹去配合蒙皮。

文件：`layout/fig1_teaser_v37.{png,pdf,json}`（图例与 v3.5 相同）和 `layout/fig1_teaser_v37_chart.{png,pdf,json}`（图例上方多一个不带文字的累积小图）。脚本 `scripts/f1_compose_v37.py`，配色定义在 `scripts/f1_palette.py`。

- **蒙皮**：与 v3.5 完全相同，蓝 #3B6FE0、绿 #22B573、黄 #F5B700、橙红 #E4572E，对应 0–20 / 21–50 / 51–70 / 71–100 步。
- **轨迹渐变改色**：四个颜色分别放在各段中点（第 10 / 35.5 / 60.5 / 85.5 步），中间平滑过渡。
  - 主图 5 台相机的机身用同一渐变重新渲染：`f1_render_cams.py --palette pal4`，tag v37s。
  - 图例里的 "Path" 渐变条同步改色。
- **读图步骤**：沿用 v3.5 的字体和半透明框，不用深色胶囊。
  - 特写里为 "Step 1: candidate views"，金棕色字加半透明白框，即 v3.5 原来的 "Step 6" 标签。
  - 右图标题前加金棕色前缀："Step 2: Imagined before moving"、"Step 3: pick the best"（后接灰色 "bar: predicted coverage gain"）、"Step 4: Real view after moving to ①"。
- 其余与 v3.5 Alhambra 相同：机位、特写、视锥、放大框、白底半透明图例卡片（不透明度 0.88），以及右图内容。

```bash
cd /bsuscratch/jiahuizhang/projects/occupancy/seen2scene
CUDA_VISIBLE_DEVICES=0 /bsuscratch/jiahuizhang/envs/magician/bin/python experiments/cvpr_results/fig/fig1/scripts/f1_render_cams.py --mode main --left alhambra_s1_v35c_az135 --steps 30 45 60 78 100 --size 4.8 --palette pal4 --tag v37s
cd experiments/cvpr_results/fig/fig1/scripts; PY=/bsuscratch/jiahuizhang/envs/seen2scene/bin/python
$PY f1_compose_v37.py --tag v37; $PY f1_compose_v37.py --chart area --tag v37_chart
```

---

# v3.8（2026-11-14）

文件：`layout/fig1_teaser_v38.{png,pdf,json}`。与 v3.7 相比只改两处，脚本仍是 `scripts/f1_compose_v37.py`（新参数 `--card 0`）。

- **主图相机从 5 台增加到 8 台**，每种颜色 2 台，都放在严格落在轨迹线上的执行位置：
  - 蓝：第 10 步（纯蓝）、第 16 步
  - 绿：第 30 步（略带蓝）、第 42 步（略带黄）
  - 黄：第 55 步、第 60 步（纯黄）
  - 橙红：第 85 步、第 100 步
  - 避让：第 0–8 步在放大框内，第 67 步压在放大框边上，第 35 步会被左上特写遮住，因此都没选。相邻相机在 1190 px 宽的预览中至少相距约 70 px。
- **右下角图例去掉白色卡片**，色块和文字直接画在图上；文字加 0.8 pt 的白色细描边，保证在纹理上可读。

```bash
cd /bsuscratch/jiahuizhang/projects/occupancy/seen2scene
CUDA_VISIBLE_DEVICES=0 /bsuscratch/jiahuizhang/envs/magician/bin/python experiments/cvpr_results/fig/fig1/scripts/f1_render_cams.py --mode main --left alhambra_s1_v35c_az135 --steps 10 16 30 42 55 60 85 100 --size 4.8 --palette pal4 --tag v38s
cd experiments/cvpr_results/fig/fig1/scripts; /bsuscratch/jiahuizhang/envs/seen2scene/bin/python f1_compose_v37.py --cams_main alhambra_s1_v35c_az135_main_v38s --card 0 --tag v38
```

---

# v3.9 / v3.9b：图例中间加覆盖率曲线图（2026-11-14）

文件：`layout/fig1_teaser_v39.{png,pdf,json}`（竖切，按用户描述）和 `layout/fig1_teaser_v39b.{png,pdf,json}`（横向叠层）。其余与 v3.8 相同。脚本 `f1_compose_v37.py --chart auc|stack --card 0`。

- **位置**：在 "Path" 渐变条和 "Surface first seen at step" 之间，横轴为步数 0–100，与上方的 Path 条对齐。
- **样式**：透明底，没有文字。曲线和底线为深色细线加白描边，色块之间用 0.45 pt 白线分隔。曲线为本视角下评测框内可见表面的"已看到比例"（与场景上色同一口径），各步之间直线相连。
- **两种分色方式**，面积均以占整个图框的比例计：

| 版本 | 怎么分色 | 蓝 / 绿 / 黄 / 橙红 |
|---|---|---|
| v3.9（竖切） | 曲线下面积按步数段竖着切开，蓝 = 第 0–20 步的 AUC | 5.8 / 17.4 / 18.8 / 27.8% |
| v3.9b（横向叠层） | 每一层是该段首次看到的表面，之后一直保留；蓝层面积 = 早期看到的表面对 AUC 的贡献 | 39.3 / 22.2 / 7.9 / 0.0% |

- 注意：竖切版中橙红最大，但场景里橙红只占 0.1%。原因是后期覆盖率已饱和，71–100 段面积大只是因为它宽 30 步。横向叠层版的颜色比例与场景一致，也直接体现"早看到得多，AUC 就高"。

```bash
cd experiments/cvpr_results/fig/fig1/scripts; PY=/bsuscratch/jiahuizhang/envs/seen2scene/bin/python; A="--cams_main alhambra_s1_v35c_az135_main_v38s --card 0"
$PY f1_compose_v37.py ${=A} --chart auc --tag v39; $PY f1_compose_v37.py ${=A} --chart stack --tag v39b
```

---

# v3.9 Final（2026-11-14）

用户选定横向叠层版 v3.9b，并作为定稿：`layout/fig1_teaser_v39_final.{png,pdf,json}`。重新生成，输入与 v3.9b 完全相同，json 中除 tag 外逐项一致。

```bash
cd experiments/cvpr_results/fig/fig1/scripts; /bsuscratch/jiahuizhang/envs/seen2scene/bin/python f1_compose_v37.py --cams_main alhambra_s1_v35c_az135_main_v38s --card 0 --chart stack --tag v39_final
```

---

# Teaser V4：多场景拼贴（2026-11-14，试验方案）

用户要求：不要右图，只放左图那种效果的多个场景，用不规则、流线形（类似 S 形）的分割拼在一张图上，可以有遮挡，参考 MAGICIAN teaser 的切割方式。

文件：`layout/fig1_teaser_v4.{png,pdf,json}`（白色天空）和 `layout/fig1_teaser_v4b.{png,pdf,json}`（推荐：浅灰蓝天空渐变，白色分割缝可见）。

- **版面**（`scripts/f1_v4_layout.py`，6.875 × 2.62 in）：两条 S 形竖向曲线把页面分成左、中、右三列，中列再由一条波浪线分成上下两块。白色分割缝宽 0.035 in。

| 格子 | 场景 | 方位角 / 仰角 / margin | 渲染尺寸（H × W） | 四段面积占比 | 相机步数 |
|---|---|---|---|---|---|
| A 左（大） | Alhambra s1 | 135 / 25 / 1.0 | 1572 × 1566 | 43 / 36 / 17 / 0.1% | 8 10 32 35 60 62 75 85 |
| B 中上 | Pantheon s1 | 0 / 35 / 0.65 | 876 × 1668 | 35 / 29 / 35 / 0.4% | 8 13 31 34 56 60 85 88 |
| C 中下 | Dunnottar s2 | 225 / 15 / 0.55 | 888 × 1800 | 43 / 8 / 49 / 0.4% | 9 30 44 60 64 86 |
| D 右（竖） | Redeemer s0 | 315 / 10 / 0.95（`--focus scene`） | 1572 × 1263 | 45 / 44 / 9 / 1% | 2 48 53 59 88 90 |

  - Redeemer s0 是新加的场景：竖构图筛选 `f1_screen_skin.py --cases redeemer:0 --size 480 370 --tag _v4p`。起点 AUC 我们 0.832 / MAGICIAN 0.788。雕像主体在第 21–50 步才被看到，所以是绿色。
  - 四段面积占比为该格子取景下评测框内可见表面的像素占比（Dunnottar 的取景比 v3.5 更近，所以和之前不同）。
- **相机**（`scripts/f1_v4_pick.py` → `work_dirs/cvpr_results/figs/fig1/v4_cams.json`）：在严格落在轨迹线上、可见、离分割缝至少 0.1 in、不进图例区的执行位置中，按颜色轮流挑选（先每色 1 台，再每色补第 2 台），相邻至少相距 0.24 in。
  - Dunnottar 和 Redeemer 的轨迹在格子内可用的位置较少，各只有 6 台，但每种颜色至少 1 台。
  - 相机大小按"margin × 场景半径 / 格子短边"换算，印刷尺寸为 v3.8 的 0.85 倍；Dunnottar 再缩到 6.0。
- **其余**：
  - 蒙皮颜色、轨迹渐变和相机配色与 v3.8 / v3.9 相同。
  - 共用一个透明图例（v3.8 样式），放在右格的天空处。
  - 每格角上有小号斜体场景名，`--labels 0` 可去掉。
- 蒙皮文件为 `skin/<case>_V3-T0-D1_v4.npz`，没有覆盖 v3.x 用的 `_v3.npz`。

```bash
cd /bsuscratch/jiahuizhang/projects/occupancy/seen2scene
MG=/bsuscratch/jiahuizhang/envs/magician/bin/python; PY=/bsuscratch/jiahuizhang/envs/seen2scene/bin/python; F=experiments/cvpr_results/fig/fig1/scripts
CUDA_VISIBLE_DEVICES=0 $MG $F/f1_render_left.py --scene alhambra --start 1 --az 135 --elev 25 --margin 1.0 --size 1572 1566 --ss 2 --frustum 0.04 --tag v4
CUDA_VISIBLE_DEVICES=0 $MG $F/f1_render_left.py --scene pantheon --start 1 --az 0 --elev 35 --margin 0.65 --size 876 1668 --ss 2 --frustum 0.04 --tag v4
CUDA_VISIBLE_DEVICES=0 $MG $F/f1_render_left.py --scene dunnottar --start 2 --az 225 --elev 15 --margin 0.55 --size 888 1800 --ss 2 --frustum 0.04 --tag v4
CUDA_VISIBLE_DEVICES=0 $MG $F/f1_render_left.py --scene redeemer --start 0 --az 315 --elev 10 --margin 0.95 --size 1572 1263 --ss 2 --frustum 0.04 --focus scene --tag v4
for n in alhambra_s1_v4_az135 pantheon_s1_v4_az000 dunnottar_s2_v4_az225 redeemer_s0_v4_az315; do CUDA_VISIBLE_DEVICES=0 $MG $F/f1_skin.py --left $n --method V3-T0-D1 --tag v4; done
$PY $F/f1_v4_pick.py          # 然后对每格：f1_render_cams.py --mode main --left <left> --steps <steps> --size <size> --palette pal4 --tag v4（Dunnottar --size 6.0）
cd $F; $PY f1_compose_v4.py --tag v4; $PY f1_compose_v4.py --sky 1 --tag v4b
```

---

# Teaser V4.1：浮岛拼贴（2026-11-14，试验方案）

用户反馈 V4 的 S 形分割太生硬，要求结合场景特点自由排版，形式不限。文件：`layout/fig1_teaser_v41.{png,pdf,json}`，脚本 `scripts/f1_compose_v41.py`。

- **思路**：不画分割线，每个场景只保留地标周围一圈地形，渲染成带透明背景的"浮岛"，用场景自己的轮廓作为边界。按形状自由摆放，允许前后遮挡，底下加柔和投影，背景为很浅的天空渐变。
  - 裁剪方式：`f1_render_left.py --crop s [--crop_floor d]`，只影响显示。保留重心落在评测框 x–z 半轴 × s 的有机椭圆内的面（半径带两个低频起伏），可选再去掉评测框底面以下 d 个单位的面。
  - 首次观测步仍按真实全网格的存储深度计算（`f1_skin.py` 只在出图渲染时用裁剪后的网格），因此评测框内的上色与未裁剪时一致。例如 Redeemer 评测框内可见像素数在加高度下限前后相同。
- **5 个场景**（从后往前绘制）：

| 场景 | 起点 | 方位角 / 仰角 / margin / 裁剪 | 页面位置 | 四段面积占比 | 相机步数 |
|---|---|---|---|---|---|
| Dunnottar | s2 | 225 / 18 / 0.75 / 1.15 | 中列上方 | 48 / 10 / 34 / 8% | 9 30 44 60 64 86 |
| Alhambra | s1 | 135 / 25 / 0.92 / 1.35 | 左侧大块 | 42 / 36 / 17 / 0% | 8 10 32 35 60 62 75 85 |
| Pantheon | s1 | 0 / 35 / 0.8 / 1.35 | 中列下方（压住 Dunnottar 的礁石底部） | 33 / 30 / 35 / 0% | 8 13 32 34 56 60 85 88 |
| Eiffel | s2（新加，AUC 我们 0.789 vs MAGICIAN 0.742） | 90 / 20 / 0.85 / 1.4 | 右侧，偏下 | 49 / 45 / 4 / 0% | 10 35 63 66 |
| Redeemer | s0 | 315 / 10 / 0.8 / 1.0，floor 2 | 最右，偏上 | 45 / 41 / 6 / 5% | 20 53 59 85 87 |

  - 按用户建议，Dunnottar 放在中列上方，Pantheon 放在下方。两座塔形地标放在右侧，一高一低错开。
  - Eiffel 的竖构图筛选：`f1_screen_skin.py --cases eiffel:0 eiffel:2 eiffel:3 eiffel:4 --size 480 300 --tag _v4p`，选 s2 az 90 el 20（48 / 46 / 4 / 0%）。
- **相机**：`f1_compose_v41.py --pick` 生成 `work_dirs/cvpr_results/figs/fig1/v41_cams.json`，规则同 V4（按颜色轮流挑，相距至少 0.22 in，避开图例），印刷大小为 v3.8 的 0.68 倍。
  - Eiffel 只有 4 台（第 71–100 步的轨迹在框外），Redeemer 5 台。
- **图例**：透明，放在左上天空。每个岛有小号斜体名字，`--labels 0` 可去掉。

```bash
cd /bsuscratch/jiahuizhang/projects/occupancy/seen2scene; MG=/bsuscratch/jiahuizhang/envs/magician/bin/python; F=experiments/cvpr_results/fig/fig1/scripts
# 渲染与蒙皮（每个场景同理；tag v41，--focus scene --ss 2 --frustum 0.04）
CUDA_VISIBLE_DEVICES=0 $MG $F/f1_render_left.py --scene redeemer --start 0 --az 315 --elev 10 --margin 0.8 --size 1452 795 --crop 1.0 --crop_floor 2 --ss 2 --focus scene --frustum 0.04 --tag v41
CUDA_VISIBLE_DEVICES=0 $MG $F/f1_skin.py --left redeemer_s0_v41_az315 --method V3-T0-D1 --tag v41
#   alhambra 1 135 / el 25 / m 0.92 / 1392x1530 / crop 1.35；dunnottar 2 225 / 18 / 0.75 / 960x1560 / 1.15；pantheon 1 0 / 35 / 0.8 / 942x1530 / 1.35；eiffel 2 90 / 20 / 0.85 / 1572x690 / 1.4
cd $F; /bsuscratch/jiahuizhang/envs/seen2scene/bin/python f1_compose_v41.py --pick     # 然后对每个岛 f1_render_cams.py --mode main --palette pal4 --tag v41
/bsuscratch/jiahuizhang/envs/seen2scene/bin/python f1_compose_v41.py --tag v41
```

---

# Teaser V4.2：紧凑拼贴 + 蓝色为主的视角（2026-11-14，试验方案）

用户反馈 V4.1 的浮岛太散（尤其右侧），要像 V4b 那样紧凑，并改用蓝色（前 20 步首次看到）占多数的视角，更能体现效率。文件：`layout/fig1_teaser_v42.{png,pdf,json}`，脚本 `scripts/f1_v42_layout.py` 和 `scripts/f1_compose_v42.py`。

- **版面**：5 块铺满整页，没有空白。分割线是直线，统一向同一方向微斜（上下错开 0.14 in），中列再用一条略斜的线分成上下两块。白缝宽 0.035 in，天空为整页统一的浅灰蓝渐变（同 V4b）。
- **视角选择**：在筛选数据中，只从我们 AUC ≥ MAGICIAN 的起点里挑，条件是 0–20 步占 58–82%，且至少还有两种颜色各占 ≥ 3%。每块按自身比例重新取景渲染（tag v42）。

| 块 | 场景 | 方位角 / 仰角 / margin | 渲染尺寸（H × W） | 四段面积占比 | 相机步数 |
|---|---|---|---|---|---|
| A 左 | Alhambra s1 | 45 / 35 / 0.9 | 1572 × 1476 | 67 / 13 / 17 / 0.4% | 8 10 30 35 60 62 84 91 |
| B 中上 | Dunnottar s2 | 270 / 25 / 0.6 | 822 × 1494 | 72 / 14 / 11 / 3% | 9 18 30 35 52 60 86 95 |
| C 中下 | Pantheon s1 | 315 / 35 / 0.62 | 876 × 1497 | 58 / 11 / 30 / 0.1% | 8 12 32 39 60 65 82 93 |
| D 右一 | Eiffel s2 | 45 / 30 / 0.75 | 1572 × 852 | 70 / 25 / 3 / 0% | 2 6 23 35 61 75 |
| E 右二 | Redeemer s0 | 45 / 20 / 0.5（`--focus scene`） | 1572 × 729 | 70 / 11 / 12 / 6% | 20 48 89（第 85 步手动去掉：离画面相机太近，显得过大） |

- 相机挑选规则同 V4（`--pick`，离分割缝至少 0.1 in，相距至少 0.22 in，避开图例），印刷大小为 v3.8 的 0.75 倍。
- 图例为透明样式，放在 Alhambra 块右上的天空处（放在右侧时会被 D / E 之间的白缝切开，并压到 Redeemer 的轨迹）。每块角上有小号斜体场景名。

```bash
cd /bsuscratch/jiahuizhang/projects/occupancy/seen2scene; MG=/bsuscratch/jiahuizhang/envs/magician/bin/python; F=experiments/cvpr_results/fig/fig1/scripts
CUDA_VISIBLE_DEVICES=0 $MG $F/f1_render_left.py --scene alhambra --start 1 --az 45 --elev 35 --margin 0.9 --size 1572 1476 --ss 2 --frustum 0.04 --tag v42
CUDA_VISIBLE_DEVICES=0 $MG $F/f1_skin.py --left alhambra_s1_v42_az045 --method V3-T0-D1 --tag v42
#   dunnottar 2 270 / 25 / 0.6 / 822x1494；pantheon 1 315 / 35 / 0.62 / 876x1497；eiffel 2 45 / 30 / 0.75 / 1572x852；redeemer 0 45 / 20 / 0.5 / 1572x729 --focus scene
cd $F; /bsuscratch/jiahuizhang/envs/seen2scene/bin/python f1_compose_v42.py --pick    # 然后对每块 f1_render_cams.py --mode main --palette pal4 --tag v42
/bsuscratch/jiahuizhang/envs/seen2scene/bin/python f1_compose_v42.py --tag v42
```

---

# Teaser V4.3：重新取景 Dunnottar / Redeemer + 更圆的轨迹（2026-11-15，试验方案）

用户对 V4.2 的反馈：
- 架构很好；
- Dunnottar 背景发黑、缩得太小，应突出主体；
- Christ the Redeemer 最好展示完整神像；
- 轨迹拐角可以更圆。

文件：`layout/fig1_teaser_v43.{png,pdf,json}`，脚本 `scripts/f1_compose_v43.py`。版面沿用 `f1_v42_layout.py`。

**Dunnottar（B）**
- **背景发黑的原因**：网格里包含大片深色海面和崖壁，评测框外的纹理只做了淡化，看上去仍是深灰。
- **处理**：
  - 用 `--crop 1.25 --crop_floor 30` 只保留城堡所在的岬角，海面和远处陆地都去掉（只影响显示），背景变成整页的浅天空。
  - 取景改为 `--focus scene`、方位角 205°、仰角 22°、margin 0.38，目标点抬高 10 个单位到城堡高度。城堡建筑的轮廓衬在天空上。
- **试过但没用的方案**：
  - 仰角 32°（v43a / b）：俯视下平台是一整片蓝色，看不出城堡。
  - 仰角 22° 且目标在框中心（v43d）：下半部被黄色崖壁占满。
- **提亮**：草地纹理较暗，蓝色会显得发黑，所以先对纹理做 gamma 0.6 再上色（只影响亮度）。
- **四段面积占比**：76 / 10 / 11 / 3%。

**Christ the Redeemer（E）**
- **神像不完整的原因**：V4.2 对准评测框中心，而框中心在神像前方的平台上（神像在 z≈1，框中心在 z≈21），所以手臂被画面切掉。
- **处理**：目标移到神像本身，方位角 75°、仰角 15°、margin 0.56。目标再沿屏幕方向平移约 3 个单位，让神像落在斜切格子的视觉中心，双臂两侧都留了空。
- **四段面积占比**：80 / 4 / 11 / 5%。

**轨迹（全部 5 块）**
- 新增显示曲线 `f1_render_left.py --smooth_mode sweep`（函数 `sweep_path`）：
  - 先去掉直行点，一段直线不论多长都算一条边；
  - 每个拐角用三次 Bézier 圆角，两侧切进各自边长的 50%，最多 2 个网格步；
  - 长直线之间是大圆弧，一步一拐的阶梯变成平滑的波浪。
- **代价**：曲线不再经过拐角处的真实位置。各块位置到曲线距离的中位为 0.08–0.21 格，p90 为 0.32–1.06 格。最大 1.0–1.6 格，出现在 V4.2 起就不画的一步往返小尖刺处。
- A / C / D 的网格渲染与 V4.2 完全相同（`--reuse`），只重算了轨迹叠加层，蒙皮直接复用 v42 的结果。

**相机**
- 用 `f1_compose_v43.py --pick` 生成 `work_dirs/cvpr_results/figs/fig1/v43_cams.json`，按颜色轮流挑，规则同 V4.2，另外两条新规则：
  - 只挑离曲线 ≤ 0.3 格的位置，渲染时把相机平移到曲线上（`f1_render_cams.py --snap`，最大平移 3.0 个场景单位）；
  - 不挑离画面相机太近的（视深 ≥ 0.45 倍取景距离）。
- 渲染时每台相机按视深缩放，屏幕上大小一致（`--const_screen`），避免前景相机变成大方块。
- 现在 Redeemer 和 Dunnottar 四种颜色的相机都有。

| 块 | 场景 | 网格渲染 | 蒙皮 | 相机步数 |
|---|---|---|---|---|
| A | Alhambra s1 | `alhambra_s1_v43_az045`（reuse v42） | v42 | 8 10 33 35 60 62 84 91 |
| B | Dunnottar s2 | `dunnottar_s2_v43e_az205` | v43e，gamma 0.6 | 9 13 29 37 60 62 86 87 |
| C | Pantheon s1 | `pantheon_s1_v43_az315`（reuse v42） | v42 | 10 12 32 39 60 65 82 89 |
| D | Eiffel s2 | `eiffel_s2_v43_az045`（reuse v42） | v42 | 2 6 35 39 60 62 85 |
| E | Redeemer s0 | `redeemer_s0_v43c_az075` | v43c | 10 49 57 70 85 87 |

图注建议：path drawn as a smoothed curve through the executed camera positions。

```bash
cd /bsuscratch/jiahuizhang/projects/occupancy/seen2scene; MG=/bsuscratch/jiahuizhang/envs/magician/bin/python; F=experiments/cvpr_results/fig/fig1/scripts
SW="--smooth_mode sweep --sweep_frac 0.5 --sweep_rmax 2.0 --frustum 0.04 --ss 2"
CUDA_VISIBLE_DEVICES=0 $MG $F/f1_render_left.py --scene dunnottar --start 2 --az 205 --elev 22 --margin 0.38 --shift 0 10 0 --focus scene --crop 1.25 --crop_floor 30 --size 822 1494 $SW --tag v43e
CUDA_VISIBLE_DEVICES=0 $MG $F/f1_skin.py --left dunnottar_s2_v43e_az205 --method V3-T0-D1 --tag v43e
CUDA_VISIBLE_DEVICES=0 $MG $F/f1_render_left.py --scene redeemer --start 0 --az 75 --elev 15 --margin 0.56 --focus scene --shift -4.69 2.85 -19.65 --size 1572 729 $SW --tag v43c
CUDA_VISIBLE_DEVICES=0 $MG $F/f1_skin.py --left redeemer_s0_v43c_az075 --method V3-T0-D1 --tag v43c
CUDA_VISIBLE_DEVICES=0 $MG $F/f1_render_left.py --reuse alhambra_s1_v42_az045 --scene alhambra --start 1 --elev 35 --margin 0.9 --size 1572 1476 --smooth_mode sweep --frustum 0.04 --tag v43
#   pantheon_s1_v42_az315: --elev 35 --margin 0.62 --size 876 1497；eiffel_s2_v42_az045: --elev 30 --margin 0.75 --size 1572 852
cd $F; /bsuscratch/jiahuizhang/envs/seen2scene/bin/python f1_compose_v43.py --pick   # 然后每块 f1_render_cams.py --mode main --palette pal4 --const_screen --snap --tag v43（命令见 work_dirs/cvpr_results/figs/fig1/v43_cams.sh）
/bsuscratch/jiahuizhang/envs/seen2scene/bin/python f1_compose_v43.py --tag v43
```

备选渲染保留在 `work_dirs/cvpr_results/figs/fig1/left/`：
- Dunnottar：v43a（az 205 el 32）、v43b（az 225 el 32）、v43d（az 205 el 22，目标在框中心）、v43f（az 205 el 28）；
- Redeemer：v43a（az 75，margin 0.5）、v43b（az 90）。

用 `f1_compose_v43.py --tile B=<left>:<skin>:<gamma>` 可替换任一块。

## V4.3t：透明背景（2026-11-15）

用户要求去掉浅蓝天空，背景直接透明（放在白色页面上即为白色）。

- 文件：`layout/fig1_teaser_v43t.{png,pdf,json}`。
- 命令：`f1_compose_v43.py --bg transparent --tag v43t`。
- 内容与 V4.3 完全相同，只是没有网格的像素 alpha = 0。PNG 为 RGBA，其中 33% 像素全透明。
- 网格边缘的半透明像素做了反预乘，所以放在任何底色上都没有白边。
- 默认 `--bg sky` 逐像素复现 V4.3（已核对，差值 0）。
- 白色分割缝仍然画在透明区域上：放在白色页面上看不见；放在彩色底上，天空部分会露出白色斜线。

---

# Teaser V4.4：修正相机贴线 + 轨迹遮挡（2026-11-15）

用户反馈 V4.3t：
- Alhambra 的绿色相机和红色线条重合，位置有偏差；
- 路径是 3D 的，被遮挡的部分要显示为被遮挡，不能所有线条都画在最前面（例如 Eiffel Tower）。

文件：`layout/fig1_teaser_v44.{png,pdf,json}`，脚本 `scripts/f1_compose_v44.py`。透明背景为默认。

**相机贴线 bug**
- **原因**：V4.3 判断"离曲线多远"以及把相机贴到曲线上时，用的是整条曲线上的最近点。轨迹会回到去过的地方，所以 Alhambra 第 33 步（绿）被贴到了第 95 步（红）的那段线上。
- **修正**（`f1_render_left.sweep_path`）：只在该步自己那一段曲线上找最近点，范围是它在折线上弧长位置 ±2.6 格。
- **结果**：
  - Alhambra 第 33 步在自己那段曲线上的距离超过 0.3 格，不再入选，改选第 30 步（贴线平移 0.6 个单位）。
  - 其余各块相机步数不变或只差一两步。
  - 所有贴线平移 ≤ 3.0 个场景单位。

**遮挡**
- **轨迹**：
  - 每个曲线采样点用渲染深度图判断是否在场景表面后面（`smooth_vis`，与 V4.2 起保存的判断相同）。长度不足 10 像素的可见 / 遮挡片段会翻转，避免在轮廓和细结构附近闪烁。
  - 可见部分照旧画（阴影 + 白边 + 颜色）。被遮挡的部分只画颜色，不透明度 0.32，线宽 0.9 倍，不加白边，看起来是从后面穿过。
  - 被遮挡的路径长度占比：Alhambra 1%，Dunnottar 16.5%（大多在格子外或崖下），Pantheon 0%，Eiffel 9%，Redeemer 6%。
  - 蓝色线段经过蓝色表面后方时，淡色几乎看不出来，这是正常的。
- **相机**：`f1_render_cams.py --occlude 0.32` 用场景深度图检测相机模型中位于表面后面的像素，同样淡化。只有 Eiffel 有 4.6% 的相机像素被挡住。

网格渲染和蒙皮都没变：overlay 用 `--reuse` 重算，tag v44；B 复用 v43e，E 复用 v43c，A / C / D 复用 v42。

```bash
bash work_dirs/cvpr_results/figs/fig1/v44_reuse.sh      # 5 块 overlay（gpu 上数秒）
cd experiments/cvpr_results/fig/fig1/scripts
/bsuscratch/jiahuizhang/envs/seen2scene/bin/python f1_compose_v44.py --pick
bash ../../../../../work_dirs/cvpr_results/figs/fig1/v44_cams.sh   # --const_screen --snap --occlude 0.32
/bsuscratch/jiahuizhang/envs/seen2scene/bin/python f1_compose_v44.py --tag v44
```

| 块 | 相机步数 |
|---|---|
| A Alhambra s1 | 8 10 30 35 60 62 84 91 |
| B Dunnottar s2 | 9 13 29 37 60 62 86 87 |
| C Pantheon s1 | 10 12 32 39 60 65 82 89 |
| D Eiffel s2 | 2 6 35 39 60 62 85 |
| E Redeemer s0 | 10 49 57 70 85 87 |

注意：V4.4 修改了 `sweep_path` 的距离定义，用现在的脚本重新挑 V4.3 的相机会得到不同的结果。V4.3 / V4.3t 的成品文件不受影响。

---

# Teaser V4.5：相机朝向核对 + 按镜头方向重挑相机（2026-11-15）

用户反馈 V4.4：Christ the Redeemer 右边的绿色相机，以及 Eiffel Tower 的绿色相机，镜头正对读者，朝向是否有问题、实现是否正确。

文件：`layout/fig1_teaser_v45.{png,pdf,json}`（png sha 8e15727e…，pdf 846d31c3…），脚本 `scripts/f1_compose_v45.py`（sha 21a6b0b8…），相机步数 `work_dirs/cvpr_results/figs/fig1/v45_cams.json`。

**朝向核对：实现正确**
- 相机模型的镜头方向（模型 +z）= 实际执行位姿的 PyTorch3D R 的第 3 列（view +z）。`camera_mesh` 用 `v @ R.T` 把局部坐标变到世界坐标，相机中心 = −T Rᵀ，与 svc 记录的 `cam_center` 一致。
- **独立核对**：用每一步 svc 记录里的 `sample_points`（该步深度图实际看到的表面点）检查。
  - V4.4 的 37 台相机：每台的观测点 100% 落在模型镜头前方，观测点平均方向与镜头方向的余弦为 0.78–1.00。
  - V4.5 的 36 台相机：35 台同样 100% 在镜头前方（余弦 0.83–1.00）。Dunnottar 第 0 步是官方起点，仰视 60° 看天，深度图里没有表面，无点可核对；它的朝向与其他步来自同一份 R。
- **镜头为什么对着读者**：这些相机在物体背面，往回看着物体。
  - Redeemer 第 49 步：相机在神像后方约 17 个单位，水平朝前，看的是神像背面和右臂。
  - Eiffel 第 35 / 39 步：相机在塔的远侧，看向塔基；第 39 步还仰视 30°。
  - 位姿是真实的；只是在一张从正面看的图里，"站在背面、镜头朝外"很难读懂。

**修改：只换挑哪些步，不旋转、不移动任何相机**
- **face 值**：镜头方向 · 相机指向画面相机的单位向量。+1 = 镜头正对读者，0 = 侧向，−1 = 背对读者。
- **第一轮**（每个颜色段 1 台）：
  - 侧向候选最少的颜色段先选。
  - 先选 face 超出 0.3 最少的步，再选最靠近颜色段中心的步。
- **第二轮**（每个颜色段第 2 台）：只从 face ≤ 0.3 的步里选；没有合适的就保持 1 台。
- **Redeemer 相机间距**：第 0–40 步在画面上挤在左下角同一个小圈里。唯一两台都侧向、又能分开的组合是蓝 14 + 绿 37，相距 0.209 英寸，所以这一块的最小间距放宽到 0.20（其余块仍为 0.22）。
- 其余全部与 V4.4 相同：网格渲染、overlay、蒙皮、遮挡、透明背景。相机层仍然用 `--const_screen --snap --occlude 0.32`。
- **回归核对**：
  - `--max_face 99 --min_d_tile` 时，A–D 的选择与 V4.4 完全相同；E 因为"候选少的颜色段先选"的顺序而不同。
  - Alhambra 的相机层与 V4.4 逐像素相同。

| 块 | V4.4 步数（face） | V4.5 步数（face） |
|---|---|---|
| A Alhambra s1 | 8 10 30 35 60 62 84 91（全部 ≤ 0） | 不变 |
| B Dunnottar s2 | 9 (+0.46) 13 (+0.69) 29 37 60 62 86 87 | 0 (+0.37) 35 (0.00) 39 (−0.14) 60 62 86 87 |
| C Pantheon s1 | 10 12 32 39 (+0.59) 60 65 82 89 | 10 12 32 40 (+0.11) 60 65 82 89 |
| D Eiffel s2 | 2 6 35 (+0.76) 39 (+0.98) 60 62 85 (+0.72) | 2 6 23 (−0.06) 59 61 75 83 (+0.10) |
| E Redeemer s0 | 10 (+0.64) 49 (+0.85) 57 70 85 87 | 14 (−0.20) 37 (+0.20) 55 (+0.18) 57 85 87 |

**限制**
- Dunnottar 0–20 步的所有候选都多少朝向读者（+0.37 到 +0.84），所以蓝色段只放 1 台，选最侧向的第 0 步（起点，镜头朝上；第 2 步 +0.38，几乎一样）。
- Eiffel 的绿色段只剩 1 台（第 23 步，在段首，机身是青绿色）。
- Redeemer 的绿色相机移到了左下角的小圈里。原来神像右侧那台在第 23–50 步（绿色段）里都在神像背后，镜头都朝向读者（+0.52 到 +0.95）。

```bash
cd experiments/cvpr_results/fig/fig1/scripts
/bsuscratch/jiahuizhang/envs/seen2scene/bin/python f1_compose_v45.py --pick      # -> v45_cams.json
bash ../../../../../work_dirs/cvpr_results/figs/fig1/v45_cams.sh                 # gpu115，数十秒
/bsuscratch/jiahuizhang/envs/seen2scene/bin/python f1_compose_v45.py             # tag v45
```

---

# Teaser V4.6：Dunnottar 抬高视角（2026-11-15）

用户反馈 V4.5：第二列上半部分 Dunnottar 的视角太平，希望稍微抬高一点，但不要拉远。

文件：`layout/fig1_teaser_v46.{png,pdf,json}`（png sha eff91cab…，pdf 7443efa0…），脚本 `scripts/f1_compose_v46.py`（sha 636be7a5…）。

**取景**
- 方位角 205°、显示裁切（`--crop 1.25 --crop_floor 30`）、画幅 822×1494、目标点上移量（`--shift 0 10 0`）都与 v43e 相同。
- **只改仰角**：22° → 28°，相机距离不变（margin 0.38，距离 131.4）。
- 试了 4 个候选，由 `work_dirs/cvpr_results/figs/fig1/v46_dun.sh` 渲染并蒙皮：

| 候选 | 设置 | 结果 |
|---|---|---|
| g（采用） | 28°，同距离 | 城堡轮廓比 22° 清楚；四种颜色的相机都在；路径没有被下边缘裁掉 |
| h（备选） | 32°，同距离 | 更俯视，平台占画面更多；黄色段（51–70）被裁出画面，没有黄色相机。另存为 `layout/fig1_teaser_v46h.*` |
| i | 36°，同距离 | 平台更大，黄色段也没有相机；只留了渲染 |
| j | 32°，稍近（0.36） | 同上，只留了渲染 |

- 网格渲染与蒙皮在 `left/` 和 `skin/` 下，文件名为 `dunnottar_s2_v46{g,h,i,j}*`。texture gamma 仍为 0.6。

**相机**
- 按 V4.5 的规则重新挑，tag v46，Dunnottar 为 18 / 33 / 35 / 60 / 88 / 90。
- 每台相机的观测点都 100% 在镜头前方（余弦 0.95–0.98）。
- 其余 4 块的选择与 V4.5 相同，画面只有 Dunnottar 区域有变化（已逐像素核对）。

**数据**：Dunnottar 块里，首次看到的表面面积按颜色段（0–20 / 21–50 / 51–70 / 71–100）分别为 0.811 / 0.102 / 0.068 / 0.017。被遮挡的路径占 29%，多为崖下低空的黄色段，以及画面外的部分。

```bash
bash work_dirs/cvpr_results/figs/fig1/v46_dun.sh          # 4 个候选，gpu115 4 卡并行，约 5 分钟
cd experiments/cvpr_results/fig/fig1/scripts
/bsuscratch/jiahuizhang/envs/seen2scene/bin/python f1_compose_v46.py --pick   # -> v46_cams.json
bash ../../../../../work_dirs/cvpr_results/figs/fig1/v46_cams.sh             # 相机层（含候选 h/i/j 的 B 块）
/bsuscratch/jiahuizhang/envs/seen2scene/bin/python f1_compose_v46.py          # tag v46
# 备选：f1_compose_v46.py --tile B=dunnottar_s2_v46h_az205:dunnottar_s2_V3-T0-D1_v46h:0.6 --tag v46h
```

---

# Teaser V4.7：Dunnottar 更俯视（2026-11-15）

用户反馈 V4.6：28° 的角度还是一般，再俯瞰一点。

文件：`layout/fig1_teaser_v47.{png,pdf,json}`（png sha 06244ea1…，pdf 4b1191d8…），脚本 `scripts/f1_compose_v47.py`（sha b196bb29…）。

**取景**
- 方位角 205°、距离（margin 0.38，与 V4.6 相同，没有拉远）、显示裁切、画幅都不变。
- **仰角 28° → 42°**。
- **目标点水平平移**：在 v43e 的 (0, 10, 0) 基础上，再朝读者方向水平移 12 个单位，即 shift (−10.876, 10, −5.071)。
  - 原因：仰角抬高后画面下移，不平移的话，崖下低空的黄 / 红色轨迹会被下边缘裁掉。
- **预览**：`v47_preview.sh`，半尺寸，不上色。共 8 张：36 / 42 / 48 / 55° × 目标点平移 0 / 12。
  - 平移 12 能把底部轨迹留在画面内。
  - 48° 以上，顶部的早期轨迹会被上边缘裁掉更多。
- **完整渲染 + 蒙皮**：`v47_dun.sh`，3 个候选：

| 候选 | 设置 | 处理 |
|---|---|---|
| a | 36°，平移 12 | 备选，`layout/fig1_teaser_v47a.*` |
| b | 42°，平移 12 | **采用** |
| c | 48°，平移 8 | 备选，`layout/fig1_teaser_v47c.*`；更俯视，但没有黄色相机，顶部轨迹被裁得更多 |

- a / c 的标签仍在旧位置。

**标签**：V4.7 中右上方的绿色轨迹会压在 "Dunnottar" 标签上，标签移到上方空白处（`--label_xy B=4.02,0.12`，英寸）。

**相机**
- 按 V4.5 的规则重新挑，tag v47，Dunnottar 为 9 / 16 / 22 / 30 / 60 / 88 / 90，四种颜色都有。
- 每台相机的观测点都 100% 在镜头前方（余弦 0.96–1.00）。
- 其余 4 块与 V4.5 / V4.6 相同；画面只有 Dunnottar 区域有变化。

**数据**：首次看到的表面面积按颜色段分别为 0.781 / 0.099 / 0.094 / 0.021。被遮挡的路径占 35%：画面更俯视后，崖下的低空段被崖顶挡住，另有画面外的部分。

**说明**：最早的几步从画面上方进入（第 0 步的位置在画面外）。

```bash
bash work_dirs/cvpr_results/figs/fig1/v47_dun.sh           # 3 个候选，gpu115 3 卡并行，约 5 分钟
cd experiments/cvpr_results/fig/fig1/scripts
/bsuscratch/jiahuizhang/envs/seen2scene/bin/python f1_compose_v47.py --pick   # -> v47_cams.json
bash ../../../../../work_dirs/cvpr_results/figs/fig1/v47_cams.sh             # 相机层（含候选 a / c 的 B 块）
/bsuscratch/jiahuizhang/envs/seen2scene/bin/python f1_compose_v47.py          # tag v47
# 备选：--tile B=dunnottar_s2_v47a_az205:dunnottar_s2_V3-T0-D1_v47a:0.6 --tag v47a（c 同理）
```

---

# Teaser V4.8：Alhambra / Dunnottar 降低蓝色占比（2026-11-15）

用户反馈 V4.7（用户补充说明）：
- Dunnottar：往右上角的城堡建筑群（"小村落"）放大，画面里要有绿、黄等颜色，不能几乎全是蓝色。
- Alhambra：换视角，必要时换场景，让蓝色稍微少一点，但不要太少。
- Pantheon、Eiffel Tower、Christ the Redeemer 不动。

文件：`layout/fig1_teaser_v48.{png,pdf,json}`（png sha 663db189…，pdf e54064bf…），脚本 `scripts/f1_compose_v48.py`（sha 1d6edcb5…）。

**参照**：用户认可的 Pantheon，可见表面中各颜色段（0–20 / 21–50 / 51–70 / 71–100 步首次看到）的面积占比为 0.584 / 0.105 / 0.302 / 0.001。

| 块 | V4.7 | V4.8 |
|---|---|---|
| Alhambra | 0.668 / 0.132 / 0.168 / 0.004 | 0.583 / 0.139 / 0.246 / 0.001 |
| Dunnottar | 0.781 / 0.099 / 0.094 / 0.021 | 0.588 / 0.284 / 0.088 / 0.022 |

**方法：视角搜索**（新脚本 `scripts/f1_view_search.py`，sha 90e784a6…）
- 对一组画面相机参数（方位角 × 仰角 × 距离 × 目标点偏移）先小尺寸渲染，再逐像素计算首次看到的步数，最后统计 ROI 内各颜色段的占比，以及轨迹落在画面内的比例。
- 计算方法与 f1_skin 完全相同：同一份 svc 记录、同一个遮挡测试。网格和 101 个执行视角只加载一次，几十个视角约 1–2 分钟。
- **核对**：V4.7 Dunnottar 和 V4.5 Alhambra 的现有视角，搜索得到的占比与成品图逐位相同。
- 结果在 `work_dirs/cvpr_results/figs/fig1/search/*.csv`。

**Dunnottar s2**
- **搜索**：`v48_search.sh` / `v48_search2.sh` / `v48_f.sh`，共 157 个视角。
- **结论**：这条轨迹前 20 步就看到了 ROI 的 81%，所以蓝色本来就多。
  - 只把镜头推近城堡建筑群（方位角 185–225°）时，蓝色仍有 0.67–0.75，增加的主要是绿色，轨迹也大多跑出画面（5–25%）。
  - 方位角在现在的 195–225° 附近时，蓝色 ≥ 0.64。
  - 把目标点放在城堡和西侧崖壁之间（偏移 (−12, −3, 47)），从 180° 方位角、25° 仰角看，蓝色降到 0.59，四色都有，66% 的轨迹在画面内。
- **采用 v48d**：方位角 180°，仰角 25°，margin 0.34（距离 96.8，比 V4.7 的 131 更近），偏移 (−12, −3, 47)，裁切和画幅不变，gamma 0.6。
  - 画面上方是城堡建筑群（绿，夹杂红色），中间是草地（蓝），下方是崖壁（绿 / 黄 / 红）。
- **备选**：
  - v48e：方位角 195°，蓝 0.64，见 `fig1_teaser_v48be.*` 中的 Dunnottar。
  - v48f：方位角 240°，近侧废墟特写，蓝 0.50、黄 0.35，轨迹 100% 在画面内；只留了渲染。
- 被遮挡的路径占 41%（低空段在崖壁后方）。蓝色段只有第 14 步可选，镜头偏向读者（face +0.55）。

**Alhambra s1**
- **搜索**：12 个方位角 × 仰角 25 / 35° × margin 0.65 / 0.9，共 48 个视角。很多视角的蓝色在 0.43–0.63 之间。
- **采用 v48b**：方位角 60°，仰角 25°，margin 0.65（比原来的 0.9 更近）。
  - 构图接近原来的 45° 视角，但更近、更低：查理五世宫的黄色立面和右下方建筑的黄 / 绿更明显。
- **备选**：
  - v48a：60°，0.9，整个建筑群，蓝 0.59，见 `fig1_teaser_v48ad.*` 中的 Alhambra。
  - v48c：90°，35°，0.65，蓝 0.58，但图例压在轨迹和相机上，不用。
- 仍用同一条 episode（Alhambra s1，我们的 AUC 高于 MAGICIAN），没有换场景。

**相机**
- 按 V4.5 的规则重新挑，tag v48。Alhambra 为 4 / 17 / 34 / 36 / 60 / 61 / 90 / 91，Dunnottar 为 14 / 47 / 50 / 58 / 59 / 93 / 97。
- 每台相机的观测点都 100% 在镜头前方（余弦 0.82–1.00）。
- C / D / E 三块与 V4.5–V4.7 相同。B 块的标签回到原位置（右上角）。

```bash
bash work_dirs/cvpr_results/figs/fig1/v48_search.sh; bash work_dirs/cvpr_results/figs/fig1/v48_search2.sh; bash work_dirs/cvpr_results/figs/fig1/v48_f.sh   # 视角搜索
bash work_dirs/cvpr_results/figs/fig1/v48_round3.sh      # Alhambra v48a/b/c 完整渲染 + 蒙皮（另含一轮 Dunnottar 搜索）
bash work_dirs/cvpr_results/figs/fig1/v48_dun.sh         # Dunnottar v48d/e/f 完整渲染 + 蒙皮
cd experiments/cvpr_results/fig/fig1/scripts
/bsuscratch/jiahuizhang/envs/seen2scene/bin/python f1_compose_v48.py --pick
bash ../../../../../work_dirs/cvpr_results/figs/fig1/v48_cams.sh
/bsuscratch/jiahuizhang/envs/seen2scene/bin/python f1_compose_v48.py          # tag v48
```

---

# Teaser V4.9：v48ad 的标签与图例微调（2026-11-15）

用户选定 V4.8 的 "ad" 组合（Alhambra v48a：方位角 60°，仰角 25°，margin 0.9；Dunnottar v48d），只调整排版：

- **地名**：5 个地名统一放在各自图块的右上角。
  - 规则相同：右边缘离该图块右侧分割线 0.07 英寸（在标签高度处计算，分割线是斜的），基线在图块顶边下方 0.17 英寸。
  - Pantheon 以中间那条斜分割线的右端为顶边；Christ the Redeemer 以页面右边缘为右侧边界。
  - 参数：`--label_dx 0.07 --label_dy 0.17`。
- **图例**：
  - 第二项 "Surface first seen at step" 改为 "Newly Covered Surfaces (Steps)"。
  - Alhambra 的右上角现在放地名，图例移到 Alhambra 左上角的空白处（`--legend_x 0.10`），与轨迹和网格都不重叠。
- **其余不变**：网格渲染、蒙皮、轨迹、相机层（tag v48）都与 `fig1_teaser_v48ad` 相同。按新的图例位置重新挑相机，结果与 v48ad 完全一致。

文件：`layout/fig1_teaser_v49.{png,pdf,json}`（png sha 2fe0cb0a…，pdf 3dd44ef8…），脚本 `scripts/f1_compose_v49.py`（sha c5bae9fa…）。

```bash
cd experiments/cvpr_results/fig/fig1/scripts
/bsuscratch/jiahuizhang/envs/seen2scene/bin/python f1_compose_v49.py --pick   # = v48ad 的相机步数
/bsuscratch/jiahuizhang/envs/seen2scene/bin/python f1_compose_v49.py          # tag v49
```

## Fig. 1 teaser V5（`layout/fig1_teaser_v5.*`，2026-11-16）

用户要求：把 Fig. 6 的对比并进 teaser。去掉 V4.9 左边两列（Alhambra、Dunnottar / Pantheon），Eiffel 和 Redeemer 两块原样移到左边；右边放 Fig. 6 那种真实纹理的 MAGICIAN vs Ours 对比，突出 MAGICIAN 缺而我们有的部分。

### 左边

- V4.9 的 D（Eiffel s2）和 E（Redeemer s0）两块，渲染、蒙皮、路径、相机、地名完全不变，只整体平移。
- Eiffel 块的左边改为页面直边。渲染本来就覆盖这块区域，只是之前被斜分割线裁掉了。
- 图例内容不变，从 Alhambra 左上角移到 Eiffel 左上角的天空处。地方小，四个颜色段排成 2 × 2（V4.9 是一行四个）。

### 右边：第 20 步时两种方法观测到的表面

两种方法用同一相机：

- 第 0–20 步内看到过的 ROI 表面 = 真实纹理；
- 还没看到的 ROI 表面 = 浅灰，与左侧蒙皮里"从未看到"的颜色相同；
- ROI 外不画，与 Fig. 6 一样。

"看到"的判定与左侧蒙皮相同（`f1_skin.seen`：各步存储深度的阴影图测试，量程 70）。图中数字是两条 Table 1 episode 的官方 Cov@20，即整个场景的覆盖率，不只是这个视角。

| 场景 | 相机 | Cov@20 MAGICIAN / Ours | 该视角可见 ROI 在第 20 步被看到的比例 |
|---|---|---|---|
| Eiffel s2 | 与左侧 Eiffel 块**同一相机**（eiffel_s2_v42_az045） | 0.589 / 0.681 | 0.414 / 0.697 |
| Neuschwanstein s3（Test 场景） | 90° / 35°（见下） | 0.448 / 0.629 | 0.554 / 0.826 |

**红圈**按规则画，不是手选位置：

1. 取"我们看到、MAGICIAN 没看到"的可见 ROI 区域（显示尺寸，闭运算后）；
2. 取其中最大的连通块，用外接框 × 1.10 / 1.06 的椭圆圈出；
3. 只画在 MAGICIAN 面板上。

### 选择与如实说明

- **Redeemer s0 没放右边。** 搜索了 9 个方位 × 4 个仰角共 36 个视角，两种方法第 20 步可见表面的比例都在 0.70–0.85 之间，例如左侧同一视角是 0.803 对 0.796。官方 Cov@20 的差距（0.559 对 0.748）来自这些视角看不到的部分，硬画红圈会误导读者。
- **Eiffel s2 的视角**是左块原有的视角，不是为这次对比挑的。注意以下几点：
  - 从背面看（f1 方位 180° / 15°）情况相反，MAGICIAN 看到 0.733，我们只看到 0.404。我们这个视角下的差距（0.41 对 0.70）大于整场景 Cov@20 的差距（0.59 对 0.68）。
  - 第 100 步时 MAGICIAN 的最终覆盖率更高（0.930 对 0.915）。所以本图只能说明"前 20 步"，图注必须写明。
  - Eiffel s2 的 Cov@20 增益 +0.092，在 27 条未见室外 episode 中排第 21，低于中位数。
- **Neuschwanstein s3**：Cov@20 增益 +0.181，排第 13/27，约等于中位数 +0.178。
  - 视角在 Fig. 6 视角附近（f1 方位 60/90/120 × 仰角 35/50，共 6 个）按 Fig. 6 的对称规则选取：只被一种方法看到的像素越多越好，对两种方法对称。最优为 90° / 35°。
  - Fig. 6 v4 用的是 50°，但在本渲染器下 35° 的得分略高（20952 对 20496）。
- **Bridge s2 也试过**（增益 +0.282），但深色地面占了大半画面，不够好看，未采用。
- **数据来源**：
  - MAGICIAN 的蒙皮用 Table 1 的 MAG-B 记录；Test-3 场景的 MAG-B 记录位于 `work_dirs/exp5_future_view/task2/eval/outdoor/closed_loop/MAG-B`，与 Fig. 6 v4 掩码清单相同。
  - `eiffel_s2_MAG-B_v5` 的守卫检查通过：t = 0 / 50 的存储深度与重渲染逐位一致。
  - 与 v42 的纹理有 0.03 % 的像素不同，都在纹理接缝处：v42 是 P100 渲染，这次是 L40S；几何与 ROI 完全一致。两个面板统一用 v42 的纹理。

### 建议图注（英文，可删减）

> Left: our 100-step trajectories and the step at which each surface is first observed. Right: surface observed after the first 20 steps by MAGICIAN and by Ours from the same viewpoint (texture = observed, grey = not yet observed; red ellipse = largest region observed only by Ours). Cov@20 = official coverage of the whole scene. Eiffel Tower: same viewpoint as on the left; Neuschwanstein (unseen test scene) gain +0.18 ≈ the median over the 27 unseen outdoor episodes (+0.178).

### 重现

```bash
MG=/bsuscratch/jiahuizhang/envs/magician/bin/python; F=experiments/cvpr_results/fig/fig1/scripts
CUDA_VISIBLE_DEVICES=0 $MG $F/f1_skin.py --left eiffel_s2_v42_az045 --method MAG-B --tag v5
CUDA_VISIBLE_DEVICES=1 $MG $F/f1_skin.py --left redeemer_s0_v43c_az075 --method MAG-B --tag v5          # 仅用于判断（未采用）
CUDA_VISIBLE_DEVICES=0 $MG $F/f1_v5_compare.py --left redeemer_s0_v43c_az075 --az 0 45 75 90 135 180 225 270 315 --el 5 15 30 45 --size 393 182 --tag search
CUDA_VISIBLE_DEVICES=1 $MG $F/f1_v5_compare.py --left eiffel_s2_v42_az045 --az 0 45 90 135 180 225 270 315 --el 15 30 45 --size 393 213 --tag search
CUDA_VISIBLE_DEVICES=0 $MG $F/f1_v5_compare.py --scene neuschwanstein --start 3 --margin 0.55 --az 60 90 120 --el 35 50 --size 300 540 --tag search
CUDA_VISIBLE_DEVICES=1 $MG $F/f1_v5_compare.py --scene bridge --start 2 --margin 0.6 --az 150 180 210 --el 20 35 --size 300 540 --tag search
CUDA_VISIBLE_DEVICES=0 $MG $F/f1_v5_compare.py --scene neuschwanstein --start 3 --margin 0.55 --az 90 --el 35 --size 1000 1800 --ss 2 --tag v5
cd $F && /bsuscratch/jiahuizhang/envs/seen2scene/bin/python f1_compose_v5.py      # -> layout/fig1_teaser_v5.*
```

## Fig. 1 teaser V5-1 / V5-2（`layout/fig1_teaser_v5-{1,2}.*`，2026-11-16）

用户对 V5 的反馈：

- 整体太普通；去掉 Redeemer，左边留 V4.9 的 Alhambra 和 Eiffel；
- 右边只放城堡，MAGICIAN 和 Ours 上下排；
- 最好是整个场景，不要抠图；
- 不写数字，圈出来即可；
- 保留标题 "Surface observed after the first 20 steps"，最好用蓝色，因为它就是左边 0–20 那段蓝色的观测结果。

脚本：`scripts/f1_compose_v51.py --mode tex|blue`，CPU。

整张图是四块瓷砖的拼贴，分割线都用 V4.2 的斜度：

- **左**：V4.9 的 A（Alhambra s1，左上角是 V4.9 原图例）和 D（Eiffel s2）。两块都原样不动，D 平移 2.30 英寸，正好贴到 A 的右分割线上。
- **右**：Neuschwanstein s3 的整个场景，渲染方式与左边相同：ROI 外的环境淡化，从未看到的 ROI 表面为浅灰。上块是 MAGICIAN，下块是 Ours，两块用同一相机（f1 方位 90° / 仰角 35°，margin 0.72，目标下移 9 个单位，保证城堡在上下两块里都完整可见），中间分割线的斜度与 V4.9 中间那条相同。
- 森林是 ROI 外的环境，颜色很深，所以淡化得比左边多一些：真实纹理权重 0.45，左边是 0.60。
- **第 0–20 步观测到的表面**：
  - V5-1 用真实纹理（Fig. 6 风格）；
  - V5-2 用左边 0–20 段的蓝色蒙皮（与 skin4 同公式），右边就是"左图蓝色那部分"的直接对比。
- **标题**：蓝色（就是 0–20 段那个蓝）。不写任何数字。
- **红圈**：规则同 V5，取"我们看到、MAGICIAN 没看到"的最大连通区域，上下两块画在同一位置。
- 对照数字（只记录，不上图）：
  - 该视角可见 ROI 在第 20 步被看到的比例：MAGICIAN 0.549，Ours 0.816（v5-2.json；2026-11-17 更正，原写的 0.554 / 0.827 是 V5 的 neuschwanstein_s3_v5 渲染）；
  - 官方 Cov@20：0.448 / 0.629（增益 +0.181，约等于 27 条未见室外 episode 的中位数 +0.178）。

```bash
MG=/bsuscratch/jiahuizhang/envs/magician/bin/python; F=experiments/cvpr_results/fig/fig1/scripts
CUDA_VISIBLE_DEVICES=0 $MG $F/f1_v5_compare.py --scene neuschwanstein --start 3 --margin 0.72 --shift 0 -9 0 --az 90 --el 35 --size 861 2109 --ss 2 --tag v51wide_b
cd $F; for m in tex blue; do /bsuscratch/jiahuizhang/envs/seen2scene/bin/python f1_compose_v51.py --mode $m; done
```

## Fig. 1 teaser V5-3（`layout/fig1_teaser_v5-3.*`，2026-11-17）

文件名更正：V5 / V5-1 / V5-2 原来叫 `fig6_teaser_v5*`，现已统一改为 `layout/fig1_teaser_v5*`。内容不变，JSON 里的 variant 字段和脚本默认 tag 一起改了。

用户对 V5-2 的反馈：

- 左边有点少，可以再加两个场景；
- 右边去掉背景（树林等），不需要可视化背景，只展示"我们扫描到的"与"MAGICIAN 没扫描到的"差异；
- 下面的标签改成 "Seen2Map (Ours)"，上面 MAGICIAN 不变；
- 版本名 5.3。

脚本：`scripts/f1_compose_v53.py`，CPU。

- **左**：V4.9 的四块原样放回：A Alhambra | B Dunnottar / C Pantheon | D Eiffel Tower。
  - 渲染、蒙皮、路径、相机模型、分割线、图例、地名规则都与 V4.9 相同。
  - 为了给右边留出一列，V4.9 的整页几何按 S = 0.89 等比缩小。页面因此从 6.875 × 2.62 in 变为 **6.875 × 2.33 in**，宽度不变。
  - 路径线宽也按 S 缩放（1.25 → 1.11 pt），字号不缩放。图例宽度随 A 块缩放，字号不变。
- **右**：Neuschwanstein s3，与 V5-2 是同一张渲染、同一相机（`neuschwanstein_s3_v51wide_b`，f1 方位 90° / 仰角 35°）。
  - **只画评估 ROI 内的表面**：第 20 步前看到的用 V5-2 的 0–20 蓝色蒙皮，没看到的用浅灰（与左边从未看到的表面同色）。
  - ROI 外的一切（森林、山体）不画，即透明。
  - 上下两块用同一裁剪（ROI 外接框），比例相同，x 位置相同。
- **城堡的缩放和位置按规则选，不是手调**：先取最大的缩放 c（步长 0.01），再取最小的上边距，需同时满足：
  1. 城堡像素在各自图块内，离分割线 / 页边 ≥ 0.03 in（另加半条分割线宽）；
  2. 两座城堡之间放得下一条斜度与 V4.9 中间分割线相同的分割线，离两边各 ≥ 同一距离；
  3. 任何城堡像素和椭圆点与任何文字的距离 ≥ 1 pt；
  4. 椭圆在各自图块内。

  结果：c = 0.94，即城堡是 V5-2 的 0.94 倍，显示为 1.52 × 0.95 in。
- **文字**：
  - 蓝色标题 "Surface observed after the first 20 steps" 单独占第一行；
  - 第二行左边 "MAGICIAN"、右边地名 "Neuschwanstein Castle"（列太窄，放不下标题和地名同一行）；
  - 下块左上 "Seen2Map (Ours)"。
- **红圈**：规则同 V5（"我们看到、MAGICIAN 没看到"的最大连通区域），与 V5-2 的椭圆是同一个（607 × 510 显示像素）。按用户 2026-11-16 的要求改为**纯红、无白边**，上下两块都画。
- 对照数字（只记录，不上图）：
  - 该视角可见 ROI 在第 20 步被看到的比例：MAGICIAN 0.549，Ours 0.816；
  - 官方 Cov@20：0.448 / 0.629。

```bash
cd experiments/cvpr_results/fig/fig1/scripts && /bsuscratch/jiahuizhang/envs/seen2scene/bin/python f1_compose_v53.py   # -> layout/fig1_teaser_v5-3.*
```

## V5-3 的 B 块替换候选（`layout/v5-3_tileB_candidates/`，2026-11-17）

用户觉得 Dunnottar 信息太少，要求多做几个场景来挑。本次按预先定好的规则搜索了 8 个场景，交付 6 个候选：

| 候选 | 场景 |
|---|---|
| B1 | Bannerman Castle s3 |
| B2 | Manhattan Bridge s3 |
| B3 | Colosseum s0 |
| B4 | Fushimi Inari s4 |
| B5 | Statue of Liberty s1 |
| B6 | Pisa Cathedral s3 |

Barts 和 Sestino Museum 落选：路径在封闭建筑内部，从外面完全看不到。

每个候选都是只换了 B 块的完整 V5-3。详细说明见该目录下的 README；对比总览见 `overview_tileB.png`。

## Fig. 1 teaser V6（`layout/fig1_teaser_v6.*`，2026-11-17）

用户决定：

- B 块用候选 **B3 Colosseum s0**（`v5-3_tileB_candidates/`）；
- 右边城堡的视角"稍微往右上一点"，因为原视角下差异不明显。

其余部分与 V5-3 相同：左边 4 块按 ×0.89 缩放，页面 6.875 × 2.33 in；城堡只画 ROI；标签为 MAGICIAN / Seen2Map (Ours)；红圈纯红。

### 左边 B 块：Colosseum s0

- 视角：f1 方位 0° / 仰角 25°，margin 0.6，focus union。
- 四段颜色占比：65 / 23 / 11 / 0 %。
- 相机模型按 V4.9 规则选，tag v53b。
- 平均覆盖率：我们 0.725，MAGICIAN 0.722，**基本持平**。Colosseum 只有 s0 这个起点满足"我们 ≥ MAGICIAN"，而且 Figure 4 也用了 Colosseum。

### 右边城堡：同一 episode，视角改为方位 75° / 仰角 45°

**方向约定**：f1 方位角变小，相机就往画面右边移，已用 `transform_points_screen` 核对；仰角变大就是往上。所以"往右上一点" = 向右 15°、向上 10°。

margin 0.72 和目标偏移 (0, −9, 0) 都不变，渲染尺寸 1200 × 2109、ss 2。

**该视角可见 ROI 在第 20 步被看到的比例**（只记录，不上图）：

| 视角 | MAGICIAN | Ours |
|---|---|---|
| V5-3（90° / 35°） | 0.549 | 0.816 |
| V6（75° / 45°） | 0.497 | 0.788 |

**城堡大小与位置**：同 V5-3 的规则，并新增 `--seam_search`：上下两块之间的分割线可以在允许范围内取 11 个高度，离正中最近的先试。不加这个参数时，V5-3 能逐像素复现（已核对）。

- 结果：c = 0.62，城堡显示为 1.33 × 0.84 in；V5-3 是 1.52 × 0.95 in。
- 变小的原因：仰角升高后，评测框内的山坡地面进入了画面，ROI 外接框变大。
- 起作用的约束是 "Seen2Map (Ours)" 标签与下块城堡的 1 pt 间距。

**红圈**：规则同 V5，是本视角"我们看到、MAGICIAN 没看到"的最大连通区域。

### 备选与落选（`layout/v6_castle_views/`）

- **75° / 55°**（再高一点）作为备选：`fig1_teaser_v6_a75e55.*`，c = 0.63。该视角可见 ROI 的比例为 MAGICIAN 0.528、Ours 0.806。
- **向右 30°（方位 60°，仰角 45° / 55°）落选**：评测框内的地面伸出画面底边，渲染高度从 1200 px 加到 1600 px 仍然被截断。合成脚本的守卫 "ROI touches the render frame" 拦下了它们。若要容纳这片地面，城堡会更小。
- **对比总览**：`overview_castle_views.png`，包含 V5-3、V6 和 75° / 55° 三个视角的右列。

```bash
cd /bsuscratch/jiahuizhang/projects/occupancy/seen2scene
bash work_dirs/cvpr_results/figs/fig1/v53b/v6_castle.sh      # GPU x4: castle views (az 60 views re-rendered by v6_castle_b.sh, still cut -> dropped)
bash work_dirs/cvpr_results/figs/fig1/v53b/v6_compose.sh     # CPU: layout/fig1_teaser_v6.* + v6_castle_views/
```

## Fig. 1 teaser V6-1（`layout/fig1_teaser_v6-1.*`，2026-11-17）

用户反馈：V6 整体没问题，但右边城堡要用原来的颜色，不要蓝色，用真实颜色。

- **唯一改动**：城堡在前 20 步看到的表面改用真实纹理，与 V5-1 的画法相同；没看到的表面仍为浅灰，ROI 外仍然不画。用的是 `f1_compose_v53.py` 新增的参数 `--castle_mode tex`，默认值 `blue` 下 V6 能逐像素复现（已核对）。
- **其余不变**：视角（75° / 45°）、裁剪、缩放 0.62、分割线、红圈和文字都与 V6 完全相同，因为这些只取决于 ROI 和"看到 / 没看到"的掩码。
- **标题颜色**："Surface observed after the first 20 steps" 仍是 0–20 段的蓝色，未改。

```bash
cd experiments/cvpr_results/fig/fig1/scripts && /bsuscratch/jiahuizhang/envs/seen2scene/bin/python f1_compose_v53.py \
  --tile B=colosseum_s0_v53b_az000:colosseum_s0_V3-T0-D1_v53b:1.0 --tile_name B=Colosseum --cam_tag B=v53b --c_max 1.4 --seam_search \
  --castle neuschwanstein_s3_v6_a75e45 --castle_mode tex --tag fig1_teaser_v6-1
```
