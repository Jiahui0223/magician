# 补充材料 Fig. 1：未见场景雷达图（2026-11-20）

生成脚本：`make_fig1_radar.py`（CPU，数据来自已校验的运行记录）。

- **场景：** Table 1 的 6 个未见场景（Unseen-6），所有方法都没训练过。每个值是 5 个官方起点的平均。
- **方法：** Seen2Map (Ours)、MAGICIAN、MACARONS、SCONE。
- **定稿 v1（用户 2026-11-20 选定）：** `fig1_v1.{png,pdf}` = AUC@20 | AUC@100 | Final coverage 一行三张，宽 7.0 in，刻度见下表（图上不标数字）。
- **v1.1（用户 2026-11-20：各子图范围不同，要在图上标出）：** `fig1_v1.1.{png,pdf}`，三张子图同 v1，改动三处：
  - 刻度取整：每张子图 4 个等距的环，环值是好读的数（`scale_nice`：步长取 0.10 / 0.15 / 0.20 / 0.25 中最小可行的一个；下限为 0.05 的倍数，且 ≤ 最小值 − 0.05；外圈 ≥ min(1, 最大值 + 0.02)，且 ≤ 1）。AUC@20 0.15 → 0.75；AUC@100 0.20 → 1.00；Final 0.20 → 1.00。
  - 标题下注明 "centre … → outer ring …"。
  - 环值位置：三张子图共用一个方向，在非水平的轴线和扇区中线里，选离所有数据线最远的那个；浅灰小字、白底。
- **v1.2（用户 2026-11-20）：** `fig1_v1.2.{png,pdf}` = v1.1，环值数字改为透明背景（去掉白色衬底）。
- **候选：** 四张单图（AUC@20、Coverage@20、AUC@100、Final）和四图一行的预览 `fig1_radar_row4` 保留；Coverage@20 没有进定稿。
- **刻度：** 每张图一个线性刻度，6 个轴共用，不按轴单独缩放；中心是下限 lo，不是 0；图上不标数字。
  - 规则（画图前定好）：lo = 4 种方法 × 6 个场景的最小值减 0.05，向下取到 0.05 的倍数；hi = 最大值加 0.02，向上取到 0.05 的倍数，不超过 1。
  - 网格是 4 个等距六边形环。

| 图 | 半径范围（中心 → 外圈） | 每个环的间隔 |
|---|---|---|
| AUC@20 | 0.15 → 0.65 | 0.125 |
| Coverage@20 | 0.20 → 0.90 | 0.175 |
| AUC@100 | 0.25 → 0.95 | 0.175 |
| Final coverage | 0.30 → 1.00 | 0.175 |

**caption 草稿：** Per-scene results on the six Macarons++ scenes that no method was trained on (mean of 5 starts). Each chart uses one linear radial scale for all axes; the centre is not zero (ranges in the supplementary text).

**关于 log 刻度：** 没有采用。
- 对指标本身取 log，会拉开低分区、压缩高分区，而 Ours 和 MAGICIAN 的差别主要在高分区。
- 对 1 − x 取 log，会把接近 1 时的微小差别（如 0.998 对 0.996）放得很大。
