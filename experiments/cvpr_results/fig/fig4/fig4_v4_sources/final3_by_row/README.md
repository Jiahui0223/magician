# Fig. 4 最终 3 行素材（一行一个文件夹）

每个文件夹就是图中的一行，7 列面板按列序编号；面板直接复制自 `setA/` 和 `setB/`，没有重画，也没有改动任何数据。
`preview_3rows_not_final.png` 只是一张预览拼图，不是正式版。

| 文件夹 | 案例 | 来源 | 步 | 候选视角已知射线 | 未知射线上的分歧 | 色尺 |
|---|---|---|---|---|---|---|
| `row1_bannerman/` | `outdoor_bannerman_s3_t0` | setA | t0 | 0.0% | 15.1% | 0–70 scene units |
| `row2_colosseum/` | `outdoor_colosseum_s3_t0` | setB | t0 | 46.4% | 16.2% | 16–70 scene units |
| `row3_QUCTc6BB5sX_L1/` | `indoor_QUCTc6BB5sX_L1_S34_t40` | setB | t40 | 62.1% | 24.1% | 1–8.1 m |

## 每个文件夹的内容

| 文件 | 列 | 内容 |
|---|---|---|
| `1_current_view_rgb` | 1 | 当前真实位姿（第 t 步）的彩色图像 |
| `2_candidate_known_unknown` | 2 | 候选视角（下一步实际执行的视角）彩色图；橙色半透明 = 未知射线，需要靠预测；未着色 = 地图已观测到，4 个假设在这里与观测相同 |
| `3_gt_future_depth` | 3 | 下一步的真实深度观测 |
| `4_hypothesis1` … `7_hypothesis4` | 4–7 | 模型对同一状态、同一候选视角预测的 4 个深度假设 |
| `8_optional_hypothesis_disagreement` | 可选第 8 列 | 4 个假设在哪些未知射线上不一致：浅紫 / 中紫 / 深紫 = 4 个样本中有 1 / 2 / 3 个命中表面；浅灰 = 未知但 4 个一致；白 = 已知射线。着色比例等于该行"未知射线上的分歧" |
| `colorbar_depth` | — | 本行深度色尺（第 3–7 列共用；户外为场景单位，室内为米） |
| `hires_912x512/` | — | 同名的 912×512 高分辨率版本 |
| `with_outline/` | — | 同名的带未知区域边界线版本 |
| `extras/` | — | 不带着色的候选视角 RGB、当前视角深度、未知射线掩码（256×456）、该行的全部数组（data.npz / data.json） |

均为 png + pdf 两种格式（png 为 342×192 px）。

注意：row1 Bannerman 的候选视角 100% 是未知射线，所以第 2 列整幅都是橙色（说明这个视角完全靠预测），这是正常的。

完整性校验：`SHA256SUMS`。

## 清晰版色尺（2026-11-15 新增）

用户反馈：`fig4_v4_composite.png` 右侧色尺模糊（Bannerman、Colosseum、QUCTc6BB5sX 三行）。

- **原因**：原色尺按 300 dpi 栅格导出，单独文件只有约 194×500 px，字号 5.3–6 pt，一放大就糊。
- **重画方式**：用相同的色图（viridis_r）、每行相同的色尺范围（来自 `extras/data.npz` 的 vmin / vmax）、相同的字体（STIX）重画，数据没有重算。
- **新文件**：每行新增两种色尺，旧文件没有覆盖。
  - `colorbar_depth_hires`：刻度与 composite 完全相同（4 个等距值）。Bannerman 0 / 23 / 47 / 70，Colosseum 16 / 34 / 52 / 70，QUCTc6BB5sX 1.0 / 3.4 / 5.7 / 8.1。
  - `colorbar_depth_hires_round`：取整刻度，更好读。Bannerman 0–60（步长 20），Colosseum 20 / 40 / 60，QUCTc6BB5sX 2 / 4 / 6 / 8。色条两端仍然是该行的 vmin / vmax。
- **格式**：每种都有 png（1200 dpi，540×746 px）、pdf 和 svg（矢量，任意放大都清晰）。
- **尺寸与对齐**：
  - 几何尺寸与 composite 中的色尺相同：色条宽 0.06 in，高 0.502 in（= 一个面板的高度），字号 5.3 pt。
  - 所有文件画布一样大（0.45 × 0.622 in）；色条位于离左下角 x 0.06–0.12 in、y 0.06–0.562 in 处。按相同比例缩放后，色条和面板正好等高。
- 三种色尺的对照：`colorbars_hires_preview.png`。
- 脚本：`fig/experiments/ablation_qualitative/scripts/fig4/fig4_v4_colorbars_hires.py`（seen2scene env，CPU）。

### 粘贴用色尺：高 1.3 × 宽 0.46（2026-11-15）

用户的用法是直接复制图片，粘贴后设成高 1.3 × 宽 0.46（与原 `colorbar_depth.png` 在版面中的大小相同），所以按这个比例单独做了一版：`<row>/colorbar_depth_paste_1.3x0.46.{png,pdf,svg}`。

- **画布比例**：正好是 宽 : 高 = 0.46 : 1.3。粘贴后按这个尺寸放置不会变形；锁定纵横比时只需输入高度 1.3。
- **样式**：同原单独色尺（竖条，每 10 个场景单位 / 1 m 一个刻度）。标签改为两行 "depth / (scene units)"。
  - 原因：单行标签的长度会把字号限制在 5.25 pt；两行后三张图统一用 6.75 pt（相对 0.46 × 1.3 in 画布），并经程序检查文字全部在画布内。
- **色条位置**：色条占画布高度的 90%，上下各留出端点刻度文字的空间。
- **数据与范围**：色图、各行范围、字体与原文件相同。
  - Bannerman：0–70，刻度 0–70；
  - Colosseum：16–70，刻度 20–70；
  - QUCTc6BB5sX：1–8.1 m，刻度 1–8。
- **分辨率**：PNG 920 × 2600 px（2000 dpi），另有矢量 PDF / SVG。
- 对照图：`colorbars_paste_preview.png`。
- 脚本：`fig/experiments/ablation_qualitative/scripts/fig4/fig4_v4_colorbars_paste.py`。
