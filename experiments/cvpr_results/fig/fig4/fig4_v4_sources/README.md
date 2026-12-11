# Fig. 4 v4 原始素材（EXP9，2026-11-11）

用于手工排版最终版 Figure 4（多假设未来观测）。按用户 23:00 的要求新增两类面板：

- **当前视角**：第 t 步真实位姿下的彩色图和真实深度；
- **候选视角的已知 / 未知示意**：在候选视角的彩色图上，用半透明橙色标出 UNKNOWN 射线。

v4 有两套案例（A、B）供选择。`fig4_v3_sources/` 没有改动。

导出脚本（都在 `experiments/cvpr_results/fig/experiments/ablation_qualitative/scripts/fig4/` 下）：

- `fig4_select.py`：选例，`--rule max_p90_inbox` / `max_p90_inbox_mixed`；
- `fig4_v4_render.py`：渲染，magician env，gpu114 物理 GPU 0，每例 7–18 s，峰值显存 ≤ 1.9 GB；
- `fig4_v4_sources.py`：导出，seen2scene env，CPU；重跑两次全部文件字节一致。

模型输出（假设深度）与 v3 是同一批数据，没有重新计算。

## 两套案例

已知占比 = 候选视角 64 × 114 条打分射线中，部分地图已经确定的射线比例（= 1 − UNKNOWN 占比）。flip = UNKNOWN 射线上，4 个假设"命中 / 不命中"不一致的比例。

### setA（= v3 的 4 行）

规则 `max_p90_inbox`：合格状态（UNKNOWN ≥ 20 %，且 UNKNOWN 射线的真实表面 ≥ 50 % 在场景 ROI 盒内）中，每个域取 flip 最大者和第 90 百分位者（不同场景）。

| 行 | 场景 | 起点 | 步 t | 已知占比 | flip | 选例 |
|---|---|---|---|---|---|---|
| (a) | Redeemer（户外） | s3 | 0 | 31.6 % | 24.6 % | 最大，69/69 |
| (b) | Bannerman（户外） | s3 | 0 | **0 %** | 15.1 % | 第 90 百分位，63/69 |
| (c) | MP3D TbHJrupSAjP L2（室内） | S2 | 10 | **0 %** | 29.8 % | 最大，41/41 |
| (d) | MP3D oLBMNvg9in8 L2（室内） | S50 | 10 | **0 %** | 21.5 % | 第 90 百分位，37/41 |

**注意**：(b)(c)(d) 候选视角的射线 100 % 都是 UNKNOWN，所以它们的 known/unknown 面板整幅都被染色，也没有边界线。这三行展示不出"已知 vs 预测"的对比。

合格池 flip 中位数：户外 4.4 %（N = 69），室内 7.0 %（N = 41）。

### setB（备选：已知与未知混合）

规则 `max_p90_inbox_mixed` = setA 的规则 + 0.20 ≤ UNKNOWN 占比 ≤ 0.80，每个域同样取 flip 最大者和第 90 百分位者（不同场景 / 层）。

| 行 | 场景 | 起点 | 步 t | 已知占比 | flip | 选例 |
|---|---|---|---|---|---|---|
| (a) | Redeemer（户外） | s3 | 0 | 31.6 % | 24.6 % | 最大，35/35（与 setA 相同） |
| (b) | Colosseum（户外） | s3 | 0 | 46.4 % | 16.2 % | 第 90 百分位，32/35 |
| (c) | MP3D oLBMNvg9in8 L0（室内） | S12 | 40 | 73.2 % | 26.4 % | 最大，24/24 |
| (d) | MP3D QUCTc6BB5sX L1（室内） | S34 | 40 | 62.1 % | 24.1 % | 第 90 百分位，22/24 |

合格池 flip 中位数：户外 4.6 %（N = 35），室内 7.3 %（N = 24）。

选例清单：

- `fig/experiments/ablation_qualitative/manifests/fig4_selection_{outdoor,indoor}_maxp90_inbox.csv`（setA）
- `fig/experiments/ablation_qualitative/manifests/fig4_selection_{outdoor,indoor}_maxp90_inbox_mixed.csv`（setB）
- 每套的 `cases.csv` 有完整数字。

## 已知射线上的假设

在已知射线上，4 个假设**彼此逐位相同，并且等于部分地图对这条射线的结论**。这是解码设计决定的；全池已知射线 100 % 成立，本包中有已知射线的案例也逐一核对过。具体分两种：

- **已知表面射线**：假设给出地图已观测到的表面，与真实观测几乎相同。与 GT 深度的差，中位数（p90）为：
  - Colosseum：0.09（0.22）场景单位；
  - oLBMNvg9in8 L0：3 mm（1.4 cm）；
  - QUCTc6BB5sX L1：4 mm（1.7 cm）。
- **已知为空的射线**：建模区域内这条射线上没有表面，假设都给出"未命中"（灰色）。若真实表面在建模区域之外，GT 上会有表面而假设是灰色：
  - setB (b) Colosseum：3,092 条已知为空射线中约 40 % 有 GT 表面，都在场景盒外的街道和建筑上（相机位于场景盒外）；
  - setB (c) oLBMNvg9in8 L0：1,542 条射线 GT 都打到地面，这些地面点 97 % 位于层盒底面以下 0–3 cm，所以候选视图下方是灰色；
  - Redeemer 的 2,303 条已知为空射线，GT 99.4 % 同样无表面。
- 结论：**未染色区域里，假设与"已观测到的部分"一致，没有任何随机性；4 个假设之间的差异只出现在染色区域。**

## 每个案例的面板（文件名 `<行>_<case>__<面板>.{png,pdf}`）

| 面板 | 内容 |
|---|---|
| `cur_rgb` | **当前视角（RGB）**：第 t 步真实位姿（svc 记录 t），传感器同款相机（fov 60，256 × 456），与候选 RGB 相同的渲染器和对比度 |
| `cur_depth` | 当前视角的真实深度（svc t 的 zbuf，取 64 × 114 布局，与 GT 面板相同），用该行的色尺；超出色尺的值显示为端点色，比例见 `cases.csv`：setB (d) 11.6 %，其余 ≤ 3.6 % |
| `cur_depth_ownscale` | 同上，但用自己的色尺（`colorbars/*__colorbar_cur_depth_ownscale`） |
| `cand_rgb` | 候选（下一步实际执行）视角的真实彩色图，与 GT 深度逐像素对齐 |
| `cand_known_unknown` | 候选彩色图上，UNKNOWN 射线（64 × 114 单元，最近邻放大 × 4 到 256 × 456）用 `#D55E00`、alpha 0.45 染色；已知射线不染色。"带边界"版本另加 0.7 pt 橙色边界线 |
| `gt` | GT future depth（下一步的真实深度），与 v3 相同 |
| `hyp1`…`hyp4` | 4 个假设深度，与 v3 相同 |

色尺：每行一个，规则与 v3 相同（GT 与 4 个假设有效深度的最小 / 最大值向外取整），所以 GT 和假设面板与 v3 完全一致。灰色 = 70 单位（户外）/ 10 m（室内）量程内无表面，或预测未命中。

## 文件夹（setA / setB 结构相同）

| 文件夹 | 内容 |
|---|---|
| `composite_draft/` | 小草图 `fig4_v4_composite.{pdf,png}`，列为 Current view (RGB) \| Candidate view (RGB, unknown tinted) \| GT future depth \| Hypothesis 1–4 \| 色尺；行标题附已知占比；深度面板不画边界线 |
| `panels_with_outline/`、`panels_no_outline/` | 342 × 192 px 单面板（pdf + png）。"带边界"版本：深度、假设、候选 RGB 上画黑色 UNKNOWN 边界，known/unknown 面板画橙色边界；当前视角面板两种版本相同 |
| `panels_with_outline_hires/`、`panels_no_outline_hires/` | 同上，912 × 512 px（深度格最近邻放大） |
| `masks/` | 二值 UNKNOWN 掩码（8 位灰度 PNG，255 = UNKNOWN），分辨率 64 × 114 和 256 × 456 |
| `colorbars/` | 每行的色尺 + 当前深度自身色尺 |
| `data/` | 每例一个 npz（`cur_rgb`、`cur_zbuf_stored`、`cur_depth`、`cand_rgb`、`cand_rgb_unknown_tinted`、`unknown`、`unknown_256x456`、`cls`、`gt_depth`、`hyp_depth`、`vmin` / `vmax`、位姿等）和 json（选例、已知占比、守卫、渲染元数据） |
| `cases.csv` | 案例表 |

## 校验（全部在脚本内断言）

- **当前视角**：同一次光栅化得到的深度与存储的 svc t zbuf 相比，7 个不同状态（8 行，Redeemer 两套共用）都是 mask 一致率 1.0000、最大 \|Δz\| = 0、100 % 逐位相等。这说明当前视角 RGB 的每个像素显示的就是传感器在该像素测到的面。
- **候选视角**（与 v3 相同的 A1–A4）：
  - 位姿 = 上一步 legal 位姿[pick]；
  - 全图 vs svc t+1 zbuf：最大 \|Δz\| = 0，100 % 逐位相等；
  - 64 × 114 GT 单元 vs 状态的 real_depth：100 % 逐位相等；
  - GT 命中点（CPU 反投影 vs 光栅化）：偏差 ≤ 2.8e-5。
- 重渲的候选 RGB 与 v3 相比：Redeemer 有 7 / 116,736 个像素不同（PyTorch3D 分箱光栅化中共面面片的先后次序），其余 3 个 setA 案例逐位相同。
- v1 的 CPU 守卫（候选位姿、下一帧、GT 深度逐位）全部为真。
- 完整性：`SHA256SUMS`。

## 建议图注（英文；以 setB 为例，用 setA 时替换数字并删去 known/unknown 的对比句）

> **Figure 4. Multi-hypothesis future observations.** Each row is one planner state of RAYSCOUT at step *t*. *Current view:* the real image at the agent's pose at step *t*. *Candidate view:* the real image of the view the planner executed next; tinted pixels are rays still unknown in the partial map, untinted pixels are rays the map already determines (known-ray share given per row). *GT future depth:* the depth actually observed from the candidate view. *Hypothesis 1–4:* the first-hit depth decoded from each of the *K* = 4 belief samples the planner scored for this candidate. On known rays all four hypotheses coincide with the partial map (the observed surface, or no surface inside the modelled region); they can differ only on the tinted rays. Grey: no surface within the sensor range or no predicted hit. **The rows are deliberately chosen to show large disagreement and are not typical:** among states whose candidate view mixes known and unknown rays (20–80 % unknown) and whose real surfaces on the unknown rays lie mostly inside the modelled scene region, we show per domain the largest disagreement ((a) 24.6 %, (c) 26.4 % of the unknown rays change between hit and no hit across the samples) and the 90th-percentile state from a different scene ((b) 16.2 %, (d) 24.1 %). The median disagreement over these states is 4.6 % (outdoor) and 7.3 % (indoor) of the unknown rays. Outdoor depth in Macarons++ scene units, indoor in metres.

setA 版本的数字：(a) 24.6 %、(b) 15.1 %、(c) 29.8 %、(d) 21.5 %；中位数 4.4 % / 7.0 %。并需写明 (b)–(d) 的候选视角全部为未知射线。

---

## final3：用户选定的 3 行（2026-11-12 00:15）

脚本：`scripts/fig4/fig4_v4_final3.py`，CPU，seen2scene env，运行时设 `CUDA_VISIBLE_DEVICES=""`。所有面板都由 setA / setB 的 `data/*.npz` 重画，没有重新计算任何数据；重跑后字节一致。

| 行 | 场景 | 起点 | 步 t | 已知占比 | flip（UNKNOWN 射线） | 来源 |
|---|---|---|---|---|---|---|
| (a) | Bannerman（户外） | s3 | 0 | 0 % | 15.1 % | setA (b) |
| (b) | Colosseum（户外） | s3 | 0 | 46.4 % | 16.2 % | setB (b) |
| (c) | MP3D QUCTc6BB5sX L1（室内） | S34 | 40 | 62.1 % | 24.1 % | setB (d) |

- 行序按用户建议：户外 0 % 已知 → 户外部分已知 → 室内。
- `final3/fig4_final3.{pdf,png}`：7.0 × 2.62 in，7 列 = Current view (RGB) | Candidate view (RGB, unknown tinted) | GT future depth | Hypothesis 1–4，每行一个色尺。
- `final3/fig4_final3_with_disagreement.{pdf,png}`：同上，另加第 8 列 "Hypothesis disagreement"，是可选列，没有放进主草图。
- `final3/disagreement_panels/`：
  - 可选列的单面板 `<行>_<case>__disagreement{,_hires}.{png,pdf}`，尺寸 342 × 192 和 912 × 512；
  - 色例 `disagreement_legend.{png,pdf}`。
- `final3/cases.csv`：每行用到的 set、面板文件、色尺和 npz。主草图用的是不带边界的深度面板和带边界的 known/unknown 面板。

**Hypothesis disagreement 的定义**：对每条打分射线（64 × 114），数 4 个样本中有几个预测到命中（量程内有第一命中，即 `hyp_valid`）。

- UNKNOWN 射线上样本不一致（1、2、3 个命中）时，用紫色系分 3 档显示；
- UNKNOWN 射线上样本一致（0 或 4 个命中）时为浅灰；
- 已知射线为白色。
- 着色射线占 UNKNOWN 射线的比例恰好等于 flip（脚本内断言）。

## outdoor_candidates：分歧更大的户外备选（2026-11-12 00:15）

用户认为假设彼此太像。这里**没有改动或新生成任何样本**，只把现有户外池重新排名。排名规则在看任何面板之前写入 `fig/experiments/ablation_qualitative/reports/01_GAP_ANALYSIS.md`（"Fig. 4 final3 + outdoor candidates"）：

1. 池：`manifests/fig4_selection_outdoor_maxp90_inbox.csv` 的 69 个合格状态；
2. 按 `flip_share_all_rays`（整幅候选视图中 4 个样本命中 / 不命中不一致的射线比例）降序；并列时依次按 flip（UNKNOWN 射线）降序、池顺序升序；
3. 排除已展示的 3 个户外状态：redeemer s3 t0、bannerman s3 t0、colosseum s3 t0；
4. 每个 (scene, start) 最多 1 个；
5. 取前 10。

池中位数（69 个）：flip_share_all_rays **2.3 %**，flip_share_on_unknown **4.4 %**。

| # | 场景 | 起点 | 步 t | 已知占比 | flip（全部射线） | flip（UNKNOWN 射线） | 全射线排名 | GT 命中在盒内 |
|---|---|---|---|---|---|---|---|---|
| 1 | Bannerman | s0 | 10 | 0 % | 21.9 % | 21.9 % | 1 / 69 | 99.5 % |
| 2 | Colosseum | s1 | 0 | 0 % | 16.6 % | 16.6 % | 3 / 69 | 99.1 % |
| 3 | Colosseum | s0 | 0 | 30.3 % | 15.4 % | 22.1 % | 4 / 69 | 67.5 % |
| 4 | Pantheon | s1 | 0 | 0 % | 14.9 % | 14.9 % | 6 / 69 | 59.3 % |
| 5 | Bannerman | s2 | 0 | 0 % | 14.4 % | 14.4 % | 7 / 69 | 86.7 % |
| 6 | Alhambra | s0 | 10 | 0 % | 14.2 % | 14.2 % | 8 / 69 | 98.9 % |
| 7 | Alhambra | s4 | 0 | 0 % | 11.1 % | 11.1 % | 9 / 69 | 99.7 % |
| 8 | Neuschwanstein | s0 | 0 | 0 % | 9.9 % | 9.9 % | 10 / 69 | 78.0 % |
| 9 | Neuschwanstein | s1 | 0 | 0 % | 9.5 % | 9.5 % | 11 / 69 | 93.8 % |
| 10 | Pantheon | s4 | 0 | 0 % | 9.1 % | 9.1 % | 12 / 69 | 69.3 % |

如实说明：

- 按"全部射线"排名，偏向于候选视图 100 % 为 UNKNOWN 的早期状态（step 0 / 10）。10 个候选中只有 #3 同时含已知射线（30 %）。
- "去重"规则在前 10 名中没有实际排除任何状态。
- 候选表中可以看到，有些行的样本彼此差异大，但与 GT 也差得多：
  - #3：GT 近处有地面，假设基本没有预测到；
  - #4：GT 有建筑立面和右侧很近的表面，假设只给出地面。
- Neuschwanstein s0/s1 的 step 0 通过了逐状态背面检查（起点 2/4 在网格内部的问题与它们无关），但 s0 从第 30 步起在网格内部。

文件：

- `outdoor_candidates/ranking.csv`：全部 69 行，按规则排序，标注候选号 / 排除原因；末尾的 `row_type=pool_stat` 行是池中位数和规则。
- `outdoor_candidates/candidate_sheet.{pdf,png}`：8.6 × 7.9 in，每个候选一行。列为 Current view depth | Known / unknown | GT future depth | Hypothesis 1–4 | Hypothesis disagreement，另加色尺。行标题含场景 / 起点 / 步 / 已知占比 / 两种 flip。
  - Current view depth 取自状态 npz 自带的 `t<t>_cur_zbuf`，已逐位核对等于 svc 记录 t。
- `outdoor_candidates/data/<#>_<case>.npz`：每行全部数组。
- 没有 RGB：本轮 8 张 GPU 都在跑 Table 4 训练，只能用 CPU。用户选定某行后，等 GPU 空闲时用 `fig4_v4_render.py` 渲染当前 / 候选视角 RGB，每例几秒，显存 < 2 GB。

注：`final3_by_row/`（00:19 生成，按行整理的 final3 素材，自带 README 和 SHA256SUMS）不是 `fig4_v4_final3.py` 的输出。本包顶层的 `SHA256SUMS` 覆盖本目录下全部文件，也包括 `final3_by_row/`。
