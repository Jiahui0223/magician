# Fig. 6 v3 原始素材（EXP9，2026-11-11）

用于手工排版最终版 Figure 6（第 20 步观测到的表面）。每个面板都由真实带纹理网格渲染：第 1 行是完整 GT；第 2、3 行只画出该方法在 0–20 步被真实深度观测命中的表面，按真实纹理着色，不涉及任何预测或重建网络。同一列三行使用同一个相机。

## 面板与 Cov@20（标在第 2、3 行下方；户外为 official，室内为 C_obs）

| 案例 | 场景 | 用途 | MAGICIAN | Ours |
|---|---|---|---|---|
| `outdoor_pisa_s0` | pisa (outdoor) | main column 1 + column-1 candidate | Cov@20 = 0.61 | Cov@20 = 0.68 |
| `outdoor_colosseum_s0` | colosseum (outdoor) | main column 2 | Cov@20 = 0.60 | Cov@20 = 0.63 |
| `outdoor_redeemer_s0` | redeemer (outdoor) | main column 3 | Cov@20 = 0.56 | Cov@20 = 0.75 |
| `indoor_oLBMNvg9in8_L2_S50` | oLBMNvg9in8_L2 (indoor) | main column 4 | Cov@20 = 0.26 | Cov@20 = 0.29 |
| `indoor_TbHJrupSAjP_L2_S2` | TbHJrupSAjP_L2 (indoor) | main column 5 | Cov@20 = 0.16 | Cov@20 = 0.19 |
| `outdoor_bridge_s0` | bridge (outdoor) | column-1 candidate | Cov@20 = 0.67 | Cov@20 = 0.77 |
| `outdoor_neuschwanstein_s0` | neuschwanstein (outdoor) | column-1 candidate | Cov@20 = 0.39 | Cov@20 = 0.49 |

文件名规则：`panels/<case>__gt.png`、`__mag.png`、`__ours.png`（400 ppi）。
- **主图 5 列：** pisa（第 1 列，待定）、colosseum、redeemer、oLBMNvg9in8_L2、TbHJrupSAjP_L2。
- **第 1 列候选：** pisa / bridge / neuschwanstein，对比图在 `column1_candidates/`。我推荐 neuschwanstein：差异最直观，Δ 在 14 个场景中排第 10，不在增益最大的 4 个之列。

## 文件夹

| 文件夹 | 内容 |
|---|---|
| `composite_draft/` | v3 草图（pdf / png）、`case_manifest.csv`（每个面板的掩码来源、等式校验、面迁移规则、相机、网格 sha）、`render_params.json`（每列 8 个方位的得分与所选方位） |
| `panels/` | 全部单面板（含 3 个第 1 列候选） |
| `column1_candidates/` | pisa / bridge / neuschwanstein 三列对比图 |
| `checks/` | GT 点叠加对齐图与渲染统计 |

## 说明

- 视角规则：每列在 8 个方位中，选两方法"仅一方观测到"的可见像素最多者，对两方法对称。
- 室内 GT 行地面的白洞，是不在评估器 GT 域内的地面（比估计的楼层地面低 0–5 cm），评估从未计入。图注需说明。
- 彩色面积不等于覆盖率（被遮挡的部分看不到），请以 Cov@20 数值为准。

## 建议图注（英文）

> **Figure 6. Surface observed after 20 steps.** Row 1: the textured scene (GT). Rows 2–3: only the parts of the real surface that MAGICIAN and our method observed within steps 0–20, shown with their true texture (no reconstruction or prediction involved); the same camera is used within each column, and numbers give Cov@20 (outdoor: official Macarons++ protocol; indoor: C_obs). Indoor views are cut below 2 m; white floor gaps in the indoor GT lie outside the evaluator's ground-truth domain.

完整性校验：`SHA256SUMS`。

## 室内候选扩充（2026-11-11 23:00，`indoor_candidates/`）

用户认为当前两列室内的差距偏小，要求更多可选的室内例子。

### 选例规则
- 候选池：EXP7 MP3D-150 的全部 44 条室内 episode，即 22 层 × 2 个起点，HO 24 条、VALSEL 20 条。
- 按 Δ = C_obs@20(Ours) − C_obs@20(MAGICIAN) 从大到小排序。
- 取 Δ 最大的 4 条，再取最接近池中位数的 2 条（排除主图已用的 oLBMNvg9in8_L2 S50 和 TbHJrupSAjP_L2 S2）。
- 44 条的中位数 Δ 为 **+0.064**。此前日志中的 +0.032 是 HO-12 首起点的中位数，两者口径不同，图注引用时请写明是哪一个。
- 没有因技术问题跳过任何候选。

| 层 | 起点 | 划分 | MAGICIAN | Ours | Δ | 名次（/44） | 入选理由 |
|---|---|---|---|---|---|---|---|
| 8194nk5LbLH_L0 | 19 | VALSEL | 0.240 | 0.681 | +0.442 | 1 | Δ 最大 |
| 8194nk5LbLH_L0 | 0 | VALSEL | 0.205 | 0.641 | +0.436 | 2 | Δ 最大 |
| pLe4wQe7qrG_L0 | 19 | VALSEL | 0.452 | 0.795 | +0.343 | 3 | Δ 最大 |
| pLe4wQe7qrG_L0 | 21 | VALSEL | 0.536 | 0.829 | +0.293 | 4 | Δ 最大 |
| zsNo4HB9uLZ_L0 | 38 | VALSEL | 0.081 | 0.145 | +0.064 | 22 | 最接近中位数 |
| x8F5xyUWy9e_L0 | 3 | VALSEL | 0.075 | 0.139 | +0.064 | 23 | 最接近中位数 |

### 需要注意
- **6 条候选全部来自 VALSEL。** VALSEL 房屋在 V3-T0 训练期间用于验证监控（选模参考），因此**不是完全留出**。正文若用其中任何一条，图注必须写明。
- **Δ 前 13 名全部是 VALSEL。** HO 中 Δ 最大的是 oLBMNvg9in8_L3 S8（+0.085，第 14 名）；其后为 oLBMNvg9in8_L2 S95（+0.085）和 TbHJrupSAjP_L2 S86（+0.084）。如果坚持只用完全留出的房屋，可以从这里选。
- Δ 最大的 4 条只来自 2 个层，每层各 2 个起点。按规则原样保留，同一层的两条在画面上很接近。
- 图注应如实写明选例依据，例如 "examples with a large gap; median indoor Δ over the 44 episodes is +0.064"。

### 校验与风格
- **掩码**：与主图相同的已验证代码（`scripts/fig6/fig6_masks.py` 的 `indoor_run`，未改动）。
  - 12/12 条 C_obs 曲线 C[0..20] 与存储值逐位相等。
  - 起点和 C[0] 相同，Ours 的 checkpoint sha256 一致。
  - Cov@20 与 `fig6_cov20_candidates.csv`（6 位小数）一致。
- **网格对齐**：GT 点从 D 重新采样后与存储点逐位相等；OBJ 角点与传感器网格的偏差 ≤ 1e-6 m。
- **渲染检查**：128 与 64 分块之间命中不同面的像素 ≤ 0.001 %；48 层没有饱和。
- **风格**：与主图室内列完全相同：
  - 60° 仰角，背面剔除，去掉 2 m 以上的表面；
  - 方位规则不变（GT 渲染中两方法并集已观测像素最多）；
  - 同一列三行共用一个正交相机；
  - 第 2、3 行下方标注 C_obs@20。
- **面板尺寸**：面板高与主图相同（1.508 in），任一候选列可以直接替换主图的室内列。
- **GPU**：gpu114 GPU 0，峰值 ≤ 0.5 GB，用时 99 s。

### 文件（`indoor_candidates/`）

| 文件 | 内容 |
|---|---|
| `indoor_candidates_sheet.{pdf,png}` | 6 列对比图，列标题为层、起点和划分 |
| `panels/<case>__{gt,mag,ours}.png` | 单面板，400 ppi |
| `indoor_candidates.csv` | 每个候选的层、起点、划分、两方法 C_obs@20、Δ、名次、掩码校验、对齐校验、渲染校验、相机 |
| `indoor_pool_ranking.csv` | 全部 44 条按 Δ 排序 |
| `render_params.json` | 每列的相机、方位得分与统计 |
| `checks/` | GT 点叠加对齐图与逐列渲染统计 |

脚本：`fig/experiments/ablation_qualitative/scripts/fig6_v3/f6v3_indoor_{masks,prep,render}.py`。
