# Website Task 01-A：Future Observation Prediction 素材生成报告

日期 2026-12-05。本报告只供研究侧使用，不部署到网站。

## 0. 结论

- **素材数量**：生成了 8 个真实案例（室内 4、室外 4），每个案例 4 张主图，共 32 张。每个案例另有 1 张色条、1 张"模型预测区域"遮罩、1 份 metadata.json。此外有 2 个局限示例。
- **数据来源**：全部来自论文模型 V3-T0（sha256 `7ed0ddd7…`）+ D1 规划器的已存决策状态。这些状态的重放与闭环日志逐位一致。
- **没有做的事**：没有跑新的推理，没有训练，没有用 GPU，没有改任何权重、评测结果或网站代码，也没有 push 到 GitHub。
- **验证**：12 项检查全部通过（第 8 节）。
- **与原目标的差异**：
  - 室外是 3 个早期 + 1 个中期，不是 2 + 2。中期合格的候选只有两个，其中一个被移入局限示例（第 4.3 节）。
  - 室外没有 Eiffel：它的所有合格状态里，模型几乎只是在复现已观测的地图。

## 1. 路径

| 内容 | 绝对路径 |
|---|---|
| 仓库 | `/bsuscratch/jiahuizhang/projects/occupancy/seen2scene` |
| 网站素材（本目录） | `…/experiments/cvpr_results/supplementary/website_assets/future_observation_prediction/` |
| manifest | `…/website_assets/future_observation_prediction/manifest.json` |
| 室内预览 | `…/website_assets/future_observation_prediction/previews/indoor_preview.png` |
| 室外预览 | `…/website_assets/future_observation_prediction/previews/outdoor_preview.png` |
| 总览表 | `…/website_assets/future_observation_prediction/contact_sheet.png` |
| 局限示例 | `…/website_assets/future_observation_prediction/failure_cases/`（含 `failure_cases_preview.png`） |
| 脚本 | `…/experiments/cvpr_results/supplementary/website_assets/scripts/{fop_common.py, fop_build.py}` |
| 研究诊断（不部署） | `/bsuscratch/jiahuizhang/projects/occupancy/seen2scene/work_dirs/cvpr_results/supplementary/website_assets/future_observation_prediction/` |

研究诊断目录的内容：

- `selection/`：
  - `pool.csv`：全部 180 个状态，含合格判定与原因；
  - `candidates.json`、`candidates_{outdoor,indoor}.png`：第 2 轮候选；
  - `*_round1*`：第 1 轮候选的记录。
- `cases/<case>/`：20 个候选各自的完整输出：
  - 原始深度数组 `arrays.npz`，含 K = 4 个样本、GT、掩码、射线类别、全分辨率 GT zbuf；
  - 完整 metadata，包含内部状态文件路径；
  - 图片。
- `validation.json`：第 8 节的逐项结果。
- `logs/`：运行日志。

按你的要求，`website_assets` 放在 `supplementary/` 下，仓库根目录没有新建网站文件夹。

## 2. 模型与数据

**模型**
- 论文主模型 Seen2Map = V3-T0 + D1，权重即 `work_dirs/checkpoints/seen2map.pt`。
- 权重 sha256 为 `7ed0ddd72bb91d1e8c6563f3192201c24a49fe862b49d2387ea8770915145ab6`，与 Table 1 主行 `V3-T0-D1` 一致。
- 模型没有 cross-attention。

**输入**
- 部分 TSDF 地图 P_t：由第 0..t 帧全部有效深度像素融合而成（D100，`p1_full.P1FusionFull`）。
- 编码：VAE 编码 P_t，推理只用 μ。
- 候选相机：64 × 114 条打分射线，每条对应 4 × 4 传感器像素块的中心。
- 每条射线的条件：潜变量上下文 + 显式射线几何（论文 Table 4 的 "Both" 配置）。

**输出**
- 每条射线的 (b̂, ŷ)，解码成未观测段上的第一个命中位置。
- 解码规则（`seen2scene/futureview/geometry.py: decode`）：
  - 只有 b̂ > 0、ŷ < 1 且射线上有未知采样时，才在未知段放置命中；
  - 否则保留部分地图的结果：沿用已知表面 t_known，或者无命中。
- 深度换算：射线距离 × k_M × dz，得到相机 z 深度（runtime 单位）。

**采样设置**
- flow matching，10 步 Euler。
- K = 4 个噪声图，种子为 sha256(seed key) 的前 15 位十六进制。seed key 形如 `…|<scene>_s<k>|t<t>|k<k>`，即规划器自己的噪声。
- 潜变量每 10 步刷新一次（R10）。所有案例都取刷新步（t = 0, 10, 20, …），因此潜变量恰好由所展示的 P_t 编码得到。
- **网页展示的是样本 k = 0**：K = 4 个样本中的第一个，由种子固定，不是按与 GT 的接近程度挑出来的。4 个样本都保存在 `arrays.npz` 中。

**数据集**
- **室外 MACARONS++**：Unseen-6 中的三个外景，Neuschwanstein、Alhambra、Manhattan Bridge。
  - 任何方法都没在这些场景上训练过；在我们的划分中三者都是 Test。
  - 单位是 Macarons++ 场景单位（非公制，runtime 坐标 = 网格 OBJ × 10）。
  - 每个 episode 100 步，传感器量程 70 单位。
- **室内 Matterport3D**：HO-12，即 5 栋留出房屋的 12 层，从未用于训练或选择。
  - runtime 7 单位 = 1 m，量程 70 单位 = 10 m。
  - 每个 episode 150 步。

## 3. 复用的已有结果（没有新推理）

**室外状态**
- `work_dirs/cvpr_results/overnight_20261110/intermediates/fig4/<scene>_s<k>.npz`：Alhambra 和 Neuschwanstein。
- `work_dirs/cvpr_results/exp9_ablation_qualitative/fig4_v7/states/bridge_s<k>.npz`：Bridge。
- 两者都由 `experiments/cvpr_results/fig/scripts/fig4/fig4_scan.py` 生成，即论文 Fig. 4 的数据源。
- 生成时的守卫：
  - 4× 网格哈希等于规划器日志；
  - 每个样本的单步价值等于日志；
  - 下一帧位姿就是所存的候选（被执行的视角）。

**室内状态**
- `work_dirs/cvpr_results/exp9_ablation_qualitative/fig4/indoor/<level>_S<start>_t<t>.npz`，由 `fig4_indoor_replay.py` 生成。
- 生成时的守卫：
  - 第 0..t 步所有候选得分与 EXP7 规划器日志逐位相等；
  - 选择、刷新区域与日志相同；
  - 下一帧 = 所选候选；
  - 权重 sha 正确。

**GT 与部分场景**
- GT 是 agent 执行该候选后模拟器记录的真实深度（第 t+1 帧服务记录）：
  - 室外：`table1/g3/closed_loop/outdoor/V3-T0-D1/V2M/svc/`；
  - 室内：`exp7/episodes/mp3d150/raw/OURS/V2M/<tag>/svc/`。
- 部分场景只读取第 0..t 帧的服务记录。

**复用的代码（未修改，只是 import）**
- `fig4_select.py`：状态池、守卫、穿模排除、ROI 盒、GT 命中点。
- `fig4_v7.py`：扩展场景池。
- `fig4_panels.py`：相机中心、视锥、体素稀疏化。
- `fig6_render.py`：正交点渲染器、EDL 光照、雾效。
- `p1_full.full_points`：融合进 P_t 的点集。
- `m_common.pixel_rays`：管线的相机模型。
- `seen2scene.futureview.rays.model_rays_torch`：dz 校验。

**新建脚本**：`fop_common.py`、`fop_build.py`（不修改任何已有文件）。

## 4. 案例选择

### 4.1 规则

规则在渲染候选之前写在 `fop_build.py` 开头。第 2 轮增加的一条规则见 4.3。

**候选池**
- 室外：4 个 Unseen-6 外景 × 5 个官方起点 × t ∈ {0, 10, 20, 30, 40, 50}，共 120 个状态。
- 室内：HO-12 的 12 层 × 每层第一个起点 × t ∈ {10, 20, 30, 40, 50}，共 60 个状态。
- 只取刷新步。
- 候选相机一律取规划器实际执行的那个视角，这样 GT 是真实的下一帧观测。

**合格条件**
- Fig. 4 的守卫全部通过。
- 不在穿模起点或背面轨迹上（室外沿用 Fig. 4 的排除规则）。
- 未知射线占比 ≥ 20%（Fig. 4 的阈值）。
- GT 在 ≥ 30% 的未知射线上有表面，即视角里确实有未来要看到的表面。
- 未知射线上的 GT 命中 ≥ 50% 落在模型的表示域内：
  - 室外：场景 ROI 盒；
  - 室内：当步的局部刷新区域 `box_m`。
- （第 2 轮新增）所展示样本在 ≥ 10% 的射线上于未观测空间放置了命中。

**典型性**
- 在每个（场景或房屋，阶段）组合中，取一个合格状态：它的样本 0 在未知射线上的命中一致率，最接近本数据集全部合格状态的中位数。
  - 室外中位数 0.887，室内 0.822。
  - 平局按 Fig. 4 的池顺序。
- 阶段划分：早期 t ≤ 10，中期 t ≥ 20。
- 这一步刻意不选最好的案例。

**最终挑选**
- 从规则给出的候选中人工挑选，标准是图像可读性和场景多样性：每个数据集至少 2 个场景或房屋，早期优先。
- 这是本流程里唯一的人工步骤，在这里如实说明。

### 4.2 合格情况（第 2 轮）

- **室外**：120 个状态中 19 个合格。不合格的原因可以叠加，各原因涉及的状态数：
  - 模型生成命中 < 10%：82 个；
  - 未知射线 < 20%：50 个；
  - GT 表面 < 30%：25 个；
  - 穿模或背面：21 个；
  - GT 在域外：17 个。
- **室内**：60 个状态中 34 个合格。各原因涉及的状态数：
  - 模型生成命中 < 10%：22 个；
  - 未知射线 < 20%：18 个；
  - GT 在域外：2 个；
  - GT 表面不足：1 个。

### 4.3 偏离与修改

所有偏离都发生在看过候选图之后，在此如实记录。

1. **视角规则**：原计划沿用 Fig. 4 的规则，即从候选相机后方偏 45°、仰角 35° / 60°。
   - 问题：室外相机多数向下倾斜 30°，这个视角几乎沿相机光轴方向看过去，视锥被画成一个平面四边形，读不出朝向。
   - 修改：改为从相机后方偏 ±70°（侧视），两侧中取视锥被观测点遮挡更少的一侧，数值相同时取 +70°。
   - 这条规则与预测和 GT 都无关。部分场景图和候选视角图共用同一个视角。
2. **模型生成命中 ≥ 10%**：
   - 问题：第 1 轮的 Eiffel 第 20 步只有 0.4% 的射线由模型放置命中，其余都是已观测地图，或模型判定未知段为空后沿用的已知表面。它的"预测深度"实际上就是已知地图，展示不出预测能力。
   - 修改：增加这条规则后重新选择。Eiffel 的所有状态都因此出局。
   - 第 1 轮的记录保存在 `selection/*_round1*`。
3. **室外 3 + 1**：
   - 第 2 轮室外的中期候选只有 Alhambra 第 30 步和 Bridge 第 30 步（起点 2）。
   - Bridge 第 30 步的命中一致率 0.77，明显低于中位数；有 28% 的射线看到的是场景盒外的表面（按设计不预测）；模型生成命中的中位误差为 15 单位。
   - 因此把它作为局限示例，室外改为 3 个早期 + 1 个中期。这也符合任务"尤其关注早期探索"的要求。

## 5. 最终案例

表中各列说明：

- 未知：未知射线占比，即射线在已知表面之前穿过了未观测空间。
- 生成：模型在未观测空间里放置命中的射线占比。
- 一致率 / F1：样本 0 与 GT 在未知射线上的命中一致率和命中 F1。
- 生成误差：模型生成命中处的深度中位绝对误差，单位与数据集相同（室外为场景单位，室内为米）。
- 域外：GT 有表面而预测为无的射线中，表面位于模型表示域外的部分，占全部射线的比例。
- 视角：相对相机后方的方位偏移（第 4.3 节）。

| id | 场景 | 起点 | 步 | 阶段 | 候选 | 未知 | 生成 | 一致率 | F1 | 生成误差 | 域外 | 视角 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| outdoor_case_001 | Neuschwanstein Castle | 1 | 0 | 早期 | c3 / 10 | 100% | 20% | 0.91 | 0.85 | 4.05 | 2.1% | +70 |
| outdoor_case_002 | Alhambra | 0 | 10 | 早期 | c4 / 9 | 100% | 38% | 0.92 | 0.95 | 4.34 | 0.0% | −70 |
| outdoor_case_003 | Manhattan Bridge | 0 | 10 | 早期 | c8 / 9 | 100% | 48% | 0.89 | 0.90 | 6.25 | 5.6% | +70 |
| outdoor_case_004 | Alhambra | 3 | 30 | 中期 | c2 / 8 | 45% | 41% | 0.99 | 0.99 | 1.72 | 0.0% | −70 |
| indoor_case_001 | oLBMNvg9in8 L1 | 36 | 10 | 早期 | c1 / 6 | 100% | 29% | 0.82 | 0.90 | 0.96 m | 13.7% | +70 |
| indoor_case_002 | TbHJrupSAjP L1 | 112 | 10 | 早期 | c6 / 8 | 80% | 49% | 0.79 | 0.88 | 0.85 m | 3.8% | +70 |
| indoor_case_003 | Z6MFQCViBuw L0 | 6 | 20 | 中期 | c3 / 8 | 58% | 10% | 0.79 | 0.82 | 0.22 m | 4.9% | −70 |
| indoor_case_004 | QUCTc6BB5sX L1 | 34 | 40 | 中期 | c4 / 8 | 38% | 24% | 0.80 | 0.89 | 0.72 m | 2.4% | +70 |

补充说明：

- 每个案例还记录了：候选编号 c_i（第 t 步合法候选中的下标）、位姿索引、R/T、相机中心、前向方向。见各案例的 `metadata.json`。
- `indoor_case_004` 就是论文 Fig. 4 的 MP3D 行（QUCTc6BB5sX L1 S34 t40），网页与论文一致。
- `outdoor_case_001` 是第 0 步，只观测过一帧。相机离已观测几何较远，视锥在左侧、指向塔楼，这是真实的位置。

## 6. 深度可视化规则

**深度定义与采样**
- 两张深度图都是相机 z 深度，对应同一 64 × 114 射线网格。
  - GT 取第 t+1 帧 zbuf 在像素 (4r + 2, 4c + 2) 处的值。
  - 模型射线穿过块中心 (4r + 1.5, 4c + 1.5)，两者相差 0.5 个传感器像素。这个偏差沿用自 Fig. 4 管线，在 256 × 456 分辨率下可以忽略。
- 行 0 是图像顶部。

**颜色范围**
- 数据集级的固定范围等于传感器量程：室外 0–70 场景单位，室内 0–10 m。
- 预测和 GT 用同一个线性归一化，色图 `viridis_r`，与论文 Fig. 4 相同。
- 没有任何值超出显示范围：GT 的有效像素定义为 < 70，预测的截断距离也是量程，脚本里有断言。

**灰色 #BFBFBF = 量程内无表面**
- GT 中的灰色包括背景（天空、窗外）和量程外的表面。两者在基准里都不算被观测到，metadata 里分别记录了数量。
- 预测中的灰色是解码结果"无命中"。
- 预测与 GT 的无命中差异原样保留。

**图像尺寸**
- 射线网格 114 × 64 按整数 7 倍最近邻放大到 798 × 448，没有插值。
- 放在 800 × 600 透明画布的 (1, 76) 处，不拉伸、不裁剪。

**哪些深度来自模型**
- 只有未知射线由生成模型决定。其中又分两种：
  - 模型在未观测段放置命中；
  - 模型判定未观测段为空，于是显示后方的已知表面。
- 已知射线和空射线的深度直接来自部分地图。
- `predicted_region_overlay.png` 用白色半透明遮住后两类射线，可以在网页上作为切换层。
- 元数据里把"预测无、GT 有"的射线按类别、按是否在域外分别统计（`disagreement_breakdown`）。例如 oLBMN 第 10 步：远处房间有 76% 在局部刷新区域外。说明文字在域外占比 ≥ 5% 时会自动注明。

**每个案例的色条**：同一数据集内完全相同（同一函数、同一参数），每个案例目录各放一份，方便按 manifest 路径读取。

## 7. 三维渲染参数

**部分场景**
- 点集是 `p1_full.full_points(第 0..t 帧记录)`，也就是融合进 P_t 的点：已存的 10% 采样点，加上其余有效像素（mask 且 zbuf < 70）的管线反投影。
- 只保留模型表示域内的点：
  - 室外：场景 ROI 盒；
  - 室内：第 t 步的刷新区域。
- 室内隐藏地板以上 min(2 m, 0.8 × 层高) 的点（天花板），只为了能看到内部，不添加任何几何。
- 未知区域不画。不使用 GT 网格，不做任何补全，稀疏的地方保持稀疏（例如 Neuschwanstein 第 0 步只有一帧）。

**渲染器**
- 论文 Fig. 6 的 CPU 正交点渲染器：圆形 splat + z-buffer + eye-dome lighting + 深度雾。
- 雾效：室外 0.30，室内 0.15。
- 3 倍超采样；按输出像素大小做体素稀疏化。
- 颜色 #3878C5，白色背景，800 × 600。

**视角**
- 仰角：室外 35°，室内 60°。
- 方位：相机后方偏 ±70°（见第 4.3 节）。
- 构图框同时包含点云和视锥，所以部分场景图和候选视角图的构图完全相同。

**视锥**
- 颜色 #9472CF。
- 顶点为真实相机中心 −T Rᵀ，四条棱指向真实视场（竖直 60°，宽高比 456 / 256）的四个角。
- 远平面上边缘中点的小圆点表示相机的"上"方向。
- 画出的深度是示意长度（构图尺寸的 0.17 倍），不代表量程。
- 视锥单独画成透明图层后再合成上去，所以两张图在视锥以外逐像素相同（已验证）。

**两种相机约定**
- 渲染器（PyTorch3D）使用像素中心约定。
- 融合管线的反投影使用 MAGICIAN 约定，NDC = W/m − 2u/(m − 1)，比前者宽 256/255，即 0.39%，在图像边缘差不到 1 个像素。
- 部分场景沿用管线约定，以便与 P_t 完全一致；视锥用渲染器约定。两者差异在网页尺寸下不可见。

## 8. 验证（`fop_build.py validate`，12 项全部通过）

| # | 检查 | 结果 |
|---|---|---|
| 1 | 四张图来自同一状态 | 每个案例的四张图由同一次 `render` 调用、同一 npz、同一状态写出 |
| 2 | 候选位姿 | Fig. 4 守卫：R/T 等于第 t 帧 legal[pick]（逐位相等），第 t+1 帧 pose_idx 等于 legal_idx[pick]，GT 等于第 t+1 帧 zbuf。用候选位姿反投影第 t+1 帧的采样像素，与模拟器记录的点最多差 7.7e-4 单位；相机中心最多差 8e-6 |
| 3 | 部分场景与候选视角对齐 | 视锥以外逐像素相同，视锥区域确有差异 |
| 4 | 深度定义一致 | 用位姿重新计算 dz，与所存 dz 最多差 3e-8；预测（射线距离 × k_M × dz）和 GT 都是 z 深度 |
| 5 | 同一色图与范围 | 是；所有有效值都在范围内；深度 PNG 可以由数组逐像素重建 |
| 6 | 图片正常 | 32 张主图都是 800 × 600 |
| 7 | manifest 路径存在 | 是 |
| 8 | NaN / 无命中 | 有效像素都是有限值；无命中在预测中为 inf、在 GT 中为 NaN，渲染为灰色（已逐像素检查） |
| 9 | 坐标变换与方向 | 已存采样点的复现误差 ≤ 1.3e-3。方向检验：有已知射线时比较已知表面深度与 GT，原方向误差分别为 0.004、0.004、0.004 m 和 0.08 单位，翻转后为 0.07–5.2；没有已知射线时比较预测深度与 GT，原方向远小于翻转（例如 0.017 m 对 1.08 / 1.63 m）。最初用的"命中一致率"检验在 GT 几乎全命中时区分不了方向，已替换 |
| 10 | 未把未来信息作为输入 | 部分场景只用第 0..t 帧（有断言）。预测来自重放，重放只用第 0..t 帧；第 t+1 帧只在打分之后作为 GT 读取（Fig. 4 脚本的结构） |
| 11 | 测试集与模型配置 | 权重 sha 正确；室外都是 Unseen-6 场景，室内都是 HO-12 |
| 12 | 引用缺失 / 命名冲突 | 无；manifest 中没有绝对路径、账户信息或内部路径 |

## 9. 局限示例（`failure_cases/`，不计入网站的 8 组）

两个示例都来自同一套规则的典型候选，不是挑出来的最差案例：

- `outdoor_bridge_s2_t30`：28% 的射线看到场景盒外的桥面和地面，按设计不预测；模型生成命中的中位误差为 15 单位（GT 约 29 单位）。
- `indoor_2azQ1b91cZZ_L0_S60_t10`：25% 的射线上，近处表面（中位 2.0 m）被预测为空。

候选图里还能看到 Bridge 第 10 步的细吊索没有被预测出来。它在最终的 `outdoor_case_003` 里，属于常态表现。

## 10. 当前局限

- 室外只有 3 个场景，没有 Eiffel（原因见第 4.3 节），中期只有 1 个案例。
- 室内 / 室外的"部分场景"画的是观测点，不是体素化的 TSDF。两者是同一份数据，前者更易读。室内地图存在已知的漏洞问题（porous band），所以点云看起来比模型实际拿到的地图更致密；地图漏洞导致的"预测无"也在元数据中单独统计。
- 室内模型只在局部刷新区域内建图，区域外的表面按设计不预测。这类射线在 oLBMN 第 10 步占 13.7%。
- 只展示 K = 4 个样本中的一个（k = 0，由种子固定）。4 个样本之间并不相同：在未知射线上，有 5–24%（8 个案例，中位约 14%）的射线在不同样本间出现"有命中 / 无命中"的翻转（metadata 字段 `k4_hit_flip_share_on_unknown`）。其余 3 个样本保存在研究目录的 `arrays.npz` 中，网页没有展示。
- 室外深度单位是非公制场景单位。

## 11. 复现命令

在 seen2scene 环境中运行，只用 CPU，每个进程 2 线程：

```bash
cd /bsuscratch/jiahuizhang/projects/occupancy/seen2scene/experiments/cvpr_results/supplementary/website_assets/scripts
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
PY=/bsuscratch/jiahuizhang/envs/seen2scene/bin/python
$PY -I fop_build.py select                      # 候选池、合格判定、候选列表 -> RES/selection/
$PY -I fop_build.py render <case> [<case> ...]  # -> RES/cases/<case>/
$PY -I fop_build.py sheet                       # 候选表
$PY -I fop_build.py export                      # 最终 8 个案例、manifest、预览、局限示例
$PY -I fop_build.py validate                    # -> RES/validation.json
```

所有 20 个候选：`render $(python -c "import json;print(' '.join(c['case'] for c in json.load(open('RES/selection/candidates.json'))))")`。最终案例列表在 `fop_build.py` 的 `FINAL` / `LIMITS` 中。

## 12. 网站集成

**复制到网站**

- `manifest.json`
- `indoor/case_001..004/`、`outdoor/case_001..004/` 下的 PNG：4 张主图 + `depth_colorbar.png`，可选 `predicted_region_overlay.png`
- 可选：各案例的 `metadata.json`（不含路径）

**不要部署**

- `README.md`
- `GENERATION_REPORT.md`
- `contact_sheet.png`
- `previews/`
- `failure_cases/`
- 整个研究诊断目录 `work_dirs/…`

**读取方式**

- 网站 AI 只需读 manifest：`groups.{indoor,outdoor}.cases[i].images.*`，所有路径都相对于 manifest。
- 深度图有透明边距，放在浅色背景上。
- 建议在说明中写明"one of four samples"和"GT = depth actually recorded after moving"。
- 遮罩层用于区分"已观测地图"和"模型生成"。
