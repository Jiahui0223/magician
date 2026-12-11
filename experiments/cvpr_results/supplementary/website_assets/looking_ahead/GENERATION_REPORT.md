# Website: Looking Ahead（Predicting Before Planning）素材生成报告

日期 2026-12-05。本报告只供研究侧使用，不部署到网站。

## 0. 结论

- **素材**：4 个规划状态（室外 2、室内 2），都是 spec 建议的状态，与 FOP 的 4 个案例一一对应，没有替换。每个状态包含所有合法候选，室外 9 个、室内 8 个，共 34 个候选。每个候选有预测深度、新几何视图、俯视新几何图层和下一视角新几何图层。
- **来源**：分数和选择都是规划器日志里的原值，回放与日志逐位一致。图里用的是规划器自己打分时的 K = 4 个样本，展示第 0 个。
- **GPU**：经你同意，在 1 张 L40S 上做了一次只读回放：gpu117，作业 3589985 和 3589988，合计约 6.5 分钟。没有训练，没有改任何已有文件或结果，没有 push。
- **验证**：7 类检查全部通过（第 7 节）。
- **两个值得放到网页上的事实**：
  - D1 的分数是**两步前瞻**：候选本身加上它最好的下一视角，所以 `combined` 字段已经填好。
  - 4 个状态里有 2 个，前瞻改变了决定：
    - Bridge：单步最好的是 c3（409.1），D1 选了 c8（单步 403.8，两步 934.5）。
    - TbHJr：单步最好的是 c5（213.0），D1 选了 c6（单步 201.5，两步 491.2）。

## 1. 路径

| 内容 | 路径 |
|---|---|
| 网站素材 | `experiments/cvpr_results/supplementary/website_assets/looking_ahead/` |
| manifest / README（可部署） | `…/looking_ahead/manifest.json`、`…/looking_ahead/README.md` |
| 每个状态 | `…/looking_ahead/{outdoor,indoor}/state_00{1,2}/` |
| 预览（仅审阅） | `…/looking_ahead/previews/<state>_preview.png` |
| 脚本 | `experiments/cvpr_results/supplementary/website_assets/scripts/la_replay.py`（GPU 回放）、`la_replay.sh` / `la_replay.sbatch`（启动）、`la_states*.txt`、`la_build.py`（CPU 出图、导出、验证） |
| 研究数据（不部署） | `work_dirs/cvpr_results/supplementary/website_assets/looking_ahead/`：`replay/<tag>.npz/.json`（所有视角的 4 个样本、守卫结果）、`replay/logs/`、`check/`（构建中间文件、frustum 投影检查图 `check_frustum_px.png`）、`validation.json` |

仓库根为 `/bsuscratch/jiahuizhang/projects/occupancy/seen2scene`。

## 2. 规划器与分数（取自代码）

**模型**：Seen2Map = V3-T0（sha256 `7ed0ddd7…`，无 cross-attention），flow matching 10 步，K = 4 个噪声图，seed key 冻结，潜变量每 10 步刷新。4 个状态都是刷新步，潜变量来自 P_t 本身。

**单步价值 V_k(视角)**：`h_policy.value_cov`，eps_cov = 1，cell = 1。
- 取样本 k 的预测第一命中点，要求它在规划域内，并且离所有已观测采样点（第 0..t 步存下的 10% 深度采样）都超过 1 个 runtime 单位。
- 这些点落入的 1×1×1 runtime 单位格子，每格权重取 max min((z/z0)², 1)，z 是预测的 z 深度。
- V_k 是这些格子权重之和。

**D1 分数**：`d_policy.py`，depth 2，λ = 0，D-v1 配置。
- Q(c) = max over c2 of mean_k V_k({c, c2})，即两个视角在同一样本 k 内取并集。
- c2 取 c 的设置网格邻居（6 种平移 + 4 种旋转），未访问过的优先；排除 c 本身，也排除线段穿过已知表面带的移动。
- 没有可用邻居时，取单步均值。

**单位**
- 室外：场景单位格。z0：Alhambra 39.51，Bridge 49.83。
- 室内：(1/7 m)³ 格。z0：QUCTc 13.05 m，TbHJr 5.72 m。

**选择规则**
- 室外 `m_score.choose`：取 argmax，并列时取最小下标；只有全部为 0 时才用 fallback。
- 室内 `nv_choice`：在未执行过的候选中取 argmax，并列取第一个；全部访问过则用全部候选；只有最大值 ≤ 0 时才随机 fallback。
- 室内各有 1 个候选因已访问而不参与选择：QUCTc 的 c0、TbHJr 的 c2。`state.json` 里用 `eligible_for_selection` 标出。

## 3. GPU 回放（`la_replay.py`）与守卫

**为什么要回放**
- 已存的 Fig. 4 / FOP 状态只保存了被执行的那个候选。
- 噪声来自 `torch.Generator(device=cuda)`，CPU 无法复现，所以其他候选必须在同型号 GPU（L40S）上重算。

**捕获方式**
- 在 d_policy 包装 `score_state` 之前，插入一个只保存引用、不改值的直通包装。
- 这样第 t 步的每一次前向都能拿到：首次调用是合法候选，之后是前瞻第二层的 29–47 个视角。
- 没有做第二次前向。

**室外**（Table 1 闭环 V3-T0-D1，V2M，rep 0）
- 按 planner child 的方式重建第 t 步：P1FusionB2 + b2 几何补丁 + h_policy capture + 4× 网格 + 冻结噪声 + 冻结 score_state + `d_policy.lookahead`。
- 守卫逐位等于日志：
  - 网格 sha256
  - 每个样本的单步值 h_value_k
  - H0 distp1
  - D1 分数
  - 每个根的最优路径及 Q
  - pick = argmax
- 另外检查第 t+1 帧位姿 = legal_idx[pick]。

**室内**（EXP7 MP3D-150，OURS/V2M）
- 与 `fig4_indoor_replay.py` 相同的冻结链，从第 0 步回放到第 t 步。
- 第 0..t 每一步都逐位等于 planner.jsonl：D1 分数、nv_choice 的 pick / greedy / fallback / 候选集、刷新框。
- 检查第 t+1 帧位姿 = pick。
- **配置路径**：EXP7 的 planner_info 记录的 D 配置路径是 11-18 整理之前的 `cvpr_results/exp7/configs/`，文件已经移到 `fig/experiments/mp3d_uav/configs/`。回放只在文件 sha256 等于日志记录的 config_sha256（`4bce058c…`）时才接受新路径，并且 `DP.install` 报告的 sha 也必须相同。两项都满足。

**两种域都做的检查**：用捕获到的样本重新计算每个根最优路径的 Q，与规划器的 per-root Q 逐位相等。这说明第二视角的预测就是规划器用的那一份。

| 状态 | N | 第二层视角 | 回放步数 | 耗时 | 守卫 |
|---|---|---|---|---|---|
| Alhambra s0 t10 | 9 | 46 | 单步重建 | 117 s | 全部通过 |
| Bridge s0 t10 | 9 | 47 | 单步重建 | 16 s | 全部通过 |
| TbHJr L1 S112 t10 | 8 | 37 | 0..10 | 59 s | 全部通过 |
| QUCTc L1 S34 t40 | 8 | 29 | 0..40 | 200 s | 全部通过 |

## 4. 状态与结果

表中"单步"是单步均值，"两步"是 D1 分数。

| id | 状态 | FOP 案例 | 选中 | 两步 | 单步 | 单步最好 | 第二视角 | 实际单步（仅评估） |
|---|---|---|---|---|---|---|---|---|
| outdoor_state_001 | Alhambra s0 t10 | outdoor_case_002 | c4 | 1147.9 | 582.9 | c4 | [5,4,9,1,7] | 373.4 |
| outdoor_state_002 | Manhattan Bridge s0 t10 | outdoor_case_003 | c8 | 934.5 | 403.8 | **c3 (409.1)** | [11,4,4,1,8] | 603.2 |
| indoor_state_001 | QUCTc6BB5sX L1 S34 t40 | indoor_case_004（论文 Fig. 4） | c4 | 132.8 | 60.5 | c4 | [15,0,35,2,6] | 18.7 |
| indoor_state_002 | TbHJrupSAjP L1 S112 t10 | indoor_case_002 | c6 | 491.2 | 201.5 | **c5 (213.0)** | [8,1,0,2,2] | 70.4 |

**"实际单步"**：用同一个价值函数作用在执行后记录到的深度上（第 t+1 帧，像素 (4r+2, 4c+2)，与射线块中心差 0.5 px）。只用于评估，不是规划器输入。
- 与预测相比：室外一个偏高、一个偏低；室内两例预测都明显偏高（约 3 倍）。
- 室内偏高与已知的地图漏洞（porous band）和局部区域有关，这里只如实记录，不展开分析。
- 网页如果要展示这个数，需要注明"evaluation only"。

所有候选的 GT 深度只有被选中的那一个有：其他候选从未被访问，没有记录。spec 中可选的"渲染 GT 网格"这次没有做，`actual_gain` 统一为 null。

## 5. 出图规则（`la_build.py`）

**俯视图**
- 部分地图 = `p1_full.full_points(第 0..t 帧)`，与 FOP 相同；只保留在域内的点，室内切掉天花板。
- 渲染器、EDL、雾效、颜色都与 FOP `partial_scene.png` 相同，画布 1600×900。

**俯视视角**
- 仰角：室外 35°，室内 60°。
- 方位：被选候选相机的后方偏 ±70°（与 FOP 相同），取所有候选视锥被遮挡平均最少的一侧，数值相同时取 +70°。
- 构图包含：所有候选视锥、各候选最优第二视角的视锥、当前相机，以及所有候选新点的 0.5–99.5 百分位框（保证图层不被裁掉）。
- 视角本身不依赖预测。

**视锥**
- 长度 = 0.085 × 构图较大边。FOP 是 0.17 × 800 px ≈ 136 px，这里 1600 px 宽保持同样的屏幕尺寸。
- 未选中的视锥用细线、淡填充，选中的用紫色。

**新几何图层**
- 内容是样本 0 中被价值函数计为"新"的预测命中点（runtime 坐标），室内同样切天花板，用俯视相机渲染。
- 在已观测地图前面的部分不透明，在后面的部分 alpha 0.35（透视），所以可以直接叠在 `scene_base.png` 上。
- `next_new_layer`：最优第二视角样本 0 的新点中，落在候选 c 自己新格子以外的部分，即第二视角额外新增的部分，用浅绿色。

**深度和 new_in_view**：与 FOP 格式完全一致，同一个 `depth_rgba` 函数、同一色图和范围。

## 6. 与 spec 的差异

1. 使用了 GPU 回放（你批准的）。
2. 候选编号用规划器自己的 0 基编号 `c0…c(N-1)`，与 FOP 的 `candidate_id` 一致；spec 示例写的是 c1…cN。
3. `predicted_gain` 是 D1 两步分数，`one_step_gain` 另外给出。图像展示候选自身的样本 0；第二视角在 `combined` 和 `next_new_layer` 中。
4. 视锥长度按屏幕像素与 FOP 对齐，而不是按构图比例。
5. 每个状态多了 `depth_colorbar.png` 和 `c<k>_next_new_layer.png` 两类文件，都是可选的。
6. 新增 `eligible_for_selection` / `visited_before` 字段（室内的"优先未访问"规则）。

## 7. 验证（`la_build.py validate`，全部通过）

| # | 检查 | 结果 |
|---|---|---|
| 1 | 分数与选择等于规划器日志 | 是，逐位相等；每个根最优路径的 Q 重算逐位相等 |
| 2 | 执行的下一位姿 = 选中候选 | 是（4/4） |
| 3 | 俯视相机一致、像素对齐 | base / all / 所有 new_layer 都是 1600×900、同一 crop；scene_all 只在视锥附近与 base 不同；所有 frustum_px 都在画布内；投影检查图在 `check/<state>/check_frustum_px.png` |
| 4 | 深度色图和范围与 FOP 相同 | 是；每张 pred_depth PNG 都能由数组逐像素重建 |
| 5 | new_in_view / new_layer 就是分数计入的命中 | 绿色射线 = 规划器的 novel 掩码，逐像素一致；新点数 = 新射线数；由这些点重算的样本 0 单步值与规划器值的相对差 ≤ 3.0e-8（点以 float32 保存） |
| 6 | 文件齐全，尺寸正确 | 是（156 个 PNG） |
| 7 | 没有未来输入，JSON 中没有内部路径 | 部分地图只用第 0..t 帧；第 t+1 帧只用于被选候选的评估 GT；manifest 和 state.json 中没有路径或账户信息 |

## 8. 局限

- 每个状态的候选里，约一半位于当前位置、只是旋转不同，所以视锥呈扇形重叠，网页上需要靠按钮和分数条辅助点击。
- 图像只展示 1 个样本，分数用的是 4 个样本的均值；FOP 已经说明样本之间的翻转比例为 5–24%。
- 室外单位是非公制场景单位；室内和室外的分数尺度不同，不能直接比较。
- 室内的预测单步值明显高于"实际单步"（第 4 节）。

## 9. 复现

```bash
# GPU（只读回放，1 张 L40S）
cd experiments/cvpr_results/supplementary/website_assets/scripts
sbatch la_replay.sbatch                                                    # 4 个状态
sbatch --export=ALL,STATES=$PWD/la_states_indoor.txt la_replay.sbatch      # 只跑室内
# CPU（2 线程）
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
PY=/bsuscratch/jiahuizhang/envs/seen2scene/bin/python
$PY -I la_build.py render && $PY -I la_build.py export && $PY -I la_build.py validate
```

## 10. 部署

- **复制**：`manifest.json`、`README.md`、`{outdoor,indoor}/state_00N/` 的全部文件。按 spec，放到 `_source/looking_ahead/`、`static/images/nbv/`、`static/data/nbv/`。
- **不部署**：`previews/`、本报告、研究目录 `work_dirs/…`。
